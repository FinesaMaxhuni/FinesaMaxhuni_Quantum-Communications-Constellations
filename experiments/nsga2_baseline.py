"""NSGA-II experiment runner for the ESA SpOC2 constellations problem.

This is the NSGA-II counterpart to ``experiments/baseline.py`` (Random
Search) and deliberately mirrors its conventions one-for-one, so the two
algorithms are comparable under ``docs/BENCHMARKING_PROTOCOL.md``:

- The official evaluator is imported **lazily**, once per run, inside the
  run function - never at module import time.
- ``elapsed_seconds`` is measured with ``time.perf_counter()`` around the
  **optimization loop only**: it excludes the one-off
  ``evaluator.constellations_udp`` import/construction (SGP4 propagation
  plus rover-dataset load) and excludes the final Hypervolume computation
  (protocol Section 6).
- Scoring goes exclusively through ``utils.metrics``, which delegates to
  the official ``combine_scores``; the ``[1.2, 1.4]`` reference point and
  the ``-HV * 10000`` convention are never touched.
- ``optimizer.archive.ParetoArchive`` is the single archive implementation
  (protocol Section 7).
- Results are written as CSV with a fixed-name, append-only summary plus
  uniquely timestamped per-run archive/history files (protocol Sections
  8-9).

Everything algorithmic lives in ``optimizer/nsga2.py`` and the modules it
composes; this file only builds the configuration, supplies the evaluator,
times the run, scores the archive, and writes files.

Results are written under ``experiments/results/nsga2/`` by default. The
Random Search results stay where they were originally produced
(``experiments/results/``) - they are committed, independently audited
(``docs/PHASE3_AUDIT.md``) and referenced by path from the documentation,
so they are deliberately not relocated.
"""
from __future__ import annotations

import csv
import os
import time
from dataclasses import dataclass
from datetime import datetime
from typing import Optional, Tuple

import numpy as np

from optimizer.archive import ArchiveEntry
from optimizer.nsga2 import EvaluationRecord, NSGA2Params, run_nsga2
from utils import metrics

ALGORITHM_NAME = "nsga2"

DEFAULT_OUTPUT_DIR = os.path.join("experiments", "results", "nsga2")

_SUMMARY_FILENAME = "nsga2_summary.csv"
_SUMMARY_COLUMNS = [
    "seed",
    "algorithm",
    "population_size",
    "n_generations",
    "max_evaluations",
    "n_evaluations",
    "n_generations_completed",
    "n_feasible",
    "n_infeasible",
    "n_invalid",
    "feasibility_rate",
    "archive_size",
    "official_score",
    "hypervolume",
    "elapsed_seconds",
    "min_f1",
    "min_f2",
    "p_crossover",
    "eta_c",
    "eta_m",
    "p_mutation_cont",
    "p_mutation_int",
    "p_swap",
]

_HISTORY_COLUMNS = [
    "eval_index",
    "generation",
    "chromosome",
    "f1",
    "f2",
    "c1",
    "c2",
    "feasible",
    "inserted",
    "invalid",
]


@dataclass(frozen=True)
class NSGA2Config:
    """Configuration for one NSGA-II run.

    The defaults are the approved initial comparison tier from
    ``docs/NSGA2_DESIGN.md`` Section 9: population 30 over 4 offspring
    generations, i.e. exactly ``30 * (4 + 1) = 150`` evaluations, matching
    the mandated Random Search budget.

    Args:
        seed: RNG seed for ``np.random.default_rng``. Genuine integer.
        max_evaluations: hard cap on evaluator calls. Genuine positive
            integer. Kept separate from ``population_size`` /
            ``n_generations`` so the budget is enforced explicitly rather
            than implied by the parameters.
        population_size: NSGA-II population size ``N``.
        n_generations: number of offspring generations after the initial
            population.
        p_crossover: per-pair probability of applying SBX to the
            continuous block.
        eta_c: SBX distribution index.
        eta_m: polynomial mutation distribution index.
        p_mutation_cont: per-gene mutation probability, continuous genes.
        p_mutation_int: per-gene mutation probability, integer genes.
        p_swap: per-gene integer uniform-crossover swap probability.
        output_dir: directory to write result files into, or None to run
            entirely in memory and write nothing.
        save_history: if True (and ``output_dir`` is not None), stream a
            per-evaluation history CSV to disk.
    """

    seed: int
    max_evaluations: int = 150
    population_size: int = 30
    n_generations: int = 4
    p_crossover: float = 0.9
    eta_c: float = 15.0
    eta_m: float = 20.0
    p_mutation_cont: float = 0.1
    p_mutation_int: float = 0.1
    p_swap: float = 0.5
    output_dir: Optional[str] = None
    save_history: bool = False

    def __post_init__(self) -> None:
        if isinstance(self.seed, bool) or not isinstance(self.seed, (int, np.integer)):
            raise TypeError(
                f"seed must be a genuine integer (bool is not accepted); "
                f"got {type(self.seed).__name__}"
            )
        if isinstance(self.max_evaluations, bool) or not isinstance(
            self.max_evaluations, (int, np.integer)
        ):
            raise TypeError(
                f"max_evaluations must be a genuine integer (bool is not "
                f"accepted); got {type(self.max_evaluations).__name__}"
            )
        if self.max_evaluations <= 0:
            raise ValueError(
                f"max_evaluations must be positive; got {self.max_evaluations}"
            )
        if not isinstance(self.save_history, bool):
            raise TypeError(
                f"save_history must be a bool; got {type(self.save_history).__name__}"
            )
        if self.output_dir is not None and not isinstance(self.output_dir, str):
            raise TypeError(
                f"output_dir must be a str or None; got {type(self.output_dir).__name__}"
            )
        # Delegates every algorithm-parameter check to NSGA2Params, so the
        # validation rules exist in exactly one place.
        self.params()

    def params(self) -> NSGA2Params:
        """The algorithm parameters as an ``NSGA2Params`` instance."""
        return NSGA2Params(
            population_size=self.population_size,
            n_generations=self.n_generations,
            p_crossover=self.p_crossover,
            eta_c=self.eta_c,
            eta_m=self.eta_m,
            p_mutation_cont=self.p_mutation_cont,
            p_mutation_int=self.p_mutation_int,
            p_swap=self.p_swap,
        )


@dataclass(frozen=True)
class NSGA2RunResult:
    """Outcome of one NSGA-II run.

    ``min_f1`` and ``min_f2`` are independent minima across the final
    archive and may belong to different entries - they are summary
    statistics, not a claim that one chromosome achieves both. Both are
    None iff the archive ended up empty.
    """

    seed: int
    algorithm: str
    population_size: int
    n_generations: int
    max_evaluations: int
    n_evaluations: int
    n_generations_completed: int
    n_feasible: int
    n_infeasible: int
    n_invalid: int
    feasibility_rate: float
    archive_size: int
    official_score: float
    hypervolume: float
    elapsed_seconds: float
    min_f1: Optional[float]
    min_f2: Optional[float]
    p_crossover: float
    eta_c: float
    eta_m: float
    p_mutation_cont: float
    p_mutation_int: float
    p_swap: float
    archive_entries: Tuple[ArchiveEntry, ...]


def run_nsga2_baseline(config: NSGA2Config) -> NSGA2RunResult:
    """Run one NSGA-II optimization against the official evaluator.

    The official evaluator's own ``_min_rover_dist`` (3000 km) and
    ``_min_sat_dist`` (50 km) attributes are read and passed through as the
    constraint-violation normalization constants, exactly as
    ``docs/NSGA2_DESIGN.md`` Section 4.1 specifies - this module never
    hardcodes those numbers itself.

    Args:
        config: the run configuration.

    Returns:
        An :class:`NSGA2RunResult`.

    Raises:
        TypeError, ValueError: propagated from ``optimizer.nsga2`` for a
            malformed configuration or a structurally invalid
            ``udp.fitness()`` result.
        RuntimeError: propagated if the initial population produced no
            usable individual at all.
    """
    rng = np.random.default_rng(config.seed)

    from evaluator.constellations_udp import udp  # lazy, expensive import

    lb, ub = udp.get_bounds()
    n_int = udp.get_nix()
    rover_threshold = udp._min_rover_dist
    sat_threshold = udp._min_sat_dist

    run_timestamp = datetime.now().strftime("%Y%m%dT%H%M%S%f")

    history_file = None
    history_writer = None
    on_record = None
    if config.output_dir is not None and config.save_history:
        os.makedirs(config.output_dir, exist_ok=True)
        history_path = os.path.join(
            config.output_dir,
            f"nsga2_history_seed{config.seed}_{run_timestamp}.csv",
        )
        history_file = open(history_path, "w", newline="", encoding="utf-8")
        history_writer = csv.writer(history_file)
        history_writer.writerow(_HISTORY_COLUMNS)

        def on_record(record: EvaluationRecord) -> None:
            history_writer.writerow(
                [
                    record.eval_index,
                    record.generation,
                    list(record.chromosome),
                    record.f1,
                    record.f2,
                    record.c1,
                    record.c2,
                    record.feasible,
                    record.inserted,
                    record.invalid,
                ]
            )

    try:
        start_time = time.perf_counter()
        result = run_nsga2(
            rng,
            udp.fitness,
            lb,
            ub,
            n_int,
            rover_threshold,
            sat_threshold,
            config.max_evaluations,
            params=config.params(),
            on_record=on_record,
        )
        elapsed_seconds = time.perf_counter() - start_time
    finally:
        if history_file is not None:
            history_file.close()

    entries = result.archive.entries
    official_score = metrics.official_hypervolume_score(result.archive.objective_points())
    # Derived arithmetically from the official score rather than calling
    # metrics.hypervolume() again, so the official Hypervolume computation
    # runs exactly once per run (same convention as experiments/baseline.py).
    positive_hv = -official_score / 10000.0

    if entries:
        min_f1 = min(entry.f1 for entry in entries)
        min_f2 = min(entry.f2 for entry in entries)
    else:
        min_f1 = None
        min_f2 = None

    run_result = NSGA2RunResult(
        seed=config.seed,
        algorithm=ALGORITHM_NAME,
        population_size=config.population_size,
        n_generations=config.n_generations,
        max_evaluations=config.max_evaluations,
        n_evaluations=result.n_evaluations,
        n_generations_completed=result.n_generations_completed,
        n_feasible=result.n_feasible,
        n_infeasible=result.n_infeasible,
        n_invalid=result.n_invalid,
        feasibility_rate=result.n_feasible / result.n_evaluations,
        archive_size=len(result.archive),
        official_score=official_score,
        hypervolume=positive_hv,
        elapsed_seconds=elapsed_seconds,
        min_f1=min_f1,
        min_f2=min_f2,
        p_crossover=config.p_crossover,
        eta_c=config.eta_c,
        eta_m=config.eta_m,
        p_mutation_cont=config.p_mutation_cont,
        p_mutation_int=config.p_mutation_int,
        p_swap=config.p_swap,
        archive_entries=entries,
    )

    if config.output_dir is not None:
        os.makedirs(config.output_dir, exist_ok=True)
        _write_summary_csv(
            run_result, os.path.join(config.output_dir, _SUMMARY_FILENAME)
        )
        _write_archive_csv(
            entries,
            os.path.join(
                config.output_dir,
                f"nsga2_archive_seed{config.seed}_{run_timestamp}.csv",
            ),
        )

    return run_result


def _write_summary_csv(result: NSGA2RunResult, path: str) -> None:
    """Append one summary row for ``result`` to ``path``.

    Writes the header only if ``path`` does not yet exist or is empty, so
    repeated runs accumulate rows in one file rather than overwriting
    earlier results.
    """
    file_has_content = os.path.exists(path) and os.path.getsize(path) > 0
    with open(path, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if not file_has_content:
            writer.writerow(_SUMMARY_COLUMNS)
        writer.writerow(
            [
                result.seed,
                result.algorithm,
                result.population_size,
                result.n_generations,
                result.max_evaluations,
                result.n_evaluations,
                result.n_generations_completed,
                result.n_feasible,
                result.n_infeasible,
                result.n_invalid,
                result.feasibility_rate,
                result.archive_size,
                result.official_score,
                result.hypervolume,
                result.elapsed_seconds,
                result.min_f1,
                result.min_f2,
                result.p_crossover,
                result.eta_c,
                result.eta_m,
                result.p_mutation_cont,
                result.p_mutation_int,
                result.p_swap,
            ]
        )


def _write_archive_csv(entries: Tuple[ArchiveEntry, ...], path: str) -> None:
    """Write the final Pareto archive to ``path``: one row per entry, with
    columns ``x0..x{n-1}`` (the chromosome genes), ``f1``, ``f2``, ``c1``,
    ``c2`` - the identical schema ``experiments/baseline.py`` writes, so
    both algorithms' archives can be pooled by the same tooling.

    Documented empty-archive behavior (same as Random Search): if
    ``entries`` is empty, no file is written at all, so a "no feasible
    solutions found" outcome is unambiguous from the filesystem alone
    rather than looking like a populated front.
    """
    if not entries:
        return

    n_genes = len(entries[0].chromosome)
    columns = [f"x{i}" for i in range(n_genes)] + ["f1", "f2", "c1", "c2"]

    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(columns)
        for entry in entries:
            writer.writerow(
                list(entry.chromosome) + [entry.f1, entry.f2, entry.c1, entry.c2]
            )


def _build_arg_parser():
    import argparse

    parser = argparse.ArgumentParser(
        description="NSGA-II experiment runner (ESA SpOC2 constellations)"
    )
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--max-evaluations", type=int, default=150)
    parser.add_argument("--population-size", type=int, default=30)
    parser.add_argument("--n-generations", type=int, default=4)
    parser.add_argument("--p-crossover", type=float, default=0.9)
    parser.add_argument("--eta-c", type=float, default=15.0)
    parser.add_argument("--eta-m", type=float, default=20.0)
    parser.add_argument("--p-mutation-cont", type=float, default=0.1)
    parser.add_argument("--p-mutation-int", type=float, default=0.1)
    parser.add_argument("--p-swap", type=float, default=0.5)
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--save-history", action="store_true")
    return parser


if __name__ == "__main__":
    _parser = _build_arg_parser()
    _args = _parser.parse_args()
    _config = NSGA2Config(
        seed=_args.seed,
        max_evaluations=_args.max_evaluations,
        population_size=_args.population_size,
        n_generations=_args.n_generations,
        p_crossover=_args.p_crossover,
        eta_c=_args.eta_c,
        eta_m=_args.eta_m,
        p_mutation_cont=_args.p_mutation_cont,
        p_mutation_int=_args.p_mutation_int,
        p_swap=_args.p_swap,
        output_dir=_args.output_dir,
        save_history=_args.save_history,
    )
    _result = run_nsga2_baseline(_config)
    print(_result)
