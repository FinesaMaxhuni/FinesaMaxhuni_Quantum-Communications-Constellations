"""Random Search baseline for the ESA SpOC2 constellations problem.

This module is pure orchestration: it reuses `optimizer.initialization`,
`optimizer.archive`, and `utils.metrics` exactly as implemented and tested
in Modules 1-3, and never reimplements chromosome generation, feasibility,
Pareto dominance, or Hypervolume calculation itself.

Run from the project root (the evaluator loads `rovers.txt` via a path
relative to the current working directory), with the spoc2-constellations
conda environment's Library\\bin on PATH (see docs/ENVIRONMENT_SETUP.md).
"""
from __future__ import annotations

import csv
import math
import os
import time
from dataclasses import dataclass
from datetime import datetime
from typing import List, Optional, Tuple

import numpy as np

from optimizer.archive import ArchiveEntry, ParetoArchive, is_feasible
from optimizer.initialization import random_chromosome
from utils import metrics

_SUMMARY_FILENAME = "baseline_summary.csv"
_SUMMARY_COLUMNS = [
    "seed",
    "n_evaluations",
    "n_feasible",
    "n_infeasible",
    "n_invalid",
    "archive_size",
    "official_score",
    "hypervolume",
    "elapsed_seconds",
    "min_f1",
    "min_f2",
]
_HISTORY_COLUMNS = [
    "eval_index",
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
class BaselineConfig:
    """Configuration for one Random Search baseline run.

    Args:
        seed: RNG seed for `np.random.default_rng`. Must be a genuine
            integer (bool rejected).
        n_evaluations: number of chromosomes to sample and evaluate. Must
            be a positive genuine integer (bool rejected).
        output_dir: directory to write result files into, or None to run
            entirely in-memory and write nothing.
        save_history: if True (and output_dir is not None), stream a
            per-evaluation history CSV to disk. Ignored (no history kept,
            no file written) if output_dir is None - there would be
            nowhere to stream it to.
    """

    seed: int
    n_evaluations: int
    output_dir: Optional[str] = None
    save_history: bool = False

    def __post_init__(self) -> None:
        if isinstance(self.seed, bool) or not isinstance(self.seed, (int, np.integer)):
            raise TypeError(
                f"seed must be a genuine integer (bool is not accepted); "
                f"got {type(self.seed).__name__}"
            )
        if isinstance(self.n_evaluations, bool) or not isinstance(
            self.n_evaluations, (int, np.integer)
        ):
            raise TypeError(
                f"n_evaluations must be a genuine integer (bool is not "
                f"accepted); got {type(self.n_evaluations).__name__}"
            )
        if self.n_evaluations <= 0:
            raise ValueError(
                f"n_evaluations must be positive; got {self.n_evaluations}"
            )
        if not isinstance(self.save_history, bool):
            raise TypeError(
                f"save_history must be a bool; got {type(self.save_history).__name__}"
            )
        if self.output_dir is not None and not isinstance(self.output_dir, str):
            raise TypeError(
                f"output_dir must be a str or None; got {type(self.output_dir).__name__}"
            )


@dataclass(frozen=True)
class BaselineResult:
    """Outcome of one Random Search baseline run.

    `min_f1` and `min_f2` are independent minima across the final archive
    and may belong to different archive entries - they are summary
    statistics, not a claim that one chromosome achieves both. Both are
    None iff the archive ended up empty.
    """

    seed: int
    n_evaluations: int
    n_feasible: int
    n_infeasible: int
    n_invalid: int
    archive_size: int
    official_score: float
    hypervolume: float
    elapsed_seconds: float
    min_f1: Optional[float]
    min_f2: Optional[float]
    archive_entries: Tuple[ArchiveEntry, ...]


def _validate_fitness_result(raw_result) -> Tuple[float, float, float, float]:
    """Validate the *structure* of one `udp.fitness()` call's return value.

    This checks only that the result looks like `[f1, f2, c1, c2]` -
    a one-dimensional sequence of exactly 4 numeric values. It does not
    check finiteness (NaN/inf is a separate, non-fatal case handled by the
    caller, see module docstring and the error-handling policy in
    `run_random_search`).

    `list` and `tuple` are accepted regardless of nesting (their length is
    simply checked). A `numpy.ndarray` is additionally required to be
    exactly one-dimensional - a malformed multidimensional array (e.g.
    shape (2, 2), which also happens to have 4 elements) is rejected
    explicitly rather than silently unpacked incorrectly.

    Raises:
        ValueError: if `raw_result` is not a list/tuple/1-D array, if a
            `numpy.ndarray` is not one-dimensional, or if the result does
            not have exactly 4 elements.
        TypeError: if any of the 4 values cannot be converted to float -
            this indicates a structural evaluator-contract violation (the
            official evaluator should always return real numbers), so it
            is allowed to propagate and abort the run, the same as any
            other unexpected evaluator exception.
    """
    if isinstance(raw_result, np.ndarray):
        if raw_result.ndim != 1:
            raise ValueError(
                "udp.fitness() must return a one-dimensional array of "
                f"exactly 4 values [f1, f2, c1, c2]; got an array with "
                f"shape {raw_result.shape}"
            )
        length = raw_result.shape[0]
    elif isinstance(raw_result, (list, tuple)):
        length = len(raw_result)
    else:
        raise ValueError(
            "udp.fitness() must return a list, tuple, or 1-D array of "
            f"exactly 4 values [f1, f2, c1, c2]; got {type(raw_result).__name__}"
        )

    if length != 4:
        raise ValueError(
            "udp.fitness() must return exactly 4 values [f1, f2, c1, c2]; "
            f"got {type(raw_result).__name__} of length {length}"
        )

    f1, f2, c1, c2 = raw_result
    return float(f1), float(f2), float(c1), float(c2)


def _all_finite(*values: float) -> bool:
    return all(math.isfinite(v) for v in values)


def run_random_search(config: BaselineConfig) -> BaselineResult:
    """Run one Random Search baseline against the official evaluator.

    Execution summary (see docs/PROBLEM_ANALYSIS.md for the evaluator
    contract this relies on): for `config.n_evaluations` iterations,
    sample a chromosome with `optimizer.initialization.random_chromosome`,
    evaluate it with the official `udp.fitness()`, classify it as
    feasible/infeasible/invalid, and attempt to insert it into a
    `ParetoArchive`. After the loop, score the final archive with
    `utils.metrics` (which itself delegates to the official
    `combine_scores`). Chromosome generation, feasibility, Pareto
    dominance, and Hypervolume are all reused unchanged from Modules 1-3.

    Error-handling policy:
        - A structurally malformed `udp.fitness()` result (wrong type or
          not exactly 4 values) raises `ValueError` and aborts the run.
        - Any other unexpected exception raised by `udp.fitness()` itself
          propagates unchanged (never silently caught).
        - A structurally valid result whose f1/f2/c1/c2 contains NaN or
          infinity is counted as `n_invalid` and the loop continues - it
          is not inserted into the archive and does not raise.
        - Every other evaluation is classified feasible/infeasible via
          `optimizer.archive.is_feasible` and offered to the archive.

    Timing: `elapsed_seconds` measures only the evaluation loop itself
    (chromosome sampling + `udp.fitness()` calls + archive updates, for
    all `n_evaluations` iterations). It explicitly excludes: the lazy
    `evaluator.constellations_udp` import/construction (SGP4 propagation,
    rover dataset load) that happens once before the loop starts, and the
    final Hypervolume computation that happens once after the loop ends.

    Output files (only written if `config.output_dir is not None`):
        - A summary CSV (fixed filename, appended across runs).
        - A Pareto-archive CSV (unique filename per run) - skipped
          entirely if the final archive is empty, documented behavior,
          see `_write_archive_csv`.
        - An optional, streamed-to-disk history CSV if
          `config.save_history` is True.
    """
    rng = np.random.default_rng(config.seed)

    from evaluator.constellations_udp import udp  # lazy, expensive import

    lb, ub = udp.get_bounds()
    n_int = udp.get_nix()

    archive = ParetoArchive()

    n_feasible = 0
    n_infeasible = 0
    n_invalid = 0

    run_timestamp = datetime.now().strftime("%Y%m%dT%H%M%S%f")

    history_file = None
    history_writer = None
    if config.output_dir is not None and config.save_history:
        os.makedirs(config.output_dir, exist_ok=True)
        history_path = os.path.join(
            config.output_dir,
            f"baseline_history_seed{config.seed}_{run_timestamp}.csv",
        )
        history_file = open(history_path, "w", newline="", encoding="utf-8")
        history_writer = csv.writer(history_file)
        history_writer.writerow(_HISTORY_COLUMNS)

    try:
        start_time = time.perf_counter()

        for eval_index in range(config.n_evaluations):
            chromosome = random_chromosome(rng, lb, ub, n_int)
            raw_result = udp.fitness(chromosome)  # unexpected exceptions propagate

            f1, f2, c1, c2 = _validate_fitness_result(raw_result)

            if not _all_finite(f1, f2, c1, c2):
                n_invalid += 1
                if history_writer is not None:
                    history_writer.writerow(
                        [eval_index, chromosome, f1, f2, c1, c2, "", "", True]
                    )
                continue

            feasible = is_feasible(c1, c2)
            if feasible:
                n_feasible += 1
            else:
                n_infeasible += 1

            inserted = archive.try_insert(chromosome, f1, f2, c1, c2)

            if history_writer is not None:
                history_writer.writerow(
                    [eval_index, chromosome, f1, f2, c1, c2, feasible, inserted, False]
                )

        elapsed_seconds = time.perf_counter() - start_time
    finally:
        if history_file is not None:
            history_file.close()

    points = archive.objective_points()
    official_score = metrics.official_hypervolume_score(points)
    # Derived directly from the official score (see Module 3's
    # hypervolume() == -official_hypervolume_score(points) / 10000.0
    # relationship) instead of calling metrics.hypervolume(points)
    # separately, so the official Hypervolume calculation itself is
    # performed only once per run.
    positive_hv = -official_score / 10000.0

    entries = archive.entries
    if entries:
        min_f1 = min(entry.f1 for entry in entries)
        min_f2 = min(entry.f2 for entry in entries)
    else:
        min_f1 = None
        min_f2 = None

    result = BaselineResult(
        seed=config.seed,
        n_evaluations=config.n_evaluations,
        n_feasible=n_feasible,
        n_infeasible=n_infeasible,
        n_invalid=n_invalid,
        archive_size=len(archive),
        official_score=official_score,
        hypervolume=positive_hv,
        elapsed_seconds=elapsed_seconds,
        min_f1=min_f1,
        min_f2=min_f2,
        archive_entries=entries,
    )

    if config.output_dir is not None:
        os.makedirs(config.output_dir, exist_ok=True)
        _write_summary_csv(result, os.path.join(config.output_dir, _SUMMARY_FILENAME))
        _write_archive_csv(
            entries,
            os.path.join(
                config.output_dir,
                f"baseline_archive_seed{config.seed}_{run_timestamp}.csv",
            ),
        )

    return result


def _write_summary_csv(result: BaselineResult, path: str) -> None:
    """Append one summary row for `result` to `path`.

    Writes the header only if `path` does not yet exist or is empty, so
    repeated calls across multiple runs accumulate rows in the same file
    rather than overwriting previous results.
    """
    file_has_content = os.path.exists(path) and os.path.getsize(path) > 0
    with open(path, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if not file_has_content:
            writer.writerow(_SUMMARY_COLUMNS)
        writer.writerow(
            [
                result.seed,
                result.n_evaluations,
                result.n_feasible,
                result.n_infeasible,
                result.n_invalid,
                result.archive_size,
                result.official_score,
                result.hypervolume,
                result.elapsed_seconds,
                result.min_f1,
                result.min_f2,
            ]
        )


def _write_archive_csv(entries: Tuple[ArchiveEntry, ...], path: str) -> None:
    """Write the final Pareto archive to `path`, one row per entry, with
    columns x0..x{n-1} (the chromosome genes), f1, f2, c1, c2.

    Documented empty-archive behavior: if `entries` is empty, no file is
    written at all (not an empty/header-only file). An empty archive is a
    legitimate outcome (e.g. the random search found no feasible
    solutions at all), but writing a file for it risks being mistaken for
    a real, populated Pareto front; skipping the write makes the "no
    solutions found" outcome unambiguous from the filesystem alone.
    """
    if not entries:
        return

    n_genes = len(entries[0].chromosome)
    columns = [f"x{i}" for i in range(n_genes)] + ["f1", "f2", "c1", "c2"]

    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(columns)
        for entry in entries:
            writer.writerow(list(entry.chromosome) + [entry.f1, entry.f2, entry.c1, entry.c2])


def _build_arg_parser():
    import argparse

    parser = argparse.ArgumentParser(description="Random Search baseline (ESA SpOC2 constellations)")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--n-evaluations", type=int, required=True)
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--save-history", action="store_true")
    return parser


if __name__ == "__main__":
    _parser = _build_arg_parser()
    _args = _parser.parse_args()
    _config = BaselineConfig(
        seed=_args.seed,
        n_evaluations=_args.n_evaluations,
        output_dir=_args.output_dir,
        save_history=_args.save_history,
    )
    _result = run_random_search(_config)
    print(_result)
