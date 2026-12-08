"""Hybrid NSGA-II experiment runner (rover-aware + optional local search).

Mirrors ``experiments/nsga2_baseline.py`` one-for-one so the arms remain
comparable under ``docs/BENCHMARKING_PROTOCOL.md``: lazy evaluator import,
``perf_counter`` around the optimization loop only, scoring exclusively
through ``utils.metrics`` (official ``combine_scores``, reference point
``[1.2, 1.4]``), one unmodified ``ParetoArchive``, and append-only summary
CSVs alongside uniquely timestamped per-run archive/history files.

The four ablation arms are selected purely by the two switches, so every
arm runs the same code path with the same budget:

    rover_aware  local_search   variant
    -----------  ------------   -----------------
    False        False          nsga2_control     (equivalent to optimizer.nsga2)
    True         False          nsga2_rover
    False        True           nsga2_ls
    True         True           hybrid_full

Results are written under ``experiments/results/hybrid/``. Random Search
and the original NSGA-II results stay where they were produced.

Run as a module from the project root (the evaluator resolves its dataset
path relative to the working directory)::

    python -m experiments.hybrid_baseline --seed 1 --max-evaluations 150 --rover-aware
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
from optimizer.hybrid_nsga2 import HybridParams, HybridRecord, run_hybrid_nsga2
from utils import metrics

DEFAULT_OUTPUT_DIR = os.path.join("experiments", "results", "hybrid")

_SUMMARY_FILENAME = "hybrid_summary.csv"
_SUMMARY_COLUMNS = [
    "seed", "variant", "rover_aware", "local_search",
    "population_size", "n_generations", "max_evaluations",
    "n_evaluations", "n_ga_evaluations", "n_ls_evaluations",
    "n_generations_completed", "n_feasible", "n_infeasible", "n_invalid",
    "feasibility_rate", "archive_size", "official_score", "hypervolume",
    "elapsed_seconds", "min_f1", "min_f2",
    "n_rover_repairs", "n_ls_calls", "n_ls_accepted", "n_gap_injected",
    "stratified_init", "gap_targeting", "gap_injection_rate",
    "p_crossover", "eta_c", "eta_m", "p_mutation_cont", "p_mutation_int",
    "p_swap", "local_search_budget_fraction", "local_search_mode",
]

_HISTORY_COLUMNS = [
    "eval_index", "generation", "source", "chromosome",
    "f1", "f2", "c1", "c2", "feasible", "inserted", "invalid",
]


def variant_name(rover_aware: bool, local_search: bool,
                 stratified_init: bool = False, gap_targeting: bool = False) -> str:
    """Canonical arm name for the switch combination."""
    if stratified_init or gap_targeting:
        tag = "strat" if stratified_init else ""
        tag += "gap" if gap_targeting else ""
        return f"nsga2_rover_{tag}" if rover_aware else f"nsga2_{tag}"
    if rover_aware and local_search:
        return "hybrid_full"
    if rover_aware:
        return "nsga2_rover"
    if local_search:
        return "nsga2_ls"
    return "nsga2_control"


@dataclass(frozen=True)
class HybridConfig:
    """Configuration for one hybrid run. Defaults match the approved
    150-evaluation comparison tier (population 30, 4 offspring generations)."""

    seed: int
    max_evaluations: int = 150
    population_size: int = 30
    n_generations: int = 4
    rover_aware: bool = True
    local_search: bool = False
    stratified_init: bool = False
    gap_targeting: bool = False
    gap_injection_rate: float = 0.20
    local_search_budget_fraction: float = 0.10
    local_search_interval: int = 1
    local_search_mode: str = "combined"
    local_search_step_fraction: float = 0.05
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
                f"seed must be a genuine integer (bool is not accepted); got "
                f"{type(self.seed).__name__}"
            )
        if isinstance(self.max_evaluations, bool) or not isinstance(
            self.max_evaluations, (int, np.integer)
        ):
            raise TypeError("max_evaluations must be a genuine integer")
        if self.max_evaluations <= 0:
            raise ValueError(
                f"max_evaluations must be positive; got {self.max_evaluations}"
            )
        if not isinstance(self.save_history, bool):
            raise TypeError("save_history must be a bool")
        if self.output_dir is not None and not isinstance(self.output_dir, str):
            raise TypeError("output_dir must be a str or None")
        self.params()      # delegates all algorithm-parameter validation

    def params(self) -> HybridParams:
        return HybridParams(
            population_size=self.population_size,
            n_generations=self.n_generations,
            p_crossover=self.p_crossover,
            eta_c=self.eta_c,
            eta_m=self.eta_m,
            p_mutation_cont=self.p_mutation_cont,
            p_mutation_int=self.p_mutation_int,
            p_swap=self.p_swap,
            rover_aware=self.rover_aware,
            local_search=self.local_search,
            stratified_init=self.stratified_init,
            gap_targeting=self.gap_targeting,
            gap_injection_rate=self.gap_injection_rate,
            local_search_budget_fraction=self.local_search_budget_fraction,
            local_search_interval=self.local_search_interval,
            local_search_mode=self.local_search_mode,
            local_search_step_fraction=self.local_search_step_fraction,
        )

    @property
    def variant(self) -> str:
        return variant_name(self.rover_aware, self.local_search,
                            self.stratified_init, self.gap_targeting)


@dataclass(frozen=True)
class HybridRunResult:
    seed: int
    variant: str
    rover_aware: bool
    local_search: bool
    stratified_init: bool
    gap_targeting: bool
    gap_injection_rate: float
    population_size: int
    n_generations: int
    max_evaluations: int
    n_evaluations: int
    n_ga_evaluations: int
    n_ls_evaluations: int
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
    n_rover_repairs: int
    n_ls_calls: int
    n_ls_accepted: int
    n_gap_injected: int
    p_crossover: float
    eta_c: float
    eta_m: float
    p_mutation_cont: float
    p_mutation_int: float
    p_swap: float
    local_search_budget_fraction: float
    local_search_mode: str
    archive_entries: Tuple[ArchiveEntry, ...]


def run_hybrid_baseline(config: HybridConfig) -> HybridRunResult:
    """Run one hybrid optimization against the official evaluator.

    The rover compatibility matrix is built from the evaluator's own rover
    table, radius and ``_min_rover_dist``; this module never hardcodes
    those values.
    """
    rng = np.random.default_rng(config.seed)

    import pykep as pk

    from evaluator.constellations_udp import udp   # lazy, expensive import
    from optimizer.rover_geometry import compatibility_matrix, rover_distance_matrix

    lb, ub = udp.get_bounds()
    n_int = udp.get_nix()
    rover_threshold = udp._min_rover_dist
    sat_threshold = udp._min_sat_dist

    distances = rover_distance_matrix(udp.lambdas, udp.phis, pk.EARTH_RADIUS / 1000.0)
    compatible = compatibility_matrix(distances, rover_threshold)

    run_timestamp = datetime.now().strftime("%Y%m%dT%H%M%S%f")

    history_file = None
    on_record = None
    if config.output_dir is not None and config.save_history:
        os.makedirs(config.output_dir, exist_ok=True)
        history_path = os.path.join(
            config.output_dir,
            f"hybrid_history_{config.variant}_seed{config.seed}_{run_timestamp}.csv",
        )
        history_file = open(history_path, "w", newline="", encoding="utf-8")
        history_writer = csv.writer(history_file)
        history_writer.writerow(_HISTORY_COLUMNS)

        def on_record(record: HybridRecord) -> None:
            history_writer.writerow([
                record.eval_index, record.generation, record.source,
                list(record.chromosome), record.f1, record.f2, record.c1,
                record.c2, record.feasible, record.inserted, record.invalid,
            ])

    try:
        start_time = time.perf_counter()
        result = run_hybrid_nsga2(
            rng, udp.fitness, lb, ub, n_int, rover_threshold, sat_threshold,
            config.max_evaluations, params=config.params(),
            compatible=compatible, on_record=on_record,
        )
        elapsed_seconds = time.perf_counter() - start_time
    finally:
        if history_file is not None:
            history_file.close()

    entries = result.archive.entries
    official_score = metrics.official_hypervolume_score(
        result.archive.objective_points()
    )
    positive_hv = -official_score / 10000.0

    if entries:
        min_f1 = min(e.f1 for e in entries)
        min_f2 = min(e.f2 for e in entries)
    else:
        min_f1 = min_f2 = None

    run_result = HybridRunResult(
        seed=config.seed, variant=config.variant,
        rover_aware=config.rover_aware, local_search=config.local_search,
        stratified_init=config.stratified_init, gap_targeting=config.gap_targeting,
        gap_injection_rate=config.gap_injection_rate,
        population_size=config.population_size,
        n_generations=config.n_generations,
        max_evaluations=config.max_evaluations,
        n_evaluations=result.n_evaluations,
        n_ga_evaluations=result.n_ga_evaluations,
        n_ls_evaluations=result.n_ls_evaluations,
        n_generations_completed=result.n_generations_completed,
        n_feasible=result.n_feasible, n_infeasible=result.n_infeasible,
        n_invalid=result.n_invalid,
        feasibility_rate=result.n_feasible / result.n_evaluations,
        archive_size=len(result.archive), official_score=official_score,
        hypervolume=positive_hv, elapsed_seconds=elapsed_seconds,
        min_f1=min_f1, min_f2=min_f2,
        n_rover_repairs=result.n_rover_repairs,
        n_ls_calls=result.n_ls_calls, n_ls_accepted=result.n_ls_accepted,
        n_gap_injected=result.n_gap_injected,
        p_crossover=config.p_crossover, eta_c=config.eta_c, eta_m=config.eta_m,
        p_mutation_cont=config.p_mutation_cont,
        p_mutation_int=config.p_mutation_int, p_swap=config.p_swap,
        local_search_budget_fraction=config.local_search_budget_fraction,
        local_search_mode=config.local_search_mode,
        archive_entries=entries,
    )

    if config.output_dir is not None:
        os.makedirs(config.output_dir, exist_ok=True)
        _write_summary_csv(run_result, os.path.join(config.output_dir, _SUMMARY_FILENAME))
        _write_archive_csv(
            entries,
            os.path.join(
                config.output_dir,
                f"hybrid_archive_{config.variant}_seed{config.seed}_{run_timestamp}.csv",
            ),
        )

    return run_result


def _write_summary_csv(result: HybridRunResult, path: str) -> None:
    """Append one summary row; header written only once."""
    file_has_content = os.path.exists(path) and os.path.getsize(path) > 0
    with open(path, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if not file_has_content:
            writer.writerow(_SUMMARY_COLUMNS)
        writer.writerow([getattr(result, c) for c in _SUMMARY_COLUMNS])


def _write_archive_csv(entries: Tuple[ArchiveEntry, ...], path: str) -> None:
    """Same schema as the Random Search and NSGA-II archives, so all three
    can be pooled by one tool. An empty archive writes no file."""
    if not entries:
        return
    n_genes = len(entries[0].chromosome)
    columns = [f"x{i}" for i in range(n_genes)] + ["f1", "f2", "c1", "c2"]
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(columns)
        for e in entries:
            writer.writerow(list(e.chromosome) + [e.f1, e.f2, e.c1, e.c2])


def _build_arg_parser():
    import argparse

    p = argparse.ArgumentParser(
        description="Hybrid NSGA-II runner (ESA SpOC2 constellations)"
    )
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--max-evaluations", type=int, default=150)
    p.add_argument("--population-size", type=int, default=30)
    p.add_argument("--n-generations", type=int, default=4)
    p.add_argument("--rover-aware", action="store_true")
    p.add_argument("--local-search", action="store_true")
    p.add_argument("--stratified-init", action="store_true")
    p.add_argument("--gap-targeting", action="store_true")
    p.add_argument("--gap-injection-rate", type=float, default=0.20)
    p.add_argument("--local-search-budget-fraction", type=float, default=0.10)
    p.add_argument("--local-search-interval", type=int, default=1)
    p.add_argument("--local-search-mode", type=str, default="combined")
    p.add_argument("--output-dir", type=str, default=None)
    p.add_argument("--save-history", action="store_true")
    return p


if __name__ == "__main__":
    _args = _build_arg_parser().parse_args()
    _config = HybridConfig(
        seed=_args.seed,
        max_evaluations=_args.max_evaluations,
        population_size=_args.population_size,
        n_generations=_args.n_generations,
        rover_aware=_args.rover_aware,
        local_search=_args.local_search,
        stratified_init=_args.stratified_init,
        gap_targeting=_args.gap_targeting,
        gap_injection_rate=_args.gap_injection_rate,
        local_search_budget_fraction=_args.local_search_budget_fraction,
        local_search_interval=_args.local_search_interval,
        local_search_mode=_args.local_search_mode,
        output_dir=_args.output_dir,
        save_history=_args.save_history,
    )
    _result = run_hybrid_baseline(_config)
    print(_result)
