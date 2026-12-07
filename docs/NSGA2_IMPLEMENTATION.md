# NSGA-II Implementation — Architecture and Record

Companion to `docs/NSGA2_DESIGN.md` (the approved design) and
`docs/NSGA2_RESULTS.md` (the experimental outcome). This file records what
was actually built, the decisions taken during implementation, and the
deviations from the design document — with reasons.

Implemented 2026-11-23 (sorting, operators) and 2026-12-07 (selection,
loop, runner).

## 1. Module map

Every module below is pure Python with no evaluator dependency except
`experiments/nsga2_baseline.py`. Each is independently unit-testable, and a
static source check in each test file asserts the absence of an
`import evaluator` statement.

| Module | Responsibility | Evaluator? | Tests |
|---|---|---|---|
| `optimizer/initialization.py` | `random_chromosome` — mixed-variable sampling (pre-existing) | no | 24 |
| `optimizer/archive.py` | `ParetoArchive`, `dominates`, `is_feasible` (pre-existing) | no | 48 |
| `optimizer/nsga2_sorting.py` | `constraint_violation`, `constraint_dominates`, `fast_non_dominated_sort`, `crowding_distance` | no | 48 |
| `optimizer/nsga2_operators.py` | `sbx_crossover`, `polynomial_mutation`, `uniform_integer_crossover`, `integer_reset_mutation`, `crossover`, `mutate` | no | 102 |
| `optimizer/selection.py` | `assign_ranks_and_crowding`, `binary_tournament_selection`, `environmental_selection` | no | 54 |
| `optimizer/nsga2.py` | `NSGA2Params`, `EvaluationRecord`, `NSGA2Result`, `run_nsga2` — the generational loop | no | 58 |
| `experiments/nsga2_baseline.py` | `NSGA2Config`, `NSGA2RunResult`, `run_nsga2_baseline`, CSV writers, CLI | yes (lazy) | 36 |
| `utils/comparison_visualizations.py` | the five comparison figures | yes (scoring only) | — |

Dependency direction is strictly one-way:
`nsga2_baseline -> nsga2 -> {selection -> nsga2_sorting -> archive, nsga2_operators, initialization}`.
No circular imports; nothing duplicates dominance, feasibility, archive,
initialization or metrics logic.

## 2. The generational loop

`run_nsga2` implements `docs/NSGA2_DESIGN.md` Section 2:

1. Sample `min(population_size, max_evaluations)` initial chromosomes with
   `random_chromosome`; evaluate each once.
2. Per generation: assign ranks and crowding distances, fill a mating pool
   by binary tournament, produce offspring with the mixed-variable
   crossover and mutation operators, evaluate each offspring once.
3. Combine parents and offspring, apply elitist environmental selection
   down to exactly `population_size` survivors.
4. Offer every feasible individual to one global `ParetoArchive`,
   including individuals later discarded from the population.

The loop is **evaluator-agnostic**: it takes an `evaluate(chromosome)`
callable. This is what lets the whole evolutionary process be tested with a
synthetic fitness function, with no SGP4 propagation or rover-dataset load.

### Evaluation budget

`max_evaluations` is a hard cap, enforced structurally rather than implied:

- the initial population is truncated if the budget is smaller than it;
- each generation produces `min(population_size, remaining_budget)`
  offspring, so a final generation may legitimately be **partial**;
- the loop breaks as soon as the budget is exhausted;
- a closing assertion raises `RuntimeError` if the count ever exceeded the
  cap.

Tests verify the exact count for every budget from 1 to 39 plus the
approved 150 (`30 x (4 + 1)`), each against a call-counting evaluator, so
"every evaluator call is counted" is checked rather than assumed.

### Non-finite results

A structurally malformed `evaluate` result (not 4 real numbers, or a
multidimensional array) raises and aborts the run. A structurally valid
result containing `NaN`/infinity is counted as `n_invalid`, excluded from
both the population and the archive, and the run continues — mirroring
`experiments/baseline.py`'s policy exactly so the two algorithms treat the
evaluator identically. If the **entire** initial population is non-finite,
`RuntimeError` is raised rather than silently returning an empty result.
Zero invalid evaluations have occurred in 3,100 real evaluations to date.

## 3. Selection

`binary_tournament_selection` draws two candidates uniformly **with
replacement** per mating-pool slot and applies the crowded-comparison
operator: lower rank wins; on equal rank the larger crowding distance wins;
on a full tie the winner is drawn from the supplied `Generator`. The random
tie-break is an addition to the design document, which specified only the
first two levels.

`environmental_selection` constraint-sorts the combined population, accepts
whole fronts in rank order, and truncates the first overflowing front by
descending crowding distance (population index as a deterministic
tie-break) to land on exactly `n_select`. It returns indices only; the
input population is never modified.

Both use the same comparator, so the algorithm has one ranking definition,
not two.

## 4. Decisions taken during implementation

1. **Module split differs from the design document.**
   `docs/NSGA2_DESIGN.md`'s review log placed selection and the loop inside
   `experiments/nsga2_baseline.py`. They were instead split into
   `optimizer/selection.py` and `optimizer/nsga2.py` so the loop stays
   evaluator-free and unit-testable without SGP4. The design's actual
   constraint — do not extract `experiments/baseline.py`'s private helpers
   into a shared module — is preserved: `optimizer/nsga2.py` defines its
   own validation, and `experiments/baseline.py` was not touched.

2. **Rank and crowding distance are recomputed on the survivors** at the
   start of each generation, rather than carried over from the
   environmental-selection fill as Deb's original C implementation does.
   Ranks are provably identical either way, because whole fronts are added
   in rank order; only crowding distances differ, and computing them among
   the actual survivors is the more accurate density estimate. The
   difference affects tie-breaks within a front only.

3. **No duplicate-chromosome rejection at initialization.** With 10
   continuous genes drawn from `rng.uniform`, exact duplicates have
   probability ~0, so a rejection step would be dead code. Duplicates
   *do* legitimately arise later — a child is an exact copy of a parent
   when crossover does not fire and no gene mutates (observed at roughly
   3 in 16 on a short synthetic run) — which is normal GA behaviour; the
   archive's existing duplicate-objective policy handles it.

4. **Population members are stored as tuples**, so no operator or caller
   can mutate a parent in place. This makes "parents are never modified" a
   structural property rather than a convention.

5. **Results layout.** New output goes to `experiments/results/nsga2/` and
   `experiments/results/comparison/`. The Random Search results stay at
   their original flat paths under `experiments/results/`: they are
   committed, independently audited in `docs/PHASE3_AUDIT.md`, and
   referenced by path from three documents, so relocating them would
   rewrite historical results.

6. **A checked-in figure generator.** `utils/comparison_visualizations.py`
   regenerates all five comparison figures from the result CSVs. This
   deliberately avoids repeating the gap recorded in
   `docs/VISUALIZATIONS.md` Section 7, where the four original Random
   Search figures have no re-runnable generator.

## 5. Running it

The project's runners are invoked **as modules**, from the project root —
the evaluator resolves its dataset path relative to the working directory,
and module invocation puts the project root on `sys.path`. Running
`python experiments/nsga2_baseline.py` directly fails with
`ModuleNotFoundError: No module named 'optimizer'`, because that form puts
`experiments/` on the path instead. `experiments/baseline.py` has the same
requirement.

```powershell
conda activate spoc2-constellations

# one run
python -m experiments.nsga2_baseline --seed 1 --max-evaluations 150 `
    --population-size 30 --n-generations 4 `
    --output-dir experiments/results/nsga2 --save-history

# the full 10-seed tier (what docs/NSGA2_RESULTS.md reports)
foreach ($s in 1..10) {
    python -m experiments.nsga2_baseline --seed $s --max-evaluations 150 `
        --population-size 30 --n-generations 4 `
        --output-dir experiments/results/nsga2 --save-history
}

# figures
python -m utils.comparison_visualizations

# tests
python -m unittest discover -s tests
```

Defaults match the approved configuration, so the parameters above are
explicit only for the record; every run also writes its own parameters into
`nsga2_summary.csv`.

## 6. Test coverage

430 tests pass across the whole suite (0 failures, 0 errors, 0 skips, 0
warnings), of which 148 are new in this phase.

- **Selection (54):** rank comparison, crowding tie-break, random
  tie-break, rank dominating distance, `inf` distances, exact population
  size for every requested size, whole-front fill, partial-front
  truncation, elitism, feasible-over-infeasible survival, all-infeasible
  CV ranking, reproducibility, input immutability, invalid inputs.
- **Loop (58):** budget enforcement across 40+ configurations, partial and
  odd generations, zero generations, every call counted, population size
  and chromosome integrity on every evaluated individual, archive
  feasibility/non-dominance/duplicates, record indices and generation
  labels, streaming callback, reproducibility, non-finite handling,
  all-infeasible runs, argument validation, malformed evaluator results.
- **Runner (36):** config validation, CSV schema and append semantics, and
  a real-evaluator integration block covering initialization, real
  chromosome evaluation, valid offspring, at least one completed
  generation, budget adherence, a feasible non-dominated archive, finite
  values, agreement with a direct `combine_scores` call, the
  `hypervolume == -score/10000` relationship, history/archive file
  contents, and same-seed reproducibility.

## 7. Known limitations

- The 150-evaluation tier is small for a GA; see `docs/NSGA2_RESULTS.md`
  for what that implies about the measured difference.
- `optimizer/nsga2.py` and `optimizer/selection.py` are exercised against
  the real 20-variable bounds only through `experiments/nsga2_baseline.py`'s
  integration tests; the unit tests themselves use small synthetic bounds.
- The integer-operator choice (uniform crossover and reset mutation versus
  SBX-then-round) and the constraint-violation normalization remain
  project decisions flagged for future ablation, not settled results.
- Protocol Section 12's ≤100-vector submission downselection is still
  unimplemented; no archive produced so far exceeds 100 entries.
