# Benchmarking Protocol — Random Search, NSGA-II, and Future Algorithms

This document codifies the rules every multi-objective optimization
algorithm implemented for this project must follow, so that results are
directly comparable without re-deriving conventions from
`experiments/baseline.py`'s source each time. It formalizes practice
already established and independently verified for Random Search (see
`docs/PHASE3_AUDIT.md`) into an explicit, reusable protocol for NSGA-II
and anything implemented after it.

Rules marked **MANDATORY** must hold for any result that claims to be
comparable under this protocol. Items marked **OPTIONAL** are useful
analyses that do not affect comparability if omitted.

## 1. Evaluator, bounds, and representation — MANDATORY

- Every algorithm must call the same unmodified evaluator singleton,
  `evaluator.constellations_udp.udp`, imported lazily (not at module
  import time), exactly as `experiments/baseline.py` does. The evaluator
  source file and `data/spoc2/constellations/rovers.txt` must never be
  modified by any algorithm's code.
- Decision-variable bounds must come from `udp.get_bounds()` and the
  integer-variable count from `udp.get_nix()` at run time — never
  hardcoded or duplicated in algorithm-specific code (matching
  `optimizer/initialization.py`'s existing contract).
- The chromosome representation is fixed: 20 variables, the first
  `len(lb) - udp.get_nix()` continuous (Python `float`), the trailing
  `udp.get_nix()` genuinely integer (Python `int`, not integer-valued
  `float` — `evaluator.constellations_udp`'s own `plot()`/internal
  arithmetic can fail or silently misbehave on float Walker-count genes,
  as observed directly during this project's visualization work).
  Any new algorithm's variation operators (crossover, mutation, etc.)
  must preserve this int/float split exactly.

## 2. Feasibility — MANDATORY

- A candidate is feasible iff `c1 <= 0 and c2 <= 0`, exactly as returned
  by `udp.fitness(x)`. Use `optimizer.archive.is_feasible(c1, c2)` for
  this check — never re-derive the condition inline.
- No algorithm may silently repair, project, or discard infeasible
  candidates before archiving; infeasible evaluations must still be
  **counted** (see Section 8), only excluded from the Pareto archive
  itself, matching `ParetoArchive.try_insert`'s existing behavior.

## 3. Evaluation budget — MANDATORY for the baseline comparison tier

- The **initial baseline comparison budget is 150 evaluations per seed**
  — the exact budget already used for the Random Search results recorded
  in `docs/PHASE3_AUDIT.md`. Any first NSGA-II vs. Random Search
  comparison must use this same budget per seed.
- Larger-budget experiments are allowed as a **separate, explicitly
  labeled tier** (e.g. "1000-evaluation comparison") — results from
  different budgets must never be merged into the same comparison table
  or statistic. Every reported result must state its evaluation budget
  alongside it.

## 4. Independent seeds — MANDATORY

- **At least 10 independent seeds** are required for any result used in
  a final comparative claim (matching the 10 main seeds, 1-10, already
  used for Random Search; the separate pilot run, seed 1000, is excluded
  from all comparative statistics, consistent with `docs/PHASE3_AUDIT.md`).
- Reusing the same seed **values** (1, 2, ..., 10) across algorithms is
  required for bookkeeping consistency, but **does not by itself make
  results "paired"** in the statistical sense — see Section 10. Each
  algorithm consumes its own RNG stream independently; using the same
  seed integer does not synchronize their internal random draws unless
  an algorithm is specifically engineered to share a random stream
  (which none currently are).

## 5. Hypervolume reference point and score convention — MANDATORY

- The reference point is **`[1.2, 1.4]`**, hardcoded inside the official
  evaluator's `combine_scores()` and never configurable — no algorithm
  or metrics code may override it. `utils.metrics.official_hypervolume_score`
  already enforces this by construction (it has no reference-point
  parameter at all).
- The **official score** is `-HV * 10000` (more negative = better); the
  **positive Hypervolume** is `-official_score / 10000.0`. Always compute
  both via `utils.metrics.official_hypervolume_score`/`hypervolume` (or,
  for an exact second opinion, the evaluator's own `combine_scores`
  directly) — never reimplement the hypervolume calculation.

## 6. Runtime measurement convention — MANDATORY

- Report **`elapsed_seconds`** as the duration of the per-evaluation loop
  only (candidate generation + evaluator call + archive update, summed
  over the full evaluation budget), measured with `time.perf_counter()`.
- **Explicitly excluded** from `elapsed_seconds`: the one-time evaluator
  import/construction cost (SGP4 propagation + rover-dataset load) and
  any final Hypervolume computation performed after the loop — matching
  `experiments/baseline.py::run_random_search`'s documented convention
  exactly. Any new algorithm's runtime reporting must state, in its own
  docstring, exactly where its timer starts and stops, using the same
  boundary convention.
- Runtime and any timestamp-derived values must **never** be used as
  reproducibility checks (they are expected to vary run-to-run); only
  deterministic outputs (archive contents, objective values, counts) may
  be used to verify reproducibility.

## 7. Pareto archive construction — MANDATORY

- Every algorithm must insert every feasible evaluation into an
  `optimizer.archive.ParetoArchive` instance via `try_insert(...)` —
  the same, unmodified class used by Random Search. No algorithm may
  implement its own dominance/archive logic.
- Exact-duplicate `(f1, f2)` pairs are resolved first-inserted-wins, and
  dominated entries are evicted automatically by `try_insert` — this is
  not reconfigurable per algorithm.

## 8. Required per-run records — MANDATORY

Every run (one seed, one algorithm, one budget tier) must record at
least:

| Field | Definition |
|---|---|
| `seed` | the RNG seed used |
| `n_evaluations` | the evaluation budget for this run |
| `n_feasible` / `n_infeasible` / `n_invalid` | counts that must sum to `n_evaluations` (an `n_invalid` evaluation is one where `udp.fitness()` returned a structurally valid but non-finite result — see `experiments/baseline.py::_validate_fitness_result`/`_all_finite` for the exact definition) |
| `archive_size` | `len(ParetoArchive)` at the end of the run |
| `official_score` / `hypervolume` | from `utils.metrics`, computed once per run (not per evaluation, to avoid redundant computation — see `experiments/baseline.py`'s explicit single-call pattern) |
| `elapsed_seconds` | per Section 6 |
| `min_f1` / `min_f2` | independent per-objective minima across the final archive (may belong to different solutions — never implied to be a single chromosome's values) |

## 9. Storage and reproducibility — MANDATORY

- A fixed-name, append-only summary CSV (one row per run) — never
  overwritten, new runs always appended, matching
  `baseline_summary.csv`'s existing pattern.
- A uniquely-named (seed + timestamp) per-run archive CSV with one row
  per retained solution: all 20 chromosome genes (named `x0`..`x19`)
  plus `f1, f2, c1, c2` — matching the existing archive CSV schema
  exactly, so cross-algorithm tooling (e.g. the global-front verification
  script pattern used in `docs/PHASE3_AUDIT.md`) works unmodified.
- A single fixed RNG instance per run (e.g.
  `np.random.default_rng(seed)` for Random Search; the NSGA-II
  equivalent must be similarly singular and seeded once at run start,
  never reseeded mid-run) — identical seed + identical code must
  reproduce identical archive contents and official score exactly
  (already demonstrated for Random Search in `docs/PHASE3_AUDIT.md`).
- History logging (**OPTIONAL**, opt-in): if enabled, stream one row per
  evaluation to a per-run CSV (index, chromosome, f1, f2, c1, c2,
  feasibility, archive-insertion outcome), in the exact order evaluations
  occurred — required only if convergence tracking (Section 10) is
  wanted for that run.

## 10. Convergence tracking — OPTIONAL

- If history logging was enabled, a convergence curve can be
  reconstructed by replaying history rows, **in their original recorded
  order**, through a fresh `ParetoArchive`, recomputing
  `utils.metrics.hypervolume` after each evaluation — exactly the method
  used for `images/convergence/hypervolume_convergence.png` and
  independently re-verified in `docs/PHASE3_AUDIT.md` (all 10 Random
  Search seeds' replayed final values matched their summary-CSV values
  exactly). Any algorithm wanting a convergence plot must use this same
  replay method, not a separately tracked running value, to avoid drift
  between the logged history and the reported curve.

## 11. Statistical reporting — MANDATORY where comparisons are claimed

- Report **mean** and **sample standard deviation** (`ddof=1`, i.e.
  Python's `statistics.stdev` or `numpy.std(ddof=1)` — matching what was
  used for the Random Search results) across the >=10 seeds, for every
  headline metric (hypervolume, archive size, feasibility rate, runtime).
- **Choosing a comparison test between two algorithms' seed samples**:
  - Default to an **unpaired (independent two-sample) comparison** —
    e.g. Welch's t-test (unequal-variance) or, given the modest sample
    size (n=10 per algorithm) and no verified normality assumption, the
    non-parametric **Mann-Whitney U test** is the safer default.
  - A **paired** test (paired t-test or Wilcoxon signed-rank, pairing by
    seed index) is only valid if the two algorithms' runs for the same
    seed index are *actually coupled* through a shared source of
    randomness by design (e.g. an identical initial population or
    identical random draw sequence at some shared stage) — **reusing the
    same seed integer alone does not establish this coupling**. Do not run
    or report a paired test unless such coupling has been verified and
    documented. **For the Random Search vs NSGA-II comparison this
    coupling has now been verified — see Section 11.1.**
  - State the chosen test, its assumptions, and the resulting p-value (or
    confidence interval) explicitly whenever a comparative claim ("NSGA-II
    outperforms Random Search") is made. Do not report a difference in
    sample means alone as a significance claim.
  - **Report every test performed, not the most favourable one.** Where
    several tests of the same hypothesis are reported, say which one was
    the pre-specified primary analysis and which are sensitivity checks
    (see Section 11.2).

### 11.1 Verified common-random-numbers coupling (Random Search vs NSGA-II)

Both `experiments/baseline.py` and `experiments/nsga2_baseline.py` build
their first individuals the same way: `np.random.default_rng(seed)` feeding
`optimizer.initialization.random_chromosome` with the official bounds.
Because NSGA-II draws its entire initial population before consuming RNG
for anything else, **NSGA-II's initial population of 30 is byte-identical
to Random Search's first 30 sampled chromosomes for the same seed**.

This was verified directly against the stored per-evaluation histories, not
assumed: for every one of seeds 1-10, all 30 of the leading chromosomes
match (30/30 x 10 seeds). The two runs therefore share **30 of their 150
evaluations** by construction, and diverge only from evaluation 31 onward,
where Random Search continues sampling independently while NSGA-II begins
evolving.

Consequences for analysis:

1. **A paired test is appropriate here**, and the condition in Section 11
   is satisfied — the coupling is real, structural and verified, not
   merely a shared seed integer. Pairing by seed removes the variance
   contributed by the shared starting sample, which is why the paired
   analysis is the more sensitive one.
2. **The two samples are not fully independent**, so the unpaired tests
   are conservative here rather than exact; their independence assumption
   is violated in the direction of under-stating the effect.
3. **Report both.** The paired test is the pre-specified primary analysis
   for this comparison; the unpaired tests are reported as sensitivity
   checks, so the conclusion is not an artifact of the pairing choice.
4. This coupling is a property of how the two runners are written, not a
   deliberate experimental design choice. **Any future algorithm added to
   this comparison must have its coupling re-verified**, not assumed: an
   algorithm that consumes RNG differently before building its initial
   population (e.g. one that samples a larger pool and filters it) will
   not share Random Search's leading draws, and the paired test would then
   be invalid for it.

The framing this supports is precise: the comparison answers *"given the
same first 30 random samples, is it better to draw 120 more random samples
or to evolve 120 offspring?"* — not *"are these two algorithms different
when started independently?"*.

### 11.2 Multiple comparisons — MANDATORY to state

When more than one p-value is reported from the same experiment, state
explicitly whether a multiplicity correction was applied and what the
conclusion is with and without it.

- Several tests of the **same** hypothesis (e.g. paired t, Wilcoxon,
  Welch, Mann-Whitney all testing the Hypervolume difference) are not a
  family of independent comparisons; they are alternative analyses of one
  question. The protection against test-shopping is to **report all of
  them**, which this protocol requires, plus naming the primary analysis
  in advance.
- Tests of **distinct** hypotheses (e.g. Hypervolume and feasibility rate)
  do form a family. Where a family-wise claim is made, report a
  Holm-Bonferroni adjustment across all reported p-values and state which
  results survive it.

## 12. Submission procedure (≤100 decision vectors) — MANDATORY if a submission-equivalent artifact is produced

- The official platform accepts **at most 100 decision vectors per
  submission** (confirmed directly from the official evaluator
  description, see `docs/PHASE3_AUDIT.md`, Objective 4).
- If an algorithm's final global archive (Section 13) has **≤100**
  entries, the entire archive is the submission-equivalent artifact —
  no downselection needed. (This has been the case for every Random
  Search result so far: the verified global front has 36 entries.)
- If an algorithm's final global archive has **>100** entries, a
  documented downselection is required before treating it as a
  submission-equivalent artifact. The specified method: iteratively
  remove the archive point with the **smallest marginal Hypervolume
  contribution** (computed via repeated calls to
  `utils.metrics.official_hypervolume_score` with and without that
  point) until exactly 100 remain. **This procedure is specified here
  but has not yet been exercised or validated against real data**, since
  no archive produced so far has exceeded 100 entries — it must be
  implemented and tested before being relied upon, not assumed to work.

## 13. Three distinct Hypervolume quantities — MANDATORY to distinguish

Never use these interchangeably; always state which one is being
reported:

1. **Mean per-run Hypervolume** — the arithmetic mean of `hypervolume`
   across the >=10 independent per-seed archives, each scored on its own
   (Section 8/11). For Random Search: **0.533455** (sample std 0.003387,
   10 seeds). Reflects typical single-run performance, not the best
   achievable result.
2. **Pooled global-front Hypervolume** — the Hypervolume of the single
   non-dominated front obtained by merging all seeds' archives through a
   fresh `ParetoArchive` (Section 7), filtering cross-run duplicates and
   dominated points (Section 2 of `docs/PHASE3_AUDIT.md`). For Random
   Search: **0.553869** (36-point global front, seeds 1-10). This is
   higher than the mean per-run value because pooling independent runs
   can only add or preserve coverage, never reduce it — this is expected,
   not an error.
3. **Final submission Hypervolume** — the Hypervolume of the ≤100-vector
   artifact actually formatted per Section 12 for submission to the
   official platform. For Random Search, this currently **equals** the
   pooled global-front value (36 ≤ 100, no downselection needed) — but
   this equality will not generally hold for an algorithm whose global
   front exceeds 100 points, or for the official leaderboard, which
   scores a one-time submission file, not a reproducible research result.
   **No actual submission has been made for this project**; this
   quantity is documented for when/if one is prepared, not reported as
   an existing result.

## What is already implemented vs. still to be defined

| Protocol element | Status |
|---|---|
| Sections 1-9, 11 (evaluator, bounds, feasibility, budget, seeds, reference point, runtime convention, archive, storage, statistics choice) | Already practiced for Random Search, now written down explicitly here |
| Section 10 (convergence tracking) | Already demonstrated and re-verified for Random Search |
| Section 11.1 (common-random-numbers coupling) | **Verified** for Random Search vs NSGA-II (30/30 leading chromosomes identical, all 10 seeds); must be re-verified for any future algorithm |
| Section 11.2 (multiple comparisons) | Applied to the Random Search vs NSGA-II comparison; see `docs/NSGA2_RESULTS.md` |
| Section 12 (submission downselection) | Specified, **still not implemented or tested** — no archive produced so far exceeds 100 entries (largest pooled front: 43) |
| Section 13 (three HV quantities) | Computed and distinguished for both algorithms; see `docs/NSGA2_RESULTS.md` Section 5 |
| An actual statistical comparison between two algorithms | **Done** — Random Search vs NSGA-II at an identical 150-evaluation budget over 10 seeds each, reported in `docs/NSGA2_RESULTS.md` Section 4 |
