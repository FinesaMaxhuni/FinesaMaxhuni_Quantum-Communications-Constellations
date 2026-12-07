# NSGA-II Technical Design — ESA SpOC2 Quantum Communications Constellations

**Status: design document only. No source files were created or modified
to produce this document.** It is based on direct inspection of the
actual project files listed in Section 0, not assumptions about them.

Literature-based recommendations are explicitly marked **[Lit]**;
project-specific decisions driven by this problem's actual structure are
marked **[Project]**. Where literature offers more than one standard
option, both are presented and one is recommended with a stated reason.

## 0. Files Inspected

`evaluator/constellations_udp.py`, `optimizer/initialization.py`,
`optimizer/archive.py`, `utils/metrics.py`, `experiments/baseline.py`,
`tests/test_archive.py`, `tests/test_initialization.py`,
`tests/test_metrics.py`, `tests/test_baseline.py`,
`docs/PROBLEM_ANALYSIS.md`, `docs/BENCHMARKING_PROTOCOL.md`,
`docs/PHASE3_AUDIT.md`, `environment.yml`.

Facts re-confirmed directly from source (not assumed) that drive this
design:

- `random_chromosome(rng, lb, ub, n_int)` returns a plain Python `list`
  of length `len(lb)`: the first `len(lb)-n_int` entries `float`, the
  last `n_int` entries genuine `int`. It raises `TypeError`/`ValueError`
  on bad input and never imports the evaluator. (`optimizer/initialization.py`)
- `ParetoArchive.try_insert(chromosome, f1, f2, c1, c2)` only accepts
  **feasible** candidates (`is_feasible(c1,c2)`, i.e. `c1<=0 and c2<=0`);
  it silently returns `False` (not an error) for infeasible, duplicate,
  or dominated candidates, and raises `TypeError`/`ValueError` for
  malformed/non-finite input. It exposes the reusable pure functions
  `dominates(a, b)` and `is_feasible(c1, c2)` at module level — these
  must be reused, not re-derived. (`optimizer/archive.py`)
- `utils.metrics.official_hypervolume_score(points)` delegates entirely
  to the evaluator's own `combine_scores`, hardcodes nothing of its own
  except validation, and has no reference-point parameter at all — `[1.2,
  1.4]` cannot be changed through this module. `hypervolume(points) ==
  -official_hypervolume_score(points) / 10000.0`. (`utils/metrics.py`)
- `experiments/baseline.py::run_random_search` establishes the exact
  conventions this design must match: lazy `udp` import inside the run
  function; `elapsed_seconds` measured via `time.perf_counter()` around
  the evaluation loop only (excluding evaluator import and the final HV
  call); a private `_validate_fitness_result` that requires `udp.fitness()`
  to return exactly 4 numeric values (1-D, length 4) and raises
  `ValueError`/`TypeError` (aborting the run) on structural violations;
  a separate, non-fatal path for structurally-valid-but-non-finite
  results; `BaselineConfig`/`BaselineResult` frozen dataclasses with
  strict `__post_init__` validation (bool rejected for int fields, etc.).
- `evaluator.constellations_udp.udp.fitness(x)` returns `[f1, f2, c1,
  c2]`; `get_bounds()`/`get_nix()` give the authoritative 20-variable
  mixed bounds (10 continuous + 10 integer, confirmed in
  `docs/PROBLEM_ANALYSIS.md`); the evaluator must never be modified.
- `docs/BENCHMARKING_PROTOCOL.md` mandates: the 150-evaluation-per-seed
  initial comparison budget, >=10 seeds for final comparisons, the fixed
  `[1.2,1.4]` reference point, the exact runtime-measurement boundary
  described above, mandatory use of `ParetoArchive` (never a reimplemented
  archive), and the three-way distinction between mean per-run, pooled
  global-front, and final-submission Hypervolume.
- `docs/PHASE3_AUDIT.md` records Random Search's verified baseline:
  mean per-seed HV 0.533455 (std 0.003387, 10 seeds, 150 evals each),
  pooled global-front HV 0.553869 (36 solutions). The leaderboard
  third-place HV (0.6444772, visually confirmed from a user-provided
  screenshot, not independently browser-verified) is this design's
  long-term target, explicitly **not** a guaranteed result.
- `environment.yml` confirms `pygmo=2.20.0` is already installed in
  `spoc2-constellations` — `pygmo` ships its own NSGA-II and non-dominated
  sorting/crowding-distance utilities (`pygmo.fast_non_dominated_sorting`,
  `pygmo.crowding_distance`), which were deliberately **not** chosen as
  the implementation basis here (see Section 6) in favor of a from-scratch
  implementation directly over this project's own `ParetoArchive`/
  `random_chromosome`/`utils.metrics` stack, for consistency and
  testability reasons explained there.

## 1. Problem-Specific Design Decisions

- **[Project]** Every component operates on the chromosome exactly as
  `random_chromosome` already produces it: a 20-element list, genes 0-9
  `float`, genes 10-19 genuine `int`. No operator may convert an integer
  gene to `float` in the final offspring (this exact failure mode already
  broke `udp.plot()` once in this project — see `docs/VISUALIZATIONS.md`
  — when a CSV round-trip silently turned integer genes into floats).
- **[Project]** Feasibility is `c1<=0 and c2<=0`, checked exclusively via
  `optimizer.archive.is_feasible` — never re-derived inline anywhere in
  the new code.
- **[Project]** The reference point `[1.2,1.4]` and the `-HV*10000` score
  convention are never touched; all scoring goes through
  `utils.metrics`.
- **[Project]** The official evaluator is called through the same lazy,
  once-per-run `from evaluator.constellations_udp import udp` pattern as
  `run_random_search` — never imported at module level in the new
  `optimizer.*` modules (which, like `initialization.py`/`archive.py`,
  must stay evaluator-independent and fast to import for testing).

## 2. Algorithm Architecture

Proposed generational loop (standard NSGA-II structure **[Lit]**, Deb et
al. 2002):

```
1. P0 = N individuals via random_chromosome(rng, lb, ub, n_int), each evaluated once via udp.fitness
2. constrained-sort P0 into fronts; assign rank + crowding distance
3. for each feasible individual in P0: archive.try_insert(...)
4. for generation g = 1 .. n_generations:
     a. build mating pool of size N via binary tournament on (rank, crowding distance)
     b. produce N offspring via (crossover + mutation), evaluate each via udp.fitness (NEW evaluations only)
     c. for each feasible offspring: archive.try_insert(...)
     d. R = P_{g-1} + offspring (size 2N, fitness values carried forward, never re-evaluated)
     e. constrained-sort R into fronts
     f. P_g = fill fronts in order; for the last partially-included front, select by
        descending crowding distance until |P_g| == N exactly
     g. (if history/convergence logging enabled) record archive hypervolume at this generation
5. return final P_g, archive, and accumulated run statistics
```

Total evaluations = `population_size * (n_generations + 1)` (the initial
population counts as one evaluation batch). For the mandated 150-evaluation
baseline tier, see Section 9 for the exact `(population_size,
n_generations)` pair chosen to hit 150 exactly.

## 3. Mixed-Variable Genetic Operator Design

### 3.1 Continuous genes (indices 0-9)

- **Crossover — Simulated Binary Crossover (SBX) [Lit]**, Deb & Agrawal
  (1995). At the individual-pair level, apply crossover with probability
  `p_crossover` (else offspring = exact parent copies for these genes).
  If applied, each continuous gene is crossed **independently** (its own
  random draw `u ~ U(0,1)`, same distribution index `eta_c` for all 10
  genes) using the standard SBX spread-factor formula, producing two
  offspring from two parents. Result is clipped to `[lb_i, ub_i]`
  afterward as a safeguard (SBX can occasionally land exactly on or
  fractionally past a bound depending on `u` and `eta_c`).
  *Why appropriate*: SBX is the de facto standard crossover for
  real-coded NSGA-II specifically (used in the original NSGA-II paper
  itself), simulates the exploration behavior of binary-coded one-point
  crossover in continuous space, and its single tunable parameter
  (`eta_c`) has well-documented, widely-reused default ranges (10-20) —
  no problem-specific retuning is needed to get a reasonable starting
  point.
- **Mutation — Polynomial mutation [Lit]**, Deb & Goyal (1996), SBX's
  standard companion operator. Each continuous gene mutated independently
  with per-gene probability `p_mutation_cont` (recommended `1/10`, i.e.
  expected ~1 continuous gene mutated per individual — Deb's own
  commonly cited "1/L" heuristic, `L` = number of genes of that type),
  using distribution index `eta_m`. Clipped to `[lb_i, ub_i]`.

### 3.2 Integer genes (indices 10-19)

These 10 genes are **not homogeneous**: `S1,P1,F1,S2,P2,F2` are genuine
small-range ordinal counts (e.g. `F1,F2 ∈ [0,9]`, only 10 possible
values), while `r1..r4 ∈ [0,99]` are indices into a 100-row lookup table
where numerical adjacency carries no physical meaning (rover 16 and
rover 17 are unrelated surface locations — see `docs/PROBLEM_ANALYSIS.md`).
A continuous-style operator that assumes "nearby values are similar"
(including a rounded SBX/polynomial-mutation adaptation) is a mismatched
assumption for at least half of these genes, and is also prone to
collapsing diversity on the smallest ranges (`F1,F2,P1,P2`) purely from
rounding artifacts.

- **Crossover — Uniform crossover [Lit→Project choice]**, Syswerda
  (1989): each integer gene is inherited from parent A or parent B
  independently with probability 0.5. **Rejected alternative**: apply
  real-valued SBX to the integer genes and round the result (this is
  what the well-known `pymoo` library does for its integer variables
  **[Lit, pymoo: Blank & Deb, 2020]**). Uniform crossover is recommended
  **[Project]** here specifically because (a) it never needs rounding or
  a post-hoc validity check — it always produces an already-valid integer
  that one parent already had — and (b) it makes no locality assumption,
  which matters for the `r1..r4` genes. SBX-then-round remains a
  reasonable alternative and is flagged as a future ablation (Section 6).
- **Mutation — Uniform random resetting [Lit→Project choice]**: with
  per-gene probability `p_mutation_int` (recommended `1/10`, same "1/L"
  heuristic as above), replace that gene with a fresh independent draw
  from `rng.integers(lb_i, ub_i + 1)` — the exact inclusive-sampling call
  already used by `random_chromosome`, reused for consistency.
  **Rejected alternative**: integer polynomial mutation (small
  perturbation around the current value, then round) — this assumes
  locality, which is actively wrong for `r1..r4` and offers no real
  advantage over reset mutation on the already-tiny ranges of
  `F1,F2,P1,P2`. Uniform reset mutation is recommended **[Project]** as
  the single, defensible default for all 10 integer genes; a
  locality-aware alternative specifically for the 6 count-like genes
  (`S1,P1,F1,S2,P2,F2`) is noted as a plausible future refinement, not
  implemented initially (Section 6).
- **Type guarantee**: both operators are specified to return genuine
  `int` values with no intermediate `float` representation at any point
  for these 10 genes — not "float then cast," but integer arithmetic
  throughout (uniform crossover copies an existing int; reset mutation
  draws a new int directly via `rng.integers`).

### 3.3 Parent selection (connects Sections 4-5 to this section)

**Binary tournament selection [Lit]**, Deb et al. (2002): to build each
mating-pool slot, draw two individuals uniformly at random (with
replacement) and keep the one with the better `(rank, crowding distance)`
pair — lower rank wins; if tied on rank, higher crowding distance wins.
This reuses the exact same `(rank, crowding_distance)` comparator as
environmental selection (Section 5), so there is only one ranking
definition in the whole algorithm, not two.

## 4. Constraint-Handling Design

**Constraint-domination [Lit]**, Deb et al. (2002) — the standard
approach for constrained NSGA-II, chosen over penalty-function methods.

### 4.1 Constraint violation formula — verified and corrected

Re-reading `evaluator/constellations_udp.py` directly:

- `get_rover_constraint`: `c1 = self._min_rover_dist - min_d`, where
  `self._min_rover_dist = 3000` (km) and `min_d` is the minimum
  great-circle distance among the 4 selected rovers on the planet's
  surface (radius `pk.EARTH_RADIUS/1000`, confirmed `udp._min_rover_dist
  == 3000` by direct attribute inspection, not assumed).
- `get_sat_constraint`: `c2 = self._min_sat_dist - d_min`, where
  `self._min_sat_dist = 50` (km) and `d_min` is the minimum pairwise
  Euclidean distance among all graph nodes with line-of-sight, across
  all epochs (confirmed `udp._min_sat_dist == 50`).

Both are "allowable threshold minus actual minimum distance" in km, so
dimensionally they *look* comparable — but their **defining thresholds
differ by a factor of 60** (`3000` vs `50`), which bounds how large a
genuine violation of each can be: a maximally bad `c1` (two rovers
exactly coincident, `min_d=0`) is `3000`; a maximally bad `c2` (two
satellites exactly coincident, `d_min=0`) is only `50`.

**This was checked against real experimental data, not a single example
or a theoretical bound alone**: all 1,600 real evaluations recorded
across the existing Random Search history CSVs
(`experiments/results/baseline_history_seed{1..10}_*.csv`, plus the
pilot) were pulled and the actual `c1`/`c2` values inspected directly.

| | `c1` | `c2` |
|---|---:|---:|
| Range (all 1,600 evaluations) | -7287.3 to 3000.0 | -1027.5 to 40.7 |
| Mean / std | -821.7 / 2222.6 | -389.7 / 294.6 |
| Count positive (violating) | 639 | 38 |
| Mean of the positive (violating) values only | 1348.3 | 18.0 |

Of the 1,600 evaluations, **15 had both `c1>0` and `c2>0` simultaneously**
— exactly the cases where an unweighted sum's scale behavior actually
matters for comparing two infeasible individuals. For those 15, the raw
ratio `c1/c2` ranged from **1.18 to 420.25** (median ≈62) — **every
single one** had `c1` numerically larger than `c2`, confirming the scale
mismatch is systematic, not occasional. An unweighted sum would have let
`c1` alone decide essentially every infeasible-vs-infeasible comparison
in this real data, making `c2` numerically irrelevant to the CV ranking
whenever both constraints are violated together.

**Normalization is therefore necessary, and a reproducible method exists
directly from evaluator semantics — no arbitrary constants are needed**:
divide each term by its own constraint's defining threshold, both of
which are literal evaluator attributes (`udp._min_rover_dist`,
`udp._min_sat_dist`), not fitted or guessed numbers:

```
CV(x) = max(0, c1 / udp._min_rover_dist) + max(0, c2 / udp._min_sat_dist)
      = max(0, c1) / 3000 + max(0, c2) / 50
```

Recomputing the same 15 real double-violation cases with this formula:
the normalized ratio `(c1/3000)/(c2/50)` ranges from **0.02 to 7.00**
(median ≈1.3) — still spread (genuine per-individual geometry still
varies, as it should), but the *systematic* bias is gone: roughly half
the cases now favor `c1`'s normalized term and half favor `c2`'s,
instead of `c1` winning unconditionally in all 15/15 cases as it did
unweighted. **Recommendation: use the normalized formula above**, not
the originally proposed unweighted sum, which this analysis has now
shown to be a real, data-confirmed scale problem rather than a
theoretical concern worth deferring.

Why this normalization and not a different one: dividing by each
constraint's own defining threshold is the natural reference scale the
evaluator itself already uses to decide feasibility (`c1<=0` and `c2<=0`
are themselves threshold-relative statements) — it introduces no new
free parameter, is fully reproducible from two named evaluator
attributes, and does not depend on any particular experimental run's
observed min/max (unlike an "observed-magnitude" normalization, which
would make `CV` depend on which chromosomes happened to be sampled, and
would need re-deriving per run — a strictly worse property for a
reproducible, comparable metric across seeds and algorithms per
`docs/BENCHMARKING_PROTOCOL.md`).

### 4.2 Constraint-domination — complete specification

For two individuals `a`, `b`:

1. **Feasible vs. feasible**: `a` constraint-dominates `b` iff
   `optimizer.archive.dominates((a.f1,a.f2), (b.f1,b.f2))` — **reusing**
   the existing archive function directly, so the GA's internal notion of
   Pareto dominance is identical, not a parallel reimplementation, to the
   external archive's. Objectives only; `CV` is irrelevant here (both are
   0 by definition of feasible).
2. **Feasible vs. infeasible**: the feasible individual always
   constraint-dominates the infeasible one, unconditionally — objectives
   and `CV` are not even consulted.
3. **Infeasible vs. infeasible**: the one with the strictly smaller `CV`
   (Section 4.1) constraint-dominates the other. Objectives are **not**
   compared at all in this case — this is deliberate, standard Deb 2002
   behavior, not an oversight: two infeasible solutions are only ever
   compared on how far they are from being feasible.
4. **Identical `CV`** (both infeasible, `CV_a == CV_b` exactly): neither
   constraint-dominates the other — they are mutually
   non-constraint-dominated and land in the same front, exactly
   analogous to case 5 below. (In practice, with continuous-valued `c1`,
   `c2`, an exact tie is rare but not impossible, e.g. two individuals
   that are both fully feasible on one constraint and happen to share an
   identical violation on the other.)
5. **Identical objectives** (feasible pair, `f1_a==f1_b` and
   `f2_a==f2_b` exactly): `dominates()` requires a strict inequality in
   at least one objective, so neither dominates the other — same front.
   This is a population-internal matter only: the GA's sorting is not
   required to deduplicate identical-objective individuals (duplicates
   are explicitly allowed in the population per Section 6's discussion);
   deduplication happens only once, at the external `ParetoArchive`
   boundary (its documented first-inserted-wins policy), never inside
   the sort itself.

**Interaction with non-dominated sorting**: rule 2 has a global
consequence worth stating explicitly — if the population contains *any*
feasible individual, every infeasible individual is constraint-dominated
by it (rule 2 is unconditional), so front 1 can contain an infeasible
individual **only if the entire population is infeasible**. As soon as
at least one feasible individual exists, fronts fill with feasible
individuals first (ranked purely by standard Pareto dominance among
themselves, rule 1), and infeasible individuals only begin appearing in
later fronts, where they are then layered purely by `CV` (rule 3): all
individuals sharing the current-smallest remaining `CV` form one front,
the next-smallest `CV` forms the next, and so on — structurally, the
infeasible region of the sort behaves like a single-criterion
minimize-by-`CV` sort, by construction.

**Interaction with crowding distance**: crowding distance (Section 5.2)
always operates on the real objectives `(f1,f2)`, **never on `CV`**, even
within a front made entirely of infeasible individuals — this is the
standard Deb 2002 convention, kept here unchanged rather than inventing
a CV-based spacing rule. This still provides a meaningful secondary
diversity signal among same-`CV` infeasible individuals (rule 4 case),
since sharing identical `CV` does not imply sharing identical objectives.

**Compatibility with `ParetoArchive`**: constraint-domination lives
entirely inside the GA's internal sorting/selection machinery
(Sections 2, 4-5); `ParetoArchive.try_insert` is never given an
infeasible individual (it would just reject it via `is_feasible`
anyway) — the two mechanisms operate at different layers and do not

**Compatibility with `ParetoArchive`**: constraint-domination lives
entirely inside the GA's internal sorting/selection machinery
(Sections 2, 4-5); `ParetoArchive.try_insert` is never given an
infeasible individual (it would just reject it via `is_feasible`
anyway) — the two mechanisms operate at different layers and do not
conflict. The archive only ever sees the subset of individuals that are
already feasible by the time `try_insert` is called.

## 5. Non-Dominated Sorting and Crowding-Distance Design

### 5.1 Fast non-dominated sort **[Lit]**, Deb et al. (2002)

For a population/combined-population of size `M`: for every individual
`p`, compute `n_p` = number of individuals that constraint-dominate `p`,
and `S_p` = set of individuals `p` constraint-dominates (all `O(M^2)`
pairwise comparisons, each comparison `O(1)` since there are only 2
objectives). Front 1 = all `p` with `n_p = 0`. Then repeatedly: for each
member of the current front, decrement `n_q` for every `q` in its `S_p`;
any `q` reaching `n_q = 0` joins the next front. Continue until all
individuals are assigned a front.

**Complexity**: `O(M^2)` dominance comparisons (a more advanced
`O(M log M)` sorting-based variant exists in the literature for large
populations, but is not justified here **[Project]**: with `M` in the
tens to low hundreds (Section 9) and each `udp.fitness()` call costing
roughly 1 second empirically — confirmed directly from Phase 3's measured
~150s for 150 evaluations — the entire `O(M^2)` sort for one generation
completes in microseconds to low milliseconds, utterly negligible next to
the evaluation cost it supports. Implementing the more complex variant
would add real risk of a subtle bug for no measurable runtime benefit.)

**Equal objective values**: two individuals with identical `(f1,f2)` are
mutually non-constraint-dominating (neither's `dominates()` call returns
`True` against the other, matching `optimizer.archive.dominates`'s exact
semantics) and land in the same front — the correct, standard outcome.

### 5.2 Crowding distance **[Lit]**, Deb et al. (2002)

Within each front independently: initialize every individual's distance
to 0. For each objective `m` in `{f1, f2}`: sort the front by `f_m`;
assign the two boundary individuals (smallest and largest `f_m`) an
**infinite** distance (guaranteeing extreme trade-off solutions are never
discarded by crowding-based truncation); for each interior individual `i`,
add `(f_m[i+1] - f_m[i-1]) / (f_m^max - f_m^min)` to its running total.

**Numerical safeguards [Project]**: if `f_m^max == f_m^min` for a given
front and objective (all members share that objective's value — possible
for small fronts or coincidental ties), skip that objective's
contribution entirely for that front (treat it as contributing 0, not
`0/0`) rather than propagating a `NaN`. A front of size 1 trivially gets
an arbitrary (e.g. infinite) distance — nothing to compare it against. A
front of size 2: both members are "boundary" for every objective by the
algorithm's own definition, so both legitimately receive infinite
distance — this is standard behavior, not a bug to special-case away.
Sorting uses Python's stable sort; given population order is itself a
deterministic function of the seeded RNG and the operators above, no
additional tie-breaking key is required for reproducibility, though using
the individual's population index as an explicit secondary sort key is a
cheap, extra-robust safeguard worth including.

## 6. Environmental Selection

Standard elitist replacement **[Lit]**, Deb et al. (2002): combine
parent population `P_t` (size `N`) and offspring `Q_t` (size `N`) into
`R_t` (size `2N`); constraint-sort `R_t` into fronts `F_1, F_2, ...`;
build `P_{t+1}` by adding whole fronts in order while `|P_{t+1}| + |F_i|
<= N`; for the first front that would overflow `N`, compute crowding
distance **within that front only**, sort descending by crowding
distance, and take exactly as many as needed to make `|P_{t+1}| == N`.

**Elitism**: because parents and offspring are sorted together in one
unified ranking, no individual from a worse front can ever displace one
from a better front, and a parent that no offspring manages to beat is
never discarded purely because it is a "parent" — it survives on its own
merit in the shared sort. This is the precise mechanism that makes
NSGA-II elitist (in contrast to the original, non-elitist NSGA).

## 7. Archive Integration

- Reuse `optimizer.archive.ParetoArchive` **unmodified**, exactly once
  per run (not recreated per generation).
- After every generation's new evaluations (the initial population, and
  each generation's offspring — never re-attempting parents that were
  already offered in a prior generation, since `try_insert` is cheap but
  redundant re-insertion attempts add no value), call
  `archive.try_insert(chromosome, f1, f2, c1, c2)` for each individual.
  Infeasible individuals are naturally rejected by the archive itself —
  no separate feasibility pre-filter is needed before calling it.
- At the end of the run, `archive.objective_points()` feeds
  `utils.metrics.official_hypervolume_score`/`hypervolume` exactly as
  `run_random_search` already does — this is the **pooled, per-run**
  Hypervolume (Section 3 of `docs/BENCHMARKING_PROTOCOL.md`'s three-way
  distinction); combining multiple seeds' archives into a **global**
  front uses the identical re-insertion procedure already independently
  verified for Random Search in `docs/PHASE3_AUDIT.md` (feed every
  seed's entries through one fresh `ParetoArchive`) — no new pooling
  logic needs to be invented for NSGA-II.

## 8. Testing Plan

All tests below operate on synthetic `(f1,f2,c1,c2)` tuples or small
hand-built bounds — **no official-evaluator import** is required except
for the one explicitly-marked smoke test, mirroring the existing
`tests/test_archive.py`/`test_initialization.py` pattern (fast, synthetic)
versus `tests/test_baseline.py` (the one real-evaluator integration test).

| Area | Proposed tests |
|---|---|
| Non-dominated sorting | Hand-built population with a known front structure (e.g. 3 fronts of sizes 2/3/2) → assert exact front assignment; all-feasible-mutually-non-dominated population → single front; a population with ties (identical objectives) → tied individuals share a front |
| Crowding distance | Boundary individuals get infinite distance; degenerate front (`f_m^max==f_m^min`) does not produce `NaN`/raise; front of size 1 and size 2 handled without error; a known 4-point front → assert exact hand-computed distances |
| Constraint-domination | Feasible vs. feasible (delegates to `optimizer.archive.dominates` — assert identical results side-by-side); feasible vs. infeasible (feasible always wins); infeasible vs. infeasible (lower `CV` wins); tied `CV` infeasible pair → neither dominates |
| Continuous crossover/mutation | 1000+ repeated calls with fixed seed → every continuous gene stays within `[lb,ub]`; with `p_crossover=0` offspring exactly equal parents; with `p_mutation=0` mutation is a no-op; distribution-index edge values (very small/large `eta`) don't raise or escape bounds |
| Integer crossover/mutation | Every integer gene in every offspring is a genuine Python `int` (`isinstance(..., int)`, explicitly `not isinstance(..., bool)`) and within `[lb,ub]`; uniform crossover offspring gene always equals one parent's value at that position; reset mutation can produce the exact bound values (statistical reachability test, same style as `tests/test_initialization.py`'s existing inclusive-upper-bound test) |
| Mixed chromosome type preservation | End-to-end: generate parents via `random_chromosome`, apply crossover+mutation, assert the offspring's first 10 genes are `float` and last 10 are `int` — exactly the representation contract from Section 1 |
| Population size invariants | After environmental selection, `len(P_{t+1}) == N` exactly, for populations where fronts divide evenly, and for the harder case where the boundary front must be truncated mid-front |
| Elitist environmental selection | A synthetic case where every parent individually dominates every offspring → assert all `N` parents survive unchanged (nothing is lost to randomness) |
| Pareto archive integration | Feeding a known sequence of feasible/infeasible/dominated/duplicate individuals through the same `ParetoArchive` used elsewhere in the project produces the expected archive contents (this is really exercising `optimizer/archive.py`'s existing, already-tested behavior through the new call site — not new logic) |
| Deterministic behavior under fixed seeds | Two full runs (synthetic small bounds, no evaluator) with the same seed produce byte-identical offspring populations across several generations; different seeds diverge |
| Edge cases | Empty population (should not be constructed, but sorting/crowding functions should raise a clear error rather than silently misbehave on empty input); a front containing exactly one individual; all-identical-objectives population (single front, crowding distances all equal/degenerate-safe); boundary-value chromosomes (every gene exactly at its `lb` or `ub`) surviving crossover/mutation without escaping bounds |
| Real-evaluator smoke test (the one exception) | A small (e.g. population 10, 2 generations = 30 evaluations) real run through `udp.fitness`, mirroring `tests/test_baseline.py::TestRandomSearchSmoke` exactly: completes without exception, archive entries are feasible and non-dominated (re-checked via `optimizer.archive.dominates`/`is_feasible`, not assumed), evaluation count matches the budget, hypervolume matches an independent recomputation |

## 9. Initial Parameter Recommendations

| Parameter | Recommended value | Reasoning |
|---|---|---|
| Population size `N` | **30** | Balances population diversity against the very small number of generations available within the mandated 150-evaluation budget; see discussion below |
| Number of generations | **4** offspring generations (+ 1 initial batch = 5 evaluation batches) | `30 * (4+1) = 150` evaluations exactly, matching the mandated baseline budget |
| Crossover probability (individual-level) | 0.9 | Standard Deb-recommended default **[Lit]** |
| SBX distribution index `eta_c` | 15 | Within the commonly cited 10-20 range **[Lit]**; no problem-specific tuning data exists yet to justify deviating |
| Polynomial mutation distribution index `eta_m` | 20 | Standard default **[Lit]** |
| Continuous per-gene mutation probability | `1/10 = 0.1` | Deb's "1/L" heuristic **[Lit]**, `L`=10 continuous genes |
| Integer per-gene mutation probability | `1/10 = 0.1` | Same heuristic applied symmetrically **[Project]**, `L`=10 integer genes |
| Integer crossover | Uniform, swap probability 0.5/gene | Section 3.2 |
| Parent selection | Binary tournament on (rank, crowding distance) | Section 3.3 |

**On population size specifically**: 150 total evaluations is a tight
budget for a real GA. A larger `N` (e.g. 75) would leave only 1 offspring
generation — essentially no evolutionary refinement. A smaller `N` (e.g.
10) would allow 14 offspring generations but with very thin
per-generation diversity, weak crowding-distance statistics (fronts of
~3-5 individuals), and higher premature-convergence risk. `N=30` with 4
offspring generations is a deliberate **[Project]** compromise favoring
"enough individuals per generation for crowding distance to be
meaningful" over "many refinement rounds," which is explicitly expected
to be a limiting factor at this budget tier — not a sign of a flawed
implementation. The larger future budget tier (Section 10) is where
standard literature population sizes (50-100) and proportionally more
generations become appropriate.

## 10. Experimental Plan

**Initial comparison tier (run now, once implemented and approved)**,
per `docs/BENCHMARKING_PROTOCOL.md`:
- 150 evaluations per seed (Section 3 of that protocol), population 30 /
  4 offspring generations (Section 9 above).
- >=10 independent seeds (seeds 1-10, matching Random Search's exact
  seed values for bookkeeping consistency — this does **not** imply a
  paired statistical test is valid; see protocol Section 11).
- Same evaluator, same `[1.2,1.4]` reference point, same feasibility
  definition, same runtime-measurement boundary (loop-only,
  `time.perf_counter()`), same CSV schema/append conventions as
  `experiments/baseline.py`.
- Report, per `docs/BENCHMARKING_PROTOCOL.md` Section 13, all **three**
  Hypervolume quantities distinctly: mean per-seed HV, pooled 10-seed
  global-front HV, and (only if the global archive exceeds 100 entries)
  a final submission-equivalent HV after downselection — otherwise the
  pooled and submission values coincide, exactly as they currently do
  for Random Search's 36-entry global front.
- **Explicitly not claimed**: that this comparison establishes a
  leaderboard ranking. The leaderboard's third-place HV (0.6444772) is
  recorded in `docs/PHASE3_AUDIT.md` as a target for future reference
  only.

**Future, larger-budget tier (proposed, not run now)**:
- A substantially larger evaluation budget (e.g. 2,000-10,000 evaluations
  per seed — exact value to be decided once the 150-evaluation tier's
  wall-clock cost is known, since each evaluation costs roughly 1 second),
  with a correspondingly larger population (e.g. 50-100) and more
  generations, specifically to let crowding-distance-driven diversity
  preservation and multi-generational refinement actually operate as
  intended.
- Still >=10 seeds, same reference point/feasibility/CSV conventions.
- This tier is where a credible comparison against the leaderboard's HV
  target becomes meaningful — the 150-evaluation tier exists purely for
  apples-to-apples comparison with the existing Random Search baseline,
  not as an attempt at the leaderboard target itself.

## 11. Risks, Limitations, and Future Improvements

- **Tight initial budget**: 150 evaluations is very small for a GA;
  NSGA-II may not clearly outperform Random Search at this tier, and that
  is an acceptable, informative possible outcome of the initial
  comparison — not evidence the implementation is wrong.
- **CV scale mismatch — resolved**: an unweighted `max(0,c1)+max(0,c2)`
  was found, by inspecting all 1,600 real recorded evaluations from
  Phase 3, to be systematically dominated by `c1` in every one of the 15
  real double-violation cases observed (raw ratio 1.18-420). Replaced
  with the threshold-normalized formula in Section 4.1
  (`max(0,c1)/3000 + max(0,c2)/50`, using the evaluator's own
  `_min_rover_dist`/`_min_sat_dist` attributes), which removes the
  systematic bias on the same real data (normalized ratio 0.02-7.00,
  split roughly evenly above/below 1). This remains a **[Project]**
  choice informed by real data, not a literature-mandated formula — a
  different normalization could in principle be devised, but this one is
  reproducible from evaluator semantics alone and has been checked
  against real data, not assumed.
- **Integer operator choice is a judgment call**: uniform
  crossover/reset mutation was chosen over SBX-then-round for stated
  reasons (Section 3.2), but this has not been empirically compared on
  this problem yet — a worthwhile future ablation.
- **No archive-feedback into reproduction**: deliberately excluded from
  the initial design to keep this a standard, attributable NSGA-II
  (Section 6 discussion below); a legitimate future enhancement.
- **`pygmo`'s own NSGA-II/sorting utilities were not used**: `pygmo`
  (already installed) ships `fast_non_dominated_sorting`,
  `crowding_distance`, and a full `nsga2` algorithm. A from-scratch
  implementation directly over this project's `ParetoArchive`/
  `random_chromosome`/`utils.metrics` was chosen instead so that (a) the
  mixed-variable representation contract (genuine `int` genes,
  `docs/PROBLEM_ANALYSIS.md`'s known quirks) is enforced by code this
  project controls and already tests, rather than trusting `pygmo`'s own
  mixed-integer handling conventions to match exactly; (b) constraint
  handling, archive integration, and CSV/reproducibility conventions stay
  consistent with the rest of this project rather than being bridged from
  `pygmo`'s own data structures; and (c) every sorting/crowding/operator
  component becomes independently unit-testable in pure Python, per the
  explicit modularity requirement for this phase. Using `pygmo.nsga2`
  directly remains a legitimate, much faster-to-implement alternative
  worth reconsidering if the from-scratch version proves hard to validate
  — noted here as an open question, not decided against permanently.
- **Known evaluator inconsistency inherited unchanged**: the rover
  coordinate-convention bug (`docs/PROBLEM_ANALYSIS.md`) affects `c1`
  identically for every algorithm, including NSGA-II — it is not
  corrected here, consistent with every other phase of this project.

## Design Review Resolution Log

A focused technical review of Section 4 (constraint handling) was
performed after this document's first draft, using real data rather
than assumption (Section 4.1). Resolutions from that review:

1. **Population size 30 / 4 offspring generations (150 evaluations
   exactly) — CONFIRMED.** The constraint-handling investigation found
   no issue affecting the evaluation-budget configuration; this remains
   the initial baseline configuration.
2. **Crossover probability 0.9, SBX `eta_c=15`, polynomial mutation
   `eta_m=20`, per-gene mutation probability `1/10` for both continuous
   and integer genes — CONFIRMED.** These are *per-gene* probabilities
   (Section 3), not per-individual: with 10 continuous and 10 integer
   genes each independently mutated with probability `0.1`, the expected
   number of mutated genes per offspring is `10 * 0.1 = 1` continuous
   gene and `10 * 0.1 = 1` integer gene (binomial with `n=10, p=0.1`;
   most offspring get 0-2 mutated genes of each type, by design — this
   is the standard "roughly one mutation per individual on average"
   behavior the `1/L` heuristic is meant to produce, not a near-certainty
   of exactly one).
3. **Constraint-violation formula — CHANGED from the original draft.**
   The originally proposed unweighted `CV = max(0,c1)+max(0,c2)` was
   checked against all 1,600 real recorded evaluations and found to be
   systematically biased toward `c1` (Section 4.1) — replaced with the
   threshold-normalized formula `max(0,c1)/3000 + max(0,c2)/50`, using
   the evaluator's own `_min_rover_dist`/`_min_sat_dist` attributes as
   the (non-arbitrary, reproducible) normalization constants.
4. **Module split (`optimizer/nsga2_sorting.py`,
   `optimizer/nsga2_operators.py`, `experiments/nsga2_baseline.py`) —
   CONFIRMED, unchanged.** Per explicit instruction, `experiments/baseline.py`'s
   private `_validate_fitness_result`/`_all_finite` helpers will **not**
   be extracted into a shared module — no concrete necessity was
   identified for it, and avoiding changes to existing files is
   preferred by default. `experiments/nsga2_baseline.py` will define its
   own equivalent, small, self-contained validation logic rather than
   import anything from `experiments/baseline.py`. This is a short-term
   duplication of a small amount of validation logic, accepted
   explicitly in exchange for touching no existing file; it can be
   revisited later if a third algorithm makes the duplication costly
   enough to justify a refactor — not before.
5. **`pygmo`'s built-in NSGA-II/sorting utilities — CONFIRMED not used.**
   The from-scratch implementation proceeds as designed, for the
   transparency and independent-testability reasons in Section 11.

No design questions remain open for the initial implementation. Items
noted throughout this document as future ablations (SBX-then-round for
integer genes as an alternative to uniform crossover/reset mutation;
archive-feedback into reproduction; a different CV normalization if
future data suggests one) remain explicitly deferred, not blocking.
