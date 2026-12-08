# Experimental Results — Consolidated Technical Record

This document is the detailed experimental record of the project. It
complements `PROJECT_REPORT.docx`, which presents the narrative and the
headline findings; this file preserves the per-seed data, configurations,
statistical tests, evaluation budgets and negative results behind them.

It consolidates eleven source documents produced during development: eight
per-sprint reports and three earlier records recovered from Git history.
Each major section ends with a source note naming the documents it draws on.

**Conventions used throughout.** The official evaluator
(`evaluator/constellations_udp.py`), the dataset, the constraints and the
reference point `[1.2, 1.4]` are unmodified everywhere. The official score
is `−HV × 10000`. A *scoring* point is one that strictly dominates the
reference point; `combine_scores` discards all others. **Official evaluator
calls and surrogate evaluations are counted separately and are never
conflated**; every Hypervolume described as official was computed from
points the official evaluator itself scored.

**Policy note.** Competing participants' results and leaderboard standings
were used during development as reference targets but are deliberately **not
reproduced in this project's documentation**. Where a derivation depended on
such a target, the derivation is given in general form and the resulting
value for our own front is reported.

---

## Contents

1. [Scope and result taxonomy](#1-scope-and-result-taxonomy)
2. [Experimental methodology and evaluation protocol](#2-experimental-methodology-and-evaluation-protocol)
3. [Random Search baseline](#3-random-search-baseline)
4. [NSGA-II and the paired comparison](#4-nsga-ii-and-the-paired-comparison)
5. [The F1 ablation and the pilot studies](#5-the-f1-ablation-and-the-pilot-studies)
6. [Exact rover optimization and the complete surrogate](#6-exact-rover-optimization-and-the-complete-surrogate)
7. [Steady-state Pareto search](#7-steady-state-pareto-search)
8. [Cached geometry and the eta search](#8-cached-geometry-and-the-eta-search)
9. [Phase sensitivity and bilevel optimization](#9-phase-sensitivity-and-bilevel-optimization)
10. [CMA-ES over fixed-f2 niches](#10-cma-es-over-fixed-f2-niches)
11. [Cold-start study and structure-level discovery](#11-cold-start-study-and-structure-level-discovery)
12. [Hypervolume analysis, ceilings and the targeting strategy](#12-hypervolume-analysis-ceilings-and-the-targeting-strategy)
13. [Failed experiments and negative results](#13-failed-experiments-and-negative-results)
14. [Reconciled discrepancies between source documents](#14-reconciled-discrepancies-between-source-documents)
15. [Consolidated findings](#15-consolidated-findings)

---

## 1. Scope and result taxonomy

Six kinds of number appear in this record. They are never interchanged.

| Kind | Meaning |
|---|---|
| **Official evaluator result** | Produced by `udp.fitness` / `combine_scores` on the unmodified evaluator |
| **Surrogate result** | Produced by this project's exact surrogate; validated against the evaluator but not itself an official call |
| **Derived bound** | Computed analytically from the Hypervolume identity, not measured |
| **Historical result** | Superseded by later work; retained for traceability |
| **Exploratory result** | From a pilot, smoke test or inconclusive run |
| **Verified final result** | The end-state submission, re-evaluated officially end to end |

**The verified final result of the project** is an official 100-point
Hypervolume of **0.6353598** (score −6353.60): 100 distinct solutions,
0 invalid, 0 infeasible, maximum re-evaluation drift `0.000e+00`, all 100
mutually non-dominated, agreeing exactly with `combine_scores`. Every other
Hypervolume in this document is historical, surrogate, pooled or derived,
and is labelled as such.

---

## 2. Experimental methodology and evaluation protocol

The protocol was written before the second algorithm existed and was
enforced thereafter.

### 2.1 Mandatory rules

| Area | Rule |
|---|---|
| Evaluator | The same unmodified `udp` singleton, imported lazily; evaluator and dataset never modified |
| Bounds | From `udp.get_bounds()` and `udp.get_nix()` at run time, never hardcoded |
| Representation | 20 variables; trailing `get_nix()` genes genuinely `int`, not integer-valued `float` — the evaluator can misbehave on float Walker-count genes |
| Feasibility | `c1 ≤ 0 and c2 ≤ 0` via `optimizer.archive.is_feasible`; infeasible candidates are still **counted**, only excluded from the archive |
| Baseline budget | **150 evaluations per seed**; larger budgets form separate, explicitly labelled tiers that are never merged into one statistic |
| Seeds | **≥ 10 independent seeds** for any comparative claim (seeds 1–10; pilot seed 1000 excluded) |
| Reference point | `[1.2, 1.4]`, never overridden |
| Runtime | `elapsed_seconds` covers the per-evaluation loop only, by `time.perf_counter()`; evaluator import and final HV computation excluded. Runtime is never used as a reproducibility check |
| Archive | Every feasible evaluation inserted via `ParetoArchive.try_insert`; no algorithm implements its own dominance logic |
| Storage | Append-only summary CSV; per-run archive CSV with `x0..x19, f1, f2, c1, c2`; one RNG seeded once per run |

### 2.2 Required per-run record

`seed`, `n_evaluations`, `n_feasible` / `n_infeasible` / `n_invalid` (which
must sum to `n_evaluations`), `archive_size`, `official_score`,
`hypervolume`, `elapsed_seconds`, and `min_f1` / `min_f2` — the latter two
being independent per-objective minima that may belong to different
solutions and are never implied to be one chromosome's values.

### 2.3 Convergence tracking

Convergence curves are reconstructed by replaying a run's history **in its
original recorded order** through a fresh `ParetoArchive`, recomputing the
official Hypervolume after each evaluation. This replay method was validated
end to end: for all 10 Random Search seeds, replaying the full 150-row
history reproduced that seed's summary-CSV Hypervolume and archive size
exactly (0 mismatches).

### 2.4 Statistical policy

Mean and sample standard deviation (`ddof=1`) are reported for every
headline metric. The default comparison is **unpaired** (Welch or
Mann–Whitney). A **paired** test is permitted only where the two
algorithms' runs are genuinely coupled through a shared random stream —
reusing the same seed integer does not establish this.

**Verified coupling (Section 11.1 of the protocol).** Both
`experiments/baseline.py` and `experiments/nsga2_baseline.py` build their
first individuals from `np.random.default_rng(seed)` feeding
`random_chromosome`. Because NSGA-II draws its entire initial population
before consuming RNG for anything else, **NSGA-II's initial population of 30
is byte-identical to Random Search's first 30 samples for the same seed** —
verified directly against the stored histories at **30/30 matching
chromosomes for all ten seeds**. The runs share 30 of their 150 evaluations
by construction and diverge from evaluation 31.

The question the comparison therefore answers is precise: *given the same
first 30 random samples, is it better to draw 120 more random samples or to
evolve 120 offspring?* — not *are these algorithms different when started
independently?*

Where several tests address the **same** hypothesis they are alternative
analyses, not a family; the protection is to report all of them and name the
primary analysis in advance. Tests of **distinct** hypotheses do form a
family and carry a Holm–Bonferroni adjustment.

### 2.5 Three distinct Hypervolume quantities

Never used interchangeably:

1. **Mean per-run HV** — arithmetic mean across ≥ 10 per-seed archives.
2. **Pooled global-front HV** — HV of the single front obtained by merging
   all seeds' archives through a fresh archive. Always ≥ the mean per-run
   value, because pooling can only add or preserve coverage.
3. **Final submission HV** — the HV of the ≤ 100-vector artifact.

*Sources: `BENCHMARKING_PROTOCOL.md`, `PHASE3_AUDIT.md`.*

---

## 3. Random Search baseline

Ten seeds, 150 evaluations each, measured 2026-11-22. All values below were
independently recomputed from the stored CSVs using the project's own
`optimizer.archive` and `utils.metrics`, never a reimplemented dominance or
Hypervolume calculation, and cross-checked against the evaluator's own
`combine_scores`.

| Metric | Verified value |
|---|---|
| Combined points from 10 seeds | 141 |
| Exact duplicate objective pairs removed | 0 |
| Dominated solutions removed | 105 |
| Global Pareto archive size | **36** |
| Global pooled-front Hypervolume | **0.553869** |
| Global official score | **−5538.688744** |
| Mean per-seed Hypervolume | **0.533455** |
| Sample standard deviation (`ddof=1`) | **0.003387** |
| Mean feasibility rate | 58.87 % (std 3.90 pts) |
| Mean archive size | 14.10 |
| Best `min f1` | 0.758170 |
| Best `min f2` | 0.022669 |
| Mean runtime per seed | 150.2 s (std 6.3 s, range 134.6–156.6 s) |

### 3.1 Independent verification performed

- The global front is **order-independent**: recomputed in seed-ascending,
  reversed and fixed-seed-shuffled order, yielding an identical 36-point
  objective set every time.
- All 36 entries re-verified pairwise as feasible and genuinely
  non-dominated, not assumed from a prior claim.
- Every stored `source_seed` matches a per-seed archive that actually
  contains that exact chromosome — 0 mismatches.
- History replay reproduced each seed's summary Hypervolume and archive size
  exactly, for all 10 seeds.

*Sources: `PHASE3_AUDIT.md`, `BENCHMARKING_PROTOCOL.md` §13.*

---

## 4. NSGA-II and the paired comparison

Experiment run 2026-12-07 at an identical budget to the baseline. Budget
parity was verified, not assumed: **exactly 150 evaluator calls per seed**,
1,500 per algorithm.

### 4.1 Configuration

| Setting | Random Search | NSGA-II |
|---|---|---|
| Seeds | 1–10 | 1–10 |
| Evaluations per seed | 150 | 150 |
| Population size | n/a | 30 |
| Generations | n/a | 4 (`30 × (4+1) = 150`) |
| Crossover probability | n/a | 0.9 |
| SBX distribution index `η_c` | n/a | 15 |
| Polynomial mutation index `η_m` | n/a | 20 |
| Per-gene mutation probability | n/a | 0.1 continuous, 0.1 integer |
| Integer swap probability | n/a | 0.5 |
| Measured | 2026-11-22 | 2026-12-07 |

### 4.2 Per-seed NSGA-II results

| Seed | Feasible / 150 | Archive | Hypervolume | min `f1` | min `f2` |
|---|---|---|---|---|---|
| 1 | 109 | 22 | 0.5443863839 | 0.775835 | 0.007833 |
| 2 | 102 | 17 | 0.5462512252 | 0.778984 | 0.025840 |
| 3 | 102 | 21 | 0.5336415544 | 0.769373 | 0.039397 |
| 4 | 103 | 15 | 0.5528919435 | **0.749855** | 0.061663 |
| **5** | 105 | 16 | **0.5582470685** | 0.759786 | 0.028558 |
| 6 | 92 | 18 | 0.5434464243 | 0.758744 | 0.037761 |
| 7 | 105 | 18 | 0.5288090620 | 0.759653 | 0.071438 |
| 8 | 107 | 18 | 0.5499364644 | 0.760585 | 0.022120 |
| 9 | 108 | 21 | 0.5249505541 | 0.790837 | 0.022023 |
| 10 | 98 | 19 | 0.5487681594 | 0.763551 | 0.026837 |

Zero invalid (non-finite) evaluations; all ten runs completed four
generations.

### 4.3 Aggregate comparison

| Metric | Random Search | NSGA-II | Difference |
|---|---|---|---|
| Mean Hypervolume | 0.533455 | **0.543133** | +0.009678 (+1.81 %) |
| Sample std | 0.003387 | 0.010744 | 3.2× more variable |
| Best Hypervolume | 0.537148 | **0.558247** | +0.021099 |
| Worst Hypervolume | **0.528236** | 0.524951 | −0.003285 |
| Median Hypervolume | 0.534657 | **0.545319** | +0.010662 |
| Mean feasibility rate | 58.87 % | **68.73 %** | +9.87 pts |
| Feasibility std | 3.90 pts | 3.39 pts | — |
| Mean archive size | 14.10 | **18.50** | +4.40 |
| Best `min f1` | 0.758170 | **0.749855** | −0.008315 |
| Best `min f2` | 0.022669 | **0.007833** | −0.014836 |

NSGA-II achieved the higher Hypervolume in **8 of 10 seeds**, losing on
seeds 7 and 9.

### 4.4 Statistical analysis

| Test | Statistic | p |
|---|---|---|
| Welch t (unpaired, protocol default) | t = +2.717 | 0.0204 |
| Mann–Whitney U (unpaired) | U = 75.0 | 0.0640 |
| **Paired t (primary — coupling verified)** | t = +3.539 | **0.0063** |
| Wilcoxon signed-rank (paired) | W = 4.0 | **0.0137** |
| Welch t, feasibility rate | t = +6.037 | **0.000011** |

Effect sizes: Cohen's **d = +1.215** (pooled, between-group) and Cohen's
**dz = +1.119** (paired, the design-appropriate measure).

Under **Holm–Bonferroni** across all five p-values (α = 0.05), **four
survive** — feasibility (1.1e-5), paired t (0.0063), Wilcoxon (0.0137) and
Welch t (0.0204) — while **Mann–Whitney (0.0640) does not**. Under plain
Bonferroni (threshold 0.01) only feasibility and the paired t survive.

**What this supports.** The feasibility improvement is large and
unambiguous (p ≈ 1e-5): constraint-domination demonstrably steers the
population toward the feasible region. The Hypervolume improvement is real
but modest.

**What this does not support.** A claim that NSGA-II is decisively better
at this budget. The effect is +1.81 % of mean Hypervolume, NSGA-II is *more*
variable than Random Search (std 0.0107 against 0.0034), and it lost
outright on two seeds.

### 4.5 The three Hypervolume quantities

| Quantity | Random Search | NSGA-II | Combined |
|---|---|---|---|
| Mean per-run HV | 0.533455 | 0.543133 | — |
| **Pooled global-front HV** | 0.5538688744 | **0.5726124943** | 0.5729242196 |
| Pooled official score | −5538.688744 | −5726.124943 | −5729.242196 |
| Pooled front size | 36 | 35 | 43 |
| Submission HV | not produced | not produced | not produced |

Pooling detail, recomputed with the project's own archive:

- NSGA-II: 185 pooled points → 0 exact duplicates → 150 dominated removed →
  **35** non-dominated.
- Combined (3,000 evaluations): 326 pooled points → 10 duplicate objective
  pairs → **43** non-dominated. Exact attribution: **31** appear only in
  NSGA-II's pool, **11** only in Random Search's, and **1** in both — a
  chromosome from the shared initial draws that survived into both archives.
  The stored CSV assigns a single `source_algorithm` per row, attributing
  the shared point to Random Search, so its split reads 12 / 31.

### 4.6 Runtime — reported, not claimed

| | Mean | Std | Range |
|---|---|---|---|
| Random Search (2026-11-22) | 150.2 s | 6.3 s | 134.6–156.6 s |
| NSGA-II (2026-12-07) | 697.7 s | 865.5 s | 137.3–2715.1 s |

**These are not comparable as an algorithmic result.** The NSGA-II batch
alone varies **19.8×** across an identical workload measured on a single
day. A plausible alternative explanation — that NSGA-II evolves denser,
more expensive constellations — was **tested and rejected**: mean satellites
per evaluated chromosome was 77.8 for NSGA-II against 83.2 for Random
Search, so NSGA-II evaluated slightly *smaller* constellations. The valid
cost metric is the evaluation count, identical by design.

### 4.7 Limitations recorded at the time

150 evaluations is a very small budget for a GA (four generations only; the
convergence figure shows the advantage emerging near the end of the budget).
Ten seeds give wide intervals. The runs share 30 of 150 evaluations.
Parameters were not tuned — all operator values are the design document's
initial values, with no sensitivity study.

*Sources: `NSGA2_RESULTS.md`, `BENCHMARKING_PROTOCOL.md` §11.1.*

---

## 5. The F1 ablation and the pilot studies

### 5.1 Four-arm F1 ablation

10 seeds × 150 evaluations × 4 variants. Result: **no significant
Hypervolume improvement** for any variant (paired t p = 0.32 / 0.29 / 0.52,
all confidence intervals including zero). Feasibility, by contrast,
improved **highly significantly**: **+29.0 points, p = 3.9e-09**, surviving
Holm–Bonferroni. Rover-aware repair was therefore retained for feasibility,
not for Hypervolume.

### 5.2 Pilot A — screening two mechanisms

Three arms, seeds 11/12/13, 250 evaluator calls per run (population 25,
9 generations), 2,250 calls in total.

| Arm | Mean HV | per-seed (11 / 12 / 13) | Archive | `f2 ≥ 0.9` occupancy |
|---|---|---|---|---|
| Rover-aware control | 0.5635730 | 0.5727 / 0.5580 / 0.5600 | 26.3 | 4.0 % |
| **+ stratified init** | **0.5673647** | 0.5725 / 0.5701 / 0.5595 | 32.7 | 9.1 % |
| + stratified + gap targeting | 0.5633495 | 0.5631 / 0.5662 / 0.5607 | 34.3 | 18.3 % |

Neither mechanism was statistically significant. Stratified init: +0.0037917,
95 % CI [−0.0138943, +0.0214777], paired t **p = 0.4537**, wins 1/3,
dz = +0.533. Stratified + gap: −0.0002235, CI [−0.0223244, +0.0218774],
**p = 0.9692**. Both fail Holm–Bonferroni. With n = 3 the design screens
direction, not significance.

Pooled fronts: control 0.5759684, stratified init **0.5780145** (39 points),
stratified + gap 0.5734266.

### 5.3 Pilot B — deliberately truncated

600 official evaluations per run (population 25, 23 generations), with
Hypervolume checkpoints planned at **150 / 300 / 450 / 600** evaluations,
obtained by replaying each run's recorded history through a fresh archive
(§2.3) so that the budget-scaling curve costs no additional evaluator
calls. Four of
six runs completed — two complete paired seeds, verified exact.

| Variant | seed 11 | seed 12 | mean |
|---|---|---|---|
| Rover-aware control | 0.5889532 | 0.5841167 | **0.5865349** |
| + stratified init | 0.5886228 | 0.5779374 | 0.5832801 |

Stratified initialization **lost both paired seeds** (mean −0.0032548, 0/2
wins). With Pilot A already returning p = 0.4537, seed 13 was never started;
this is reported as **truncated, not completed**. With n = 2 no inferential
test is meaningful, so only direction is claimed.

*Sources: `TOP3_STRATEGY.md`, `SPRINT_FINAL_REPORT.md` §4–5.*

---

## 6. Exact rover optimization and the complete surrogate

This was the single largest contributor to the project's result.

### 6.1 The derivation

The evaluator computes

```
f1 = 1/34 · 1/(n_epochs−1) · Σ_ep average_shortest_path(G_ep, src, dst)
```

and `average_shortest_path` accumulates over rovers with a **plain sum**.
Therefore

```
f1 = ( 1 / (34 · (n_epochs−1) · src · dst) ) · Σ_{r ∈ chosen} cost(r)
cost(r) = Σ_ep Σ_m  d_ep(m, r)
```

Each rover contributes **additively and independently**, provided no
shortest path from a mothership to one rover routes through another rover.
That premise was **not assumed** — it was tested (§6.3).

Two evaluator details had to be replicated exactly:

- **Rover slot does not matter.** `qkd_metric(idx, …)` uses `idx` only in
  the test `idx ≤ n_rovers`. A rover in slot `s` occupies node `N−4+s`, and
  `build_graph` passes `idx = N − i`, so `idx = 4 − s ∈ {1,2,3,4}`, which
  always satisfies the test. Satellite edges have `idx > 4` and never take
  that branch. Hence `f1` depends on the rover **set**, not gene order. *(An
  earlier reading of the code suggested order mattered; it does not.)*
- **Weight zero means "no edge".** `qkd_metric` returns 0 when
  `cos_theta_z < eps_z`; `build_graph` writes that into a zero-initialised
  dense matrix and `nx.from_numpy_array` treats a zero entry as *no edge*.
  Such links are absent from the official graph and are treated as absent.

### 6.2 The algorithm

1. Propagate satellites once — the satellite/mothership block does not
   depend on the rover choice.
2. One Dijkstra per mothership per epoch over that fixed block:
   `7 × 10 = 70` runs.
3. For each of the 100 candidates, `d(m,r) = min_v [ d(m,v) + w(v,r) ]`.
4. Sum over motherships and epochs for `cost(r)`.

`optimal_rover_set` then finds the exact minimum-cost compatible 4-subset by
branch and bound, pruning when

```
partial_cost + (k − chosen) · cheapest_remaining ≥ best_cost
```

which is admissible. The result is the **exact optimum over all
C(100,4) = 3,921,225 subsets**, in about **10 ms**.

### 6.3 Validation against the official evaluator

| Test | Result |
|---|---|
| Predicted `f1` vs `udp.fitness`, real archived solutions | max error **2.2e-16** |
| Predicted `f1` on 12 **random** rover sets, model built once | max error **1.4e-14** |
| Rover positions vs `udp.construct_rover_pos` | **0.0** |
| Predicted `c2` vs official (14 random configurations) | max error **0.0** |
| Predicted `f2` vs official | max error **2.2e-16** |
| `c1` satisfied by construction | 14 / 14 |
| Branch and bound vs exhaustive enumeration | exact, 200+ randomized instances |

The random-set test is the decisive one: the model was built once and then
asked about sets it had never seen, across `f1` values from **0.87 to 66.9**.
The separability premise therefore holds exactly in every case tested.

### 6.4 The complete surrogate

| Quantity | How obtained |
|---|---|
| `f1` | the cost model above — exact |
| `f2` | `(η₁·S₁·P₁ + η₂·S₂·P₂)/100000` from the genes — exact |
| `c1` | `_min_rover_dist − min pairwise rover distance` — exact, **satisfied by construction** |
| `c2` | `_min_sat_dist − min link distance` — exact |

Cost **0.085 s** per complete candidate after vectorising the satellite
weight matrix, against **≈ 1.7 s** per official call — a **≈ 20×** speedup
with the optimum over 3.9 M rover subsets included. A reduced variant
scoring only the four incumbent rovers costs **0.018 s**, against **0.078 s**
for the full 100-candidate evaluation, with `f1` agreeing to `0.0`.

### 6.5 Measured payoff

Two distinct polish passes were run; both start from the same pooled front
and must not be conflated (see §14.1).

| Pass | Configurations | Improved | Mean `f1` gain | Max gain | Pooled HV |
|---|---|---|---|---|---|
| Front-only | 64 | **64 / 64** | +0.017441 | +0.063671 | 0.5949692 → **0.6081605** (+0.0131913) |
| Full archive | 1,225 | **1,154 / 1,225** | +0.686142 (among improved) / +0.646373 (over all) | **+87.906105** | 0.6081605 → **0.6113403** (+0.0031798) |

Cumulative effect of both passes: **0.5949692 → 0.6113403**. Median gain in
the full pass: +0.023511. The very large maximum is not an anomaly —
configurations whose rover sets left mothership–rover pairs unreachable
incur the evaluator's fixed penalty of `1e4`, and repairing them removes a
large constant from `f1`.

**Why this was the missing piece.** The pre-sprint pipeline only ever
*repaired* rover genes for feasibility (`c1`) and never *optimized* them for
`f1`. Holding satellites fixed and varying only the four rover genes moves
`f1` across the range **0.754 to 30.13**.

### 6.6 Stated limits

The derivation is specific to this evaluator's objective and graph
construction. It is exact *as validated*, but rests on the separability test
rather than on a proof that rover-to-rover routing can never help; a
configuration where it did would appear as a prediction error, and none has.
`c1` being satisfied by construction depends on the compatibility matrix
being built from the evaluator's own convention, including the documented
coordinate-convention swap in `get_rover_constraint`.

*Sources: `ROVER_F1_OPTIMIZATION.md`, `SPRINT_FINAL_REPORT.md` §3.1–3.2.*

---

## 7. Steady-state Pareto search

Persistent archive, random-scale mutation (log-uniform step size over
decades), whole-constellation crossover, random immigrants and an eta
resampling operator. The search runs on the surrogate; official calls are
spent only to **confirm** the archive.

| Seed | Surrogate evals | Official calls | Archive | HV (surrogate) | Best `f1` |
|---|---|---|---|---|---|
| 11 | 15,000 | 893 | 813 | 0.6294045 | 0.728579 |
| 12 | 15,000 | 686 | 606 | **0.6313214** | 0.725718 |
| 13 | 15,000 | 824 | 744 | 0.6290084 | 0.729341 |
| 21 (cold start) | 20,000 | 221 | 221 | 0.6274498 | 0.733437 |
| 31 (warm, 120 seeds) | 25,806 | 1,577 | 1,457 | 0.6325520 | 0.725718 |
| 41 (warm, 150 seeds) | 30,000 | ≈ 900 | — | 0.6333893 | **0.721703** |
| 42 (warm, 150 seeds) | 30,000 | ≈ 900 | — | **0.6340092** | 0.722048 |

Three warm-started independent seeds (11, 12, 13): mean **0.6299114**,
sd **0.0012** — a consistent result, not one lucky seed. The cold-start run
(seed 21) confirms warm starting helps.

**Surrogate reliability in practice:** across the three deep runs,
**0 of 2,163** archive confirmations were rejected by the official
evaluator.

### 7.1 Constant-`f2` refinement

`f2` depends on only six genes, so the other ten satellite genes are
`f2`-neutral; optimizing them lowers `f1` at **bit-identical** `f2`, which is
pure Hypervolume gain. First application: **124 of 179** points improved,
mean `f1` **+0.004516**, HV **0.6248388 → 0.6286581**.

A **second** application saturated: 6 to 10 improvements per 190 points.
The front was already locally optimal along those genes.

*Sources: `SPRINT_FINAL_REPORT.md` §3.3–3.4, §9.*

---

## 8. Cached geometry and the eta search

### 8.1 The observation

In `qkd_metric` the quality factors enter additively:

```
w(i, j) = −log(η_j) + 2·log(d_ij)      [ + zenith term on rover links ]
```

So `η₁` and `η₂` do **not** change positions, do **not** change which links
exist, and do **not** enter either constraint. One geometry can therefore be
built once and evaluated at many `(η₁, η₂)` pairs: **one expensive
evaluation yields an entire curve of Pareto points**. Because `f2` is linear
in η while `f1` depends on η only through `log(η)`, the natural search
coordinate is `log(η)` — a linear step in `[1, 1000]` spends most of its
range where the objective barely responds.

### 8.2 Measured cost

| Step | Cost |
|---|---|
| Geometry build | ≈ 0.041 s (small constellations) |
| One η query on a cached geometry | ≈ 0.014 s |
| Full rebuild per η (previous approach) | ≈ 0.058 s |

Each η costs about **4.2× less**, and the build is amortised over `n_eta`
queries: `O(n·B)` becomes `O(B + n·Q)` with `Q ≪ B`.

### 8.3 Correctness

| Check | Result |
|---|---|
| Predicted `f1`, 3 geometries × 5 η pairs spanning η = 1 to 1000 | max error **2.2e-16** |
| Predicted `c2` | max error **0.0** |
| `f2` from genes | max error **2.2e-16** |
| Rover optimum re-solved per η | exact branch and bound |
| New unit tests (`tests/test_eta_curve.py`) | 10, all passing |
| Full regression at that point | **704 tests, OK** (829 s, 20 modules) |

A cold-start smoke run (150 geometry builds, 900 η evaluations, no seeding)
reached surrogate HV **0.6059552** in 141 s, with **0 of 88** archive
confirmations rejected.

### 8.4 Experiments executed

| Experiment | Seed | Geometry builds | η evaluations (surrogate) | Official calls | Archive | HV (surrogate) | Runtime |
|---|---|---|---|---|---|---|---|
| eta search | 11 | 8,880 | 52,530 | **0** | 1,666 | 0.6349509 | 2,250 s |
| eta search | 12 | 8,870 | 52,470 | **0** | 1,669 | 0.6349785 | 2,250 s |
| eta search | 13 | 8,874 | 52,494 | **0** | 1,815 | 0.6349682 | 2,250 s |
| η sweep over existing geometries | — | 968 geometries | 78,408 | **0** | 2,341 | 0.6350986 (+0.0002614) | 2,550 s |
| Final assembly + validation | — | — | — | **200** | 100 | **0.6347236 (official)** | 108 s |

Total official evaluator calls in that sprint: **288**.

**Official outcome:** 100-point HV **0.6345297 → 0.6347236**
(**+0.0001939**); uncapped pooled front (5,134 points) 0.6351148.

### 8.5 Front profile measured at this stage

Best `f1` attainable at each `f2` level on our front, measured during the
diagnosis that ended this sprint. These are **our own** measurements:

| `f2` ≤ | our best `f1` |
|---|---|
| 0.0005 | 1.140282 |
| 0.0100 | 0.946491 |
| 0.0500 | 0.846012 |
| 0.2000 | 0.761184 |
| 1.0000 | 0.725174 |
| 1.3900 | 0.721703 |

The profile was flat in a specific sense: the shortfall against the best
reference front available at the time was roughly **uniform across every
`f2` level**, not concentrated at low `f2`. That refuted the working
hypothesis carried into the sprint — that the deficit was a low-`f2`
*coverage* problem — and reframed it as a geometry-*quality* problem across
the whole front, worst at low `f2`. Best scoring `f2` at this stage:
**0.000339**.

### 8.6 Why the gain was small

All three seeded searches, across **26,624 geometry builds and 157,494 η
evaluations**, left the best scoring `f1` at exactly **0.721703** — the value
they were seeded with. Per-seed surrogate HV landed within **0.0000276** of
each other. That consistency *is* the finding: the search reliably converges
to the same structure. Throughput was never the binding constraint;
**geometry quality was**, and more candidates drawn from the same
distribution do not fix that.

The η sweep over the 30 best-`f1` geometries gave only **+0.000127** —
those geometries are already represented across the η range, so the sweep
mostly rediscovers known points.

`GeometryCache` holds `O(E·N²)` floats, a few hundred MB for the largest
constellations if every epoch is held at once. It is built per candidate and
released, so peak memory stays bounded, but it is unsuitable for caching
many geometries simultaneously.

*Sources: `NEW_OPTIMIZATION_METHOD.md`, `FINAL_TOP3_SPRINT_REPORT.md`.*

---

## 9. Phase sensitivity and bilevel optimization

### 9.1 The scale separation

`f1` is sampled at only 10 epochs, one per year. The semi-major axis enters
in two ways: orbit shape (smooth, slow) and along-track phase (periodic,
with period `2π/S`). Inverting the mean-motion relation:

```
n(a)         = sqrt( μ / a³ / R³ )
da_for_phase = a · ( n / (n + u/dt) )^(2/3) − a      (u wrapped to ±period/2)
```

Measured in this project:

| Quantity | Value |
|---|---|
| One full phase period | `Δa` = **3.19e-05 … 8.90e-05** (depends on `S` and `a`) |
| Smallest mutation step used | `σ·(ub−lb)` ≈ **7.4e-04** |
| Ratio | **8 to 23 full phase periods per mutation** |

The two effects are three orders of magnitude apart in scale. A
single-level search over `a` cannot resolve both: every geometry it proposes
arrives with an essentially random phase, and the objective it sees is true
geometry quality plus a large phase-lottery noise term.

### 9.2 The bilevel formulation

```
minimize over g:   F(g) = min over φ  f1( g, φ, r*(g, φ) )
subject to    :    c1 ≤ 0,  c2 ≤ 0
```

with `g` the coarse geometry, `φ = (u₁, u₂)` the along-track phases realised
through `a`, and `r*(·)` the exact rover set.

Two properties make the split sound:

- **`a` does not affect `f2`** — verified numerically, `f2` deviation
  **0.0e+00** on every probe. The inner level can change `f1` but can never
  move a point along the `f2` axis.
- **Phase does not decouple across satellites.** Within a walker all
  satellites share `a`, so one phase variable shifts the constellation
  rigidly. The inner search is genuinely two-dimensional, not
  `N`-dimensional, and no independence between satellites is assumed.

### 9.3 The one approximation, stated precisely

Scoring all 100 rover candidates dominates an evaluation (0.078 s against
0.018 s for four). The inner scan therefore **ranks** lattice points using
the incumbent rover set, and only the best `n_exact` are re-evaluated with
the full branch and bound. The ranking is heuristic, but **every value
returned is exact**, because the returned candidate is always one evaluated
with the full model. The approximation can cause a slightly worse phase to be
chosen; it can never misreport what the chosen phase is worth.

### 9.4 Correctness

| Check | Result |
|---|---|
| Inner solver vs `udp.fitness` (6 probes across the front) | max error **2.2e-16** |
| `f2` moved by the inner level | **0.0e+00** on every probe |
| A full phase period wraps to no change in `a` | asserted in tests |
| Inner solve never returns a worse `f1` than its input | asserted |

### 9.5 Unscreened bilevel — per-seed results

Runs 2026-12-08 20:13–20:33 CEST, Python 3.11, single-threaded BLAS, three
runs concurrent. Identical configuration: inner lattice `grid = 6` (36 phase
points), `n_exact = 3`, 1 polish round, wall-clock cap 1,130 s, seeded with
60 geometries spread evenly across the 5,134-point pooled front.

| Seed | Outer candidates | Inner fast | Inner exact | Official calls | Feasible | Infeas. | Accepted | Archive | HV (surrogate) | Best `f1` | Best `f2` | Runtime |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 11 | 992 | 35,568 | 9,054 | **0** | 989 | 0 | 169 | 143 | 0.6279114 | 0.721703 | 0.000468 | 1,130 s |
| 12 | 1,008 | 36,000 | 9,336 | **0** | 1,004 | 0 | 157 | 145 | 0.6259539 | 0.721703 | 0.000283 | 1,131 s |
| 13 | 1,012 | 36,180 | 9,318 | **0** | 1,004 | 1 | 161 | 142 | 0.6272363 | 0.721703 | 0.000272 | 1,130 s |

Totals: **3,012 outer candidates**, **107,748 fast** and **27,708 exact**
inner evaluations, **0 official calls during search**.

The surrogate HVs above are each run's *standalone* ~143-point archive and
are **not** comparable to the 5,000-point pooled front; they are reported
only to show the three seeds behaved consistently.

**Official outcome: no measurable improvement.** 100-point HV **0.6347236**,
change **+0.0000000**. Pooled front 5,134 → 5,141 points (+7), none of which
changed the HV-optimal 100.

### 9.6 Why — the cost/smoothness trade

The inner solver costs **≈ 45 evaluations per outer candidate** (36 fast +
≈ 9 exact).

| | Outer geometries explored | Per-candidate cost |
|---|---|---|
| Previous eta search (per seed, 2,250 s) | **8,875** | 1 build |
| Bilevel (per seed, 1,130 s) | **1,004** | ≈ 45 evaluations |

Normalised for runtime, the bilevel explores roughly **18× fewer geometries
per unit time**. This is a budget-versus-resolution trade-off: not evidence
that the idea is wrong, but not evidence that it is right either. **On this
experiment it is unproven.**

### 9.7 The controlled A/B the first bilevel never ran

25 identical random coarse geometries, each evaluated twice — arm A at its
own (effectively random) phase, arm B with the inner phase solve:

| Metric | Value |
|---|---|
| Mean `f1` gain from phase optimization | **+0.004402** |
| Median / max / min | +0.002960 / +0.018894 / −0.004534 |
| Geometries improved | **22 of 24** |
| Scoring and feasible | A 24/25, B 25/25 |
| Cost | A 0.066 s, B 1.057 s → **16.1×** |

**Phase optimization works — it is not a null mechanism.** But at 16.1× the
cost it must not be spent on every candidate, which is exactly what the
first bilevel did.

### 9.8 Screened bilevel

A cheap screen was added: evaluate plainly first (0.066 s), keep that point,
and phase-solve only if its `f1` is within `screen_margin = 0.012` of the
incumbent front at its own `f2`.

| | Unscreened | **Screened** |
|---|---|---|
| Outer candidates per seed | 992 – 1,012 | **2,146 – 2,249** |
| Runtime per seed | 1,130 s | 881 s |
| Phase solves / screened | all | 518/1,700, 461/1,600, 493/1,600 |
| Archive per seed | 142 – 145 | **226 – 257** |
| Standalone surrogate HV | 0.6259 – 0.6279 | **0.6293 – 0.6297** |
| Best `f1` | 0.721703 | 0.721703 |

Seeds 11, 12, 13: 6,552 outer candidates, 77,616 fast and 25,624 exact inner
evaluations, **0 official calls during search**; 100 official calls for
assembly, 100 for validation.

**Official outcome: again no change.** 100-point HV **0.6347236**
(+0.0000000); pooled front 5,141 → 5,207 points (+66); uncapped HV
0.6351148 → 0.6351152 (+0.0000004).

### 9.9 Why the improvement did not reach the front

Measured directly: phase-optimized **random** geometries land at `f1`
0.76–0.88, while the existing front already sits at **0.803015** for
`f2 ≤ 0.1` and **0.753461** for `f2 ≤ 0.3`. The phase solve buys a mean of
+0.0044, but a random geometry starts **0.03 to 0.12** worse than the front.
**Phase optimization refines a geometry; it does not find a good one.**

Applied *post-hoc* to the existing front, phase refinement recovered only
**+0.001168 across six probes** — an archive built from very many random
phase samples has already absorbed good phases for the geometries it holds.

*Sources: `BILEVEL_PHASE_OPTIMIZATION.md`, `BILEVEL_EXPERIMENT_RESULTS.md`,
`FINAL_TOP3_SPRINT_REPORT.md` §6.*

---

## 10. CMA-ES over fixed-`f2` niches

### 10.1 Design

CMA-ES was implemented inline (`optimizer/cmaes_geometry.py`) with
rank-one and rank-mu covariance updates, run in a normalised `[0,1]` box
reflected into the official bounds — the `cma` package is not installed in
the project environment and adding one was out of scope.

**The key design choice: fixed-`f2` niches.** Holding the six
`f2`-determining genes fixed makes `f2` constant, so the problem collapses
to single-objective minimization of `f1` — and **any `f1` gain is a
guaranteed Hypervolume gain**, because the point keeps its slab and the slab
grows taller. Pareto diversity is preserved by running separate niches and
pooling every feasible point into a shared archive, not by scalarising.

### 10.2 First run — niches spread geometrically across `f2`

Three seeds, 14 niches each, ≈ 44 s per niche, `sigma0 = 0.03`. An initial
test at `sigma0 = 0.22` destroyed the already-optimized templates and
improved nothing, so the step was reduced.

| Seed | Niches | **Improved** | Screened | Phase-solved | Official calls | Points added | Runtime |
|---|---|---|---|---|---|---|---|
| 11 | 14 | **3** | 5,010 | 286 | **0** | 86 | 646 s |
| 12 | 14 | 0 | 4,480 | 327 | **0** | 95 | 640 s |
| 13 | 14 | 0 | 4,610 | 319 | **0** | 92 | 642 s |

Totals: 42 niche optimizations, 14,100 screened evaluations, 932 phase
solves, 0 official calls during search; 200 official calls for assembly and
validation.

**Official outcome:** 100-point HV **0.6347236 → 0.6348067**
(**+0.0000831**); uncapped pooled front 0.6351968 (5,205 points); best
scoring `f1` **0.721703 → 0.721077**.

This was the **first movement in `f1` across three sprints** — the value had
been pinned at exactly 0.721703 through the eta search, the bilevel and the
screened bilevel, roughly 12,000 outer geometries. Two honest caveats: only
**3 of 42** niches improved, all on one seed; and the templates are heavily
refined local optima, so CMA-ES competed against several sprints of prior
search.

### 10.3 Slab-targeted run with IPOP restarts

Improving a front point's `f1` by `d` adds exactly `d × slab_width` to the
Hypervolume. Measured on the 5,205-point front:

| | |
|---|---|
| Widest single slab | 0.13000 (`f1` 0.721077 at `f2` 1.27) |
| **20 widest slabs** | **64.1 % of the 1.3998 `f2` span** |
| `f1` gain of 0.005 on those 20 | +0.004485 HV |
| `f1` gain needed across the whole front to close the then-current gap | **0.006909** |

Niches were therefore selected **by slab width** and sharded across five
workers, giving each ≈ 190 s instead of ≈ 44 s. IPOP-style restarts were
added: when the step size collapses or there is no improvement for 8
generations, the search restarts from the best point so far with a jittered
mean, a larger step and a doubled population.

| Shard | Seed | Niches | **Improved** | Screened | Phase-solved | Official calls | Runtime |
|---|---|---|---|---|---|---|---|
| 0 | 21 | 4 | **2** | 720 | 526 | 0 | 795 s |
| 1 | 22 | 4 | **1** | 880 | 588 | 0 | 814 s |
| 2 | 23 | 4 | **1** | 2,060 | 455 | 0 | 793 s |
| 3 | 24 | 4 | **1** | 620 | 508 | 0 | 808 s |
| 4 | 25 | 4 | **2** | 2,452 | 421 | 0 | 782 s |

**7 of 20 niches improved — a 35 % hit rate against 7 % previously.**
Individual gains in `f1`: **+0.001286** at `f2` 0.60, **+0.001157** at 0.64,
**+0.000742** at 0.45, **+0.000655** at 0.36, **+0.000633** at 1.27 (the
widest slab), **+0.000527** at 0.85, **+0.000387** at 0.398.

Totals: 6,732 screened evaluations, 2,498 phase solves, 0 official calls
during search; 200 for assembly and validation.

**Official outcome:** 100-point HV **0.6348067 → 0.6351185**
(**+0.0003118**, 3.8× the previous sprint; **+0.0003949** cumulative across
the two CMA-ES sprints); uncapped pooled front 0.6354785
(5,182 points); best scoring `f1` **0.721077 → 0.720444**.

The targeting change worked, but the gain remained an order of magnitude
short of what was needed: the best single-niche improvement was 0.001286
against a required front-wide average of 0.006909.

*Source: `CMAES_SPRINT_RESULTS.md` and its addendum.*

---

## 11. Cold-start study and structure-level discovery

### 11.1 Geometry concentration — the diagnosis

The pooled front proved to be **84.9 % a single integer structure**
`(4,2,6,2)`: 4,394 of 5,182 points. Only **22 of 3,969** possible
`(S₁,P₁,S₂,P₂)` combinations ever appeared. Among the best 200 solutions by
`f1`, the coarse orbital spread is extremely tight — `i₂` standard deviation
**0.055** on a 3.14 range (1.7 %), `a₁` **0.073** on 0.74, `a₂` **0.151** on
1.5.

### 11.2 Cold-start A/B — randomising orbital parameters

Paired design: identical 6 widest-slab niches (hence identical `f2`), equal
430 s budget, 3 workers per arm. Cold randomised the 8 coarse orbital
parameters at `sigma0 = 0.30`; warm kept templates at `sigma0 = 0.04`.

| `f2` niche | Incumbent `f1` | COLD best | WARM best | cold − warm |
|---|---|---|---|---|
| 1.27000 | 0.720444 | 0.724392 | 0.720936 | +0.003456 |
| 1.13000 | 0.722473 | 0.724533 | 0.724406 | +0.000127 |
| 0.98000 | 0.724934 | 0.731022 | 0.727253 | +0.003769 |
| 0.85000 | 0.728255 | 0.733546 | 0.727284 | +0.006262 |
| 0.77000 | 0.730933 | 0.735620 | 0.731317 | +0.004303 |
| 0.64000 | 0.733320 | 0.734246 | 0.733143 | +0.001103 |

**Cold start lost every niche**: 0/6 beat the incumbent against warm's 2/6,
and cold was worse than warm in all six. Contribution to the final 100:
**COLD 15 points produced, 0 selected; WARM 18 produced, 2 selected.**

**Official outcome:** 100-point HV 0.6351185 → **0.6352243**
(**+0.0001058**), entirely from the warm arm.

### 11.3 Structure-level search

The cold-start design randomised *orbital parameters* but held the
*structure* fixed — and the structure is where the concentration lives. The
next experiment inverted this: keep orbital parameters warm, vary
`(S₁,P₁,S₂,P₂)`, and solve the η pair that hits the niche's exact `f2`.

An initial attempt sampled structures randomly and wasted most of its
budget: at high `f2` the η bounds force `N ≥ 64`, so most random structures
are infeasible. It was replaced by enumeration of the **valid** structure set
for each target `f2`, with the CMA-ES polish made unconditional, since a
fresh structure starts un-optimized and would be rejected unfairly if judged
before polish.

Five shards, 15 widest-slab niches, ~200 s per niche:

| Shard seed | Structures tried | Screened | Phase-solved | Official calls | Wins |
|---|---|---|---|---|---|
| 51 | 609 | 917 | 30 | **0** | **2** |
| 52 | 868 | 1,042 | 30 | **0** | **1** |
| 53 | 1,002 | 1,200 | 30 | **0** | 0 |
| 54 | 1,044 | 1,200 | 30 | **0** | 0 |
| 55 | 1,028 | 1,200 | 30 | **0** | 0 |

**Three new structural families won, all at high `f2`:**

| `f2` | Slab | Incumbent `f1` | New `f1` | New structure |
|---|---|---|---|---|
| 1.27000 | 0.13000 | 0.720444 | **0.720405** | **(8, 8, 9, 7)** |
| 1.13000 | 0.12967 | 0.722473 | **0.721845** | **(8, 8, 7, 7)** |
| 1.05000 | 0.03698 | 0.724711 | **0.723995** | **(8, 7, 7, 7)** |

All three are structurally unrelated to the dominant `(4,2,6,2)`. The nine
mid- and low-`f2` niches produced no structural winner despite ~1,000
structures each.

**Official outcome:** 100-point HV 0.6352243 → **0.6353598**
(**+0.0001355**); best scoring `f1` **0.720444 → 0.720405**. The final 100
draw on **21 distinct structures**, the most common holding **54.0 %**,
against **84.9 %** in the pooled front it was selected from.

*Sources: project experiment logs consolidated into `PROJECT_REPORT.docx`;
cold/warm archives in `experiments/results/cold`, `…/warm`; structure runs in
`experiments/results/structure2`.*

---

## 12. Hypervolume analysis, ceilings and the targeting strategy

### 12.1 The identity and the bound

For a front sorted by increasing `f1`:

```
HV = Σ_i ( 1.2 − f1,i ) · Δf2,i ,     Σ_i Δf2,i = 1.4 − f2_min
```

Every term is bounded by the largest `(1.2 − f1)` available, so

```
HV ≤ ( 1.2 − f1_min ) · ( 1.4 − f2_min )
```

### 12.2 Ceilings evaluated at successive stages

| Stage | Best `f1` | Best `f2` | Derived ceiling |
|---|---|---|---|
| Random Search | 0.758170 | — | 0.618562 (with `f2 → 0`) |
| NSGA-II | **0.7498545795** | 0.007833 | **0.6302035887** (with `f2 → 0`) |
| NSGA-II, with best observed `f2` | 0.749855 | 0.003517 | **0.6286203** |
| Later programme | 0.721703 | 0.000240 | 0.658816 |

Four quantities must not be confused: NSGA-II mean per-run HV
**0.5431328840** (measured), NSGA-II pooled global-front HV
**0.5726124943** (measured), combined RS + NSGA-II front HV
**0.5729242196** (measured), and the ceiling **0.6302035887** (derived
bound). The gap between the pooled value and the bound —
**0.0575910944** — is the headroom available without ever improving `f1`;
because `f2` was already near-saturated (best 0.007833 out of a 1.4 range),
most of that headroom was not realistically recoverable.

The NSGA-II ceiling **0.6302035887** was checked empirically as well as
analytically: setting every pooled NSGA-II front point's `f2` to exactly 0
and rescoring through the official `combine_scores` yields 0.6302035887,
matching the formula to within 1e-9. It is attained only in the limit of a
single point at `(f1*, 0)`.

**Inverting the bound.** For any target Hypervolume `H`, the `f1` required
even in the unreachable limit `f2 → 0` is

```
f1_required = 1.2 − H / 1.4
```

For the external reference target in use during the project this evaluated
to **`f1 ≤ 0.739659`** — a value no run of that era had approached, which is
how the project established analytically that the target was then out of
reach, rather than assuming it from a shortfall in measured Hypervolume.
*(The reference figure itself is not reproduced here, per the documentation
policy stated at the top of this file.)*

A **withdrawn** earlier analysis had proposed a 0.59–0.61 target from a
uniform-improvement simulation. That simulation implicitly assumed the
discovery of solutions below the observed `f1` minimum, which it had no
evidence for. Both the simulation and the target were withdrawn and replaced
by the identity bound above, which is a bound, not a model.

### 12.3 Position at the start of the targeting work

| Quantity | Value | Source |
|---|---|---|
| Best single-run Hypervolume | **0.5547029** | `experiments/results/hybrid/` |
| Grand pooled front, all 7,033 feasible solutions | **0.5780289** (54 points) | pooled-front analysis |
| Best `f1` then observed | 0.749855 | 9,100 recorded evaluations |
| Best `f2` then observed | 0.003517 | 9,100 recorded evaluations |

The operational objective at that point was framed as closing the gap
between the **pooled** front (0.5780289) and the single-run ceiling — a
sampling-efficiency problem rather than a search-depth one, which is what
the band-leverage diagnosis below indicated.

### 12.4 Band leverage — the early diagnosis

Measured over all 7,033 feasible solutions available at the time:

| `f2` band | Share of HV | Share of evaluations | Leverage |
|---|---|---|---|
| [1.1, 1.4) | 23.4 % | 0.8 % | **28.8× under-sampled** |
| [0.9, 1.1) | ≈ 14 % | ≈ 2.6 % | **5.4× under-sampled** |
| [0.0, 0.3) | ≈ 17 % | ≈ 46 % | heavily over-sampled |

The search spent almost half its budget in the region yielding the least
area. `f1` told the same story: the best `f1` plateaued after feasible
evaluation **1,422 of 7,033**, with only **four** record improvements ever.

This diagnosis motivated stratified initialization and gap targeting — both
of which subsequently **failed** (§13). The lesson is recorded in §15.

### 12.5 Headroom decomposition of the mature front

| `f2` band | Points | HV achieved | Headroom to `f1_min` | Mean `f1` | Share of headroom |
|---|---|---|---|---|---|
| [0.00, 0.05) | 235 | 0.014661 | 0.009127 | 0.948711 | 28.4 % |
| [0.05, 0.20) | 373 | 0.060796 | 0.010158 | 0.796115 | 31.6 % |
| [0.20, 0.40) | 31 | 0.103997 | 0.006697 | 0.754262 | 20.8 % |
| [0.40, 0.60) | 21 | 0.076020 | 0.002999 | 0.743200 | 9.3 % |
| [0.60, 0.80) | 14 | 0.134167 | 0.002781 | 0.735803 | 8.7 % |
| [0.80, 1.00) | 5 | 0.242110 | 0.000367 | 0.728065 | 1.1 % |

**60 % of the remaining headroom sits at `f2 < 0.2` — and most of it is not
recoverable.** At `f2 = 0.00024`, `η·N` is about 24 with `N ≥ 8`, forcing η
near its lower bound of 1, which removes the `−log(η)` discount from every
edge. Low `f1` at very low `f2` is excluded by the objective's own structure,
so the identity bound is **loose** there and must not be read as an
achievable target.

### 12.6 Slab concentration

On the final pooled front (5,174 points) the **20 widest slabs cover 70.4 %**
of the `f2` span; pooled-front HV **0.635703**, total headroom **0.035630**.
An earlier measurement on the 5,205-point front gave **64.1 %** — see §14.3.

### 12.7 Selection cost

The exact Hypervolume-maximizing selection of 100 points from the pooled
front costs only **≈ 0.00022–0.0004** relative to the uncapped front. The
official `combine_scores` imposes no limit on point count, so the uncapped
pooled HV is legitimate under that function; the 100-point figure is
reported separately because a submission carries 100 solutions.

*Sources: `TOP3_STRATEGY.md`, `NSGA2_RESULTS.md` §6,
`SPRINT_FINAL_REPORT.md` §6, `CMAES_SPRINT_RESULTS.md` addendum.*

---

## 13. Failed experiments and negative results

These are recorded in full because they constrained the direction of later
work at least as much as the positive results did.

| Mechanism | Evidence | Outcome |
|---|---|---|
| **Local search** | Three independent experiments: combined **+0.030** against random **+0.043** and random+repair **+0.046**; re-anchoring to the best-`f1` member made it worse still (**+0.007**) | Implemented, tested, **disabled** |
| **Stratified `f2` initialization** | Pilot A **+0.0038**, p = **0.4537**, CI includes zero; lost **both** paired Pilot B seeds (mean −0.0032548, 0/2) | Not adopted |
| **Archive-gap targeting** | Pilot A mean **0.5633495** against control **0.5635730**, p = **0.9692**, despite raising `f2 ≥ 0.9` occupancy **4.6×** | Not adopted |
| **Bilevel phase search (unscreened)** | 3,012 outer candidates over three seeds; best `f1` unchanged at 0.721703; **+0.0000000** official | Superseded by the screened variant |
| **Screened bilevel** | 6,552 outer candidates; every internal metric improved; **+0.0000000** official | Superseded |
| **η/N sweep at fixed `f2`** | Standalone fronts HV **0.482** and **0.580**; never beat the incumbent front at any `f2` level tested | Not adopted |
| **Constant-`f2` refinement, second application** | Saturated: 6 to 10 improvements per 190 points | Stopped |
| **Cold-start orbital search** | Lost **all six** paired niches; 0 of its 15 points reached the final 100 | Not adopted |
| **η sweep over the 30 best-`f1` geometries** | **+0.000127** only | Marginal |
| **Post-hoc phase refinement** | **+0.001168** across six probes | Insufficient alone |

**Gap targeting is the clearest cautionary result.** It did exactly what it
was designed to do — 4.6× more high-`f2` occupancy — and produced **no**
Hypervolume benefit. Occupancy of a region is not quality within it.

### 13.1 Work requested but not completed

| Item | Status | Reason |
|---|---|---|
| Pilot B runs 5–6 (seed 13) | **Not run** | Superseded mechanism losing both paired seeds; ~100 min cost against a deadline |
| MAP-Elites over `N₁+N₂` | **Not implemented** | The descriptor is the satellite-count axis, which the exact surrogate already sweeps directly at ≈ 0.085 s per candidate; with refinement and the η sweep both saturating, a new archive framework had no evidence behind it |
| Branch-and-bound vs **exhaustive evaluator** sweep | **Partial** | Validated against exhaustive enumeration on 200+ instances and against `udp.fitness`; a full `C(100,4)` sweep *through the official evaluator* at ≈ 1.7 s per call is ≈ 74 years |
| DP + Convex Hull Trick | **Substituted** | The CHT deque disagreed with exhaustive search (0.2768 against 0.2844 on a 6-point instance); replaced by a vectorised exact DP of the same recurrence, reported honestly as `O(k·n²)` rather than the `O(k·n)` result |
| (1+1)-ES with J2 fixed | **Adapted** | Implemented as constant-`f2` refinement, which fixes the six `f2`-determining genes — a stronger invariant than fixing J2 alone |

*Sources: `TOP3_STRATEGY.md` §5, `SPRINT_FINAL_REPORT.md` §4 and §9,
`BILEVEL_EXPERIMENT_RESULTS.md`, `CMAES_SPRINT_RESULTS.md`.*

---

## 14. Reconciled discrepancies between source documents

Where sources disagreed, the discrepancy was traced rather than resolved
silently.

### 14.1 Rover polish — two passes, one starting point

`ROVER_F1_OPTIMIZATION.md` reports "64 of 64 improved, mean +0.017441,
pooled HV 0.5949692 → 0.6081605". `SPRINT_FINAL_REPORT.md` reports "1,225
configurations, 1,154 improved, mean +0.686142, 0.5949692 → 0.6113403".

These are **two different passes**, not conflicting measurements of one. The
first polished only the 64 members of the pooled front; the second polished
the full 1,225-configuration archive. The second began where the first
ended. Both are reported separately in §6.5, with the cumulative effect
stated as 0.5949692 → 0.6113403.

### 14.2 Mean rover gain — two definitions

**+0.686142** is the mean over configurations that *improved*;
**+0.646373** is the mean over *all* 1,225 including those unchanged. The
source documents quote the former. Both are given in §6.5 with their
definitions, since the difference is one of denominator, not measurement.

### 14.3 Slab concentration — 64.1 % against 70.4 %

`CMAES_SPRINT_RESULTS.md` reports the 20 widest slabs covering **64.1 %** of
the `f2` span; the final project documentation reports **70.4 %**. These are
measurements of **different fronts** — the 5,205-point front at the time of
the CMA-ES sprint, and the 5,174-point final front respectively. Both are
correct for their front, and both are stated with their front in §12.6.

### 14.4 Best `f1` — a progression, not a disagreement

Different documents report 0.749855, 0.725718, 0.721703, 0.721077, 0.720444
and 0.720405 as "best `f1`". These are successive records across the
programme, not conflicting claims:

| Stage | Best scoring `f1` |
|---|---|
| NSGA-II (seed 4) | 0.749855 |
| Steady-state (seeds 12, 31) | 0.725718 |
| Steady-state (seed 41) | 0.721703 |
| CMA-ES, first run | 0.721077 |
| CMA-ES, slab-targeted | 0.720444 |
| **Structure discovery (final)** | **0.720405** |

### 14.5 "Record" `f1` values that do not score

During one sprint a feasible point with `f1 = 0.744814` appeared to be a
record, but its `f2 = 1.431451` placed it **outside** the reference region,
so it could contribute nothing and could not raise the ceiling. The runner's
`min_f1` column ranges over *feasible* points, not *scoring* ones. Among
scoring points that sprint's best `f1` was 0.752246 — **worse** than the
prior 0.749855. All `f1` and `f2` records in this document are over scoring
points.

### 14.6 Archived documents predate the final two stages

The eight archived sprint documents end at an official 100-point HV of
**0.6351185**. The cold/warm study and structure-level discovery followed,
carrying the verified result to **0.6353598**. Where an archived document
calls 0.6351185 "final", that statement was accurate when written and is
historical here.

---

## 15. Consolidated findings

### 15.1 Verified result chain

Each stage pools everything available, selects the HV-optimal 100 by exact
dynamic program, and re-evaluates officially.

| Stage | Mechanism introduced | Official 100-point HV | Change |
|---|---|---|---|
| 1 | Exact rover optimization + steady-state search | 0.6345297 | — |
| 2 | Cached-geometry η search | 0.6347236 | +0.0001939 |
| 3 | Bilevel phase optimization | 0.6347236 | **+0.0000000** |
| 4 | Screened bilevel | 0.6347236 | **+0.0000000** |
| 5 | CMA-ES over fixed-`f2` niches | 0.6348067 | +0.0000831 |
| 6 | Slab-width targeting + IPOP restarts | 0.6351185 | +0.0003118 |
| 7 | Cold/warm initialization study | 0.6352243 | +0.0001058 |
| 8 | Structure-level discovery | **0.6353598** | +0.0001355 |

Net movement across the 5-hour sprint that introduced exact rover
optimization: **0.5779881 → 0.6348372**, an increase of **+0.0568491
(+9.8 %)**, of which the single largest contribution was exact rover
optimization. Best scoring `f2` reached **0.000358** at that point (from
0.003517 at sprint start). The regression suite stood at **694 tests
passing in 918 s** across 19 modules at the end of that sprint, and at
**704 tests in 829 s** across 20 modules after the η-search work.

Earlier, pre-submission pooled fronts: NSGA-II pooled 0.5779881 → Pilot B
0.5947142 → + exact rover optimization 0.6113403 → + steady-state (3 seeds)
0.6317510 → + constant-`f2` refinement 0.6326222 → + two further warm runs
0.6338759 → 2,453-point pooled front 0.6348372.

### 15.2 Final validation

| Check | Result |
|---|---|
| Solutions | 100 |
| Distinct | 100 |
| Invalid / infeasible | 0 / 0 |
| Maximum re-evaluation drift | **0.000e+00** |
| Mutually non-dominated | 100 / 100 |
| Agreement with `combine_scores` | exact (−6353.60) |
| Best scoring `f1` / `f2` | 0.720405 / 0.000318 |
| Distinct structures in the final 100 | 21 |
| Regression suite | 704 tests passing (20 modules) |

### 15.3 What the evidence establishes

1. **Three exploitable properties of the evaluator**, each confirmed to
   floating-point rounding: the rover contribution to `f1` is additive and
   exactly solvable; the quality factors enter only as `−log(η)`, so one
   geometry serves a whole curve; and `f2` depends on only six genes, so the
   other fourteen can be optimized at constant `f2`.
2. **Exact rover optimization was the dominant contributor** — 1,154 of
   1,225 configurations improved, lifting the pooled front from 0.5949692 to
   0.6113403.
3. **Throughput was never the binding constraint.** The η search produced
   vastly more candidates per unit work and did not move `f1` at all.
   Geometry quality was the constraint.
4. **Occupancy is not quality.** Gap targeting achieved its design goal and
   delivered zero Hypervolume.
5. **Targeting matters more than tuning.** Selecting niches by slab width —
   the quantity that determines what a front point is worth — produced a 5×
   better hit rate and 3.8× the Hypervolume gain from the *same* optimizer.
6. **The search converged to one geometry family**: 84.9 % of the pooled
   front shares a single structure, and only 22 of 3,969 structures ever
   appeared. Varying structure found three new winning families; randomising
   orbital parameters found none.

### 15.4 Open limitations

- **Statistical power.** Several comparisons rest on three seeds — enough to
  establish direction, not to support strong inferential claims.
- **The bilevel hypothesis is unproven, not refuted.** Its inner solver
  re-propagates the orbit at every lattice point; a phase-map decomposition
  (≈ 3× cheaper at `G = 6`, ≈ 6× at `G = 12`) is the prerequisite for a fair
  test.
- **Separability is validated, not proved.** A configuration where a
  shortest path routed rover-to-rover would appear as a prediction error;
  none has, across every test run.
- **Warm-started deep runs share a common starting archive.** They are
  independent in stochastic trajectory, not in starting point.
- **The HV selection DP is `O(k·n²)`**, not the `O(k·n)` Convex Hull Trick,
  which disagreed with exhaustive search and was replaced rather than
  debugged under deadline.
- **Headroom figures use the identity bound**, which is loose at low `f2`.
  They indicate where headroom *could* be, not where it is attainable.
- **Structure-level search was introduced late** and could not be run to
  convergence.

---

## Source documents consolidated

| Document | Origin |
|---|---|
| `ROVER_F1_OPTIMIZATION.md` | archive |
| `NEW_OPTIMIZATION_METHOD.md` | archive |
| `TOP3_STRATEGY.md` | archive |
| `SPRINT_FINAL_REPORT.md` | archive |
| `FINAL_TOP3_SPRINT_REPORT.md` | archive |
| `BILEVEL_PHASE_OPTIMIZATION.md` | archive |
| `BILEVEL_EXPERIMENT_RESULTS.md` | archive |
| `CMAES_SPRINT_RESULTS.md` | archive |
| `NSGA2_RESULTS.md` | Git history (`2b4f165`) |
| `PHASE3_AUDIT.md` | Git history (`2b4f165`) |
| `BENCHMARKING_PROTOCOL.md` | Git history (`2b4f165`) |

The three recovered from Git history remain retrievable with
`git show 2b4f165:docs/<name>`. Raw experimental data for every result above
is in `experiments/results/`, and the figures with their plotted values are
in `images/mechanisms/` and `images/results/`.
