# ESA SpOC 2 — Quantum Communications Constellations

A multi-objective optimizer for the European Space Agency's SpOC 2 problem *Quantum
Communications Constellations*: design two Walker satellite constellations and select
four ground rovers so that communication cost and infrastructure cost are minimised
together.

**Final verified result: Hypervolume 0.6353598** (official score −6353.60) over 100
distinct, feasible, mutually non-dominated solutions — reproduced exactly by the
unmodified official scoring function, with zero re-evaluation drift.

The project was built from scratch: a Random Search baseline, a from-scratch NSGA-II, an
**exact** solver for the rover sub-problem, a **mathematically exact surrogate** of the
official evaluator, and a sequence of searches built on top of it. Every stage was
measured against the official evaluator, and the mechanisms that *failed* are documented
alongside those that worked.

---

## Contents

- [Overview](#overview)
- [The problem](#the-problem)
- [Algorithmic development](#algorithmic-development)
- [Key optimization techniques](#key-optimization-techniques)
- [Results](#results)
- [Visualizations](#visualizations)
- [Project structure](#project-structure)
- [Installation](#installation)
- [Running the project](#running-the-project)
- [Tests and validation](#tests-and-validation)
- [Technologies](#technologies)
- [Acknowledgements](#acknowledgements)

---

## Overview

The task is not to find one good design but to produce a **set** of designs that trade
communication quality against infrastructure cost. Quality is measured by the
**Hypervolume** of the resulting Pareto front against a fixed reference point.

The central engineering challenges were:

- **Evaluation is expensive.** One official evaluator call costs ≈ 1.7 s (SGP4
  propagation of both constellations plus Dijkstra over the network at 10 epochs).
- **A discrete sub-problem sits inside a continuous one.** Choosing 4 rovers from 100 is
  a combinatorial choice with 3,921,225 possibilities, nested in a continuous orbital
  design problem.
- **The scoring discards aggressively.** Any solution not dominating the reference point
  `(1.2, 1.4)` contributes nothing at all.

Three documents carry the detail behind this README:

| Document | Contents |
|---|---|
| [`docs/PROBLEM_DESCRIPTION.md`](docs/PROBLEM_DESCRIPTION.md) | The ESA problem itself: system, objectives, constraints, scoring |
| [`docs/EXPERIMENTAL_RESULTS.md`](docs/EXPERIMENTAL_RESULTS.md) | The full experimental record: per-seed data, statistical tests, configurations, budgets and negative results |
| `docs/PROJECT_REPORT.docx` | The academic write-up: 12 chapters, 16 figures, 5 tables |

---

## The problem

A solution is a vector of 20 variables — 10 continuous, 10 integer:

| Index | Meaning |
|---|---|
| 0–3 | Walker 1 orbital elements `a₁, e₁, i₁, ω₁` |
| 4 | `η₁` — Walker 1 quality factor, `[1, 1000]` |
| 5–8 | Walker 2 orbital elements `a₂, e₂, i₂, ω₂` |
| 9 | `η₂` — Walker 2 quality factor, `[1, 1000]` |
| 10–12 | Walker 1 structure `S₁, P₁, F₁` |
| 13–15 | Walker 2 structure `S₂, P₂, F₂` |
| 16–19 | Indices of the four selected rovers, `[0, 99]` |

**Objectives** (both minimised):

```
f₁ = (1/34) · 1/(E−1) · Σ_ep [ 1/(|M|·|R|) · Σ_r Σ_m d_ep(m, r) ]      edge weight: −log(η_j) + 2·log(d_ij)
f₂ = ( η₁·N₁ + η₂·N₂ ) / 100000                                        N₁ = S₁·P₁ , N₂ = S₂·P₂
```

**Constraints** (both must hold): rovers at least 3000 km apart (`c₁ ≤ 0`), and no two
network nodes within 50 km at any epoch (`c₂ ≤ 0`).

**Scoring:** Hypervolume of the non-dominated front against reference point `(1.2, 1.4)`;
official score is `−HV × 10000`. For a front sorted by increasing `f₁`:

```
HV = Σ_i ( 1.2 − f₁,i ) · ( f₂,i−1 − f₂,i ),   f₂,0 = 1.4
```

This identity is used throughout the project to decide *which* solutions are worth
optimizing.

---

## Algorithmic development

The progression below is chronological and reflects what the repository actually
contains. Not every stage improved the result — that is stated explicitly.

### 1. Random Search baseline → NSGA-II

A Random Search baseline established a reference (mean HV ≈ 0.5335 over 10 seeds at 150
evaluations). A complete **NSGA-II** was then implemented from scratch
(`optimizer/nsga2*.py`): fast non-dominated sorting, crowding distance,
constraint-domination (Deb 2002), SBX + polynomial mutation for continuous genes, and
uniform crossover + random-reset mutation for integer genes. It is retained unmodified
as a control.

### 2. Rover-aware repair and the F1 ablation

Infeasibility was traced almost entirely to `c₁`: repeated or too-close rover indices.
A rover compatibility matrix was built from the evaluator's own geometry (4,603 of 4,950
pairs compatible), and a repair operator guaranteed feasible rover sets.

A four-arm ablation over 10 seeds × 150 evaluations tested stratified `f₂`
initialization and archive-gap targeting. **Neither improved Hypervolume** (paired *t*
p = 0.32 / 0.29 / 0.52, all confidence intervals including zero), although rover-aware
repair improved feasibility highly significantly (+29.0 points, p = 3.9e-09, surviving
Holm–Bonferroni).

### 3. Exact rover optimization — the turning point

The decisive observation: in the evaluator, shortest-path costs are accumulated over
rovers by a **plain summation**, so for a fixed satellite configuration each rover's
contribution to `f₁` is **independent of the other three**.

That makes the rover choice *exactly solvable*: run one Dijkstra per mothership per epoch
over the satellite subgraph (which doesn't depend on the rovers), score all 100
candidates against the resulting distance field, then branch-and-bound to the exact
minimum-cost compatible 4-subset — the optimum over all 3,921,225 subsets in ≈ 10 ms.

Until this point the pipeline only ever *repaired* rover genes for feasibility; it never
optimized them for `f₁`. Holding satellites fixed and varying only the rover genes moves
`f₁` across the range **0.754 → 30.13**.

### 4. The exact surrogate

The same machinery yields a complete surrogate: `f₁` from the cost model, `f₂` from the
genes alone, `c₁` guaranteed by construction, and `c₂` from the minimum link distance.
Cost ≈ **0.085 s** versus ≈ 1.7 s per official call — and it is *exact*, not approximate.

This decoupled search from the official evaluation budget: searches run on the surrogate,
and official calls are spent confirming the archive.

### 5. Steady-state Pareto search

A steady-state search (`optimizer/steady_state.py`) with a persistent archive,
random-scale mutation, whole-constellation crossover and random immigrants. Three
warm-started seeds gave HV 0.6294 / 0.6313 / 0.6290 (mean 0.6299, sd 0.0012), with
**0 of 2,163** archive confirmations rejected by the official evaluator.

### 6. Cached geometry and log-space η

`η₁` and `η₂` do not move satellites, do not change which links exist, and do not enter
either constraint — they appear only as `−log(η)` on each edge. One geometry build can
therefore serve an entire grid of `(η₁, η₂)` pairs
(`optimizer/eta_curve.py`, `optimizer/eta_search.py`). Throughput rose sharply; the
official HV did not, because geometry quality was the binding constraint, not throughput.

### 7. Bilevel geometry/phase optimization

`f₁` is sampled at only 10 yearly epochs, so a tiny change in semi-major axis shifts each
satellite's along-track phase while leaving the orbit shape untouched. Measured here, one
phase period is `Δa = 3.187e-05`, while the smallest mutation step used was `7.4e-04` —
**23.2 full periods**. Every mutation of `a` therefore landed on an effectively random
phase.

A bilevel optimizer (`optimizer/bilevel_phase.py`) searches coarse geometry outside and
resolves phase inside. A controlled A/B on 25 identical random geometries showed the
inner phase solve is worth **+0.004402 in `f₁` on average (22 of 24 improved)** — but at
**16.1× the cost**. Spending it on every candidate wasted most of the budget, so a cheap
screen was added. The screened version explored 2.2× more geometries, **but neither
version improved the official Hypervolume.**

### 8. CMA-ES over fixed-`f₂` niches

Since `f₂` depends on only six genes, fixing those makes `f₂` constant and reduces the
problem to single-objective `f₁` minimization — where any gain is a *guaranteed*
Hypervolume gain. CMA-ES was implemented directly (`optimizer/cmaes_geometry.py`; no
CMA-ES package is installed) and run per niche.

The first attempt spread niches evenly across `f₂` and improved 3 of 42. Measuring the
Hypervolume decomposition showed that **20 front points carry 70.4 % of the whole `f₂`
span**, so effort was re-targeted by slab width and IPOP-style restarts were added:
**7 of 20 niches improved**, a 35 % hit rate against 7 %, and the largest single-stage
gain of the project.

### 9. Structure-level discovery

The pooled front turned out to be **84.9 % a single integer structure** `(4,2,6,2)`, with
only 22 of 3,969 possible structures ever represented. A cold-start study
(randomising orbital parameters at fixed structure) **lost all six paired niches**. A
structure-level search — keeping orbital parameters warm and varying `(S₁,P₁,S₂,P₂)`
instead — found three new winning families at high `f₂`: `(8,8,9,7)`, `(8,8,7,7)`,
`(8,7,7,7)`.

---

## Key optimization techniques

| Technique | Where | Contribution |
|---|---|---|
| Exact rover branch-and-bound | `optimizer/rover_f1.py` | Largest single contributor; 1,154 / 1,225 configurations improved |
| Exact surrogate of the evaluator | `optimizer/rover_f1.py`, `optimizer/eta_curve.py` | ≈ 20× cheaper than official calls, machine-precision agreement |
| Pareto archive | `optimizer/archive.py` | Persistent non-dominated set used by every search |
| Exact Hypervolume selection (DP) | `optimizer/front_selection.py` | Selects the HV-optimal 100 from thousands; validated against exhaustive search |
| Cached geometry + log-space η | `optimizer/eta_curve.py`, `optimizer/eta_search.py` | One build serves a whole η curve |
| Phase-resolved refinement | `optimizer/phase_refine.py` | Resolves the along-track phase lottery |
| Slab-width targeting | `experiments/cmaes_run.py` | Concentrates effort where HV actually is |
| Structure-level search | `experiments/structure_search.py` | Escapes a single-structure front |

---

## Results

All values below were produced by the **unmodified official evaluator**. Surrogate
evaluations are never counted as official calls.

| Stage | Mechanism introduced | Verified HV |
|---|---|---|
| 1 | Exact rover optimization + steady-state search | 0.6345297 |
| 2 | Cached-geometry η search | 0.6347236 |
| 3 | Bilevel phase optimization | 0.6347236 *(no gain)* |
| 4 | Screened bilevel | 0.6347236 *(no gain)* |
| 5 | CMA-ES over fixed-`f₂` niches | 0.6348067 |
| 6 | Slab-width targeting + IPOP restarts | 0.6351185 |
| 7 | Cold/warm initialization study | 0.6352243 |
| 8 | Structure-level discovery | **0.6353598** |

**Final submission validation**

| Check | Result |
|---|---|
| Solutions | 100 |
| Distinct | 100 |
| Invalid / infeasible | 0 / 0 |
| Maximum re-evaluation drift | `0.000e+00` |
| Mutually non-dominated | 100 / 100 |
| Agreement with official `combine_scores` | exact (−6353.60) |
| Best scoring `f₁` / `f₂` | 0.720405 / 0.000318 |

Source: `experiments/results/final8/submission_100pts_20261208T222704.csv`.
Per-seed data, statistical tests, evaluation budgets and the reconciliation of
conflicting values across experiment reports are in
[`docs/EXPERIMENTAL_RESULTS.md`](docs/EXPERIMENTAL_RESULTS.md).

> The Hypervolume measures the area dominated by the 100-solution front relative to the
> reference point `(1.2, 1.4)`. It is a *local* measurement from this repository's own
> runs; no external or leaderboard comparison is made.

---

## Visualizations

### Technical mechanisms

![Exact rover optimization before and after](images/mechanisms/rover_polish_before_after.png)

**Exact rover optimization.** 1,225 archived configurations, re-solved for their optimal
rover set. **1,154 improved**; mean gain among improved **+0.686142**, median +0.023511,
maximum +87.906105. The very large maxima come from configurations whose original rover
sets left mothership–rover pairs unreachable, incurring the evaluator's fixed penalty.
Data: [`images/mechanisms/rover_polish_data.csv`](images/mechanisms/rover_polish_data.csv),
generated from the authoritative 1,225-row run
`experiments/results/polish/polish_detail_20261208T150216.csv`. A shorter
duplicate run exists in the same directory and is **not** the source for these
figures.

![Surrogate against the official evaluator](images/mechanisms/surrogate_exactness.png)

**Surrogate exactness.** 24 archived solutions evaluated both ways, using **24 official
evaluator calls**. Maximum absolute residual **4.44e-16** — floating-point rounding, not
approximation error. This is the evidence that search on the surrogate is search on the
real objective. Data: [`surrogate_exactness_data.csv`](images/mechanisms/surrogate_exactness_data.csv).

![Phase sensitivity at two scales](images/mechanisms/phase_sensitivity.png)

**Phase sensitivity.** `f₁` against a change in semi-major axis, at two scales. Left:
within roughly one phase period (`Δa = 3.187e-05`) the variation is resolvable structure.
Right: across one mutation step (`7.4e-04`, i.e. 23.2 periods) it is not. The curve is
**not a clean sinusoid** — it carries fine structure below the period scale — so the
supported finding is the *contrast in resolvability* between the panels, not strict
periodicity. Produced with **720 surrogate evaluations and 0 official evaluator calls**.
Data: [`phase_sensitivity_data.csv`](images/mechanisms/phase_sensitivity_data.csv).

![Cold versus warm initialization](images/mechanisms/cold_vs_warm.png)

**Cold vs warm start.** Six paired niches at identical `f₂` and identical budget. Warm
initialization reached a lower `f₁` in **all six**. A randomly initialised geometry starts
too far behind to be recovered at the budgets tested — a negative result that redirected
the work towards structure-level search.
Data: [`cold_vs_warm_data.csv`](images/mechanisms/cold_vs_warm_data.csv).

### Optimization results

![Hypervolume progression by stage](images/results/hv_ladder.png)

**Hypervolume progression.** Verified official HV of the 100-solution submission across
the eight assembly stages: **0.6345297 → 0.6353598**, a total gain of **+0.0008301**. The
x-axis is truncated so stage-to-stage differences stay visible; the axis label says so.
Data: [`hv_ladder_data.csv`](images/results/hv_ladder_data.csv).

![Final Pareto front](images/results/final_pareto_front.png)

**Final Pareto front.** The 100 submitted solutions with the official reference point.
The shaded region is the dominated area — the Hypervolume itself, **0.6353598**. Best
`f₁` 0.720405, best `f₂` 0.000318.
Data: [`final_pareto_front_data.csv`](images/results/final_pareto_front_data.csv).

![Hypervolume decomposition by slab](images/results/slab_decomposition.png)

**Where the Hypervolume is.** Decomposing the 5,174-point pooled front by the `f₂` slab
each solution covers: the **20 widest slabs cover 70.4 %** of the whole `f₂` span. Pooled
front HV 0.635703, remaining headroom 0.035630 — where headroom is the area that would be
gained if `f₁` at each point matched the best `f₁` attained anywhere. That headroom is an
**upper bound, not a target**: most of it sits at very low `f₂`, where the infrastructure
budget forces `η` to its lower bound and a low `f₁` is structurally unattainable. This
measurement is what motivated slab-width targeting.
Data: [`slab_decomposition_data.csv`](images/results/slab_decomposition_data.csv).

![Structural diversity of the final set](images/results/structural_diversity.png)

**Structural composition.** The final 100 solutions use **21 distinct** `(S₁,P₁,S₂,P₂)`
structures. The most common one holds **54.0 %** of the selected 100, against **84.9 %**
of the pooled front it was drawn from. The selection is more diverse than the front
because Hypervolume is gained by spreading points along `f₂`, and different regions of
that axis are best served by different satellite counts — hence different structures.
This is *not* evidence that diversity increased over the project: the earliest submission
already contained 25 structures.
Data: [`structural_diversity_data.csv`](images/results/structural_diversity_data.csv).

![Best f1 trajectory](images/results/best_f1_trajectory.png)

**Best `f₁` trajectory.** Best scoring `f₁` across ten experiment stages: **0.749855 →
0.720405**. `f₁` alone does **not** determine the Hypervolume — the area depends on the
whole front and its `f₂` spread — but a lower attainable `f₁` raises the ceiling available
to every point on the front. The plateau in the middle corresponds to the period where
search throughput rose but geometry quality did not.
Data: [`best_f1_trajectory_data.csv`](images/results/best_f1_trajectory_data.csv).

---

## Project structure

```
Quantum-Communications-Constellations/
├── evaluator/                  Official ESA evaluator (unmodified)
│   └── constellations_udp.py
├── data/spoc2/constellations/  Official rover dataset (unmodified)
│   └── rovers.txt
├── optimizer/                  Algorithm modules
│   ├── archive.py              Pareto archive
│   ├── nsga2*.py               NSGA-II: sorting, operators, selection, loop
│   ├── rover_geometry.py       Rover distances + compatibility matrix
│   ├── rover_f1.py             Exact rover cost model + branch and bound
│   ├── steady_state.py         Steady-state Pareto search
│   ├── eta_curve.py            Cached geometry, η at query time
│   ├── eta_search.py           Multi-η-per-build geometry search
│   ├── phase_refine.py         Along-track phase ↔ Δa inversion
│   ├── bilevel_phase.py        Outer geometry / inner phase optimizer
│   ├── cmaes_geometry.py       CMA-ES over fixed-f₂ niches
│   └── front_selection.py      Exact Hypervolume selection (DP)
├── experiments/                Runnable entry points
│   ├── results/                All recorded CSV results (41 directories)
│   └── *.py                    One runner per experiment type
├── tests/                      20 test modules
├── utils/                      metrics + figure generators
├── images/                     Problem figures, mechanisms, results
├── docs/
│   ├── PROBLEM_DESCRIPTION.md  The ESA problem, objectives and scoring
│   ├── EXPERIMENTAL_RESULTS.md Full experimental record and negative results
│   └── PROJECT_REPORT.docx     Academic report (12 chapters, 16 figures)
└── environment.yml
```

---

## Installation

The project uses a conda environment defined by `environment.yml`:

```bash
conda env create -f environment.yml
conda activate spoc2-constellations
```

Dependencies (exact versions pinned in `environment.yml`): Python 3.11.18, pykep 2.6.4,
pygmo 2.20.0, NumPy 2.3.5, SciPy 1.17.1, NetworkX 3.6.1, matplotlib 3.11.2,
seaborn 0.13.2, sgp4 2.26.

All commands below are run **from the repository root**, using module form (`python -m`)
so that package imports resolve.

---

## Running the project

```bash
# Exact rover optimization over every archived solution
python -m experiments.rover_polish --out experiments/results/polish

# Steady-state search (surrogate-driven; official calls confirm the archive)
python -m experiments.steady_state_run --seed 11 --max-official 1200 \
    --max-surrogate 15000 --surrogate-search --out experiments/results/deep

# Cached-geometry η search
python -m experiments.eta_search_run --seed 11 --max-builds 100000 \
    --max-official 0 --n-eta 6 --time-limit 2250 --out experiments/results/etasearch

# CMA-ES over the widest-slab niches, with restarts
python -m experiments.cmaes_run --seed 21 --time-limit 760 --niches 20 \
    --by-slab --sigma0 0.04 --out experiments/results/cmaes_slab

# Structure-level discovery
python -m experiments.structure_search --seed 51 --time-limit 600 --niches 15 \
    --out experiments/results/structure2

# Pool everything, select the HV-optimal 100, re-evaluate with the official evaluator
python -m experiments.assemble_best --select 100 --out experiments/results/final

# Regenerate all nine report figures
python -m utils.report_visualizations --all
```

Results are written to `experiments/results/<name>/` as CSV: per-run archives,
per-evaluation histories and a `*_summary.csv` with budgets, runtimes and metrics.

**Verifying a submission with the official evaluator** — `assemble_best` re-evaluates the
selected 100 through `udp.fitness` and reports invalid/infeasible counts, maximum drift,
and agreement with `combine_scores`.

---

## Tests and validation

```bash
python -m unittest $(ls tests/test_*.py | sed 's#tests/##;s#\.py$##;s#^#tests.#')
```

The suite covers **20 test modules**. The most recent full run recorded **704 tests
passing**. Notable correctness tests:

- `tests/test_rover_f1.py` — branch-and-bound against **exhaustive enumeration** on 200+
  randomized instances, and predicted `f₁` against `udp.fitness` on rover sets the model
  never saw.
- `tests/test_front_selection.py` — Hypervolume selection DP against **exhaustive subset
  search** on 150 instances.
- `tests/test_eta_curve.py` — cached-geometry evaluation against the official evaluator
  across four decades of `η`; `c₂` invariance under `η`.
- `tests/test_switch_combinations.py` — all four switch combinations against the real
  problem geometry, with exact evaluator-call accounting.
- `validation/test_evaluator.py` — evaluator sanity check.

Feasibility and validity are checked by re-evaluating final candidates through the
official evaluator and asserting `c₁ ≤ 0`, `c₂ ≤ 0`, finite objectives and zero drift.

---

## Technologies

| Technology | Role |
|---|---|
| Python 3.11 | Implementation language |
| NumPy | Vectorised geometry, cost models, CMA-ES linear algebra |
| SciPy | Sparse Dijkstra (`scipy.sparse.csgraph`), paired statistics |
| NetworkX | Graph construction inside the official evaluator |
| pykep | Orbital constants and propagation support |
| pygmo | Official Hypervolume computation in `combine_scores` |
| sgp4 | Satellite propagation over the epoch grid |
| matplotlib | All figures (300 dpi, colour-vision-safe palette) |
| unittest | Test suite |

---

## Acknowledgements

This project addresses the **ESA SpOC 2 "Quantum Communications Constellations"**
challenge, published by the Advanced Concepts Team of the European Space Agency. The
evaluator and rover dataset are supplied by the challenge and are used **unmodified**.

### References

1. K. Deb, A. Pratap, S. Agarwal, T. Meyarivan — *A fast and elitist multiobjective
   genetic algorithm: NSGA-II*, IEEE Trans. Evol. Comput. 6(2), 2002.
2. K. Deb, R. B. Agrawal — *Simulated binary crossover for continuous search space*,
   Complex Systems 9, 1995.
3. N. Hansen, A. Ostermeier — *Completely derandomized self-adaptation in evolution
   strategies*, Evolutionary Computation 9(2), 2001.
4. A. Auger, N. Hansen — *A restart CMA evolution strategy with increasing population
   size*, IEEE CEC, 2005.
5. E. W. Dijkstra — *A note on two problems in connexion with graphs*, Numerische
   Mathematik 1, 1959.
6. M. Okabe, K. Ito — *Color universal design*, 2008 (palette used for all figures).

---

*Author: Finesë Maxhuni · University of Prishtina "Hasan Prishtina", Faculty of
Electrical and Computer Engineering · Design and Analysis of Algorithms · December 2026*
