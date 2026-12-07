# NSGA-II Results and Random Search Comparison

Experiment run 2026-12-07. Every number below comes from the committed
result CSVs and was recomputed for this document; nothing is estimated.
The official evaluator, the `[1.2, 1.4]` reference point and the
`-HV * 10000` score convention are unchanged throughout.

## 1. Experimental configuration

| Setting | Random Search | NSGA-II |
|---|---|---|
| Seeds | 1-10 | 1-10 |
| Evaluations per seed | 150 | 150 |
| Total evaluations | 1,500 | 1,500 |
| Population size | n/a | 30 |
| Offspring generations | n/a | 4 (`30 x (4+1) = 150`) |
| Crossover probability | n/a | 0.9 (continuous block) |
| SBX distribution index | n/a | 15 |
| Polynomial mutation index | n/a | 20 |
| Per-gene mutation probability | n/a | 0.1 continuous, 0.1 integer |
| Integer swap probability | n/a | 0.5 |
| Measured | 2026-11-22 | 2026-12-07 |

Budget parity was verified, not assumed: both algorithms made **exactly
150 evaluator calls per seed**, 1,500 each in total.

### A property of this comparison worth stating up front

Both algorithms build their first individuals with
`np.random.default_rng(seed)` and `random_chromosome`. NSGA-II's initial
population of 30 is therefore **byte-identical to Random Search's first 30
samples** for the same seed — verified at 30/30 matching chromosomes for
all ten seeds. The two runs share 30 of their 150 evaluations by
construction.

This is a common-random-numbers design for the initial phase, not a flaw:
it means the question being answered is precisely *"given the same first 30
random samples, is it better to draw 120 more random samples or to evolve
120 offspring?"*. It also means the per-seed results are **coupled**, which
is what justifies the paired analysis in Section 4 alongside the protocol's
default unpaired test.

## 2. Per-seed results

| Seed | Feasible / 150 | Archive | Hypervolume | min f1 | min f2 |
|---:|---:|---:|---:|---:|---:|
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

Zero invalid (non-finite) evaluations; all ten runs completed all four
generations.

## 3. Aggregate comparison

| Metric | Random Search | NSGA-II | Difference |
|---|---:|---:|---:|
| Mean Hypervolume | 0.533455 | **0.543133** | +0.009678 (+1.81%) |
| Sample std | 0.003387 | 0.010744 | 3.2x more variable |
| Best Hypervolume | 0.537148 | **0.558247** | +0.021099 |
| Worst Hypervolume | **0.528236** | 0.524951 | -0.003285 |
| Median Hypervolume | 0.534657 | **0.545319** | +0.010662 |
| Mean feasibility rate | 58.87% | **68.73%** | +9.87 pts |
| Feasibility std | 3.90 pts | 3.39 pts | — |
| Mean archive size | 14.10 | **18.50** | +4.40 |
| Best min f1 | 0.758170 | **0.749855** | -0.008315 |
| Best min f2 | 0.022669 | **0.007833** | -0.014836 |

NSGA-II achieved the higher Hypervolume in **8 of 10 seeds** (it lost on
seeds 7 and 9).

## 4. Statistical analysis

`docs/BENCHMARKING_PROTOCOL.md` Section 11 defaults to an unpaired test
"unless the RNG streams are deliberately coupled". Here they *are* coupled
by construction (Section 1), so both analyses are reported.

| Test | Statistic | p |
|---|---|---|
| Welch t (unpaired, protocol default) | t = +2.717 | 0.0204 |
| Mann-Whitney U (unpaired) | U = 75.0 | 0.0640 |
| Paired t (justified by the verified coupling) | t = +3.539 | **0.0063** |
| Wilcoxon signed-rank (paired) | W = 4.0 | **0.0137** |
| Welch t, feasibility rate | t = +6.037 | **0.000011** |

Effect sizes: Cohen's **d = +1.215** (pooled, between-group) and Cohen's
**dz = +1.119** (paired, the appropriate one for this design).

**Primary analysis.** The paired t-test is the primary analysis, because
the common-random-numbers coupling of Section 1 is verified and satisfies
`docs/BENCHMARKING_PROTOCOL.md` Section 11.1. The other three Hypervolume
tests are reported as sensitivity checks, so the conclusion cannot be an
artifact of that choice.

**Multiple comparisons.** Five p-values are reported. The four Hypervolume
tests are alternative analyses of one hypothesis rather than a family of
independent comparisons, so a family-wise correction across them is
conservative; it is reported anyway for completeness. Under
**Holm-Bonferroni** across all five (alpha = 0.05), four survive — feasibility
(p = 1.1e-5), paired t (p = 0.0063), Wilcoxon (p = 0.0137) and Welch t
(p = 0.0204) — and **Mann-Whitney (p = 0.0640) does not**. Under the far
stricter plain Bonferroni (threshold 0.01) only feasibility and the paired
t-test survive. The feasibility result is robust under every correction;
the Hypervolume result is significant under the primary analysis and
survives Holm, but not plain Bonferroni except via the paired test.

**What this supports.** The feasibility-rate improvement is large and
unambiguous (p ~ 1e-5): constraint-domination demonstrably steers the
population toward the feasible region. The Hypervolume improvement is
real but modest — significant under both paired tests and the unpaired
t-test, though the unpaired Mann-Whitney does not reach 0.05 with n = 10.

**What this does not support.** A claim that NSGA-II is decisively better
at this budget. The effect is +1.81% of mean Hypervolume, NSGA-II is
*more* variable than Random Search (std 0.0107 vs 0.0034) and lost outright
on two seeds. With ten seeds the confidence intervals are wide.

## 5. The three Hypervolume quantities

Reported separately, per `docs/BENCHMARKING_PROTOCOL.md` Section 13.

| Quantity | Random Search | NSGA-II | Combined |
|---|---:|---:|---:|
| **1. Mean per-run HV** | 0.533455 | 0.543133 | — |
| **2. Pooled global-front HV** | 0.5538688744 | **0.5726124943** | 0.5729242196 |
| Pooled official score | -5538.688744 | **-5726.124943** | -5729.242196 |
| Pooled front size | 36 | 35 | 43 |
| **3. Submission HV** | not produced | not produced | not produced |

Pooling detail, recomputed with the project's own `ParetoArchive`:

- NSGA-II: 185 pooled points -> 0 exact duplicates -> 150 dominated
  removed -> **35** non-dominated. Each per-seed archive was independently
  verified feasible and internally non-dominated before pooling.
- Combined (both algorithms, 3,000 evaluations): 326 pooled points -> 10
  duplicate objective pairs -> **43** non-dominated. Exact attribution:
  **31** appear only in NSGA-II's pool, **11** only in Random Search's,
  and **1** appears in both — a chromosome from the shared initial draws
  of Section 1 that survived into both archives. The stored
  `combined_global_pareto_rs_nsga2.csv` assigns every row a single
  `source_algorithm`, attributing that shared point to Random Search, so
  its split reads 12 / 31.

**No submission has been made.** Quantity 3 is listed only to keep the
distinction visible.

## 6. Leaderboard context

The leaderboard figures come from a user-provided screenshot
(`docs/PHASE3_AUDIT.md`, Objective 4) and were never independently
fetched — treat them as secondhand evidence.

| | Hypervolume | Gap to 3rd place |
|---|---:|---:|
| Random Search pooled front | 0.5538688744 | 0.0906083256 |
| **NSGA-II pooled front** | **0.5726124943** | **0.0718647057** |
| Combined pooled front | 0.5729242196 | 0.0715529804 |
| 3rd place (screenshot) | 0.6444772 | — |

NSGA-II closes about 21% of the Random Search gap to third place, reaching
**88.85%** of that Hypervolume (Random Search reached 85.94%).

### The binding constraint is f1

**This subsection reports a derived upper bound, not a measured or
predicted Hypervolume.** It must not be confused with the measured pooled
value of 0.5726124943 in Section 5. The four quantities are distinct:

| | Quantity | Value | Kind |
|---|---|---:|---|
| (a) | NSGA-II mean per-run HV | 0.5431328840 | **measured** |
| (b) | NSGA-II pooled global-front HV | 0.5726124943 | **measured** |
| (c) | Combined RS + NSGA-II front HV | 0.5729242196 | **measured** |
| (d) | HV ceiling at the best f1 found | 0.6302035887 | **derived bound** |

Quantity (d) is computed exactly as follows. Hypervolume is the area
dominated by the front inside the reference box `[0, 1.2] x [0, 1.4]`.
Every feasible solution found so far has `f1 >= 0.7498545795`, so no point
can contribute any area to the left of that line. The largest region any
set of such points could possibly dominate is the full rectangle
`[f1*, 1.2] x [0, 1.4]`:

```
(1.2 - 0.7498545795) x 1.4 = 0.6302035887
```

attained only in the limit of a single point at `(f1*, 0)`. This was
checked empirically as well as analytically: setting every pooled NSGA-II
front point's f2 to exactly 0 and rescoring through the official
`combine_scores` yields 0.6302035887, matching the formula to within 1e-9.

So (d) is what the current search would reach **if f2 optimisation were
perfect and free**; the gap between (b) and (d) — 0.0575910944 — is the
headroom still available without ever improving f1. Because f2 is already
near-saturated (best 0.0078 out of a 1.4 range), most of that headroom is
not realistically recoverable.

Because the reference point is `[1.2, 1.4]`, the ceiling reachable while
the best known f1 stays at `f1*` is `(1.2 - f1*) x 1.4`:

| | Best f1 found | HV ceiling even with f2 = 0 everywhere |
|---|---:|---:|
| Random Search | 0.758170 | 0.618562 |
| NSGA-II | 0.749855 | 0.630204 |
| Required to tie 3rd place | **<= 0.739659** | 0.644477 |

NSGA-II pushed the best-known f1 below Random Search's best for the first
time, raising the ceiling from 0.6186 to 0.6302 — but **both remain below
third place**. No amount of f2 refinement can reach the podium: f1 must
drop by at least a further 1.4% below the best value found in 3,100
evaluations. f2 is already near-saturated (best 0.0078 out of a 1.4 range).

## 7. Runtime — reported, not claimed

| | Mean | Std | Range |
|---|---:|---:|---|
| Random Search (2026-11-22) | 150.2 s | 6.3 s | 134.6-156.6 s |
| NSGA-II (2026-12-07) | 697.7 s | 865.5 s | 137.3-2715.1 s |

**These are not comparable as an algorithmic result.** The NSGA-II batch
alone varies **19.8x** across an identical workload measured on a single
day, so wall clock here reflects machine load, not algorithm cost. The
full test suite showed the same effect (883 s today versus 263 s for
comparable work earlier).

A plausible alternative explanation — that NSGA-II evolves denser, more
expensive constellations — was **tested against the data and rejected**:
mean satellites per evaluated chromosome was 77.8 for NSGA-II versus 83.2
for Random Search. NSGA-II evaluated slightly *smaller* constellations.

The valid cost metric is the evaluation count, which is identical by
design: 150 per seed for both. NSGA-II's own overhead (sorting, selection,
operators) is microseconds against a ~1 s evaluator call.

## 8. Figures

All generated by `utils/comparison_visualizations.py`
(`python -m utils.comparison_visualizations`) exclusively from the result
CSVs — never from recomputed or adjusted values. Palette validated for
colour-vision deficiency (worst adjacent pair ΔE 26.6 protan / 35.2
normal).

| Figure | Source data | Method |
|---|---|---|
| `images/comparison/pareto_fronts_rs_vs_nsga2.png` | the 20 per-seed archive CSVs | Each algorithm's 10 archives pooled through one fresh `ParetoArchive`; drawn as step functions (an attainment front is a step function). Framed on the scoring region: 3 points with `f1 >= 1.2` are discarded by the official scorer and are noted on the figure. |
| `images/comparison/hypervolume_convergence_rs_vs_nsga2.png` | the 20 per-evaluation history CSVs | Protocol Section 10 replay: each run's history fed in original order through a fresh archive, recording official Hypervolume after every evaluation; mean of 10 seeds with a ±1 sample-std band clipped at 0. Two panels: full run, and a zoom on evaluations 31-150. |
| `images/comparison/hypervolume_across_seeds_rs_vs_nsga2.png` | both summary CSVs | Dumbbell paired by seed, reflecting the coupled design of Section 1. |
| `images/comparison/feasibility_rate_rs_vs_nsga2.png` | both summary CSVs | `n_feasible / n_evaluations` per seed, with per-algorithm means. |
| `images/comparison/runtime_rs_vs_nsga2.png` | both summary CSVs | Per-seed loop wall clock, markers only (seeds are unordered categories), carrying the Section 7 caveat in-figure. |

The convergence zoom shows the two algorithms tracking each other until
roughly evaluation 110, after which NSGA-II separates — consistent with a
GA that has only just begun to pay off when the budget ends.

## 9. Limitations

1. **150 evaluations is a very small budget for a GA.** NSGA-II completes
   only 4 generations; the convergence figure shows the advantage emerging
   near the very end of the budget. This result should not be read as the
   algorithm's ceiling.
2. **Ten seeds give wide confidence intervals**, and NSGA-II's higher
   variance means seed choice matters more than for Random Search.
3. **The runs share 30 of 150 evaluations** by construction, which makes
   the paired analysis appropriate but means the two samples are not
   independent in the sense the protocol's default test assumes. This is
   now recorded in `docs/BENCHMARKING_PROTOCOL.md` Section 11.1, which
   also requires the coupling to be re-verified for any future algorithm
   rather than assumed.
4. **Runtime is not comparable** across the two measurement dates.
5. **Leaderboard figures are screenshot-derived**, not independently
   verified.
6. **Parameters were not tuned.** Population size, generation count and all
   operator parameters are the design document's initial values; no
   sensitivity study has been run.
7. **No submission artifact has been produced**, and protocol Section 12's
   downselection procedure remains untested.

## 10. What this justifies doing next

The evidence points at one lever far more strongly than the others: the
evaluation budget. NSGA-II's advantage appears only in the last ~40
evaluations of a 150-evaluation run, its feasibility handling is clearly
working, and the f1 ceiling analysis shows the podium is unreachable
without finding materially better f1 values than 3,100 evaluations have
produced. A substantially larger budget — with parallel evaluation to make
it affordable — is the change most likely to matter, ahead of operator
ablations or parameter tuning.
