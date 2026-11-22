# Phase 3 Audit — Random Search Analysis and Benchmark

This is the persisted record of the Phase 3 technical audit (previously
delivered only as a chat response) plus the Objective 4 leaderboard
update. All numerical results below were independently recomputed from
the existing CSV files using the project's real
`optimizer.archive`/`utils.metrics` modules — never a separately
reimplemented dominance or hypervolume calculation — and cross-checked
against `experiments/results/baseline_summary.csv` and the per-seed
archive/history CSVs. No source code, CSVs, plots, or the official
evaluator/dataset were modified to produce this audit.

## Verified Random Search Results

| Metric | Verified result | Source |
|---|---:|---|
| Combined points from 10 seeds | **141** | sum of the 10 `baseline_archive_seed{1..10}_*.csv` row counts, recomputed |
| Exact duplicate objective pairs removed | **0** | recomputed via `optimizer.archive.ParetoArchive` |
| Dominated solutions removed | **105** | recomputed (141 − 0 duplicates − 36 final) |
| Global Pareto archive size | **36** | matches `experiments/results/global_pareto_archive_seeds1-10.csv` exactly |
| Global Pareto-front Hypervolume | **0.553869** | `utils.metrics.hypervolume`, confirmed identical via a direct call to the evaluator's own `combine_scores` |
| Global official score | **-5538.688744** | `utils.metrics.official_hypervolume_score` / `combine_scores`, identical both ways |
| Mean per-seed Hypervolume | **0.533455** | recomputed from `baseline_summary.csv`, 10 main seeds (seed 1000 pilot excluded) |
| Sample standard deviation (per-seed HV) | **0.003387** | `ddof=1`, recomputed from the same 10 rows |

Additional checks performed, all passed: the global front is
**order-independent** (recomputed in seed-ascending, reversed, and a
fixed-seed-shuffled order — identical 36-point objective set every time);
every one of the 36 global entries is feasible and genuinely
non-dominated (re-verified pairwise, not assumed); every stored
`source_seed` value matches a per-seed archive that actually contains
that exact chromosome (0 mismatches); replaying each seed's full,
150-row history (in original order) through a fresh `ParetoArchive`
reproduces that seed's `baseline_summary.csv` hypervolume and archive
size exactly, for all 10 seeds (0 mismatches) — this also validates the
convergence-plot methodology end to end, not just its final value.

## Objective Status

### Objective 1 — Global Pareto Front Verification: **COMPLETE**

All 10 seeds represented; combined count (141) matches the sum of the 10
archive sizes exactly; all input points feasible; the global archive is
genuinely non-dominated (independently re-checked, not assumed from a
prior claim); no exact duplicate objective pairs remain; the global
archive's chromosome set and objective set both match a from-scratch
recomputation exactly; every `source_seed` is consistent with the
originating per-seed archive.

### Objective 2 — Removal of Dominated and Duplicate Solutions: **COMPLETE**

Exact counts: 141 combined, 0 duplicates, 105 dominated and removed, 36
remaining. The global front was confirmed **order-independent**
(ascending/reversed/shuffled processing orders all yield the identical
final objective set), and the stored global CSV is **reproducible**
from the original 10 archives (a fresh recomputation matches it exactly).
No inconsistencies found.

### Objective 3 — Random Search Results and Visualizations: **COMPLETE**

Mean/std figures above are reproduced exactly from `baseline_summary.csv`.
All 10 seeds' replayed-from-history hypervolume and archive size match
the summary CSV exactly. File timestamps confirm each plot was generated
from the data it claims to depict, not stale/mismatched inputs. The four
core Random Search performance figures (`images/pareto_fronts/`,
`images/convergence/`, `images/comparisons/*`) are now documented in
`docs/VISUALIZATIONS.md` (Section 7), including source CSVs, methodology,
axis/unit definitions, interpretation limitations, and suggested
captions for each. One residual limitation remains, noted there: these
four figures were produced by ad hoc session scripts, not a single
checked-in, re-runnable script (unlike the 11 problem-visualization
figures, which are produced by `utils/problem_visualizations.py`).

### Objective 4 — Official ESA Leaderboard Research and Top 3 Benchmark: **VISUALLY CONFIRMED FROM USER-PROVIDED SCREENSHOT**

**Evidence source**: a screenshot of the official ESA SpOC2 "Quantum
Communications Constellations" leaderboard, provided by the user and
reported as captured on **22 November 2026**. This audit did not
independently fetch or render the live leaderboard — the live page is a
JavaScript-rendered single-page application that this session's web
tools could not execute (confirmed by two direct, failed fetch attempts
in the prior audit round, which returned only the page's static shell
with no leaderboard data). The figures below come from the user-provided
screenshot, not from an independent browser-based verification, and are
recorded here as such.

**Leaderboard entries exactly as shown in the screenshot:**

| Rank | Username | Official score | Submission date |
|---|---|---:|---|
| 1 | anonymous3651 | -6466.645 | Sep 12, 2023 |
| 2 | anonymous4672 | -6451.437 | Oct 10, 2026 |
| 3 | anonymous8662 | -6444.772 | Jun 30, 2023 |
| 4 | anonymous2905 | -6382.697 | Jun 30, 2023 |

**Score convention**: the official score is `-Hypervolume * 10000` (the
same convention independently verified from the evaluator's
`combine_scores()` throughout this project) — **more negative scores
correspond to higher Hypervolume and better results**. Rank 1's
-6466.645 is the best (most negative) score shown; rank 4's -6382.697 is
the worst of the four shown.

**Comparison with our global Pareto front:**

| Quantity | Value |
|---|---:|
| Our global-front Hypervolume | 0.5538688744 |
| Our global-front official score | -5538.688744 |
| Third-place Hypervolume (rank 3, anonymous8662) | 0.6444772 |
| Third-place official score | -6444.772 |
| **Gap in official score** (third place minus ours) | **-906.083256** (third place is 906.083256 score-units more negative, i.e. better) |
| **Gap in Hypervolume** | **0.0906083256** (third place covers this much more of the reference-point-bounded objective space) |

**Important qualifications — preserved exactly as required:**

- Our 36-point global Pareto front is a **pooled research result** built
  by merging 10 independent 150-evaluation Random Search runs and
  filtering for global non-dominance (Objectives 1-2 above). **It is not
  an actual completed competition submission**, and this audit makes no
  claim that it has been, or is equivalent to, a submission scored by the
  official platform. See `docs/BENCHMARKING_PROTOCOL.md` Section 13 for
  the explicit distinction between mean per-run Hypervolume, pooled
  global-front Hypervolume, and final submission Hypervolume — our
  0.5538688744 figure is the **second** of these three, not the third.
- The original 2023 competition's submission deadline was **30 June
  2023**; entries received after that date do not count toward the
  original competition's awards, although the leaderboard portal remains
  open and continues to display later submissions (confirmed from the
  official `esa/SpOC2` GitHub README in the prior audit round). Comparing
  the screenshot's four submission dates against that cutoff: ranks 3
  and 4 (both dated exactly **Jun 30, 2023**) are consistent with having
  been received by the deadline; ranks 1 (**Sep 12, 2023**) and 2
  (**Oct 10, 2026**) were submitted after it, by about 2.5 months and
  over 3 years respectively. This means the **current top-of-leaderboard
  scores shown are not necessarily the same as the original 2023
  competition's awarded Top 3 for this specific challenge** — this audit
  does not know, and does not claim to know, which specific entries
  counted toward the original awards beyond what the dates themselves
  indicate.
- Separately, an earlier (unverified, search-snippet-based) pass of this
  audit reported named teams "fcmaes", "ML Actonauts", and "Team HRI" in
  a similar score range from a web search; those figures are **superseded
  by the screenshot values above** for this audit's record, and this
  audit does not assert that those named teams correspond to the
  screenshot's anonymized usernames (`anonymous3651` etc.) — no evidence
  links the two naming schemes together.

### Objective 5 — Fair Comparison Procedure: **COMPLETE**

`docs/BENCHMARKING_PROTOCOL.md` has been created, specifying: the
unmodified evaluator/bounds/representation, feasibility convention, the
150-evaluation-per-seed baseline budget, a minimum of 10 independent
seeds, the fixed `[1.2, 1.4]` reference point, the official score/positive-HV
conversion, the runtime measurement boundary, mandatory use of
`optimizer.archive.ParetoArchive` for both per-run and pooled-global
archives, CSV storage/reproducibility requirements, the history-replay
convergence-tracking method, a statistical-reporting policy (mean +
sample std, with an explicit, justified default to unpaired/independent
two-sample tests rather than assuming same-seed pairing is valid), a
≤100-decision-vector submission procedure (specified but not yet
exercised, since no archive has yet exceeded 100 entries), and the
three-way distinction between mean per-run, pooled global-front, and
final submission Hypervolume. This protocol has not yet been applied to
a second algorithm (no NSGA-II results exist yet), so its practical
enforceability against a real second data set remains unverified in
practice, even though it is now fully written down and internally
consistent with the existing evaluator and metrics implementation.

## Remaining Limitations (explicit, unresolved)

1. The four core Random Search performance figures have no single
   checked-in, re-runnable generator script (they were produced by
   session-only scratchpad scripts) — documented as a known gap in
   `docs/VISUALIZATIONS.md` Section 7, not fixed.
2. Objective 4's Top 3/4 scores rest on a user-provided screenshot
   transcription, not an independently rendered live page view by this
   audit — treat the leaderboard figures as visually confirmed secondhand
   evidence, not as independently fetched data.
3. This audit cannot determine with certainty which leaderboard entries
   counted toward the original 2023 competition awards versus merely
   appearing on the live leaderboard afterward, beyond what the four
   submission dates directly indicate.
4. The ≤100-decision-vector submission downselection procedure
   (`docs/BENCHMARKING_PROTOCOL.md` Section 12) is specified but has
   never been implemented or tested against real data, since no archive
   produced so far has exceeded 100 entries.
5. The benchmarking protocol has not yet been exercised against a second
   algorithm's results (NSGA-II does not exist yet) — its statistical
   comparison guidance (Section 11) is therefore unvalidated in practice.
