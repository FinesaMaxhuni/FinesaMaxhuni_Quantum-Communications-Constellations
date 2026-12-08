"""Content of docs/PROJECT_REPORT.docx. Run: python tools/report_content.py"""
from build_report_docx import (p, h1, h2, bullet, equation, figure, table,
                               page_break, toc, build)

# ====================== COVER ======================
p("UNIVERSITY OF PRISHTINA “HASAN PRISHTINA”", align="center", size=13, bold=True,
  space_before=1500, space_after=60)
p("Faculty of Electrical and Computer Engineering", align="center", size=12, space_after=1100)
p("Multi-Objective Optimization of a Quantum", align="center", size=19, bold=True, space_after=40)
p("Communications Satellite Constellation", align="center", size=19, bold=True, space_after=200)
p("ESA SpOC 2 – Quantum Communications Constellations", align="center", size=13,
  italic=True, space_after=1200)
p("Author:  Finesë Maxhuni", align="center", size=12, space_after=60)
p("Course:  Design and Analysis of Algorithms", align="center", size=12, space_after=60)
p("December 2026", align="center", size=12, space_after=700)
p("Final verified Hypervolume: 0.6353598   (official score −6353.60)",
  align="center", size=11, italic=True)
page_break()

p("Table of Contents", style="Heading1", space_after=160)
toc()
page_break()

# ====================== 1 ======================
h1("1. Introduction")
p("This report documents the design, implementation and experimental evaluation of a "
  "multi-objective optimizer for the European Space Agency SpOC 2 problem “Quantum "
  "Communications Constellations”. The task is to design two Walker satellite "
  "constellations and to select four ground rovers so that the communication cost "
  "between a set of motherships and those rovers is minimised at the same time as the "
  "cost of the orbital infrastructure.")
p("The work was carried out locally in Python. It began with a Random Search baseline "
  "and a from-scratch NSGA-II implementation, then progressed through a series of "
  "increasingly problem-specific mechanisms: an exact solver for the rover sub-problem, "
  "a mathematically exact surrogate of the official evaluator, a steady-state Pareto "
  "search, a bilevel geometry and phase optimizer, and a niche-based CMA-ES. Each stage "
  "was validated against the official evaluator before it was accepted.")
p("Two commitments shaped the methodology. First, the official evaluator, the dataset, "
  "the constraints and the reference point were never modified; every performance claim "
  "in this report was produced by the unmodified evaluator. Second, negative results are "
  "reported as prominently as positive ones. Several mechanisms that appeared promising "
  "did not improve the result, and Chapter 8 documents them in full.")
p("The final verified result is a Hypervolume of 0.6353598 over 100 distinct, feasible, "
  "mutually non-dominated solutions, reproduced exactly by the official scoring function.")

# ====================== 2 ======================
h1("2. Problem Description and System Architecture")
p("The system consists of two Walker satellite constellations orbiting a planet, a fixed "
  "set of seven motherships, and four rovers on the planet surface. Communication travels "
  "from a mothership, through the satellite network, to a rover. A design is judged by "
  "how cheaply that communication can be carried and by how much orbital infrastructure "
  "it requires.")

h2("2.1 Rovers and the planet surface")
p("One hundred candidate rover sites are supplied by the challenge dataset, each as a "
  "latitude and longitude pair, and exactly four must be selected. Figure 1 shows the "
  "candidate sites in geographic coordinates; Figure 2 shows the same sites on the planet "
  "surface, which makes the required separation between selected rovers easier to read.")
figure("images/rovers/rover_positions_latlon.png",
       "The 100 candidate rover sites in latitude and longitude. Exactly four of these "
       "must be selected by any solution.", 0.80)
figure("images/rovers/rover_positions_3d_sphere.png",
       "The same candidate sites on the planet surface. The spatial spread matters "
       "because any two selected rovers must remain at least 3000 km apart.", 0.60)

h2("2.2 Orbital configuration")
p("Each Walker constellation is described by a semi-major axis, eccentricity, inclination "
  "and argument of perigee, together with an integer structure giving the number of "
  "planes, the number of satellites per plane and a phasing parameter. Figure 3 shows a "
  "complete system for one example solution.")
figure("images/orbital_configuration/example_solution_3d_constellation.png",
       "A complete system: two Walker constellations, the motherships and the four "
       "selected rovers, for one example solution.", 0.64)

h2("2.3 Communication links and coverage")
p("A link between two nodes exists only when the geometry permits it. The evaluator tests "
  "a line-of-sight condition and a zenith-angle condition at each epoch, and a pair that "
  "satisfies neither is not connected at all. Figures 4 and 5 contrast an epoch in which "
  "a mothership-to-rover path exists with one in which it does not.")
figure("images/communication_links/communication_link_connected_example.png",
       "An epoch at which a communication path between a mothership and a rover exists "
       "through the satellite network.", 0.60)
figure("images/communication_links/communication_link_unavailable_example.png",
       "An epoch at which the same pair cannot be connected. Unreachable pairs are charged "
       "a fixed penalty by the evaluator, so coverage gaps are expensive.", 0.60)
p("Because the first objective is averaged over ten epochs spanning ten years, a design "
  "must hold coverage over time rather than at a single instant. Figure 6 shows the "
  "coverage achieved by an example solution, and Figure 7 the distribution of link "
  "distances on which the collision-avoidance constraint acts.")
figure("images/coverage/example_solution_coverage.png",
       "Coverage achieved by an example solution across the epoch grid.", 0.84)
figure("images/distance_analysis/example_solution_distance_analysis.png",
       "Distance analysis for an example solution. The minimum inter-node distance over "
       "all epochs determines the collision-avoidance constraint.", 0.84)

# ====================== 3 ======================
h1("3. Mathematical Formulation and Optimization Objectives")
h2("3.1 Decision vector")
p("A solution is a vector of twenty variables, ten continuous and ten integer.")
table(["Indices", "Meaning"],
      [["0–3", "Walker 1 orbital elements: a₁, e₁, i₁, ω₁"],
       ["4", "η₁, quality factor of Walker 1, range [1, 1000]"],
       ["5–8", "Walker 2 orbital elements: a₂, e₂, i₂, ω₂"],
       ["9", "η₂, quality factor of Walker 2, range [1, 1000]"],
       ["10–12", "Walker 1 structure: S₁, P₁, F₁"],
       ["13–15", "Walker 2 structure: S₂, P₂, F₂"],
       ["16–19", "Indices of the four selected rovers, range [0, 99]"]],
      "The twenty decision variables of the problem.", [2200, 7160])

h2("3.2 Objectives")
p("The first objective is the average shortest-path communication cost between every "
  "mothership and every rover, averaged over the epoch grid and normalised:")
equation("f1 = (1/34) · 1/(E−1) · Σ_ep [ 1/(|M|·|R|) · Σ_r Σ_m d_ep(m, r) ]")
p("Edge weights follow a QKD-inspired metric in which a link from node i to node j costs")
equation("w(i, j) = −log(η_j) + 2 · log(d_ij)    [ + a zenith term on rover links ]")
p("The second objective is the infrastructure cost, which depends only on the quality "
  "factors and the satellite counts N₁ = S₁·P₁ and N₂ = S₂·P₂:")
equation("f2 = ( η₁ · N₁ + η₂ · N₂ ) / 100000")
p("This separation is important for the methods described later: f2 depends on only six "
  "of the twenty variables, so the remaining fourteen can be changed without moving a "
  "solution along the f2 axis at all.")

h2("3.3 Constraints")
p("Both inequality constraints must hold for a solution to be feasible:")
equation("c1 = 3000 − min pairwise great-circle distance between selected rovers  ≤ 0")
equation("c2 = 50 − min distance between any two network nodes, over all epochs  ≤ 0")

h2("3.4 Scoring")
p("Solutions are scored by the Hypervolume of the non-dominated front with respect to the "
  "reference point r = (1.2, 1.4). Points that do not dominate the reference point are "
  "discarded. The official score is −HV × 10000, so a more negative score is better. For "
  "a front sorted by increasing f1 the Hypervolume decomposes exactly as")
equation("HV = Σ_i ( 1.2 − f1,i ) · ( f2,i−1 − f2,i ),   with f2,0 = 1.4")
p("This decomposition is used directly in Chapter 9 to identify which solutions carry the "
  "most Hypervolume and are therefore worth the most optimization effort.")

# ====================== 4 ======================
h1("4. Optimization Methodology")
p("The methodology separates search from verification. Search is performed on a surrogate "
  "that is mathematically exact, while every reported result was produced by the "
  "unmodified official evaluator. Surrogate evaluations and official evaluator calls are "
  "counted separately throughout this report and are never conflated.")

h2("4.1 Pareto archive and final selection")
p("All searches maintain a persistent Pareto archive of feasible, non-dominated solutions. "
  "Because a submission carries at most 100 solutions while the pooled archive grows to "
  "several thousand, the final 100 are chosen by an exact dynamic program that maximises "
  "Hypervolume rather than by a heuristic. That dynamic program was validated against "
  "exhaustive subset enumeration on 150 randomised instances.")

h2("4.2 Budget accounting")
p("Every experiment records the number of official evaluator calls, the number of "
  "surrogate evaluations and the wall-clock runtime. Comparisons between variants always "
  "use equal budgets, and paired seeds are used wherever a paired comparison is possible.")

# ====================== 5 ======================
h1("5. Implemented Algorithms and Technical Contributions")
h2("5.1 NSGA-II baseline")
p("A complete NSGA-II was implemented from scratch: fast non-dominated sorting, crowding "
  "distance, constraint-domination in the sense of Deb (2002), simulated binary crossover "
  "and polynomial mutation for the continuous genes, and uniform crossover with "
  "random-reset mutation for the integer genes. This implementation remains in the "
  "repository as an unmodified control against which later work is compared.")

h2("5.2 Exact optimization of the rover sub-problem")
p("The decisive observation of the project is that the rover contribution to f1 is "
  "additive. In the evaluator the shortest-path cost is accumulated over rovers by a "
  "plain summation, so for a fixed satellite configuration each rover contributes "
  "independently of the other three. The f1-optimal set of four mutually compatible "
  "rovers can therefore be found exactly rather than searched heuristically.")
p("The implementation runs one Dijkstra pass per mothership per epoch over the satellite "
  "subgraph, which does not depend on the rover choice, and then scores all 100 rover "
  "candidates against the resulting distance field. A branch-and-bound search with an "
  "admissible bound returns the exact minimum-cost compatible four-subset out of all "
  "3 921 225 possibilities in roughly ten milliseconds.")
p("This mechanism was the single largest contributor to the result. Applied to every "
  "archived configuration it improved 1154 of 1225 of them, as Figure 8 shows.")
figure("images/mechanisms/rover_polish_before_after.png",
       "Exact rover optimization applied to 1225 archived configurations. Left: f1 before "
       "against f1 after, where every point below the diagonal improved. Right: the "
       "distribution of improvements on a logarithmic scale. 1154 of 1225 improved, with a "
       "mean gain of +0.686142 among those that improved and a maximum of +87.906105. "
       "Source: polish_detail_20261208T150216.csv.", 0.95)
p("The very large maximum gain is not an anomaly. Configurations whose rover sets left "
  "some mothership-rover pairs unreachable incur the evaluator's fixed penalty, and "
  "repairing those pairs removes a large constant from f1.")

h2("5.3 An exact surrogate of the evaluator")
p("The same machinery yields a complete surrogate. For any candidate it returns f1 from "
  "the cost model, f2 from the genes alone, c1 from the rover geometry, which is satisfied "
  "by construction when the rover set is drawn from the compatibility matrix, and c2 from "
  "the minimum link distance. A complete candidate evaluation costs about 0.085 s against "
  "about 1.7 s for one official call.")
p("The surrogate is not an approximation. Figure 9 compares it with the official evaluator "
  "on archived solutions; the residuals lie at the level of floating-point rounding.")
figure("images/mechanisms/surrogate_exactness.png",
       "Surrogate against the official evaluator on 24 archived solutions, using 24 "
       "official evaluator calls. Left: predicted against official f1. Right: residuals, "
       "with a maximum absolute error of 4.44e−16, which is machine precision rather "
       "than approximation error.", 0.95)

h2("5.4 Cached geometry and the role of the quality factors")
p("The quality factors η₁ and η₂ do not move satellites, do not change which links exist "
  "and do not enter either constraint. They appear only as the additive term −log(η) on "
  "each edge. A geometry can therefore be built once and evaluated at many (η₁, η₂) "
  "pairs, turning one expensive evaluation into an entire curve of Pareto candidates. It "
  "also follows that η should be searched in logarithmic space, because that is the form "
  "in which the objective responds to it.")

h2("5.5 Phase structure of the semi-major axis")
p("The first objective is sampled at only ten epochs, one per year. A very small change in "
  "the semi-major axis leaves the orbit shape unchanged but alters the mean motion, so by "
  "epoch k every satellite has drifted along-track by approximately k times the drift per "
  "epoch. The fine choice of the semi-major axis is therefore a periodic variable with "
  "period 2π/S, while any mutation large enough to change the orbit crosses many periods.")
p("Measured on this project, one phase period corresponds to a change in the semi-major "
  "axis of 3.187e−05, whereas the smallest mutation step the search ever used was "
  "7.4e−04, that is 23.2 full periods. Figure 10 shows the consequence directly. It was "
  "produced with 720 surrogate evaluations and no official evaluator calls.")
figure("images/mechanisms/phase_sensitivity.png",
       "f1 against a change in semi-major axis at two scales. Left: within roughly one "
       "phase period the variation is resolvable structure. Right: across one mutation step "
       "of 23.2 periods the same function is not resolvable. The curve is not a clean "
       "sinusoid, since it carries fine structure below the period scale, so the supported "
       "finding is the contrast in resolvability between the two panels rather than strict "
       "periodicity.", 0.95)

h2("5.6 Search algorithms built on the surrogate")
p("Three searches were implemented on top of the surrogate. A steady-state Pareto search "
  "maintains a persistent archive and uses random-scale mutation, whole-constellation "
  "crossover and occasional random immigrants. A bilevel optimizer searches coarse "
  "geometry at the outer level while an inner solver resolves the along-track phase on a "
  "lattice. A niche-based CMA-ES, implemented directly because no CMA-ES package was "
  "available in the environment, fixes the six f2-determining genes so that f2 is constant "
  "within a niche; any f1 improvement found there is therefore a guaranteed Hypervolume "
  "gain.")

# ====================== 6 ======================
h1("6. Experimental Design and Evaluation Protocol")
p("Experiments follow a fixed protocol. Variants are compared at equal official evaluation "
  "budgets, with paired seeds where the design allows. Surrogate evaluations are recorded "
  "separately from official calls. Every reported Hypervolume is computed from points that "
  "the official evaluator itself scored, and the final submission is re-evaluated end to "
  "end before any figure is produced.")
p("Statistical claims use paired tests appropriate to the design. Where several "
  "comparisons are made simultaneously, p-values carry a Holm–Bonferroni correction. "
  "Effect sizes are reported as Cohen's dz for paired designs. Where a sample is too small "
  "for an inferential test to be meaningful, only the direction of the effect is claimed.")
table(["Validation check", "Result"],
      [["Solutions in the final submission", "100"],
       ["Distinct solutions", "100"],
       ["Invalid solutions", "0"],
       ["Infeasible solutions", "0"],
       ["Maximum re-evaluation drift", "0.000e+00"],
       ["Mutually non-dominated", "100 of 100"],
       ["Agreement with official combine_scores", "exact (−6353.60)"]],
      "Validation of the final 100-solution submission against the official evaluator.",
      [5400, 3960])

# ====================== 7 ======================
h1("7. Experimental Results and Analysis")
p("Table 3 and Figure 11 record the progression of the verified Hypervolume across eight "
  "successive assembly stages. Each stage pools every solution produced up to that point, "
  "selects the Hypervolume-optimal 100 by dynamic program, and re-evaluates them with the "
  "official evaluator.")
table(["Stage", "Mechanism introduced", "Verified HV"],
      [["1", "Exact rover optimization and steady-state search", "0.6345297"],
       ["2", "Cached-geometry quality-factor search", "0.6347236"],
       ["3", "Bilevel phase optimization", "0.6347236"],
       ["4", "Screened bilevel", "0.6347236"],
       ["5", "CMA-ES over fixed-f2 niches", "0.6348067"],
       ["6", "Slab-width targeting and IPOP restarts", "0.6351185"],
       ["7", "Cold and warm initialization study", "0.6352243"],
       ["8", "Structure-level discovery", "0.6353598"]],
      "Verified official Hypervolume after each assembly stage. Stages 3 and 4 produced no "
      "measurable gain; they are reported unchanged rather than omitted.",
      [900, 6000, 2460])
figure("images/results/hv_ladder.png",
       "Verified official Hypervolume of the 100-solution submission at each stage, rising "
       "from 0.6345297 to 0.6353598, a total gain of +0.0008301. The horizontal axis is "
       "truncated so that stage-to-stage differences remain visible, and the axis label "
       "states this explicitly.", 0.92)
p("Figure 12 gives the complementary view: the best scoring f1 found at each stage of the "
  "programme, improving from 0.749855 to 0.720405. The value of f1 alone does not "
  "determine the Hypervolume, since the area depends on the whole front and on its spread "
  "along f2, but a lower attainable f1 raises the ceiling available to every point on the "
  "front.")
figure("images/results/best_f1_trajectory.png",
       "Best scoring f1 achieved across ten experiment stages, falling from 0.749855 to "
       "0.720405. The plateau between the quality-factor search and the screened bilevel "
       "corresponds to the period in which search throughput increased but geometry quality "
       "did not.", 0.92)

# ====================== 8 ======================
h1("8. Ablation Studies and Failed Approaches")
p("Several mechanisms were implemented, tested and found not to improve the result. They "
  "are reported here because the negative evidence constrained the direction of later work "
  "at least as much as the positive evidence did.")
table(["Mechanism", "Evidence", "Outcome"],
      [["Local search",
        "Three independent experiments; worse than both controls (combined +0.030 against "
        "random +0.043)", "Not adopted"],
       ["Stratified f2 initialization",
        "Pilot A paired t p = 0.4537, confidence interval includes zero; lost both paired "
        "Pilot B seeds", "Not adopted"],
       ["Archive-gap targeting",
        "Raised high-f2 occupancy 4.6 times but mean HV 0.5633 against control 0.5636, "
        "p = 0.9692", "Not adopted"],
       ["Bilevel phase search, unscreened",
        "3012 outer candidates over three seeds; best f1 unchanged; no HV gain",
        "Superseded"],
       ["Quality-factor and size sweep at fixed f2",
        "Standalone fronts 0.482 and 0.580; never beat the incumbent front", "Not adopted"],
       ["Cold-start orbital search",
        "Lost all six paired niches, see Figure 13", "Not adopted"]],
      "Mechanisms that did not improve the verified result.", [2500, 4700, 2160])
p("The gap-targeting result deserves emphasis. The mechanism did exactly what it was "
  "designed to do, raising occupancy of the high-f2 region by a factor of 4.6, and it "
  "produced no Hypervolume benefit whatsoever. Occupancy of a region is not the same as "
  "quality within it.")
p("The cold-start study tested whether randomising the coarse orbital parameters could "
  "escape the geometry family the search had settled into. Under identical niches and "
  "identical budgets it was worse in every comparison, as Figure 13 shows.")
figure("images/mechanisms/cold_vs_warm.png",
       "Paired cold-start against warm-start across six niches at identical f2 and "
       "identical budget. Warm initialization reached a lower f1 in all six niches: a "
       "randomly initialised geometry begins too far behind to be recovered within the "
       "budget tested.", 0.88)

# ====================== 9 ======================
h1("9. Final Pareto Front and Solution Analysis")
p("Figure 14 presents the final submission. The shaded region is the area dominated by the "
  "front with respect to the official reference point, which is precisely the quantity "
  "being maximised.")
figure("images/results/final_pareto_front.png",
       "The final 100-solution Pareto front, verified with the official evaluator. "
       "Hypervolume 0.6353598 with respect to the reference point (1.2, 1.4), best f1 "
       "0.720405 and best f2 0.000318.", 0.84)

h2("9.1 Where the Hypervolume is concentrated")
p("Decomposing the pooled front by the f2 slab that each solution covers shows that the "
  "area is very unevenly distributed: the twenty widest slabs account for 70.4 per cent of "
  "the entire f2 span. This measurement motivated the slab-width targeting of stage 6, "
  "which concentrated optimization effort on those solutions and produced the largest "
  "single-stage gain of the programme.")
figure("images/results/slab_decomposition.png",
       "Hypervolume decomposition of the pooled front of 5174 points. Left: cumulative "
       "share of the f2 span against front points ordered by slab width, where twenty "
       "points cover 70.4 per cent. Right: achieved Hypervolume and remaining headroom by "
       "f2 band, headroom being the area that would be gained if f1 at that point matched "
       "the best f1 attained anywhere on the front.", 0.95)
p("The headroom shown in the right-hand panel totals 0.035630 against an achieved pooled "
  "Hypervolume of 0.635703. That headroom should be read as an upper bound rather than a "
  "target: most of it lies at very low f2, where the infrastructure budget forces the "
  "quality factors towards their lower bound and a low f1 is structurally unattainable.")

h2("9.2 Structural composition of the final set")
p("The final 100 solutions draw on 21 distinct integer structures. Figure 15 also contrasts "
  "the composition of the selected set with that of the pooled front from which it was "
  "drawn.")
figure("images/results/structural_diversity.png",
       "Left: the 21 distinct (S1, P1, S2, P2) structures present in the final 100 "
       "solutions. Right: the share held by the single most common structure, 84.9 per cent "
       "of the 5174-point pooled front against 54.0 per cent of the selected 100.", 0.95)
p("The pooled front is dominated by one structure, yet the Hypervolume-optimal selection of "
  "100 is markedly less concentrated. This follows from how Hypervolume is computed rather "
  "than from any diversity mechanism: area is gained by spreading points along the f2 axis, "
  "and different regions of that axis are best served by different satellite counts and "
  "therefore by different structures. It should not be read as evidence that structural "
  "diversity increased over the project as a whole, since the earliest submission already "
  "contained 25 structures.")

# ====================== 10 ======================
h1("10. Computational Complexity and Implementation")
table(["Operation", "Measured cost", "Note"],
      [["Official evaluator call", "about 1.7 s", "Unmodified ESA code"],
       ["Complete surrogate evaluation", "about 0.085 s", "Exact, about 20 times cheaper"],
       ["Surrogate with four rovers only", "about 0.018 s", "Used for inner ranking"],
       ["Exact rover branch and bound", "about 0.010 s", "Optimum over 3 921 225 subsets"],
       ["Cached-geometry quality-factor query", "about 0.014 s", "After one geometry build"],
       ["Inner phase solve, grid 6 with polish", "about 1.0 s", "About 45 evaluations"]],
      "Measured cost of the principal operations.", [4300, 2200, 2860])
p("The rover sub-problem is solved exactly with |M| × E Dijkstra passes plus candidate "
  "scoring linear in the number of nodes, followed by a branch and bound whose admissible "
  "bound prunes almost the entire four-subset space. Selecting 100 points from n front "
  "points is a dynamic program evaluated in vectorised quadratic form; a Convex Hull Trick "
  "would reduce this to linear time in n but was not required at the front sizes "
  "encountered.")
p("The project is implemented in Python 3.11 using NumPy, SciPy, NetworkX, pykep and pygmo, "
  "and is covered by a suite of 20 test modules. Correctness tests check the branch and "
  "bound against exhaustive enumeration, the Hypervolume dynamic program against exhaustive "
  "subset search, and the surrogate against the official evaluator on chromosomes it has "
  "never seen.")

# ====================== 11 ======================
h1("11. Limitations and Future Work")
bullet("The search converged repeatedly to a single geometry family. 84.9 per cent of the "
       "pooled front shares one integer structure, and the coarse orbital parameters of the "
       "best solutions occupy a narrow region of their legal ranges.")
bullet("Only 22 of the 3969 possible integer structures ever appeared in the pooled front. "
       "Structure-level search was introduced late and tested briefly; it found three new "
       "winning families at high f2 but could not be run to convergence.")
bullet("The bilevel phase optimizer is correct and validated but was never given a budget "
       "large enough to test its hypothesis properly. Its inner solver re-propagates the "
       "orbit at every lattice point, and a phase-map decomposition that avoids this is the "
       "prerequisite for a fair test.")
bullet("Cold-start orbital search failed at the budgets tried. Whether it fails in principle "
       "or merely needs far more time is not established by the present evidence.")
bullet("Statistical power is limited. Several comparisons rest on three seeds, which is "
       "enough to establish direction but not to support strong inferential claims.")

# ====================== 12 ======================
h1("12. Conclusions")
p("The project produced a verified Hypervolume of 0.6353598 over 100 distinct, feasible, "
  "mutually non-dominated solutions, confirmed by the unmodified official scoring function "
  "with zero re-evaluation drift.")
p("The most valuable outcome is not the number itself but the structure uncovered in the "
  "problem. Three properties of the evaluator proved exploitable, and each was confirmed "
  "against the official implementation to the level of floating-point rounding: the rover "
  "contribution to f1 is additive and therefore exactly solvable; the quality factors enter "
  "only as an additive term, so one geometry can serve an entire curve of candidates; and "
  "f2 depends on only six variables, so the remaining fourteen can be optimised at constant "
  "f2. Together these turned a problem that had been attacked with generic evolutionary "
  "search into one with a fast exact surrogate.")
p("The work also produced a clear record of what did not succeed. Local search, stratified "
  "initialization, gap targeting, the quality-factor sweep and cold-start orbital search "
  "were each implemented, measured and set aside on the evidence. Reporting them is part of "
  "the result, because they delimit where the remaining difficulty actually lies, which is "
  "in discovering new geometry families rather than in refining those already found.")

h1("References")
p("[1] European Space Agency, SpOC 2 – Quantum Communications Constellations: challenge "
  "description and official evaluator.", space_after=80)
p("[2] K. Deb, A. Pratap, S. Agarwal and T. Meyarivan, “A fast and elitist multiobjective "
  "genetic algorithm: NSGA-II”, IEEE Transactions on Evolutionary Computation, 6(2), 2002.",
  space_after=80)
p("[3] K. Deb and R. B. Agrawal, “Simulated binary crossover for continuous search space”, "
  "Complex Systems, 9, 1995.", space_after=80)
p("[4] N. Hansen and A. Ostermeier, “Completely derandomized self-adaptation in evolution "
  "strategies”, Evolutionary Computation, 9(2), 2001.", space_after=80)
p("[5] A. Auger and N. Hansen, “A restart CMA evolution strategy with increasing population "
  "size”, IEEE Congress on Evolutionary Computation, 2005.", space_after=80)
p("[6] E. W. Dijkstra, “A note on two problems in connexion with graphs”, Numerische "
  "Mathematik, 1, 1959.", space_after=80)
p("[7] M. Okabe and K. Ito, “Color universal design”, 2008: the colour-vision-safe palette "
  "used for every figure in this report.", space_after=80)

build()
