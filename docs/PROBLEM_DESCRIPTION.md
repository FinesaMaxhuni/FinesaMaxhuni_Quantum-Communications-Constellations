# ESA SpOC 2 — Quantum Communications Constellations: Problem Description

This document describes the optimization problem itself: the system being designed, the
quantities being minimised, the constraints that must hold, and how a submission is
scored. It describes the **problem**, not this project's solution — the methods,
experiments and results are in `PROJECT_REPORT.docx`.

Everything below was taken from the official evaluator supplied with the challenge
(`evaluator/constellations_udp.py`) and from the dataset in
`data/spoc2/constellations/rovers.txt`. Neither file has been modified.

---

## 1. Background and context

SpOC (Space Optimisation Competition) is run by the Advanced Concepts Team of the
European Space Agency. The second edition posed "Quantum Communications
Constellations": design an orbital communications infrastructure that can distribute
quantum keys between orbiting motherships and rovers on a planet surface.

The design problem is genuinely two-sided. A dense constellation of high-quality
satellites gives short, cheap communication hops but is expensive to build. A sparse
constellation of poor satellites is cheap but forces long, lossy paths. Neither extreme
is correct, so the task is not to find one solution but to produce a **set** of
solutions that trades the two costs off against each other as well as possible.

---

## 2. The system

The system has four kinds of component.

**Two Walker constellations.** A Walker constellation is a regular arrangement of
satellites defined by a shared orbit shape plus a structure: a number of orbital planes,
a number of satellites per plane, and a phasing parameter that offsets satellites
between adjacent planes. The design carries two independent constellations, each with
its own orbit and its own structure.

**Seven motherships.** These are fixed by the problem. Their positions over the epoch
grid are supplied by the evaluator and cannot be changed. They are the sources of
communication.

**One hundred candidate rovers, of which four are chosen.** The dataset gives 100
candidate surface sites as latitude/longitude pairs. A solution selects exactly four.
These are the destinations of communication.

![Candidate rover sites in latitude and longitude](../images/rovers/rover_positions_latlon.png)

*The 100 candidate rover sites. A solution picks four of them; the choice is a discrete
combinatorial decision embedded inside an otherwise continuous design problem.*

![Candidate rover sites on the planet surface](../images/rovers/rover_positions_3d_sphere.png)

*The same sites on the surface. The spatial spread matters because the chosen four must
be mutually separated by at least 3000 km.*

**A communication graph.** At each epoch the satellites, motherships and rovers form the
nodes of a weighted graph. The edges are the links that geometry permits at that instant.

![A full constellation with motherships and rovers](../images/orbital_configuration/example_solution_3d_constellation.png)

*A complete system for one example solution: the two Walker constellations, the
motherships and the four selected rovers.*

---

## 3. Communication links and coverage

A link between two nodes exists only if the geometry allows it. The evaluator admits an
edge when **either** the line of sight between the two nodes clears the planet by a
margin, **or** the zenith angle condition is satisfied. A pair that satisfies neither is
not connected at all at that epoch.

Rover links carry an extra penalty term that grows as the link approaches the horizon,
and a rover link whose zenith cosine falls below a threshold is given weight zero — which
the evaluator's graph construction treats as *no edge*, not as a free edge.

![An epoch with a working communication path](../images/communication_links/communication_link_connected_example.png)

*An epoch at which a mothership can reach a rover through the satellite network.*

![An epoch with no available path](../images/communication_links/communication_link_unavailable_example.png)

*An epoch at which the same pair cannot be connected. Unreachable pairs are charged a
fixed penalty of 1e4 by the evaluator, so coverage gaps are extremely expensive.*

Coverage is evaluated at **10 epochs spaced one year apart** (the grid holds 11 epochs;
the first is not counted). A design must therefore hold up over a decade of orbital
evolution, not merely at one instant.

![Coverage achieved by an example solution](../images/coverage/example_solution_coverage.png)

*Coverage of an example solution across the epoch grid.*

![Distance analysis for an example solution](../images/distance_analysis/example_solution_distance_analysis.png)

*Link distances for an example solution. The minimum inter-node distance over all epochs
is what the collision-avoidance constraint acts on.*

---

## 4. Decision vector

A solution is 20 variables — 10 continuous followed by 10 integer.

| Index | Symbol | Meaning | Range |
|---|---|---|---|
| 0 | `a₁` | Walker 1 semi-major axis | [1.06, 1.80] planet radii |
| 1 | `e₁` | Walker 1 eccentricity | [0.0, 0.02] |
| 2 | `i₁` | Walker 1 inclination | [0, π] |
| 3 | `ω₁` | Walker 1 argument of perigee | [0, 2π] |
| 4 | `η₁` | Walker 1 quality factor | [1, 1000] |
| 5 | `a₂` | Walker 2 semi-major axis | [2.0, 3.5] planet radii |
| 6 | `e₂` | Walker 2 eccentricity | [0.0, 0.1] |
| 7 | `i₂` | Walker 2 inclination | [0, π] |
| 8 | `ω₂` | Walker 2 argument of perigee | [0, 2π] |
| 9 | `η₂` | Walker 2 quality factor | [1, 1000] |
| 10–12 | `S₁, P₁, F₁` | Walker 1 planes, satellites per plane, phasing | [4,10], [2,10], [0,9] |
| 13–15 | `S₂, P₂, F₂` | Walker 2 planes, satellites per plane, phasing | [4,10], [2,10], [0,9] |
| 16–19 | `r₀…r₃` | Indices of the four selected rovers | [0, 99] |

The satellite counts follow as `N₁ = S₁·P₁` and `N₂ = S₂·P₂`, so the total constellation
size ranges from 16 to 200 satellites.

---

## 5. Objectives

Both objectives are **minimised**.

### 5.1 `f₁` — average communication cost

`f₁` is the average shortest-path cost from every mothership to every rover, averaged
over the epoch grid and normalised by 34:

```
f₁ = (1/34) · 1/(E−1) · Σ_ep [ 1/(|M|·|R|) · Σ_r Σ_m  d_ep(m, r) ]
```

where `E − 1 = 10` epochs, `|M| = 7` motherships and `|R| = 4` rovers. Each `d_ep(m, r)`
is a Dijkstra shortest path through the graph at that epoch, or the fixed penalty `1e4`
if no path exists.

Edge weights follow a QKD-inspired metric. A link from node `i` to node `j` costs

```
w(i, j) = −log(η_j) + 2·log(d_ij)        [ + a zenith term if the link touches a rover ]
```

Two consequences are worth stating explicitly, because they shape the problem:

- The quality factor enters **additively through its logarithm**, and it is taken from
  the *destination* satellite. A higher `η` makes every hop cheaper.
- Because the weight is a sum over hops, a longer chain of short hops can be cheaper
  than a short chain of long ones — the trade-off depends on `η`.
- A negative weight would make shortest paths ill-defined, so the evaluator clamps any
  negative edge weight to `1e3`.

### 5.2 `f₂` — infrastructure cost

```
f₂ = ( η₁·N₁ + η₂·N₂ ) / 100000
```

`f₂` depends on only six of the twenty variables: `η₁, η₂, S₁, P₁, S₂, P₂`. The orbital
elements and the rover choice do not affect it at all.

---

## 6. Constraints

A solution is feasible only when **both** inequalities hold:

| Constraint | Definition | Meaning |
|---|---|---|
| `c₁ ≤ 0` | `c₁ = 3000 − min pairwise great-circle distance between the 4 chosen rovers` | Selected rovers must be at least 3000 km apart, ensuring surface coverage |
| `c₂ ≤ 0` | `c₂ = 50 − min distance between any two network nodes, over all epochs` | No two nodes may approach within 50 km, avoiding collisions |

`c₁` depends only on the four rover indices. `c₂` depends on the full geometry over all
epochs, including the rover positions.

---

## 7. Scoring and the official evaluator

The evaluator exposes the problem through `udp.fitness(x)`, which returns
`[f₁, f₂, c₁, c₂]` for a single decision vector. A submission is a **set** of solutions,
scored by `combine_scores`:

```python
ref_point = np.array([1.2, 1.4])
filtered  = [s[:2] for s in points if pg.pareto_dominance(s[:2], ref_point)]
return -pg.hypervolume(filtered).compute(ref_point) * 10000
```

Three properties of this scoring matter:

1. **The reference point is `(1.2, 1.4)`.** Any solution that does not strictly dominate
   it — `f₁ ≥ 1.2` or `f₂ ≥ 1.4` — is silently discarded and contributes nothing, no
   matter how good its other objective is.
2. **The score is `−HV × 10000`**, so a *more negative* score is better.
3. For a front sorted by increasing `f₁`, the Hypervolume decomposes exactly as

   ```
   HV = Σ_i ( 1.2 − f₁,i ) · ( f₂,i−1 − f₂,i ),   with f₂,0 = 1.4
   ```

   Each solution contributes the area of one slab. This identity makes it possible to
   say precisely how much a given solution is worth, and it bounds the achievable
   Hypervolume by `HV ≤ (1.2 − f₁min)·(1.4 − f₂min)`.

A competition submission carries at most **100 solutions**, so when an archive holds more
than that, a subset must be selected — and the selection itself affects the score.

---

## 8. Why the problem is hard

- **Mixed-integer and multi-objective.** Ten continuous variables interact with ten
  integer ones, and the goal is a well-spread front rather than a single optimum.
- **Expensive evaluation.** One call to `udp.fitness` costs roughly 1.7 seconds, since
  it propagates both constellations with SGP4 and runs Dijkstra over the network at
  every epoch.
- **A discrete sub-problem inside a continuous one.** Choosing 4 rovers from 100 is a
  combinatorial choice with 3,921,225 possibilities, nested inside a continuous orbital
  design problem.
- **Constraints that bind in different places.** `c₁` depends only on the rover choice,
  while `c₂` depends on the entire time-varying geometry.
- **A hard discard rule.** The reference point means effort spent outside the scoring
  box is wasted entirely.
- **Sensitivity at very fine scales.** Because `f₁` is sampled at only 10 yearly epochs,
  the along-track phase of a constellation is a meaningful design variable, and it
  changes on a scale of the semi-major axis far finer than a typical search step.

---

## 9. References

- European Space Agency, Advanced Concepts Team — *SpOC 2: Quantum Communications
  Constellations*, challenge description and official evaluator.
- Official evaluator as supplied: `evaluator/constellations_udp.py` (unmodified).
- Rover dataset as supplied: `data/spoc2/constellations/rovers.txt` (unmodified,
  100 sites).
