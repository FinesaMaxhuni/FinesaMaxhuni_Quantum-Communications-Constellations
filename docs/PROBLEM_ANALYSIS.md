# Problem Analysis — ESA SpOC2 "Quantum Communications Constellations"

This document describes the official evaluator (`evaluator/constellations_udp.py`,
unmodified) as verified by direct inspection of its source code and by running
`udp.pretty(udp.example())` in the `spoc2-constellations` environment. Nothing
in this document is assumed; every claim below is traceable to a specific
line or behavior in the evaluator file as shipped.

## 1. Chromosome

```
x = [a1,e1,i1,w1,eta1] + [a2,e2,i2,w2,eta2] + [S1,P1,F1] + [S2,P2,F2] + [r1,r2,r3,r4]
```

20 genes describing two independent Walker constellations relaying between
7 fixed motherships (real Earth TLEs, used as an orbital-dynamics proxy) and
4 selectable rovers on the surface of "New Mars".

## 2. Decision variables (verified against `get_bounds()`, lines 109-117)

`get_bounds()` is the authoritative source of truth. Note: the `example(verbose=True)`
docstring (lines 526-549) prints a *different* set of bounds for some of these
variables — see Section 7, this is a confirmed discrepancy in the official file.

| # | Name | Meaning | Type | Lower | Upper |
|---|------|---------|------|-------|-------|
| 1 | a1 | Walker-1 semi-major axis (Earth-radii units) | float | 1.06 | 1.8 |
| 2 | e1 | Walker-1 eccentricity | float | 0.0 | 0.02 |
| 3 | i1 | Walker-1 inclination (rad) | float | 0.0 | π |
| 4 | w1 | Walker-1 argument of perigee (rad) | float | 0.0 | 2π |
| 5 | eta1 | Walker-1 quality indicator | float | 1.0 | 1000.0 |
| 6 | a2 | Walker-2 semi-major axis | float | 2.0 | 3.5 |
| 7 | e2 | Walker-2 eccentricity | float | 0.0 | 0.1 |
| 8 | i2 | Walker-2 inclination (rad) | float | 0.0 | π |
| 9 | w2 | Walker-2 argument of perigee (rad) | float | 0.0 | 2π |
| 10 | eta2 | Walker-2 quality indicator | float | 1.0 | 1000.0 |
| 11 | S1 | Walker-1 satellites per plane | int | 4 | 10 |
| 12 | P1 | Walker-1 number of planes | int | 2 | 10 |
| 13 | F1 | Walker-1 phasing factor | int | 0 | 9 |
| 14 | S2 | Walker-2 satellites per plane | int | 4 | 10 |
| 15 | P2 | Walker-2 number of planes | int | 2 | 10 |
| 16 | F2 | Walker-2 phasing factor | int | 0 | 9 |
| 17 | r1 | Rover 1 index into `rovers.txt` | int | 0 | 99 |
| 18 | r2 | Rover 2 index into `rovers.txt` | int | 0 | 99 |
| 19 | r3 | Rover 3 index into `rovers.txt` | int | 0 | 99 |
| 20 | r4 | Rover 4 index into `rovers.txt` | int | 0 | 99 |

`get_nix()` returns `10` (the last 10 genes — S1,P1,F1,S2,P2,F2,r1-r4 — are
integers), consistent with pygmo's convention that integer variables occupy
the tail of the chromosome. Nothing in `get_bounds()` or `fitness()` prevents
`r1..r4` from repeating the same index; a duplicate simply shows up as an
automatic violation of constraint `c1` (Section 4) rather than a crash.

## 3. Objectives (`fitness()`, lines 426-499), both minimized

- **f1** — mean "QKD-weighted" shortest-path cost from every mothership to
  every rover, averaged over epochs 1 through 10 of the 11-epoch time grid
  (epoch 0 is only used to seed mothership positions and is not scored),
  normalized by dividing by `nf1 = 34`.
- **f2** — `eta1*S1*P1 + eta2*S2*P2` (quality-weighted total satellite
  count), normalized by dividing by `nf2 = 100000`.

## 4. Constraints (both inequality, pygmo convention: feasible when `g(x) <= 0`)

- **c1** — `get_rover_constraint()`: `3000 - min_pairwise_rover_distance_km`.
  The 4 selected rovers must be at least 3000 km apart (great-circle
  distance on the planet's surface).
- **c2** — `get_sat_constraint()`: `50 - min_satellite_pairwise_distance_km`
  (the minimum taken over all satellite/mothership/rover pairs across all
  epochs). All nodes must stay at least 50 km apart at all times
  (collision avoidance).

`fitness()` returns `[f1, f2, c1, c2]`. `get_nobj()` returns 2, `get_nic()`
returns 2. Feasibility is determined solely by `c1 <= 0 and c2 <= 0`; a
solution can have arbitrarily poor objective values and still be feasible.

## 5. Execution flow (`fitness()`)

1. `construct_walkers(x)` builds two `SatrecArray`s (SGP4-ready satellites)
   from the Walker-constellation genes.
2. The 4 rover indices are sliced from `x[-4:]`, looked up in
   `self.lambdas`/`self.phis` (loaded from `rovers.txt`), and propagated
   across the time grid as rotating-surface points (`construct_rover_pos`).
3. Walker-1, Walker-2, the 7 motherships, and the 4 rovers are concatenated
   into one position array per epoch (`construct_pos`).
4. For each of epochs 1-10: `build_graph()` builds a weighted graph (nodes =
   all satellites/motherships/rovers; edges = line-of-sight links weighted
   by the QKD-inspired metric in `qkd_metric()`), tracking the global
   minimum inter-node distance for that epoch. `average_shortest_path()`
   then sums Dijkstra shortest-path lengths from each of the 7 motherships
   to each of the 4 rovers (an unreachable pair is penalized with `1e4`).
5. f1 is the epoch-averaged, normalized total; f2 is computed directly from
   the chromosome genes (no propagation needed). c1 is evaluated once
   (static over epochs); c2 uses the epoch-wise global minimum distance.

## 6. Hypervolume aggregation (`combine_scores()`, lines 705-717)

This function is **not** part of `fitness()` — it is a separate,
population-level aggregator used for the competition leaderboard score. It
is not required to use pykep/sgp4 directly, only `pygmo`.

- Reference point: **`[1.2, 1.4]`** (in the same normalized `[f1, f2]`
  units `fitness()` returns).
- Points that do not Pareto-dominate the reference point are discarded
  (`pg.pareto_dominance(s[:2], ref_point)`).
- If no points remain, the score is `0.0`.
- Otherwise, the score is `-pygmo.hypervolume(filtered_points).compute(ref_point) * 10000`.
- Because of the leading minus sign, a **more negative** score indicates a
  **larger** dominated hypervolume, i.e. a better population. Lower
  (more negative) is better under this specific scoring convention.

## 7. Confirmed discrepancy: `get_bounds()` vs. `example()` docstring

The `example(verbose=True)` printout (lines 526-536) states different
bounds than `get_bounds()` (lines 109-117) actually enforces:

| Variable | `example()` docstring says | `get_bounds()` actually enforces |
|---|---|---|
| a1 lower bound | 1.05 | 1.06 |
| e1 upper bound | 0.1 | 0.02 |
| eta1 bounds | [0, 100] | [1.0, 1000.0] |
| eta2 bounds | [0, 100] | [1.0, 1000.0] |

`get_bounds()` is authoritative (it is what pygmo actually queries); the
printed help text in `example()` is simply stale/incorrect documentation
inside the official file. This was verified by direct comparison of both
code blocks, not inferred.

## 8. Confirmed inconsistency: rover coordinate convention

`fitness()` calls both of the following with the **same** arguments —
`lambda0 = self.lambdas[rovers_idx]` (dataset column 0, true latitude) and
`phi0 = self.phis[rovers_idx]` (dataset column 1, true longitude), see
lines 447-450 and 484:

- **`construct_rover_pos(lambda0, phi0)`** (lines 385-402) uses the
  standard geographic mapping:
  ```
  x = R*cos(lambda0)*cos(phi0 + w_p*t)
  y = R*cos(lambda0)*sin(phi0 + w_p*t)
  z = R*sin(lambda0)
  ```
  Here `z` depends only on `lambda0`, i.e. `lambda0` is correctly treated
  as **latitude** and `phi0` as **longitude** (the planetary-rotation term
  `w_p*t` is correctly added to the longitude component only).

- **`get_rover_constraint(lambda0, phi0)`** (lines 143-169) uses:
  ```
  x = sin(lambda0)*cos(phi0)
  y = cos(lambda0)*cos(phi0)
  z = sin(phi0)
  ```
  Here `z` depends only on `phi0` — the **opposite** role assignment from
  `construct_rover_pos`.

Both expressions are valid unit-vector embeddings in isolation (norm = 1 in
both cases), but they are *different, non-equivalent* mappings from
(latitude, longitude) to a point on the sphere. Algebraically,
`get_rover_constraint`'s formula is equivalent to `construct_rover_pos`'s
formula evaluated at the arguments swapped (lon, lat) instead of (lat, lon).

This was verified numerically (not just symbolically): for rovers #1
(`lambda0=0.329089`, `phi0=3.455813`) and #9 (`lambda0=0.514029`,
`phi0=5.356690`) from `rovers.txt`, the great-circle distance computed
under each convention differs by roughly 1,350 km (≈10,710 km under
`construct_rover_pos`'s convention vs. ≈12,058 km under
`get_rover_constraint`'s convention).

**Practical implication:** constraint `c1` (minimum 3000 km rover
separation) is checked against a different geometric embedding than the one
actually used to simulate rover positions in `fitness()`'s graph
construction. A rover pair that is truly close together on the planet could
register as satisfying the separation constraint, or vice versa. This is a
property of the official evaluator as shipped and has **not** been
corrected — `constellations_udp.py` has not been modified.
