"""CMA-ES over the 8 coarse orbital parameters, inside a fixed f2 niche.

Why a niche
-----------
`f2 = (eta1*N1 + eta2*N2)/100000` depends only on genes 4, 9, 10, 11, 13, 14.
Hold those fixed and `f2` is a constant: the problem collapses to a pure
single-objective minimization of `f1`, which is exactly what CMA-ES is good
at, and **any `f1` improvement found is a guaranteed Hypervolume gain** -
the point keeps its slab and the slab gets taller.

The 8 free parameters are the orbital elements of the two walkers:
`a1, e1, i1, w1` and `a2, e2, i2, w2`. The integers `F1`, `F2` are
`f2`-neutral but discrete, so they stay at the niche's values.

The objective CMA-ES sees
-------------------------
`F(g) = min over phase of f1(g, phase)`, evaluated by the existing inner
phase solver. That objective is smooth in `a`, whereas raw `f1` is a
high-frequency phase lottery. The phase solve costs 16x a plain evaluation
(measured), so the existing cheap-screen idea is reused: evaluate plainly
first, and spend the phase solve only on candidates within `screen_margin`
of the best `f1` seen so far in this run.

CMA-ES is implemented here directly (the `cma` package is not installed and
installing one was out of scope). It is the standard formulation with
rank-mu and rank-one covariance updates, run in a normalized [0, 1] box and
mapped to the official bounds.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, List, Optional, Sequence, Tuple

import numpy as np

FREE = (0, 1, 2, 3, 5, 6, 7, 8)       # a, e, i, w for both walkers
N_FREE = len(FREE)


@dataclass
class CMAESState:
    """Standard CMA-ES state over an n-dimensional normalized box."""
    n: int
    mean: np.ndarray
    sigma: float
    lam: int = 0
    mu: int = 0
    weights: np.ndarray = field(default_factory=lambda: np.zeros(0))
    mueff: float = 0.0
    cc: float = 0.0
    cs: float = 0.0
    c1: float = 0.0
    cmu: float = 0.0
    damps: float = 0.0
    pc: np.ndarray = field(default_factory=lambda: np.zeros(0))
    ps: np.ndarray = field(default_factory=lambda: np.zeros(0))
    C: np.ndarray = field(default_factory=lambda: np.zeros((0, 0)))
    gen: int = 0

    def __post_init__(self) -> None:
        n = self.n
        if self.lam <= 0:
            self.lam = 4 + int(3 * math.log(n))
        self.mu = self.lam // 2
        w = np.log(self.mu + 0.5) - np.log(np.arange(1, self.mu + 1))
        self.weights = w / w.sum()
        self.mueff = 1.0 / np.sum(self.weights ** 2)
        self.cc = (4 + self.mueff / n) / (n + 4 + 2 * self.mueff / n)
        self.cs = (self.mueff + 2) / (n + self.mueff + 5)
        self.c1 = 2.0 / ((n + 1.3) ** 2 + self.mueff)
        self.cmu = min(1 - self.c1,
                       2 * (self.mueff - 2 + 1 / self.mueff) / ((n + 2) ** 2 + self.mueff))
        self.damps = 1 + 2 * max(0.0, math.sqrt((self.mueff - 1) / (n + 1)) - 1) + self.cs
        self.pc = np.zeros(n)
        self.ps = np.zeros(n)
        self.C = np.eye(n)

    def ask(self, rng: np.random.Generator) -> np.ndarray:
        d, B = np.linalg.eigh(self.C)
        d = np.sqrt(np.maximum(d, 1e-20))
        z = rng.standard_normal((self.lam, self.n))
        y = (B * d) @ z.T
        return self.mean[None, :] + self.sigma * y.T

    def tell(self, samples: np.ndarray, losses: Sequence[float]) -> None:
        n = self.n
        order = np.argsort(losses)
        sel = samples[order[:self.mu]]
        old = self.mean.copy()
        self.mean = self.weights @ sel
        y = (self.mean - old) / max(self.sigma, 1e-16)

        d, B = np.linalg.eigh(self.C)
        d = np.sqrt(np.maximum(d, 1e-20))
        Cinv = (B / d) @ B.T
        self.ps = (1 - self.cs) * self.ps + \
            math.sqrt(self.cs * (2 - self.cs) * self.mueff) * (Cinv @ y)
        self.gen += 1
        chiN = math.sqrt(n) * (1 - 1 / (4 * n) + 1 / (21 * n * n))
        hsig = (np.linalg.norm(self.ps)
                / math.sqrt(1 - (1 - self.cs) ** (2 * self.gen)) / chiN) < (1.4 + 2 / (n + 1))
        self.pc = (1 - self.cc) * self.pc + \
            (1.0 if hsig else 0.0) * math.sqrt(self.cc * (2 - self.cc) * self.mueff) * y

        ys = (sel - old) / max(self.sigma, 1e-16)
        rank_mu = (ys * self.weights[:, None]).T @ ys
        self.C = ((1 - self.c1 - self.cmu) * self.C
                  + self.c1 * (np.outer(self.pc, self.pc)
                               + (0.0 if hsig else self.cc * (2 - self.cc)) * self.C)
                  + self.cmu * rank_mu)
        self.C = (self.C + self.C.T) / 2.0
        self.sigma *= math.exp((self.cs / self.damps)
                               * (np.linalg.norm(self.ps) / chiN - 1))
        self.sigma = float(min(max(self.sigma, 1e-7), 0.5))


def to_box(z: np.ndarray) -> np.ndarray:
    """Reflect into [0,1]; keeps the search inside the official bounds."""
    y = np.abs(z) % 2.0
    return np.where(y > 1.0, 2.0 - y, y)


def make_chromosome(template: Sequence[float], u: np.ndarray, lb, ub) -> List[float]:
    x = list(template)
    for k, i in enumerate(FREE):
        x[i] = float(lb[i] + u[k] * (ub[i] - lb[i]))
    return x


def niche_cmaes(udp, template: Sequence[float], compatible: np.ndarray,
                rng: np.random.Generator, params, lb, ub, mu_const, radius,
                dt, budget_seconds: float, screen_margin: float,
                on_point: Callable[[list, float, float], None],
                counters: dict, sigma0: float = 0.22,
                restarts: bool = True) -> Tuple[float, Optional[list]]:
    """Run CMA-ES inside one fixed-`f2` niche. Returns (best f1, best x).

    With `restarts`, a run that stalls (step size collapsed, or no
    improvement for several generations) is restarted from the best point
    found so far with a larger step and a doubled population - the IPOP
    idea. A single CMA-ES run converges into whichever basin it started in,
    and these niche templates are already strong local optima, so without
    restarts the search mostly re-confirms the incumbent.
    """
    import time

    from optimizer.bilevel_phase import inner_phase_solve, plain_evaluate

    u0 = np.array([(float(template[i]) - lb[i]) / (ub[i] - lb[i]) for i in FREE])
    st = CMAESState(n=N_FREE, mean=np.clip(u0, 0.0, 1.0), sigma=sigma0)
    best_f1, best_x = float("inf"), None
    best_u = st.mean.copy()
    stall = 0
    n_restart = 0
    t0 = time.time()

    while time.time() - t0 < budget_seconds:
        cand = st.ask(rng)
        losses = []
        for row in cand:
            x = make_chromosome(template, to_box(row), lb, ub)
            scr = plain_evaluate(udp, x, compatible)
            counters["screened"] += 1
            if scr is None:
                losses.append(1e6)
                continue
            sx, sf1, sc2 = scr
            if sc2 <= 0.0 and sf1 < 1.2:
                on_point(sx, sf1, sc2)
            # spend the expensive phase solve only on a promising candidate
            if sf1 < best_f1 + screen_margin:
                got = inner_phase_solve(udp, sx, compatible, params, lb, ub,
                                        mu_const, radius, dt, counters)
                counters["phase"] += 1
                if got is not None:
                    px, pf1, pc2 = got
                    if pc2 <= 0.0 and pf1 < 1.2:
                        on_point(px, pf1, pc2)
                    if pf1 < best_f1:
                        best_f1, best_x = pf1, px
                    losses.append(pf1 if math.isfinite(pf1) else 1e6)
                    continue
            losses.append(sf1 if (sc2 <= 0.0 and math.isfinite(sf1)) else 1e6)
        improved_this_gen = min(losses) < best_f1 - 1e-12
        st.tell(cand, losses)
        stall = 0 if improved_this_gen else stall + 1
        if restarts and (st.sigma < 1e-5 or stall >= 8):
            n_restart += 1
            counters["restarts"] = counters.get("restarts", 0) + 1
            base = best_u if best_x is None else np.array(
                [(float(best_x[i]) - lb[i]) / (ub[i] - lb[i]) for i in FREE])
            jitter = rng.standard_normal(N_FREE) * 0.05
            st = CMAESState(n=N_FREE,
                            mean=np.clip(base + jitter, 0.0, 1.0),
                            sigma=min(sigma0 * (2.0 ** n_restart), 0.30),
                            lam=min(int((4 + int(3 * math.log(N_FREE)))
                                        * (2 ** n_restart)), 64))
            stall = 0
        elif st.sigma < 1e-6:
            break
    return best_f1, best_x
