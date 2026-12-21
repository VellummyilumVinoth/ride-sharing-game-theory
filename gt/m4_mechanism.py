"""Module 4: Bayesian games, mechanism design and central control.

Owner: Karunarathna W. K.

The platform buys rides from N drivers. Driver i's cost of doing the trip, θᵢ (Rs per trip), is private:
nature draws θᵢ ~ F independently, each driver sees only its own θᵢ, then all drivers bid at once.

1. First-price reverse auction (lowest bid wins and is paid its bid): symmetric Bayesian Nash equilibrium
   b(θ) = θ + ∫_θ^θmax (1 − F(x))^(N−1) dx / (1 − F(θ))^(N−1), simulated over Monte Carlo type draws.
2. VCG for k identical rides (unit-supply drivers) with Clarke pivot payments. k = 1 is the second-price
   (Vickrey) auction. Truthful reporting is a dominant strategy and utility is never negative.
3. Pigouvian tolls τₑ = xₑ* t′ₑ(xₑ*) on the Module 1C road network make the selfish Wardrop flow equal the
   social optimum, so the Price of Anarchy becomes 1.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize
from scipy.stats import norm, truncnorm

from . import m1c_congestion as m1c

# ---------------------------------------------------------------- private types


@dataclass(frozen=True)
class TypeDist:
    """θ ~ Uniform[lo, hi] or Normal(mu, sd) truncated to [lo, hi] (Rs per trip)."""
    kind: str = "uniform"   # "uniform" or "normal"
    lo: float = 200.0
    hi: float = 500.0
    mu: float = 350.0
    sd: float = 60.0

    def _tn(self):
        a, b = (self.lo - self.mu) / self.sd, (self.hi - self.mu) / self.sd
        return truncnorm(a, b, loc=self.mu, scale=self.sd)

    def cdf(self, x):
        x = np.clip(np.asarray(x, dtype=float), self.lo, self.hi)
        if self.kind == "uniform":
            return (x - self.lo) / (self.hi - self.lo)
        return self._tn().cdf(x)

    def pdf(self, x):
        x = np.asarray(x, dtype=float)
        if self.kind == "uniform":
            return np.where((x >= self.lo) & (x <= self.hi), 1 / (self.hi - self.lo), 0.0)
        return self._tn().pdf(x)

    def sample(self, size, rng: np.random.Generator) -> np.ndarray:
        if self.kind == "uniform":
            return rng.uniform(self.lo, self.hi, size)
        return self._tn().rvs(size=size, random_state=rng)


# ---------------------------------------------------------------- 1. first-price BNE


def bne_bid(theta, n: int, dist: TypeDist, grid: int = 4001) -> np.ndarray:
    """Symmetric BNE of the first-price reverse auction with n drivers.

    b(θ) = θ + ∫_θ^θmax (1 − F(x))^(n−1) dx / (1 − F(θ))^(n−1). For Uniform[lo, hi]: θ + (hi − θ)/n.
    """
    theta = np.asarray(theta, dtype=float)
    xs = np.linspace(dist.lo, dist.hi, grid)
    S = (1 - dist.cdf(xs)) ** (n - 1)                      # P(all n−1 rivals cost more than x)
    seg = (S[1:] + S[:-1]) / 2 * np.diff(xs)
    tail = np.concatenate([np.cumsum(seg[::-1])[::-1], [0.0]])  # ∫_x^hi S
    with np.errstate(divide="ignore", invalid="ignore"):
        markup = np.where(S > 1e-12, tail / S, 0.0)
    # Near θmax the markup tends to 0; at the top grid points S underflows, so carry the last good value down.
    ok = S > 1e-12
    if not ok.all():
        last = np.flatnonzero(ok)[-1]
        markup[last + 1:] = np.linspace(markup[last], 0.0, len(xs) - last)[1:]
    return theta + np.interp(theta, xs, markup)


def forward_bne_bid(v, n: int, dist: TypeDist, grid: int = 4001) -> np.ndarray:
    """Lecture case (forward first-price auction, values v ~ F): b(v) = v − ∫_lo^v F(x)^(n−1) dx / F(v)^(n−1).

    With v ~ U[0, 1] and n = 2 this is b(v) = v / 2.
    """
    v = np.asarray(v, dtype=float)
    xs = np.linspace(dist.lo, dist.hi, grid)
    G = dist.cdf(xs) ** (n - 1)
    cum = np.concatenate([[0.0], np.cumsum((G[1:] + G[:-1]) / 2 * np.diff(xs))])
    with np.errstate(divide="ignore", invalid="ignore"):
        shade = np.where(G > 1e-12, cum / G, 0.0)
    return v - np.interp(v, xs, shade)


@dataclass
class AuctionSim:
    theta: np.ndarray        # draws × n private costs
    fpa_pay: np.ndarray      # platform payment per draw, first-price BNE
    spa_pay: np.ndarray      # platform payment per draw, second-price (truthful)
    win_cost: np.ndarray     # cost of the winning driver (lowest θ)
    fpa_efficient: float     # share of draws where the lowest-cost driver wins under first price


def simulate_auctions(n: int, dist: TypeDist, draws: int = 2000, seed: int = 4) -> AuctionSim:
    """Monte Carlo over type profiles θ ~ F^n: first-price BNE vs second-price truthful bidding."""
    rng = np.random.default_rng(seed)
    theta = dist.sample((draws, n), rng)
    bids = bne_bid(theta, n, dist)
    w_fpa = bids.argmin(axis=1)
    s = np.sort(theta, axis=1)
    rows = np.arange(draws)
    return AuctionSim(theta, bids[rows, w_fpa], s[:, 1], s[:, 0],
                      float(np.mean(w_fpa == theta.argmin(axis=1))))


def expected_utility_vs_bid(theta_i: float, bids: np.ndarray, n: int, dist: TypeDist,
                            draws: int = 20000, seed: int = 5) -> tuple[np.ndarray, np.ndarray]:
    """Uᵢ(b, s₋ᵢ(·) | θᵢ) for a grid of own bids while rivals play the BNE.

    Returns (Monte Carlo estimate, exact value). Exact: (b − θᵢ) · P(every rival bids above b).
    """
    rng = np.random.default_rng(seed)
    rival_bids = bne_bid(dist.sample((draws, n - 1), rng), n, dist)
    low = rival_bids.min(axis=1)
    mc = np.array([np.mean((b - theta_i) * (b < low)) for b in bids])
    # Exact: rival bids above b  <=>  rival cost above b⁻¹(b); invert the increasing BNE on a grid.
    xs = np.linspace(dist.lo, dist.hi, 2001)
    bx = bne_bid(xs, n, dist)
    inv = np.interp(bids, bx, xs, left=dist.lo, right=dist.hi)
    win = np.where(bids < bx[0], 1.0, np.where(bids >= bx[-1], 0.0, (1 - dist.cdf(inv)) ** (n - 1)))
    return mc, (bids - theta_i) * win


# ---------------------------------------------------------------- 2. VCG


@dataclass
class VCGResult:
    winners: np.ndarray       # indices of the k drivers chosen
    payments: np.ndarray      # payment to every driver (0 for losers)
    utilities: np.ndarray     # payment − true cost for winners, 0 for losers


def _min_cost(reports: np.ndarray, k: int) -> float:
    """Total reported cost of the cheapest allocation of k rides (one ride per driver)."""
    return float(np.sort(reports)[:k].sum())


def vcg(reports: np.ndarray, k: int, true_costs: np.ndarray | None = None) -> VCGResult:
    """VCG procurement of k identical rides with Clarke pivot payments.

    Allocation: the k lowest reports win. Payment to winner i:
        pᵢ = [cost of others in the best allocation without i] − [cost of others in the chosen allocation].
    This equals the (k+1)-th lowest report. k = 1 is the second-price auction.
    """
    r = np.asarray(reports, dtype=float)
    n = len(r)
    if not 1 <= k < n:
        raise ValueError("need 1 <= k < n")
    winners = np.argsort(r, kind="stable")[:k]
    pay = np.zeros(n)
    chosen_total = r[winners].sum()
    for i in winners:
        others = np.delete(r, i)
        pay[i] = _min_cost(others, k) - (chosen_total - r[i])
    theta = r if true_costs is None else np.asarray(true_costs, dtype=float)
    util = np.zeros(n)
    util[winners] = pay[winners] - theta[winners]
    return VCGResult(winners, pay, util)


def utility_grid(true_grid: np.ndarray, report_grid: np.ndarray, n: int, k: int, dist: TypeDist,
                 rule: str = "vcg", draws: int = 3000, seed: int = 6) -> np.ndarray:
    """Expected utility of driver i for every (true θᵢ, report θ̂ᵢ) pair; rivals report their costs truthfully.

    rule = "vcg": a winner is paid the k-th lowest rival report (the (k+1)-th lowest overall).
    rule = "pay_as_bid": a winner is paid its own report (first-price style).
    Returns an array of shape (len(true_grid), len(report_grid)).
    """
    rng = np.random.default_rng(seed)
    rivals = np.sort(dist.sample((draws, n - 1), rng), axis=1)
    kth = rivals[:, k - 1]                                    # i wins iff θ̂ᵢ < kth
    win = report_grid[None, :] < kth[:, None]                 # draws × reports
    P = win.mean(axis=0)
    if rule == "vcg":
        pay_if_win = (win * kth[:, None]).mean(axis=0)        # E[payment · 1{win}]
        return pay_if_win[None, :] - true_grid[:, None] * P[None, :]
    return (report_grid[None, :] - true_grid[:, None]) * P[None, :]


# ---------------------------------------------------------------- 3. Pigouvian tolls on the 1C network


def _incidence(edges):
    P = m1c.paths(edges)
    M = np.zeros((len(edges), len(P)))
    for j, pth in enumerate(P):
        M[pth, j] = 1
    return P, M


def wardrop_tolled(edges, d: float, tolls_min: np.ndarray) -> m1c.FlowResult:
    """Selfish equilibrium when drivers minimise travel time plus toll (both in minutes).

    Beckmann potential with tolls: Σₑ ∫₀^xₑ tₑ(s) ds + τₑ xₑ. Total cost reported is travel time only.
    """
    _, M = _incidence(edges)
    t0 = np.array([e.t0 for e in edges])
    k = np.array([e.k for e in edges])
    tau = np.asarray(tolls_min, dtype=float)
    obj = lambda s: (m1c.bpr_integral(M @ (s * d), t0, k) + tau * (M @ (s * d))).sum() / d
    jac = lambda s: M.T @ (m1c.bpr(M @ (s * d), t0, k) + tau)
    n = M.shape[1]
    res = minimize(obj, np.full(n, 1 / n), jac=jac, method="SLSQP", bounds=[(0, 1)] * n,
                   constraints=[{"type": "eq", "fun": lambda s: s.sum() - 1, "jac": lambda s: np.ones_like(s)}],
                   options={"ftol": 1e-12, "maxiter": 500})
    f = np.clip(res.x, 0, None) * d
    x = M @ f
    te = m1c.bpr(x, t0, k)
    return m1c.FlowResult(f, x, te, M.T @ te, float(x @ te))


def pigouvian_tolls(edges, d: float) -> tuple[np.ndarray, m1c.FlowResult]:
    """τₑ = xₑ* t′ₑ(xₑ*) in minutes, the marginal delay one more car imposes on everyone else on road e."""
    so = m1c.social_optimum(edges, d)
    t0 = np.array([e.t0 for e in edges])
    k = np.array([e.k for e in edges])
    tau = m1c.bpr_marginal(so.edge_flow, t0, k) - m1c.bpr(so.edge_flow, t0, k)
    return tau, so


@dataclass
class TollOutcome:
    tolls_min: np.ndarray
    untolled: m1c.FlowResult
    tolled: m1c.FlowResult
    optimum: m1c.FlowResult

    @property
    def poa_before(self) -> float:
        return self.untolled.total_cost / self.optimum.total_cost

    @property
    def poa_after(self) -> float:
        return self.tolled.total_cost / self.optimum.total_cost


def toll_outcome(with_flyover: bool, d: float, cap_scale: float = 1.0) -> TollOutcome:
    edges = m1c.network(with_flyover, cap_scale)
    tau, so = pigouvian_tolls(edges, d)
    return TollOutcome(tau, m1c.wardrop(edges, d), wardrop_tolled(edges, d, tau), so)


def toll_sweep(demands: np.ndarray, cap_scale: float = 1.0) -> dict[str, np.ndarray]:
    """Selfish, tolled and optimal total travel time across demand, with and without the flyover."""
    out = {f"{a}_{b}": [] for a in ("ne", "toll", "opt") for b in ("base", "fly")}
    for d in demands:
        for tag, fly in (("base", False), ("fly", True)):
            r = toll_outcome(fly, float(d), cap_scale)
            out[f"ne_{tag}"].append(r.untolled.total_cost)
            out[f"toll_{tag}"].append(r.tolled.total_cost)
            out[f"opt_{tag}"].append(r.optimum.total_cost)
    res = {k: np.array(v) for k, v in out.items()}
    for tag in ("base", "fly"):
        res[f"poa_{tag}"] = res[f"ne_{tag}"] / res[f"opt_{tag}"]
        res[f"poa_toll_{tag}"] = res[f"toll_{tag}"] / res[f"opt_{tag}"]
    return res
