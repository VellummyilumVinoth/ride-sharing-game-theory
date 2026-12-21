"""Module 4 (Bayesian part): a static game of incomplete information, the first-price auction.

Owner: Karunarathna W. K.

Follows the lecture's Bayesian game (Week 8): nature draws a type profile, each player sees only its own
type, then all act at once. The platform buys a ride from N drivers. Driver i's cost θᵢ (Rs per trip) is its
private type, θᵢ ~ F independently. The lowest bid wins and is paid its own bid, so

    uᵢ(b; θ) = bᵢ − θᵢ if bᵢ is the lowest bid, else 0      (ties split by a coin toss)
    Uᵢ(b, s₋ᵢ(·) | θᵢ) = (b − θᵢ) · P(every rival bids above b)

The lecture solves the forward auction with symmetric linear strategies bᵢ = a + c vᵢ (two bidders on
U[0, 1] give b = v/2). The same method for N drivers with costs on U[θmin, θmax] gives
b(θ) = θ + (θmax − θ)/N. The lecture's "relaxing constraints" case (any increasing strategy, any
distribution) gives b(θ) = θ + ∫_θ^θmax (1 − F(x))^(N−1) dx / (1 − F(θ))^(N−1), used for the Normal costs.

The central-control half of Module 4 (second-price / VCG mechanism, Pigouvian tolls) waits for the
Mechanism Design lecture.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.stats import truncnorm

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
    win_cost: np.ndarray     # cost of the winning driver (lowest θ)
    fpa_efficient: float     # share of draws where the lowest-cost driver wins under first price


def simulate_auctions(n: int, dist: TypeDist, draws: int = 2000, seed: int = 4) -> AuctionSim:
    """Monte Carlo over type profiles θ ~ F^n with every driver bidding the BNE b(θ)."""
    rng = np.random.default_rng(seed)
    theta = dist.sample((draws, n), rng)
    bids = bne_bid(theta, n, dist)
    w_fpa = bids.argmin(axis=1)
    s = np.sort(theta, axis=1)
    rows = np.arange(draws)
    return AuctionSim(theta, bids[rows, w_fpa], s[:, 0],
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
    return mc, (bids - theta_i) * win_probability(bids, n, dist)


def win_probability(bids: np.ndarray, n: int, dist: TypeDist) -> np.ndarray:
    """P(win | b) = P(every rival's BNE bid is above b) = (1 − F(b⁻¹(b)))^(n−1)."""
    bids = np.asarray(bids, dtype=float)
    xs = np.linspace(dist.lo, dist.hi, 2001)
    bx = bne_bid(xs, n, dist)
    inv = np.interp(bids, bx, xs, left=dist.lo, right=dist.hi)
    return np.where(bids < bx[0], 1.0, np.where(bids >= bx[-1], 0.0, (1 - dist.cdf(inv)) ** (n - 1)))
