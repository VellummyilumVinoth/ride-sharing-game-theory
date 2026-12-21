"""Module 5: coalitional carpool game, the core LP, and exact vs Monte Carlo Shapley fares.

Owner: Vinoth V.

Riders live along one corridor (Galle Road) and all travel to Fort. Rider i lives x_i km from Fort.
A car seats `seats` riders. Carrying a group g in one car costs

    F + r * max_{i in g} x_i + h * (|g| - 1)

(flag-down fare, the per-km fare for the farthest rider, and a pickup detour charge for every extra rider).
The cheapest way to carry a coalition S sorts its riders by distance and fills cars from the farthest
rider inwards, so

    c(S) = F * G + r * sum_{g=0}^{G-1} x_(g*seats + 1) + h * (|S| - G),   G = ceil(|S| / seats)

where x_(1) >= x_(2) >= ... are the distances of S in decreasing order. (Each extra car adds F - h > 0
and one more head, so fewer cars is better; and the g-th car's farthest rider is at least the
(g*seats + 1)-th farthest rider of S, so filling from the farthest rider is optimal.)

The savings game is v(S) = sum_{i in S} c({i}) - c(S), with c({i}) = F + r x_i.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from math import factorial

import numpy as np
from scipy.optimize import linprog

RATE_PER_KM = 75.0  # Rs per km: the 1A Standard fare is Rs 750 for a 10 km trip


@dataclass(frozen=True)
class Carpool:
    x: np.ndarray        # distance of each rider from Fort (km)
    F: float = 150.0     # flag-down fare per car (Rs)
    r: float = 75.0      # fare per km (Rs/km)
    h: float = 40.0      # pickup detour charge per extra rider (Rs)
    seats: int = 4       # riders per car

    @property
    def n(self) -> int:
        return len(self.x)

    def standalone(self) -> np.ndarray:
        """c({i}): rider i takes a car alone."""
        return self.F + self.r * self.x

    def cost(self, members) -> float:
        """c(S) for a list or boolean mask of riders."""
        xs = np.sort(np.asarray(self.x)[np.asarray(members)])[::-1]
        k = len(xs)
        if k == 0:
            return 0.0
        G = -(-k // self.seats)
        return float(self.F * G + self.r * xs[::self.seats].sum() + self.h * (k - G))

    def value(self, members) -> float:
        """v(S) = sum_{i in S} c({i}) - c(S): rupees the coalition saves by sharing."""
        m = np.asarray(members)
        return float(self.standalone()[m].sum() - self.cost(m))


def make_riders(n: int, max_km: float = 20.0, seed: int = 5, **kw) -> Carpool:
    """n riders spread uniformly between 2 km and max_km from Fort (0.1 km resolution)."""
    rng = np.random.default_rng(seed)
    x = np.round(rng.uniform(2.0, max_km, n), 1)
    return Carpool(x=x, **kw)


# ---------------------------------------------------------------- every coalition at once


def _mask_bits(n: int, order: np.ndarray) -> np.ndarray:
    """(2^n, n) booleans; column j says whether rider order[j] is in the coalition with that bitmask."""
    masks = np.arange(2 ** n, dtype=np.int64)
    return ((masks[:, None] >> order[None, :]) & 1).astype(bool)


def coalition_tables(cp: Carpool) -> tuple[np.ndarray, np.ndarray]:
    """c(S) and v(S) for all 2^n coalitions, indexed by bitmask (bit i = rider i). Vectorised."""
    n = cp.n
    if n > 22:
        raise ValueError("exact tables are limited to n <= 22 riders")
    order = np.argsort(-cp.x, kind="stable")
    xs = cp.x[order]
    bits = _mask_bits(n, order)
    rank = np.cumsum(bits, axis=1, dtype=np.int16) - 1
    head = bits & (rank % cp.seats == 0)
    G = head.sum(axis=1)
    size = bits.sum(axis=1)
    cost = cp.F * G + cp.r * (head * xs).sum(axis=1) + cp.h * (size - G)
    alone = (bits * (cp.F + cp.r * xs)).sum(axis=1)
    return cost.astype(float), (alone - cost).astype(float)


def popcount(n: int) -> np.ndarray:
    masks = np.arange(2 ** n, dtype=np.int64)
    return ((masks[:, None] >> np.arange(n)) & 1).sum(axis=1)


# ---------------------------------------------------------------- the core


@dataclass
class CoreResult:
    nonempty: bool
    epsilon: float            # least-core epsilon; the core is non-empty iff epsilon <= 0
    allocation: np.ndarray    # a least-core cost allocation y (Rs each rider pays)
    n_constraints: int        # 2^n - 1 coalition constraints (incl. the grand coalition)
    seconds: float


def core_lp(cost: np.ndarray, n: int, target: np.ndarray | None = None) -> CoreResult:
    """Least-core LP on the cost game.

        min eps  s.t.  sum_{i in S} y_i <= c(S) + eps   for every S with 0 < |S| < n
                       sum_i y_i = c(N)

    The core {y : y(N) = c(N), y(S) <= c(S)} is non-empty iff the optimum eps* <= 0.
    The least core usually has many points. If `target` is given (e.g. the Shapley fares), a second LP
    picks the least-core point closest to it in total absolute difference, so the answer is well defined.
    """
    t0 = time.perf_counter()
    full = 2 ** n - 1
    masks = np.arange(1, full, dtype=np.int64)
    A = ((masks[:, None] >> np.arange(n)) & 1).astype(float)
    A_ub = np.hstack([A, -np.ones((len(masks), 1))])
    b_ub = cost[masks]
    A_eq = np.hstack([np.ones((1, n)), np.zeros((1, 1))])
    res = linprog(np.r_[np.zeros(n), 1.0], A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=[cost[full]],
                  bounds=[(None, None)] * (n + 1), method="highs")
    if res.status != 0:
        raise RuntimeError(res.message)
    eps = float(res.x[-1])
    y = res.x[:n]
    if target is not None:
        # variables (y, d): min sum d  s.t.  y(S) <= c(S) + eps*,  y(N) = c(N),  -d <= y - target <= d
        I = np.eye(n)
        A2 = np.vstack([np.hstack([A, np.zeros_like(A)]), np.hstack([I, -I]), np.hstack([-I, -I])])
        b2 = np.r_[b_ub + eps + 1e-9, target, -target]
        res2 = linprog(np.r_[np.zeros(n), np.ones(n)], A_ub=A2, b_ub=b2,
                       A_eq=np.hstack([np.ones((1, n)), np.zeros((1, n))]), b_eq=[cost[full]],
                       bounds=[(None, None)] * n + [(0, None)] * n, method="highs")
        if res2.status == 0:
            y = res2.x[:n]
    return CoreResult(eps <= 1e-7, eps, y, len(masks) + 1, time.perf_counter() - t0)


def max_excess(y: np.ndarray, cost: np.ndarray) -> tuple[float, int]:
    """Largest y(S) - c(S) over proper coalitions (> 0 means S would rather leave). Returns (excess, mask)."""
    n = len(y)
    masks = np.arange(1, 2 ** n - 1, dtype=np.int64)
    A = ((masks[:, None] >> np.arange(n)) & 1).astype(float)
    ex = A @ y - cost[masks]
    k = int(ex.argmax())
    return float(ex[k]), int(masks[k])


# ---------------------------------------------------------------- Shapley value


def shapley_exact(v: np.ndarray, n: int) -> np.ndarray:
    """phi_i = sum_{S not containing i} |S|! (n-|S|-1)! / n! * [v(S u {i}) - v(S)]   (O(n 2^n))."""
    masks = np.arange(2 ** n, dtype=np.int64)
    size = popcount(n)
    w = np.array([factorial(s) * factorial(n - s - 1) / factorial(n) for s in range(n)])
    phi = np.zeros(n)
    for i in range(n):
        S = masks[((masks >> i) & 1) == 0]
        phi[i] = (w[size[S]] * (v[S | (1 << i)] - v[S])).sum()
    return phi


@dataclass
class MonteCarloShapley:
    phi: np.ndarray           # estimate
    stderr: np.ndarray        # standard error of each estimate
    marginals: np.ndarray     # (permutations, n) marginal contribution of each rider in each permutation
    seconds: float


def _prefix_values(cp: Carpool, perms: np.ndarray) -> np.ndarray:
    """v(first k riders of each permutation) for k = 0..n, shape (B, n+1). Vectorised over the batch."""
    B, n = perms.shape
    xp = cp.x[perms]                                              # (B, n)
    tri = np.tril(np.ones((n, n), dtype=bool))                    # row k-1 holds the first k riders
    M = np.where(tri[None, :, :], xp[:, None, :], -np.inf)        # (B, n, n)
    srt = -np.sort(-M, axis=2)                                    # each prefix sorted farthest first
    k = np.arange(1, n + 1)
    G = -(-k // cp.seats)
    heads = np.where((np.arange(n) % cp.seats == 0)[None, None, :] & tri[None, :, :], srt, 0.0).sum(axis=2)
    cost = cp.F * G[None, :] + cp.r * heads + cp.h * (k - G)[None, :]
    alone = np.cumsum(cp.F + cp.r * xp, axis=1)
    return np.hstack([np.zeros((B, 1)), alone - cost])


def shapley_monte_carlo(cp: Carpool, n_perm: int = 2000, seed: int = 0, batch: int = 250) -> MonteCarloShapley:
    """Average marginal contribution over random rider orders (Castro, Gomez and Tejada, 2009)."""
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    n = cp.n
    out = np.zeros((n_perm, n))
    done = 0
    while done < n_perm:
        B = min(batch, n_perm - done)
        perms = np.argsort(rng.random((B, n)), axis=1)
        vals = _prefix_values(cp, perms)
        marg = np.diff(vals, axis=1)                              # contribution of perms[:, k]
        np.put_along_axis(out[done:done + B], perms, marg, axis=1)
        done += B
    sd = out.std(axis=0, ddof=1) if n_perm > 1 else np.zeros(n)
    return MonteCarloShapley(out.mean(axis=0), sd / np.sqrt(n_perm), out, time.perf_counter() - t0)


def running_error(marginals: np.ndarray, exact: np.ndarray, checkpoints) -> list[tuple[int, float, float]]:
    """(permutations, max |error|, RMSE) of the running Monte Carlo mean at each checkpoint."""
    rows = []
    for P in checkpoints:
        if P <= len(marginals):
            err = marginals[:P].mean(axis=0) - exact
            rows.append((int(P), float(np.abs(err).max()), float(np.sqrt((err ** 2).mean()))))
    return rows


# ---------------------------------------------------------------- other cost splits for comparison


def equal_split(cp: Carpool, total: float) -> np.ndarray:
    return np.full(cp.n, total / cp.n)


def proportional_split(cp: Carpool, total: float) -> np.ndarray:
    """Share the bill in proportion to each rider's solo fare."""
    a = cp.standalone()
    return total * a / a.sum()


# ---------------------------------------------------------------- scale benchmark


def benchmark(n_exact=range(4, 19, 2), n_mc=(8, 12, 25, 50), n_perm: int = 2000, seed: int = 5, **kw):
    """Wall-clock seconds of exact Shapley (tables + sum) and of the permutation estimator."""
    exact, mc = [], []
    for n in n_exact:
        cp = make_riders(n, seed=seed, **kw)
        t0 = time.perf_counter()
        _, v = coalition_tables(cp)
        shapley_exact(v, n)
        exact.append((n, time.perf_counter() - t0))
    for n in n_mc:
        cp = make_riders(n, seed=seed, **kw)
        mc.append((n, shapley_monte_carlo(cp, n_perm, seed=seed).seconds))
    return exact, mc
