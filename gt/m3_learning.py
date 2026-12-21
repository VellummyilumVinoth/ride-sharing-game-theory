"""Module 3: learning dynamics in the repeated fare game (fictitious play, regret matching, Hedge).

Owner: Wijerathne R. M. N. S.

Each round t = 1..T every agent i picks a fare a_i^t, earns u_i(a^t) and sees what every other fare would
have earned against the same rival fares, u_i(a', a_{-i}^t). The three learners differ only in how they turn
that history into tomorrow's choice.

  Fictitious play (Brown 1951; Fudenberg and Levine 1998): best respond to the empirical distribution of the
      rivals' past play, a_i^{t+1} in argmax_a sum_{s<=t} u_i(a, a_{-i}^s). For N = 2 this is classic FP
      (the empirical distribution of one rival is its empirical mixed strategy). For N > 2 the belief is the
      empirical distribution of the rivals' past *profiles*, not the product of their marginals.
  Regret matching (Hart and Mas-Colell 2000, unconditional form): play a with probability proportional to
      the positive part of the cumulative external regret R_i^t(a) = sum_s [u_i(a, a_{-i}^s) - u_i(a^s)].
  Hedge / multiplicative weights (Freund and Schapire 1997): s_i^{t+1}(a) proportional to
      exp(eta * sum_s u~_i(a, a_{-i}^s)), payoffs rescaled to [0, 1], eta = sqrt(8 ln m / T).

Average external regret  r_i^T = max_a (1/T) sum_s [u_i(a, a_{-i}^s) - u_i(a^s)]  goes to 0 at rate O(1/sqrt(T))
for regret matching and Hedge, whatever the rivals do.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .params import DomainParams, fare_levels

ALGORITHMS = ("Fictitious play", "Regret matching", "Hedge")


# ---------------------------------------------------------------- games


class Game:
    """A finite N-player game where every player has the same m actions."""

    n: int
    m: int
    labels: list[str]

    def counterfactual(self, a: np.ndarray) -> np.ndarray:
        """(N, m) matrix whose row i holds u_i(a', a_{-i}) for every alternative a'."""
        raise NotImplementedError

    def payoff(self, a: np.ndarray) -> np.ndarray:
        return self.counterfactual(a)[np.arange(self.n), a]

    def payoff_range(self) -> tuple[float, float]:
        raise NotImplementedError


class FareGame(Game):
    """N fleets choose a fare level; generalises the 1A game exactly.

    D_i(a) = min{Q, max{0, Q/N - beta (a_i - abar_{-i})}},  u_i(a) = ((1 - kappa) a_i - c) min{D_i(a), K},
    where abar_{-i} is the average fare of the other fleets. N = 2 gives m1a.build_payoffs.
    """

    def __init__(self, p: DomainParams, n: int = 2, m: int = 3):
        if n < 2:
            raise ValueError("need at least two fleets")
        self.p, self.n, self.m = p, n, m
        self.labels, base = fare_levels(m)
        self.fares = base * p.sigma
        self.margin = (1 - p.kappa) * self.fares - p.c

    def counterfactual(self, a: np.ndarray) -> np.ndarray:
        p, f = self.p, self.fares
        own = f[a]
        others = (own.sum() - own) / (self.n - 1)                     # abar_{-i}
        D = np.clip(p.Q / self.n - p.beta * (f[None, :] - others[:, None]), 0, p.Q)
        return self.margin[None, :] * np.minimum(D, p.K)

    def payoff_range(self) -> tuple[float, float]:
        cap = min(self.p.Q, self.p.K)
        return min(0.0, self.margin.min() * cap), max(0.0, self.margin.max() * cap)


class BimatrixGame(Game):
    """Two players: A[i, j] is player 1's payoff, B[i, j] player 2's."""

    def __init__(self, A: np.ndarray, B: np.ndarray, labels: list[str] | None = None):
        self.A, self.B = np.asarray(A, float), np.asarray(B, float)
        self.n, self.m = 2, self.A.shape[0]
        self.labels = labels or [str(k) for k in range(self.m)]

    def counterfactual(self, a: np.ndarray) -> np.ndarray:
        return np.vstack([self.A[:, a[1]], self.B[a[0], :]])

    def payoff_range(self) -> tuple[float, float]:
        return float(min(self.A.min(), self.B.min())), float(max(self.A.max(), self.B.max()))


HOTSPOTS = ["Fort", "Kollupitiya", "Bambalapitiya"]


def hotspot_chase(p: DomainParams) -> BimatrixGame:
    """Shapley-type 3 x 3 game (Shapley 1964): fictitious play does not converge.

    Three pickup hotspots lie on a one-way loop Fort -> Kollupitiya -> Bambalapitiya -> Fort. F1 (a small
    fleet) profits only when it waits where F2 waits, because it picks up F2's overflow riders. F2 profits only
    when it waits one hotspot downstream of F1, catching riders before F1's drivers drift there. The prize R is
    an hour of Standard-fare rides for half the zone's demand.
    """
    fare = 750.0 * p.sigma
    R = max(((1 - p.kappa) * fare - p.c) * min(p.Q / 2, p.K), 1.0)
    A = R * np.eye(3)                              # F1 wins on a match
    B = R * np.roll(np.eye(3), 1, axis=1)          # F2 wins at hotspot (F1's + 1) mod 3
    return BimatrixGame(A, B, list(HOTSPOTS))


def rock_paper_scissors() -> BimatrixGame:
    Z = np.array([[0, -1, 1], [1, 0, -1], [-1, 1, 0.0]])
    return BimatrixGame(Z, -Z, ["Rock", "Paper", "Scissors"])


# ---------------------------------------------------------------- learners


@dataclass
class Run:
    algorithm: str
    actions: np.ndarray      # (T, N) chosen action index per round
    freq: np.ndarray         # (T, N, m) empirical frequency of each action after round t
    avg_payoff: np.ndarray   # (T, N) average realised payoff up to round t
    regret: np.ndarray       # (T, N) average external regret r_i^t (may be negative)
    final_cf: np.ndarray     # (N, m) average counterfactual payoff of each fixed action
    seconds: float

    @property
    def T(self) -> int:
        return len(self.actions)


def _sample(prob: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """One draw per row of a (N, m) probability matrix."""
    u = rng.random((prob.shape[0], 1))
    return np.minimum((prob.cumsum(axis=1) < u).sum(axis=1), prob.shape[1] - 1)


def run(game: Game, algorithm: str, T: int, seed: int = 0, eta: float | None = None) -> Run:
    """Simulate T rounds of `algorithm` played by every agent of `game`."""
    import time

    if algorithm not in ALGORITHMS:
        raise ValueError(algorithm)
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    N, m = game.n, game.m
    lo, hi = game.payoff_range()
    scale = max(hi - lo, 1e-12)
    if eta is None:
        eta = np.sqrt(8 * np.log(m) / T)

    cum_cf = np.zeros((N, m))      # sum_s u_i(a', a_{-i}^s)
    cum_real = np.zeros(N)         # sum_s u_i(a^s)
    counts = np.zeros((N, m))
    actions = np.zeros((T, N), dtype=np.int16)
    freq = np.zeros((T, N, m), dtype=np.float32)
    avg_pay = np.zeros((T, N))
    regret = np.zeros((T, N))
    rows = np.arange(N)
    a = rng.integers(0, m, N)      # round 1: a random fare for everyone

    for t in range(T):
        if t > 0:
            if algorithm == "Fictitious play":
                best = cum_cf.max(axis=1, keepdims=True)
                ties = cum_cf >= best - 1e-9 * (np.abs(best) + 1)
                a = _sample(ties / ties.sum(axis=1, keepdims=True), rng)   # random tie-break
            elif algorithm == "Regret matching":
                R = np.maximum(cum_cf - cum_real[:, None], 0)
                tot = R.sum(axis=1, keepdims=True)
                prob = np.where(tot > 0, R / np.where(tot > 0, tot, 1), 1 / m)
                a = _sample(prob, rng)
            else:  # Hedge
                z = eta * (cum_cf - lo * t) / scale
                w = np.exp(z - z.max(axis=1, keepdims=True))
                a = _sample(w / w.sum(axis=1, keepdims=True), rng)
        cf = game.counterfactual(a)
        cum_cf += cf
        cum_real += cf[rows, a]
        counts[rows, a] += 1
        actions[t] = a
        freq[t] = counts / (t + 1)
        avg_pay[t] = cum_real / (t + 1)
        regret[t] = (cum_cf.max(axis=1) - cum_real) / (t + 1)

    return Run(algorithm, actions, freq, avg_pay, regret, cum_cf / T, time.perf_counter() - t0)


# ---------------------------------------------------------------- diagnostics


def oscillation(r: Run, agent: int = 0, start: float = 0.5) -> float:
    """Largest swing of any empirical frequency of `agent` over the last part of the run.

    Near 0 means the empirical strategy has settled; a large value means it keeps cycling.
    """
    tail = r.freq[int(start * r.T):, agent, :]
    return float((tail.max(axis=0) - tail.min(axis=0)).max())


def run_lengths(r: Run, agent: int = 0) -> np.ndarray:
    """Lengths of the consecutive stretches in which `agent` repeats the same action."""
    x = r.actions[:, agent]
    cuts = np.flatnonzero(np.diff(x)) + 1
    return np.diff(np.concatenate([[0], cuts, [len(x)]]))


def regret_fit(r: Run, burn_in: int = 100) -> tuple[float, float]:
    """Least-squares slope and constant c of log(max_i r_i^t) against log t (O(1/sqrt T) means slope ~ -0.5)."""
    t = np.arange(1, r.T + 1)
    y = np.maximum(r.regret.max(axis=1), 1e-12)
    sel = (t >= burn_in) & (y > 1e-9)
    if sel.sum() < 10:
        return float("nan"), float("nan")
    slope, intercept = np.polyfit(np.log(t[sel]), np.log(y[sel]), 1)
    return float(slope), float(np.exp(intercept))


def symmetric_pure_ne(game: Game) -> list[int]:
    """Fare levels k such that 'every fleet charges k' is a pure Nash equilibrium of the stage game."""
    out = []
    for k in range(game.m):
        cf = game.counterfactual(np.full(game.n, k))
        if cf[0, k] >= cf[0].max() - 1e-9:
            out.append(k)
    return out


def symmetric_payoff(game: Game, k: int) -> float:
    """Each fleet's stage payoff when every fleet charges level k."""
    return float(game.counterfactual(np.full(game.n, k))[0, k])
