"""Module 6: adversarial stress tests. Bidding rings against the ride auction and Q-learning fleets.

Owner: Wijesekera H. T. J.

Part 1 attacks the Module 4 reverse auction. The platform buys one ride from N drivers whose private
costs theta_i are uniform on [lo, hi] (Rs per trip). A ring of k drivers agrees that only its cheapest
member bids; the others bid hi (they stay out). The second-price (VCG) rule stays truthful for every
single driver, but it is not collusion-proof: removing the ring's second-cheapest bid can raise the price
the platform pays. A reserve price r (the platform never pays more than r) limits the damage.

Part 2 lets two fleets learn fares with Q-learning on the repeated 1A fare game, with no communication.
We measure how close they get to the collusive outcome (Calvano et al., 2020, AER) and run an
impulse-response test: force F1 to undercut once and watch whether F2 punishes.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .m1a_normal_form import build_payoffs, pure_nash
from .params import DomainParams

# ---------------------------------------------------------------- part 1: bidding rings


@dataclass
class RingResult:
    ks: np.ndarray            # ring sizes
    pay_sp: np.ndarray        # mean platform payment, second-price, no reserve
    pay_sp_r: np.ndarray      # mean platform payment, second-price with reserve r
    pay_fp: np.ndarray        # mean platform payment, first-price
    gain_sp: np.ndarray       # mean extra surplus of the ring (vs. honest bidding), second-price
    gain_sp_r: np.ndarray     # same, with reserve
    gain_fp: np.ndarray       # same, first-price
    unserved_r: np.ndarray    # share of draws with no bid <= r (ride not bought)
    honest_unserved_r: float


def second_price(bids: np.ndarray, reserve: float = np.inf) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Reverse second-price (VCG for one ride), vectorised over draws.

    bids: (draws, N). Bids above the reserve are rejected. The lowest valid bid wins and is paid
    min(second-lowest valid bid, reserve). Returns winner index, payment, served flag.
    """
    b = np.where(bids <= reserve, bids, np.inf)
    order = np.argsort(b, axis=1)
    win = order[:, 0]
    rows = np.arange(len(b))
    low = b[rows, win]
    second = b[rows, order[:, 1]] if b.shape[1] > 1 else np.full(len(b), np.inf)
    served = np.isfinite(low)
    pay = np.where(served, np.minimum(second, reserve), 0.0)
    return win, pay, served


def fp_bne_bid(theta: np.ndarray, n: int, hi: float) -> np.ndarray:
    """Symmetric BNE of the reverse first-price auction with U[lo, hi] costs: b(theta) = theta + (hi - theta)/n."""
    return theta + (hi - theta) / n


def fp_ring_bid(theta: np.ndarray, n: int, k: int, lo: float, hi: float) -> np.ndarray:
    """Best bid of the ring's designated member against N - k honest drivers playing the N-bidder BNE.

    Honest bids are uniform on [b_lo, hi] with b_lo = lo + (hi - lo)/n, so the ring maximises
    (b - theta) * ((hi - b)/(hi - b_lo))^m with m = n - k, giving b* = max(b_lo, (hi + m theta)/(m + 1)).
    For k = 1 this is exactly the BNE bid, so a ring of one changes nothing.
    """
    m = n - k
    if m == 0:
        return np.full_like(theta, hi)
    b_lo = lo + (hi - lo) / n
    return np.maximum(np.maximum(b_lo, (hi + m * theta) / (m + 1)), theta)


def first_price(bids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    win = bids.argmin(axis=1)
    return win, bids[np.arange(len(bids)), win]


def ring_utility(theta, win, pay, served, k) -> np.ndarray:
    """Total surplus of drivers 0..k-1 (the ring) in each draw."""
    rows = np.arange(len(theta))
    u = np.where(served & (win < k), pay - theta[rows, win], 0.0)
    return u


def bidding_ring(n: int = 10, lo: float = 250.0, hi: float = 650.0, reserve: float = 550.0,
                 draws: int = 4000, seed: int = 0, ks: np.ndarray | None = None) -> RingResult:
    """Monte Carlo of a ring of the first k drivers for every k in ks (common random numbers)."""
    rng = np.random.default_rng(seed)
    theta = rng.uniform(lo, hi, size=(draws, n))
    ks = np.arange(1, n + 1) if ks is None else np.asarray(ks)
    rows = np.arange(draws)

    # honest benchmarks
    w0, p0, s0 = second_price(theta)
    w0r, p0r, s0r = second_price(theta, reserve)
    fb = fp_bne_bid(theta, n, hi)
    w0f, p0f = first_price(fb)
    out = {k: [] for k in ("pay_sp", "pay_sp_r", "pay_fp", "gain_sp", "gain_sp_r", "gain_fp", "unserved_r")}
    for k in ks:
        ring_cost = theta[:, :k]
        leader = ring_cost.argmin(axis=1)
        # second-price: the leader bids truthfully, other members bid hi (stay out)
        bids = theta.copy()
        bids[:, :k] = hi
        bids[rows, leader] = theta[rows, leader]
        w, pay, s = second_price(bids)
        wr, payr, sr = second_price(bids, reserve)
        # first-price: leader best-responds to N - k honest BNE bidders, other members bid hi
        fbids = fb.copy()
        fbids[:, :k] = hi + 1.0
        fbids[rows, leader] = fp_ring_bid(theta[rows, leader], n, int(k), lo, hi)
        wf, payf = first_price(fbids)
        out["pay_sp"].append(pay.mean())
        out["pay_sp_r"].append(payr[sr].mean() if sr.any() else 0.0)
        out["pay_fp"].append(payf.mean())
        out["gain_sp"].append((ring_utility(theta, w, pay, s, k) - ring_utility(theta, w0, p0, s0, k)).mean())
        out["gain_sp_r"].append((ring_utility(theta, wr, payr, sr, k) - ring_utility(theta, w0r, p0r, s0r, k)).mean())
        out["gain_fp"].append((ring_utility(theta, wf, payf, np.ones(draws, bool), k)
                               - ring_utility(theta, w0f, p0f, np.ones(draws, bool), k)).mean())
        out["unserved_r"].append(1 - sr.mean())
    return RingResult(ks=ks, honest_unserved_r=float(1 - s0r.mean()), **{k: np.array(v) for k, v in out.items()})


# ---------------------------------------------------------------- part 2: Q-learning fleets


@dataclass
class QResult:
    labels: list[str]
    A: np.ndarray
    B: np.ndarray
    Q1: np.ndarray            # (m*m states, m actions), state = last joint action index i*m + j
    Q2: np.ndarray
    path: np.ndarray          # (T // stride, 2) average fare (Rs) of F1 and F2 over each window
    profit_path: np.ndarray   # (T // stride,) mean profit per fleet over each window
    cycle: list[tuple[int, int]]   # greedy limit cycle after training
    pi_bar: float             # mean per-fleet profit on the limit cycle
    pi_ne: float
    pi_m: float
    delta_index: float        # collusion index
    steps: int


def stage_benchmarks(A: np.ndarray, B: np.ndarray) -> tuple[float, float]:
    """Per-fleet profit at the best pure stage NE (the competitive benchmark) and at joint-profit maximum."""
    ne = pure_nash(A, B)
    pi_ne = max((A[c] + B[c]) / 2 for c in ne) if ne else float(np.min((A + B) / 2))
    pi_m = float(((A + B) / 2).max())
    return float(pi_ne), pi_m


def collusion_index(pi_bar: float, pi_ne: float, pi_m: float) -> float:
    """Delta = (pi_bar - pi_NE) / (pi_M - pi_NE): 0 = competitive, 1 = full collusion."""
    return (pi_bar - pi_ne) / (pi_m - pi_ne) if pi_m > pi_ne else float("nan")


def greedy_cycle(Q1, Q2, m: int, start: int, max_len: int = 200) -> list[tuple[int, int]]:
    """Follow both greedy policies from a state until a state repeats; return the cycle of joint actions."""
    seen: dict[int, int] = {}
    seq: list[int] = []
    s = start
    while s not in seen and len(seq) < max_len:
        seen[s] = len(seq)
        seq.append(s)
        s = int(Q1[s].argmax()) * m + int(Q2[s].argmax())
    cyc = seq[seen[s]:] if s in seen else seq[-1:]
    return [divmod(x, m) for x in cyc]


def q_learning_fleets(A: np.ndarray, B: np.ndarray, gamma: float = 0.9, alpha: float = 0.15,
                      steps: int = 200_000, eps_end: float = 1e-3, seed: int = 0, stride: int = 1000,
                      labels: list[str] | None = None, fares: np.ndarray | None = None) -> QResult:
    """Two independent tabular Q-learners on the repeated fare game.

    Q_i(s, a) <- (1 - alpha) Q_i(s, a) + alpha [u_i(a, a_j) + gamma max_a' Q_i(s', a')],
    with s = last joint action and exploration eps_t = exp(-beta t), beta set so eps_T = eps_end.
    Payoffs are scaled by pi_M for numerical stability; results are reported in Rs.
    """
    m = A.shape[0]
    fl = (np.arange(m, dtype=float) if fares is None else np.asarray(fares, dtype=float)).tolist()
    pi_ne, pi_m = stage_benchmarks(A, B)
    scale = pi_m if pi_m > 0 else 1.0
    a_s, b_s = (A / scale).tolist(), (B / scale).tolist()
    # Calvano initialisation: discounted payoff against a uniformly random rival
    Q1 = np.repeat((A.mean(axis=1) / scale / (1 - gamma))[None, :], m * m, axis=0)
    Q2 = np.repeat((B.mean(axis=0) / scale / (1 - gamma))[None, :], m * m, axis=0)
    q1, q2 = Q1.tolist(), Q2.tolist()

    rng = np.random.default_rng(seed)
    beta = -math.log(eps_end) / steps
    eps = np.exp(-beta * np.arange(steps))
    u1 = (rng.random(steps) < eps).tolist()
    u2 = (rng.random(steps) < eps).tolist()
    r1 = rng.integers(0, m, steps).tolist()
    r2 = rng.integers(0, m, steps).tolist()
    s = int(rng.integers(0, m * m))
    n_win = steps // stride
    path = np.zeros((n_win, 2))
    prof = np.zeros(n_win)
    acc_i = acc_j = acc_p = 0.0
    rm = range(m)
    for t in range(steps):
        row1, row2 = q1[s], q2[s]
        i = r1[t] if u1[t] else max(rm, key=row1.__getitem__)
        j = r2[t] if u2[t] else max(rm, key=row2.__getitem__)
        p1, p2 = a_s[i][j], b_s[i][j]
        s2 = i * m + j
        row1[i] += alpha * (p1 + gamma * max(q1[s2]) - row1[i])
        row2[j] += alpha * (p2 + gamma * max(q2[s2]) - row2[j])
        s = s2
        acc_i += fl[i]
        acc_j += fl[j]
        acc_p += p1 + p2
        if (t + 1) % stride == 0:
            w = (t + 1) // stride - 1
            path[w] = (acc_i / stride, acc_j / stride)
            prof[w] = acc_p * scale / (2 * stride)
            acc_i = acc_j = acc_p = 0.0
    Q1, Q2 = np.array(q1), np.array(q2)
    cyc = greedy_cycle(Q1, Q2, m, s)
    pi_bar = float(np.mean([(A[c] + B[c]) / 2 for c in cyc]))
    return QResult(labels or [str(k) for k in range(m)], A, B, Q1, Q2, path, prof, cyc, pi_bar, pi_ne, pi_m,
                   collusion_index(pi_bar, pi_ne, pi_m), steps)


def _play(Q1, Q2, A, s: int, periods: int, m: int, shock_at: int | None = None):
    f1, f2 = [], []
    for t in range(periods):
        i, j = int(Q1[s].argmax()), int(Q2[s].argmax())
        if t == shock_at:
            lower = list(range(i)) or [0]
            i = max(lower, key=lambda a: A[a, j])
        f1.append(i)
        f2.append(j)
        s = i * m + j
    return np.array(f1), np.array(f2)


def impulse_response(res: QResult, horizon: int = 12, pre: int = 3) -> dict[str, np.ndarray]:
    """Start on the learned cycle, force F1 to undercut for one period at t = 0, then let both greedy
    policies run. Also returns the counterfactual path without the shock. Periods t = -pre .. horizon.

    F1's forced fare is the most profitable fare today (given F2's greedy fare) among fares below F1's own
    greedy fare; if F1 is already at the lowest fare, the lowest fare is used.
    """
    A, B, Q1, Q2 = res.A, res.B, res.Q1, res.Q2
    m = A.shape[0]
    i0, j0 = res.cycle[-1]          # enter the cycle so that t = -pre starts on cycle[0]
    s = i0 * m + j0
    n = pre + horizon + 1
    f1, f2 = _play(Q1, Q2, A, s, n, m, shock_at=pre)
    c1, c2 = _play(Q1, Q2, A, s, n, m)
    return {"t": np.arange(-pre, horizon + 1), "f1": f1, "f2": f2, "u1": A[f1, f2], "u2": B[f1, f2],
            "cf1": c1, "cf2": c2, "cu1": A[c1, c2], "cu2": B[c1, c2]}


@dataclass
class DeviationVerdict:
    retaliates: bool        # F2 charges less than on the no-shock path in some period after the shock
    unprofitable: bool      # F1's discounted profit from t = 0 on is lower with the undercut
    returns: bool           # both fleets are back on the no-shock path by the end of the horizon
    gain: float             # F1's discounted gain from deviating (Rs, negative = deviation does not pay)


def deviation_verdict(irf: dict[str, np.ndarray], gamma: float, pre: int = 3) -> DeviationVerdict:
    post = slice(pre, None)
    w = gamma ** np.arange(len(irf["t"]) - pre)
    gain = float(w @ (irf["u1"][post] - irf["cu1"][post]))
    retaliates = bool((irf["f2"][pre + 1:] < irf["cf2"][pre + 1:]).any())
    returns = bool(irf["f1"][-1] == irf["cf1"][-1] and irf["f2"][-1] == irf["cf2"][-1])
    return DeviationVerdict(retaliates, gain < 0, returns, gain)


def q_learning_seeds(p: DomainParams, m: int = 3, seeds: int = 5, steps: int = 200_000, alpha: float = 0.15,
                     gamma: float | None = None) -> list[QResult]:
    g = build_payoffs(p, m)
    gam = p.delta if gamma is None else gamma
    return [q_learning_fleets(g.A, g.B, gamma=gam, alpha=alpha, steps=steps, seed=s, labels=g.labels,
                              fares=g.fares)
            for s in range(seeds)]
