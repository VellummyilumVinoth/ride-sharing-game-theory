"""Module 5 checks: carpool costs, the core LP and the Shapley value on games with known answers."""
import itertools

import numpy as np
import pytest

from gt import m5_coalitions as m5


def _brute_cost(cp: m5.Carpool, members: list[int]) -> float:
    """Cheapest split of the riders into cars, by trying every set partition."""
    def parts(lst):
        if not lst:
            yield []
            return
        first, rest = lst[0], lst[1:]
        for k in range(min(len(rest), cp.seats - 1) + 1):
            for comb in itertools.combinations(rest, k):
                rem = [r for r in rest if r not in comb]
                for p in parts(rem):
                    yield [[first, *comb]] + p
    return min(sum(cp.F + cp.r * cp.x[g].max() + cp.h * (len(g) - 1) for g in p) for p in parts(members))


def test_cost_formula_is_the_cheapest_car_split():
    cp = m5.make_riders(7, seed=3, seats=3)
    cost, _ = m5.coalition_tables(cp)
    for mask in range(1, 2 ** 7):
        members = [i for i in range(7) if mask >> i & 1]
        assert cost[mask] == pytest.approx(_brute_cost(cp, members))
        assert cp.cost(members) == pytest.approx(cost[mask])


def test_exact_shapley_matches_all_permutations():
    cp = m5.make_riders(7, seed=2)
    _, v = m5.coalition_tables(cp)
    phi = m5.shapley_exact(v, 7)
    brute = np.zeros(7)
    for perm in itertools.permutations(range(7)):
        S = 0
        for i in perm:
            brute[i] += v[S | 1 << i] - v[S]
            S |= 1 << i
    assert np.allclose(brute / 5040, phi)
    assert phi.sum() == pytest.approx(v[-1])


def test_shapley_glove_game():
    # One left glove (player 0), two right gloves: v(S) = 1 if S has a pair. Shapley = (2/3, 1/6, 1/6).
    v = np.array([0, 0, 0, 1, 0, 1, 0, 1], dtype=float)
    assert np.allclose(m5.shapley_exact(v, 3), [2 / 3, 1 / 6, 1 / 6])


def test_core_lp_on_known_games():
    # Airport game (cost = longest runway needed) is concave: core non-empty.
    lengths = np.array([1.0, 2.0, 3.0])
    cost = np.array([max(lengths[[i for i in range(3) if m >> i & 1]], default=0) for m in range(8)])
    assert m5.core_lp(cost, 3).nonempty
    # Three riders, two-seat cars, any pair rides for 1, everyone for 2: any pair is charged at most 1, so
    # 2 (y1+y2+y3) <= 3 < 2 c(N) = 4. The core is empty and the least-core epsilon is 1/3.
    cost = np.array([0, 1, 1, 1, 1, 1, 1, 2], dtype=float)
    res = m5.core_lp(cost, 3)
    assert not res.nonempty and res.epsilon == pytest.approx(1 / 3)
    assert res.n_constraints == 7


def test_core_lp_scale_twelve_riders():
    cp = m5.make_riders(12, seed=1)
    cost, _ = m5.coalition_tables(cp)
    res = m5.core_lp(cost, 12)
    assert res.n_constraints == 4095 and res.nonempty
    assert m5.max_excess(res.allocation, cost)[0] <= 1e-6
    # Choosing the core point closest to the Shapley fares keeps it in the core and moves it closer.
    _, v = m5.coalition_tables(cp)
    target = cp.standalone() - m5.shapley_exact(v, 12)
    near = m5.core_lp(cost, 12, target=target)
    assert m5.max_excess(near.allocation, cost)[0] <= 1e-6
    assert near.allocation.sum() == pytest.approx(cost[-1])
    assert np.abs(near.allocation - target).sum() <= np.abs(res.allocation - target).sum() + 1e-6


def test_monte_carlo_converges_and_is_efficient():
    cp = m5.make_riders(10, seed=4)
    _, v = m5.coalition_tables(cp)
    exact = m5.shapley_exact(v, 10)
    mc = m5.shapley_monte_carlo(cp, 4000, seed=0)
    assert np.abs(mc.phi - exact).max() < 4 * mc.stderr.max() + 1e-9
    assert np.allclose(mc.marginals.sum(axis=1), v[-1])   # every permutation splits exactly v(N)


def test_monte_carlo_fifty_riders_is_fast():
    cp = m5.make_riders(50, seed=1)
    mc = m5.shapley_monte_carlo(cp, 2000)
    assert mc.phi.sum() == pytest.approx(cp.value(np.ones(50, bool)))
    assert mc.seconds < 5
