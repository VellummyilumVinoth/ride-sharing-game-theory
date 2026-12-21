"""Module 4 checks: the first-price auction Bayesian Nash equilibrium (lecture, Week 8)."""
import numpy as np
import pytest

from gt import m4_mechanism as m4

U = m4.TypeDist("uniform", 200.0, 500.0)


@pytest.mark.parametrize("n", [5, 10, 20])
def test_uniform_bne_matches_closed_form(n):
    th = np.linspace(200, 500, 31)
    assert np.allclose(m4.bne_bid(th, n, U), th + (500 - th) / n, atol=1e-3)


def test_lecture_two_bidder_first_price_auction():
    # Two bidders, values on U[0, 1]: the lecture's BNE is b(v) = v / 2.
    v = np.linspace(0.05, 1, 20)
    assert np.allclose(m4.forward_bne_bid(v, 2, m4.TypeDist("uniform", 0.0, 1.0)), v / 2, atol=1e-4)


def test_bne_is_a_best_response():
    bids = np.linspace(300, 500, 201)
    _, exact = m4.expected_utility_vs_bid(300.0, bids, 10, U)
    assert bids[exact.argmax()] == pytest.approx(float(m4.bne_bid(300.0, 10, U)), abs=1.0)


def test_monte_carlo_cheapest_driver_always_wins():
    sim = m4.simulate_auctions(10, U, draws=5000)
    assert sim.fpa_efficient == 1.0
    assert (sim.fpa_pay >= sim.win_cost).all()
    # Expected payment with uniform costs equals E[second-lowest cost] = lo + 2 (hi - lo) / (n + 1).
    assert sim.fpa_pay.mean() == pytest.approx(200 + 2 * 300 / 11, rel=0.01)


def test_normal_costs_bne_is_increasing_and_above_cost():
    N = m4.TypeDist("normal", 200.0, 500.0, 350.0, 60.0)
    th = np.linspace(200, 495, 60)
    b = m4.bne_bid(th, 10, N)
    assert (np.diff(b) > 0).all() and (b >= th).all()
