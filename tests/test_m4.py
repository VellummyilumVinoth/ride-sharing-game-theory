"""Module 4 checks: first-price BNE, VCG payments and truthfulness, Pigouvian tolls on the 1C network."""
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


def test_revenue_equivalence():
    sim = m4.simulate_auctions(10, U, draws=5000)
    assert sim.fpa_efficient == 1.0
    assert sim.fpa_pay.mean() == pytest.approx(sim.spa_pay.mean(), rel=0.01)


@pytest.mark.parametrize("k", [1, 2, 4])
def test_vcg_payment_is_next_lowest_report(k):
    rng = np.random.default_rng(0)
    for _ in range(50):
        r = rng.uniform(200, 500, 8)
        res = m4.vcg(r, k)
        assert set(res.winners) == set(np.argsort(r)[:k])
        assert np.allclose(res.payments[res.winners], np.sort(r)[k])
        assert (res.utilities >= -1e-9).all()


def test_truthful_report_maximises_utility_on_grid():
    g = np.linspace(200, 500, 41)
    for k in (1, 3):
        Uv = m4.utility_grid(g, g, 10, k, U, "vcg")
        assert np.all(Uv.diagonal() >= Uv.max(axis=1) - 1e-9)   # DSIC on the grid
        assert Uv.diagonal().min() >= -1e-9                     # IR
    Up = m4.utility_grid(g, g, 10, 1, U, "pay_as_bid")
    # Pay-as-bid: truth earns 0, while overstating earns more for every type with a real chance to win.
    assert np.allclose(Up.diagonal(), 0) and (Up.max(axis=1)[:20] > 0).all()


def test_pigouvian_tolls_remove_price_of_anarchy():
    out = m4.toll_outcome(True, 1500.0)
    assert out.poa_before > 1.05
    assert out.poa_after == pytest.approx(1.0, abs=1e-3)
    assert np.allclose(out.tolled.edge_flow, out.optimum.edge_flow, atol=5.0)
