"""Module 6 checks: bidding rings and Q-learning collusion."""
import numpy as np
import pytest

from gt import m6_stress as m6
from gt.params import DomainParams


@pytest.fixture(scope="module")
def ring():
    return m6.bidding_ring(n=10, lo=250, hi=650, reserve=550, draws=3000, seed=1)


def test_ring_of_one_changes_nothing(ring):
    # k = 1 is honest bidding in both auctions
    assert ring.gain_sp[0] == pytest.approx(0, abs=1e-9)
    assert ring.gain_fp[0] == pytest.approx(0, abs=1e-6)
    assert ring.gain_sp_r[0] == pytest.approx(0, abs=1e-9)


def test_ring_raises_payment_monotonically(ring):
    assert np.all(np.diff(ring.pay_sp) >= -1e-9)
    assert ring.pay_sp[-1] == pytest.approx(650)        # everyone in the ring: the platform pays the cap hi
    assert np.all(ring.gain_sp >= -1e-9)


def test_reserve_caps_payment(ring):
    assert np.all(ring.pay_sp_r <= 550 + 1e-9)
    assert np.all(ring.pay_sp_r <= ring.pay_sp + 1e-9)
    assert ring.gain_sp_r[-1] < ring.gain_sp[-1]


def test_second_price_vcg_payment():
    bids = np.array([[300.0, 420.0, 380.0]])
    win, pay, served = m6.second_price(bids)
    assert win[0] == 0 and pay[0] == 380 and served[0]
    win, pay, served = m6.second_price(bids, reserve=350)
    assert win[0] == 0 and pay[0] == 350
    assert not m6.second_price(bids, reserve=200)[2][0]


def test_first_price_ring_of_one_is_bne():
    th = np.linspace(250, 650, 9)
    assert np.allclose(m6.fp_ring_bid(th, 10, 1, 250, 650), m6.fp_bne_bid(th, 10, 650))


def test_q_learning_deterministic_and_index_finite():
    p = DomainParams()
    a = m6.q_learning_seeds(p, m=3, seeds=1, steps=30_000)[0]
    b = m6.q_learning_seeds(p, m=3, seeds=1, steps=30_000)[0]
    assert np.array_equal(a.Q1, b.Q1) and a.cycle == b.cycle
    assert np.isfinite(a.delta_index)
    assert a.path.shape == (30, 2) and a.profit_path.shape == (30,)


def test_collusion_index_endpoints():
    assert m6.collusion_index(50.0, 50.0, 90.0) == 0
    assert m6.collusion_index(90.0, 50.0, 90.0) == 1


def test_impulse_response_shape():
    r = m6.q_learning_seeds(DomainParams(), m=3, seeds=1, steps=30_000)[0]
    irf = m6.impulse_response(r, horizon=10, pre=3)
    assert len(irf["t"]) == 14 and irf["t"][0] == -3 and irf["t"][3] == 0
    for k in ("f1", "f2", "u1", "u2", "cf1", "cf2"):
        assert irf[k].shape == (14,)
    # before the shock the two paths agree; at t = 0 F1 charges less than without the shock (or is at the floor)
    assert np.array_equal(irf["f1"][:3], irf["cf1"][:3])
    assert irf["f1"][3] < irf["cf1"][3] or irf["cf1"][3] == 0
    v = m6.deviation_verdict(irf, 0.9, pre=3)
    assert isinstance(v.gain, float)
