"""Module 3 checks: learners on textbook games and the N-fleet fare game."""
import numpy as np
import pytest

from gt import m1a_normal_form as m1a
from gt import m2a_repeated as m2a
from gt import m3_learning as m3
from gt.params import DomainParams


@pytest.mark.parametrize("m", [3, 4, 5, 6])
def test_two_fleet_fare_game_matches_1a(m):
    p = DomainParams()
    g, ref = m3.FareGame(p, 2, m), m1a.build_payoffs(p, m)
    A = np.array([[g.payoff(np.array([i, j]))[0] for j in range(m)] for i in range(m)])
    B = np.array([[g.payoff(np.array([i, j]))[1] for j in range(m)] for i in range(m)])
    assert np.allclose(A, ref.A) and np.allclose(B, ref.B)


def test_regret_matching_regret_decays_on_rps():
    r = m3.run(m3.rock_paper_scissors(), "Regret matching", 5000, seed=0)
    assert r.regret[-1].max() < 0.05
    assert r.regret[-1].max() < r.regret[499].max() or r.regret[499].max() < 0.05


def test_hedge_regret_rate_on_rps():
    r = m3.run(m3.rock_paper_scissors(), "Hedge", 5000, seed=0)
    slope, _ = m3.regret_fit(r)
    assert r.regret[-1].max() < 0.05 and slope < -0.3


def test_fictitious_play_finds_rps_mixed_equilibrium():
    r = m3.run(m3.rock_paper_scissors(), "Fictitious play", 20000, seed=0)
    assert np.allclose(r.freq[-1], 1 / 3, atol=0.03)


def test_fictitious_play_cycles_in_hotspot_chase():
    r = m3.run(m3.hotspot_chase(DomainParams()), "Fictitious play", 20000, seed=0)
    assert m3.oscillation(r) > 0.1                 # empirical mix keeps moving
    lengths = m3.run_lengths(r)
    assert lengths[-3:].mean() > 5 * lengths[:3].mean()   # each lap is longer than the last


def test_fictitious_play_settles_on_a_stage_ne_in_fare_game():
    g = m3.FareGame(DomainParams(), 2, 3)
    r = m3.run(g, "Fictitious play", 5000, seed=1)
    final = tuple(int(x) for x in r.actions[-1])
    ref = m1a.build_payoffs(DomainParams(), 3)
    assert final in m1a.pure_nash(ref.A, ref.B) and m3.oscillation(r) < 0.02


def test_no_regret_payoff_above_minmax():
    p = DomainParams()
    ref = m1a.build_payoffs(p, 3)
    mu1, mu2, *_ = m2a.mixed_minmax(ref.A, ref.B)
    r = m3.run(m3.FareGame(p, 2, 3), "Regret matching", 5000, seed=3)
    assert (r.avg_payoff[-1] >= np.array([mu1, mu2]) - np.maximum(r.regret[-1], 0) - 1e-6).all()


def test_ten_fleets_twenty_thousand_rounds_is_fast():
    r = m3.run(m3.FareGame(DomainParams(), 10, 6), "Regret matching", 20000, seed=0)
    assert r.actions.shape == (20000, 10) and r.seconds < 5
