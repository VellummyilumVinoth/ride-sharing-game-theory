import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from gt import m2a_repeated as m2a
from gt import m3_learning as m3
from gt.m1a_normal_form import support_enumeration
from gt.params import DomainParams
from ui import diagrams
from ui.style import (AQUA, BLUE, INK, INK_2, ORANGE, RED, SERIES, card, chart, how_to_read, module_header,
                      show_badge, how_it_works)

SCENARIOS = {
    "fare": "Fare game from 1A (settles down)",
    "chase": "Hotspot chase (keeps cycling)",
}
ALGO_COLOUR = {"Fictitious play": BLUE, "Regret matching": ORANGE, "Hedge": AQUA}


def _game(p: DomainParams, scenario: str, n: int, m: int) -> m3.Game:
    return m3.FareGame(p, n, m) if scenario == "fare" else m3.hotspot_chase(p)


@st.cache_data(show_spinner="Simulating the learners...", max_entries=8)
def _runs(p: DomainParams, scenario: str, n: int, m: int, T: int, seed: int) -> dict[str, m3.Run]:
    g = _game(p, scenario, n, m)
    return {alg: m3.run(g, alg, T, seed=seed) for alg in m3.ALGORITHMS}


def _idx(T: int, points: int = 500) -> np.ndarray:
    """Plot points spread evenly on a log scale of rounds (early rounds move fastest)."""
    return np.unique(np.geomspace(1, T, points).astype(int)) - 1


def _bounds_n2(g: m3.Game):
    """Stage NE, mixed minmax and the best joint fare pair for a two-player game."""
    A = np.array([[g.counterfactual(np.array([i, j]))[0, i] for j in range(g.m)] for i in range(g.m)])
    B = np.array([[g.counterfactual(np.array([i, j]))[1, j] for j in range(g.m)] for i in range(g.m)])
    eqs, _ = support_enumeration(A, B)
    mu1, mu2, *_ = m2a.mixed_minmax(A, B)
    joint = np.unravel_index((A + B).argmax(), A.shape)
    return A, B, eqs, (mu1, mu2), joint


def render(p: DomainParams) -> None:
    module_header("3", "Learning dynamics: fleets that adapt",
                  "Real fleets do not solve for equilibrium. They adjust fares from experience, day after day. "
                  "Does that learning settle on a Nash equilibrium, and how fast does regret disappear?",
                  ["Fictitious play", "Regret matching", "Hedge (multiplicative weights)", "External regret",
                   "O(1/√T) decay", "Shapley cycling"],
                  "Wijerathne R. M. N. S.")
    how_it_works(diagrams.M3, "Each day every fleet updates from what happened and picks tomorrow's fare.")

    with card("1 · Set up the learners", "Every fleet uses the same rule. Each round it sees what every fare would "
                                         "have earned against the rivals' actual fares."):
        c1, c2, c3 = st.columns([1.4, 1, 1])
        scenario = c1.radio("Stage game", list(SCENARIOS), format_func=SCENARIOS.get, key="3_scen")
        if scenario == "fare":
            n = c2.slider("Fleets N", 2, 10, 2, key="3_n")
            m = c3.segmented_control("Fare levels m", [3, 4, 5, 6], default=3, key="3_m") or 3
        else:
            n, m = 2, 3
            c2.caption("F1 earns when it waits at the same hotspot as F2 (it picks up F2's overflow). F2 earns "
                       "when it waits one hotspot down the loop Fort → Kollupitiya → Bambalapitiya → Fort.")
        c1, c2, c3 = st.columns([1.4, 1, 1])
        T = c1.select_slider("Rounds T (days)", [5000, 10000, 15000, 20000], value=10000, key="3_T")
        alg = c2.selectbox("Learner shown in detail", m3.ALGORITHMS, key="3_alg")
        seed = c3.number_input("Random seed", 0, 999, 1, key="3_seed")

    g = _game(p, scenario, n, m)
    runs = _runs(p, scenario, n, m, int(T), int(seed))
    r = runs[alg]
    labels = g.labels
    slope, _ = m3.regret_fit(r)
    osc = m3.oscillation(r)
    settled = osc < 0.02

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Worst average regret", f"Rs {max(r.regret[-1].max(), 0):,.1f}",
              help="max over fleets of r_i^T, in Rs per hour. 0 means no single fixed fare would have done better.")
    k2.metric("Regret decay exponent", "already 0" if np.isnan(slope) else f"t^{slope:.2f}",
              help="Slope of log regret against log t. −0.5 or steeper is the O(1/√T) rate.")
    k3.metric("Swing in late frequencies", f"{osc:.3f}",
              help="Largest change of any empirical fare share of F1 over the second half of the run.")
    k4.metric("Simulation time", f"{sum(x.seconds for x in runs.values()):.1f} s",
              help=f"All three learners, N = {n}, T = {T:,}.")
    show_badge(settled, f"{alg}: empirical strategies settle down" if settled
               else f"{alg}: empirical strategies keep moving (no convergence)")

    idx = _idx(r.T)
    rounds = idx + 1
    with card("2 · Strategy paths", "Share of days on which a fleet has charged each fare so far (its empirical "
                                    "mixed strategy). Log scale on rounds so the early learning is visible."):
        c1, c2 = st.columns([1.5, 1])
        with c1:
            who = st.selectbox("Fleet", range(n), format_func=lambda i: f"F{i + 1}", key="3_who") if n > 2 else 0
            fig = go.Figure()
            for k, lab in enumerate(labels):
                fig.add_scatter(x=rounds, y=r.freq[idx, who, k], name=lab, line=dict(color=SERIES[k], width=2),
                                hovertemplate=f"{lab}: %{{y:.3f}}<extra></extra>")
            fig.update_layout(title=f"F{who + 1} under {alg.lower()}", xaxis_title="Round t (log scale)",
                              yaxis_title="Share of rounds", xaxis_type="log", yaxis_range=[0, 1.02],
                              hovermode="x unified")
            chart(fig, 380, key="3_freq")
        with c2:
            if scenario == "chase" or m == 3:
                fig = go.Figure()
                for a_name, run in runs.items():
                    pts = run.freq[idx, 0]
                    fig.add_trace(go.Scatterternary(a=pts[:, 0], b=pts[:, 1], c=pts[:, 2], mode="lines",
                                                    name=a_name, line=dict(color=ALGO_COLOUR[a_name], width=2)))
                    fig.add_trace(go.Scatterternary(a=[pts[-1, 0]], b=[pts[-1, 1]], c=[pts[-1, 2]], mode="markers",
                                                    marker=dict(color=ALGO_COLOUR[a_name], size=9),
                                                    showlegend=False, hoverinfo="skip"))
                fig.update_layout(title="F1's empirical mix (simplex)", ternary=dict(
                    aaxis=dict(title=labels[0]), baxis=dict(title=labels[1]), caxis=dict(title=labels[2]),
                    bgcolor="#ffffff"), margin=dict(l=40, r=40, t=70, b=60), legend=dict(orientation="h", y=-0.15, yanchor="top", x=0))
                chart(fig, 380, key="3_tern")
            else:
                last = pd.DataFrame(r.freq[-1], columns=labels, index=[f"F{i + 1}" for i in range(n)])
                fig = go.Figure()
                for k, lab in enumerate(labels):
                    fig.add_bar(x=last.index, y=last[lab], name=lab, marker_color=SERIES[k])
                fig.update_layout(barmode="stack", title=f"Final mix of every fleet (round {T:,})",
                                  yaxis_title="Share of rounds", yaxis_range=[0, 1])
                chart(fig, 380, key="3_final")
        if scenario == "fare" and n > 2:
            st.caption("With more than two fleets, fictitious play best responds to the empirical distribution of "
                       "the rivals' past fare profiles. For two fleets this is exactly classic fictitious play.")

    with card("3 · Regret decay", "Average external regret rᵢᵗ: how much more a fleet would have earned by "
                                  "charging the single best fixed fare every day, given what the rivals did."):
        lo, hi = g.payoff_range()
        t_all = np.arange(1, r.T + 1)
        fig = go.Figure()
        floor = 1e-3
        for a_name, run in runs.items():
            y = np.maximum(run.regret[idx].max(axis=1), floor)
            fig.add_scatter(x=rounds, y=y, name=a_name, line=dict(color=ALGO_COLOUR[a_name], width=2),
                            hovertemplate="Rs %{y:,.2f}<extra>" + a_name + "</extra>")
        ref = (hi - lo) * np.sqrt(g.m - 1) / np.sqrt(t_all[idx])
        fig.add_scatter(x=rounds, y=ref, name="Δ√(m−1)/√t (regret matching bound)",
                        line=dict(color=INK_2, width=1.5, dash="dash"))
        fig.update_layout(title="Worst fleet's average regret", xaxis_title="Round t", yaxis_title="Rs per hour",
                          xaxis_type="log", yaxis_type="log", hovermode="x unified")
        chart(fig, 400, key="3_regret")
        rows = []
        for a_name, run in runs.items():
            s, c = m3.regret_fit(run)
            rows.append({"Learner": a_name, "Final worst regret (Rs/h)": f"{max(run.regret[-1].max(), 0):,.2f}",
                         "Fitted exponent": "regret is 0" if np.isnan(s) else f"{s:.2f}",
                         "Late swing in F1 mix": f"{m3.oscillation(run):.3f}", "Time (s)": f"{run.seconds:.2f}"})
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        st.latex(r"r_i^T=\max_{a\in A_i}\frac{1}{T}\sum_{t=1}^{T}\Big[u_i(a,a_{-i}^t)-u_i(a^t)\Big],\qquad "
                 r"s_i^{t+1}(a)=\frac{[R_i^t(a)]^+}{\sum_{a'}[R_i^t(a')]^+}\ \text{(regret matching)}")
        st.latex(r"a_i^{t+1}\in\arg\max_{a}\sum_{s\le t}u_i(a,a_{-i}^s)\ \text{(fictitious play)},\qquad "
                 r"s_i^{t+1}(a)\propto\exp\Big(\eta\sum_{s\le t}\tilde u_i(a,a_{-i}^s)\Big)\ \text{(Hedge)}")
        how_to_read("Both axes are logarithmic, so a rate t^(−1/2) is a straight line with slope −1/2, parallel to "
                    "the dashed guide. Regret matching and Hedge promise this rate against any rivals. Fictitious "
                    "play has no such promise: in the hotspot chase its regret stays well above the others. Lines "
                    "that drop to the bottom mean regret reached zero (the fleet already plays its best fixed fare).")

    with card("4 · Learned profits against the theory", "Average profit per hour after T rounds, compared with "
                                                        "the Module 1A equilibria and the Module 2A minmax floor."):
        if n == 2:
            A, B, eqs, mu, joint = _bounds_n2(g)
            fig = go.Figure()
            for a_name, run in runs.items():
                fig.add_bar(x=["F1", "F2"], y=run.avg_payoff[-1], name=a_name, marker_color=ALGO_COLOUR[a_name])
            fig.add_scatter(x=["F1", "F2"], y=list(mu), mode="markers", name="Mixed minmax μᵢ (2A)",
                            marker=dict(symbol="line-ew-open", size=60, line=dict(color=RED, width=3)))
            fig.add_scatter(x=["F1", "F2"], y=[A[joint], B[joint]], mode="markers",
                            name=f"Best joint pair {labels[joint[0]]} / {labels[joint[1]]}",
                            marker=dict(symbol="line-ew-open", size=60, line=dict(color=INK, width=3)))
            fig.update_layout(barmode="group", title="Average profit per hour", yaxis_title="Rs per hour",
                              yaxis_tickformat=",", legend=dict(orientation="h", y=-0.15, yanchor="top", x=0))
            c1, c2 = st.columns([1.5, 1])
            with c1:
                chart(fig, 380, key="3_pay")
            with c2:
                st.dataframe(pd.DataFrame(
                    [{"Stage NE (1A)": ("pure " if e.is_pure else "mixed ") +
                      ", ".join(f"{labels[k]} {x:.2f}" for k, x in enumerate(e.p) if x > 1e-6),
                      "F1 Rs/h": f"{e.u1:,.0f}", "F2 Rs/h": f"{e.u2:,.0f}"} for e in eqs]),
                    hide_index=True, width="stretch")
                ok = all((run.avg_payoff[-1] >= np.array(mu) - np.maximum(run.regret[-1], 0) - 1e-6).all()
                         for a_name, run in runs.items() if a_name != "Fictitious play")
                show_badge(ok, "No-regret learners earn at least μᵢ minus their regret")
                st.caption("Why: with two fleets, a fleet's average profit is at least its best fixed fare against "
                           "the rival's empirical mix minus regret, and that best response is never below μᵢ.")
        else:
            ne = m3.symmetric_pure_ne(g)
            best_k = max(range(g.m), key=lambda k: m3.symmetric_payoff(g, k))
            fig = go.Figure()
            for a_name, run in runs.items():
                fig.add_bar(x=[f"F{i + 1}" for i in range(n)], y=run.avg_payoff[-1], name=a_name,
                            marker_color=ALGO_COLOUR[a_name])
            for k in ne:
                fig.add_hline(y=m3.symmetric_payoff(g, k), line=dict(color=RED, dash="dash", width=1.5),
                              annotation_text=f"Everyone {labels[k]} (stage NE)", annotation_font_color=INK_2)
            fig.add_hline(y=m3.symmetric_payoff(g, best_k), line=dict(color=INK, dash="dot", width=1.5),
                          annotation_text=f"Everyone {labels[best_k]} (best for all)", annotation_font_color=INK_2)
            fig.update_layout(barmode="group", title=f"Average profit per hour, {n} fleets", yaxis_title="Rs per hour",
                              yaxis_tickformat=",", legend=dict(orientation="h", y=-0.15, yanchor="top", x=0))
            chart(fig, 380, key="3_pay_n")
            st.caption("Symmetric stage equilibria: " + (", ".join(f"everyone charges {labels[k]}" for k in ne)
                                                         if ne else "none in pure fares") + ".")

    if scenario == "chase":
        with card("5 · Why fictitious play never settles", "Length of each stretch in which F1 stays at the same "
                                                           "hotspot. The stretches keep getting longer."):
            runs_len = m3.run_lengths(runs["Fictitious play"], 0)
            fig = go.Figure()
            fig.add_scatter(x=np.arange(1, len(runs_len) + 1), y=runs_len, mode="lines+markers",
                            line=dict(color=BLUE, width=2), marker=dict(size=6), name="Stretch length",
                            hovertemplate="Stretch %{x}: %{y:,} days<extra></extra>")
            fig.update_layout(title="F1 under fictitious play", xaxis_title="Stretch number",
                              yaxis_title="Days at one hotspot (log scale)", yaxis_type="log")
            chart(fig, 340, key="3_runs")
            how_to_read("F1 follows F2, F2 runs one hotspot ahead, so their best responses chase each other around "
                        "the loop. Each lap takes longer than the last because the empirical counts grow, so the "
                        "empirical mix circles the unique equilibrium (1/3, 1/3, 1/3) without ever reaching it "
                        "(Shapley 1964). Regret matching and Hedge still drive regret to zero, but what they converge "
                        "to is a coarse correlated equilibrium, not a Nash equilibrium.")
    else:
        st.caption(f"Most rounds end on a stage Nash equilibrium of the fare game. Which one depends on the learner "
                   f"and the first rounds: change the seed to see different equilibria selected. Payoffs come from "
                   f"the shared sidebar sliders (Q = {p.Q:,.0f}, β = {p.beta}, K = {p.K:,.0f}).")
