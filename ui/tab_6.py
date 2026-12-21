import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from gt import m6_stress as m6
from gt.m1a_normal_form import build_payoffs
from gt.params import DomainParams
from ui import diagrams
from ui.style import (AQUA, BLUE, INK_2, MUTED, ORANGE, RED, YELLOW, card, chart, how_to_read, module_header,
                      show_badge, how_it_works)


@st.cache_data(show_spinner="Simulating bidding rings over 4,000 rides...")
def _ring(n, lo, hi, reserve):
    return m6.bidding_ring(n=n, lo=lo, hi=hi, reserve=reserve, draws=4000, seed=0)


@st.cache_data(show_spinner="Training Q-learning fleets...")
def _qlearn(p: DomainParams, m, gamma, alpha, steps, seeds):
    return m6.q_learning_seeds(p, m=m, seeds=seeds, steps=steps, alpha=alpha, gamma=gamma)


def _ring_section(p: DomainParams) -> None:
    with card("1 · Bidding ring against the ride auction",
              "The platform buys one ride from N drivers with private costs. A ring of k drivers agrees that only "
              "its cheapest member bids. Each driver alone still has no reason to lie, but the group does."):
        c1, c2, c3 = st.columns(3)
        n = c1.slider("Drivers bidding N", 5, 20, 10, key="6_n")
        lo, hi = c2.slider("Driver cost range θ (Rs per trip)", 100, 1000, (250, 650), 10, key="6_theta",
                           help="Each driver's cost is uniform on this range and known only to that driver.")
        reserve = c3.slider("Reserve price r (Rs)", int(lo), int(hi), int(lo + 0.75 * (hi - lo)), 10, key="6_r",
                            help="The platform never pays more than r and rejects any bid above it.")
        k = st.slider("Ring size k (colluding drivers)", 1, n, min(5, n), key="6_k")
        r = _ring(n, float(lo), float(hi), float(reserve))
        i = k - 1
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Honest second-price payment", f"Rs {r.pay_sp[0]:,.0f}")
        k2.metric(f"With a ring of {k}", f"Rs {r.pay_sp[i]:,.0f}", delta=f"{r.pay_sp[i] - r.pay_sp[0]:+,.0f}",
                  delta_color="inverse")
        k3.metric("Ring's extra profit per ride", f"Rs {r.gain_sp[i]:,.0f}",
                  help="Average over all rides, compared with every ring member bidding honestly.")
        k4.metric(f"With reserve r = Rs {reserve:,}", f"Rs {r.pay_sp_r[i]:,.0f}",
                  delta=f"{r.pay_sp_r[i] - r.pay_sp[i]:+,.0f} vs no reserve", delta_color="inverse")
        if r.gain_sp[i] > 1:
            show_badge(False, f"A ring of {k} raises the platform's price by "
                              f"{(r.pay_sp[i] / r.pay_sp[0] - 1) * 100:.1f}%: truthful is not collusion-proof")
        else:
            show_badge(True, "No gain from this ring")
        if r.unserved_r[i] > 0.005:
            show_badge(None, f"The reserve leaves {r.unserved_r[i] * 100:.1f}% of rides unbought "
                             f"(honest bidding: {r.honest_unserved_r * 100:.1f}%)")

        c1, c2 = st.columns(2)
        with c1:
            fig = go.Figure()
            fig.add_scatter(x=r.ks, y=r.pay_sp, name="Second-price (VCG)", mode="lines+markers",
                            line=dict(color=BLUE, width=2))
            fig.add_scatter(x=r.ks, y=r.pay_sp_r, name=f"Second-price, reserve Rs {reserve:,}", mode="lines+markers",
                            line=dict(color=AQUA, width=2))
            fig.add_scatter(x=r.ks, y=r.pay_fp, name="First-price", mode="lines+markers",
                            line=dict(color=ORANGE, width=2, dash="dot"))
            fig.add_vline(x=k, line=dict(color=MUTED, width=1, dash="dot"))
            fig.update_layout(title="What the platform pays per ride", xaxis_title="Ring size k",
                              yaxis_title="Rs per ride", hovermode="x unified")
            fig.update_traces(hovertemplate="Rs %{y:,.0f}")
            chart(fig, 360, key="6_pay")
        with c2:
            fig = go.Figure()
            fig.add_scatter(x=r.ks, y=r.gain_sp, name="Second-price (VCG)", mode="lines+markers",
                            line=dict(color=BLUE, width=2))
            fig.add_scatter(x=r.ks, y=r.gain_sp_r, name="Second-price with reserve", mode="lines+markers",
                            line=dict(color=AQUA, width=2))
            fig.add_scatter(x=r.ks, y=r.gain_fp, name="First-price", mode="lines+markers",
                            line=dict(color=ORANGE, width=2, dash="dot"))
            fig.add_vline(x=k, line=dict(color=MUTED, width=1, dash="dot"))
            fig.update_layout(title="Ring's extra profit per ride", xaxis_title="Ring size k",
                              yaxis_title="Rs per ride", hovermode="x unified")
            fig.update_traces(hovertemplate="Rs %{y:,.1f}")
            chart(fig, 360, key="6_gain")
        st.latex(r"p^{SP}=\min\{\theta_{(2)},\,r\},\qquad \Delta p=\mathbb{E}\big[p^{ring}-p^{honest}\big]")
        st.latex(r"\theta^{ring}_{(2)}=\text{second lowest cost after removing all ring members but the cheapest}")
        how_to_read("The ring only gains when its two cheapest members would have been the two lowest bids, because "
                    "then the price is set by the next honest driver instead of a ring member. That happens rarely for "
                    "small rings and almost always when most drivers join, so the curves bend upward. In the "
                    "first-price auction the ring's bidder must also guess the honest bids, so it gains less. A reserve "
                    "price caps the worst case at r, at the cost of sometimes not buying the ride. The Module 4 "
                    "truthfulness result holds for one driver at a time; it says nothing about groups.")


def _fare(fares, idx):
    return np.asarray(fares)[np.asarray(idx)]


def _q_section(p: DomainParams) -> None:
    with card("2 · Q-learning fleets on the daily fare game",
              "Two pricing algorithms learn from profit alone. Each sees yesterday's fares and never talks to the "
              "other. Do they find the Module 2B collusion on their own?"):
        c1, c2, c3, c4, c5 = st.columns(5)
        m = c1.segmented_control("Stage game", [3, 4], default=4, key="6_m",
                                 format_func=lambda k: f"{k} × {k}") or 4
        gamma = c2.slider("Discount γ", 0.50, 0.99, float(p.delta), 0.01, key="6_gamma",
                          help="How much each algorithm values future profit. Plays the role of patience δ in 2B.")
        alpha = c3.slider("Learning rate α", 0.05, 0.50, 0.15, 0.05, key="6_alpha")
        steps = c4.select_slider("Training days", [50_000, 100_000, 200_000, 400_000], value=200_000, key="6_steps",
                                 format_func=lambda x: f"{x:,}")
        seeds = c5.slider("Independent runs", 1, 8, 5, key="6_seeds")
        res = _qlearn(p, int(m), float(gamma), float(alpha), int(steps), int(seeds))
        g = build_payoffs(p, int(m))
        L, F = g.labels, g.fares
        idx = np.array([r.delta_index for r in res])
        r0 = res[0]
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Competitive profit π_NE", f"Rs {r0.pi_ne:,.0f}", help="Best pure stage Nash equilibrium, per fleet.")
        k2.metric("Collusive profit π_M", f"Rs {r0.pi_m:,.0f}", help="Joint-profit maximum, per fleet.")
        k3.metric("Learned profit π̄ (mean of runs)", f"Rs {np.mean([r.pi_bar for r in res]):,.0f}")
        k4.metric("Collusion index Δ", f"{np.nanmean(idx):.2f}", help="0 = competitive, 1 = full collusion. "
                  f"Runs: {', '.join(f'{x:.2f}' for x in idx)}")
        mean_idx = float(np.nanmean(idx))
        show_badge(True if mean_idx < 0.2 else (None if mean_idx < 0.5 else False),
                   "Learned fares stay near competition" if mean_idx < 0.2 else
                   ("Partial tacit collusion" if mean_idx < 0.5 else "Algorithms learned to collude without talking"))
        st.latex(r"Q_i(s,a_i)\leftarrow(1-\alpha)Q_i(s,a_i)+\alpha\Big[u_i(a_i,a_j)+\gamma\max_{a'}Q_i(s',a')\Big],"
                 r"\quad s=(a_1,a_2)_{t-1},\quad \varepsilon_t=e^{-\beta t},\qquad "
                 r"\Delta=\frac{\bar\pi-\pi^{NE}}{\pi^{M}-\pi^{NE}}")

        c1, c2 = st.columns([1.6, 1])
        with c1:
            pick = st.selectbox("Run shown", range(len(res)), key="6_run",
                                index=int(np.argmax([x.delta_index for x in res])),
                                format_func=lambda s: f"Run {s + 1} · Δ = {res[s].delta_index:.2f} · learned "
                                                      + " → ".join(f"{L[a]}/{L[b]}" for a, b in res[s].cycle))
            r = res[pick]
            x = (np.arange(len(r.path)) + 1) * (r.steps // len(r.path))
            fig = go.Figure()
            fig.add_scatter(x=x, y=r.path[:, 0], name="F1 average fare", line=dict(color=BLUE, width=1.5))
            fig.add_scatter(x=x, y=r.path[:, 1], name="F2 average fare", line=dict(color=ORANGE, width=1.5))
            ne_cells = [c for c in range(m) if np.isclose((g.A[c, c] + g.B[c, c]) / 2, r.pi_ne)]
            if ne_cells:
                fig.add_hline(y=F[ne_cells[0]], line=dict(dash="dash", color=INK_2, width=1),
                              annotation_text="Stage Nash fare", annotation_font_color=INK_2)
            mc = int(np.argmax([(g.A[c, c] + g.B[c, c]) for c in range(m)]))
            fig.add_hline(y=F[mc], line=dict(dash="dot", color=RED, width=1),
                          annotation_text="Collusive fare", annotation_font_color=RED, annotation_position="bottom right")
            fig.update_layout(title="Fares while learning (average over each 1,000-day window)",
                              xaxis_title="Training day", yaxis_title="Rs per trip", xaxis_tickformat=",",
                              yaxis_tickformat=",", hovermode="x unified")
            chart(fig, 360, key="6_path")
        with c2:
            fig = go.Figure(go.Bar(x=[f"Run {s + 1}" for s in range(len(res))], y=idx, marker_color=BLUE,
                                   hovertemplate="%{x}<br>Δ %{y:.2f}<extra></extra>"))
            fig.add_hline(y=1, line=dict(dash="dot", color=RED, width=1), annotation_text="Full collusion",
                          annotation_font_color=RED)
            fig.add_hline(y=0, line=dict(color=INK_2, width=1))
            fig.update_layout(title="Collusion index by run", yaxis_title="Δ", yaxis_range=[min(-0.1, idx.min() - 0.1), 1.15])
            chart(fig, 410, key="6_idx")

    with card("3 · Deviation test: is it real collusion?",
              "Force F1 to undercut for one day on the learned path and let both algorithms react. Collusion means "
              "F2 punishes the cut and both return to high fares afterwards, as in a 2B trigger strategy."):
        irf = m6.impulse_response(r, horizon=12, pre=3)
        v = m6.deviation_verdict(irf, gamma, pre=3)
        c1, c2, c3 = st.columns(3)
        with c1:
            show_badge(v.retaliates, "F2 punishes the undercut" if v.retaliates else "F2 does not react")
        with c2:
            show_badge(v.unprofitable, f"Undercutting loses Rs {-v.gain:,.0f} (discounted)" if v.unprofitable
                       else f"Undercutting gains Rs {v.gain:,.0f} (discounted)")
        with c3:
            show_badge(v.returns, "Fares return to the learned path" if v.returns else "Fares do not return")
        t = irf["t"]
        fig = go.Figure()
        fig.add_vrect(x0=-0.5, x1=0.5, fillcolor=YELLOW, opacity=0.15, line_width=0, annotation_text="Forced cut",
                      annotation_position="top left", annotation_font_color=INK_2)
        fig.add_scatter(x=t, y=_fare(F, irf["cf1"]), name="Without the cut", mode="lines",
                        line=dict(color=MUTED, width=2, dash="dot", shape="hv"))
        fig.add_scatter(x=t, y=_fare(F, irf["f1"]), name="F1 fare", mode="lines+markers",
                        line=dict(color=BLUE, width=2, shape="hv"), marker=dict(size=8))
        fig.add_scatter(x=t, y=_fare(F, irf["f2"]), name="F2 fare", mode="lines+markers",
                        line=dict(color=ORANGE, width=2, shape="hv"), marker=dict(size=8, symbol="diamond"))
        fig.update_layout(title=f"Impulse response, run {pick + 1}", xaxis_title="Day (0 = forced undercut)",
                          yaxis_title="Rs per trip", yaxis_tickformat=",", hovermode="x unified")
        chart(fig, 360, key="6_irf")
        st.dataframe(pd.DataFrame({"Day": t, "F1 fare": [L[a] for a in irf["f1"]], "F2 fare": [L[a] for a in irf["f2"]],
                                   "F1 profit": [f"{u:,.0f}" for u in irf["u1"]],
                                   "F1 profit without cut": [f"{u:,.0f}" for u in irf["cu1"]]}),
                     hide_index=True, width="stretch", height=250)
        how_to_read("High learned fares alone do not prove collusion; the algorithms might simply have failed to learn. "
                    "The test (Calvano et al., 2020) is the reaction to a cheat. If F2's algorithm cuts its own fare "
                    "the day after F1 undercuts, and both drift back to the old fares, the high fares are held up by "
                    "a reward and punishment scheme, exactly the logic of the Module 2B trigger strategies, but "
                    "found by trial and error with no agreement. Higher γ (more patience) makes this more likely.")


def render(p: DomainParams) -> None:
    module_header("6", "Stress tests: rings and algorithmic collusion",
                  "Can drivers beat the platform's truthful auction by bidding as a group, and can pricing "
                  "algorithms learn to keep fares high without ever talking?",
                  ["Bidding rings", "VCG collusion", "Reserve price", "Multi-agent Q-learning", "Collusion index",
                   "Impulse response"], "Wijesekera H. T. J.")
    how_it_works(diagrams.M6, "Two attacks on the market: a ring of drivers, and pricing algorithms that learn on their own.")
    _ring_section(p)
    _q_section(p)
