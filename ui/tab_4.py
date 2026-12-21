import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from gt import m1c_congestion as m1c
from gt import m4_mechanism as m4
from gt.params import DomainParams
from ui import diagrams
from ui.style import (AQUA, BLUE, DIV_SCALE, INK, INK_2, MUTED, ORANGE, card, chart, how_to_read, module_header,
                      show_badge, how_it_works)

NODE_NAME = {"O": "Maharagama", "A": "Nugegoda", "B": "Rajagiriya", "C": "Kirulapana", "D": "Fort (CBD)"}


@st.cache_data(show_spinner="Simulating auctions over the type draws...")
def _auctions(n, dist, draws):
    return m4.simulate_auctions(n, dist, draws)


@st.cache_data(show_spinner=False)
def _best_response(theta_i, n, dist):
    bids = np.linspace(theta_i, dist.hi, 121)
    mc, exact = m4.expected_utility_vs_bid(theta_i, bids, n, dist)
    return bids, mc, exact


@st.cache_data(show_spinner="Scanning every true cost against every report...")
def _grids(n, k, dist):
    g = np.linspace(dist.lo, dist.hi, 41)
    return g, m4.utility_grid(g, g, n, k, dist, "vcg"), m4.utility_grid(g, g, n, k, dist, "pay_as_bid")


@st.cache_data(show_spinner=False)
def _tolls(fly, d, cap):
    return m1c.network(fly, cap), m4.toll_outcome(fly, d, cap)


@st.cache_data(show_spinner="Solving 30 demand levels with and without tolls...")
def _toll_sweep(cap):
    ds = np.linspace(100, 5000, 30)
    return ds, m4.toll_sweep(ds, cap)


def _route_name(edges, pth):
    return " → ".join([NODE_NAME[edges[pth[0]].tail]] + [NODE_NAME[edges[i].head] for i in pth])


def render(p: DomainParams) -> None:
    module_header("4", "Bayesian auctions and central control",
                  "Drivers know their own trip cost but the platform does not. How should the platform buy rides "
                  "so drivers tell the truth, and how can it price roads so selfish routing stops wasting time?",
                  ["Bayesian Nash equilibrium", "First-price auction", "VCG mechanism", "DSIC and IR",
                   "Pigouvian tolls"],
                  "Karunarathna W. K.")
    how_it_works(diagrams.M4, "Private costs, simultaneous bids, and the two payment rules; tolls fix the 1C traffic.")

    with card("Private costs", "Nature draws each driver's cost θᵢ for one 10 km trip. Each driver sees only "
                               "its own cost, then all drivers bid at the same time."):
        c1, c2, c3, c4 = st.columns(4)
        n = c1.slider("Drivers bidding N", 5, 20, 10, key="4_n")
        lo, hi = c2.slider("Cost range [θmin, θmax] (Rs)", 100, 800, (200, 500), 10, key="4_range")
        kind = c3.radio("Cost distribution F", ["Uniform", "Normal"], horizontal=True, key="4_kind")
        draws = c4.select_slider("Monte Carlo draws", [1000, 2000, 5000, 10000], 2000, key="4_draws")
        if hi - lo < 20:
            st.warning("Widen the cost range.")
            return
        sd = (hi - lo) / 5
        dist = m4.TypeDist("uniform" if kind == "Uniform" else "normal", float(lo), float(hi),
                           float(p.c) if lo < p.c < hi else (lo + hi) / 2, sd)
        if kind == "Normal":
            st.caption(f"Normal with mean Rs {dist.mu:,.0f} (the sidebar trip cost c) and spread Rs {sd:,.0f}, "
                       "cut to the cost range.")

    sim = _auctions(n, dist, draws)
    with card("1 · First-price auction: the Bayesian Nash equilibrium",
              "The cheapest bid wins and is paid its own bid. Each driver adds a markup that shrinks as more "
              "drivers compete."):
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Average payment, first price", f"Rs {sim.fpa_pay.mean():,.0f}")
        k2.metric("Average payment, second price", f"Rs {sim.spa_pay.mean():,.0f}",
                  delta=f"{sim.spa_pay.mean() - sim.fpa_pay.mean():+,.1f}", delta_color="off",
                  help="Revenue equivalence: both formats cost the platform the same on average.")
        k3.metric("Average cost of the winner", f"Rs {sim.win_cost.mean():,.0f}")
        k4.metric("Cheapest driver wins", f"{sim.fpa_efficient:.0%}", help=f"Share of {draws:,} type draws.")
        st.latex(r"b^*(\theta_i)=\theta_i+\frac{\int_{\theta_i}^{\theta_{\max}}\bigl(1-F(x)\bigr)^{N-1}dx}"
                 r"{\bigl(1-F(\theta_i)\bigr)^{N-1}}\quad\text{(Uniform: }\ \theta_i+\tfrac{\theta_{\max}-\theta_i}{N}\text{)}")
        c1, c2 = st.columns(2)
        with c1:
            th = np.linspace(lo, hi, 200)
            fig = go.Figure()
            fig.add_scatter(x=th, y=th, name="Bid = cost", line=dict(color=MUTED, dash="dot", width=1.5))
            for nn, col in zip(sorted({5, n, 20}), (AQUA, BLUE, ORANGE)):
                fig.add_scatter(x=th, y=m4.bne_bid(th, nn, dist), name=f"N = {nn}" + (" (chosen)" if nn == n else ""),
                                line=dict(color=col, width=3 if nn == n else 2))
            fig.update_layout(title="Equilibrium bid b*(θ)", xaxis_title="Driver's true cost θ (Rs)",
                              yaxis_title="Bid (Rs)", hovermode="x unified")
            chart(fig, 360, key="4_bid")
        with c2:
            fig = go.Figure()
            fig.add_histogram(x=sim.fpa_pay, name="First price (BNE)", marker_color=BLUE, opacity=0.65, nbinsx=40)
            fig.add_histogram(x=sim.spa_pay, name="Second price (truthful)", marker_color=ORANGE, opacity=0.65,
                              nbinsx=40)
            fig.update_layout(barmode="overlay", title=f"Platform payment over {draws:,} draws",
                              xaxis_title="Payment per ride (Rs)", yaxis_title="Draws")
            chart(fig, 360, key="4_pay")

        theta_i = st.slider("Check one driver: true cost θᵢ (Rs)", int(lo), int(hi) - 10,
                            int(lo + 0.35 * (hi - lo)), 5, key="4_theta_i")
        bids, mc, exact = _best_response(float(theta_i), n, dist)
        b_star = float(m4.bne_bid(theta_i, n, dist))
        best = bids[mc.argmax()]
        fig = go.Figure()
        fig.add_scatter(x=bids, y=exact, name="Exact expected profit", line=dict(color=BLUE, width=2))
        fig.add_scatter(x=bids, y=mc, name="Monte Carlo (20,000 rival draws)", mode="markers",
                        marker=dict(color=ORANGE, size=5))
        fig.add_vline(x=b_star, line=dict(color=INK, dash="dash", width=1.5),
                      annotation_text=f"b* = Rs {b_star:,.0f}", annotation_font_color=INK)
        fig.update_layout(title=f"Best response of a driver with cost Rs {theta_i} when rivals play b*",
                          xaxis_title="Own bid (Rs)", yaxis_title="Expected profit per auction (Rs)",
                          hovermode="x unified")
        chart(fig, 330, key="4_br")
        show_badge(abs(best - b_star) <= (bids[1] - bids[0]) * 2 + 1,
                   f"Best bid in the simulation Rs {best:,.0f} vs equilibrium Rs {b_star:,.0f}")
        how_to_read("Uᵢ(b, s₋ᵢ(·) | θᵢ) = (b − θᵢ) · P(every rival bids above b). Bidding more raises the profit "
                    "if you win but lowers the chance of winning. The peak sits at b*(θᵢ), so no type gains by "
                    "leaving the strategy: that is the Bayesian Nash equilibrium. This is the procurement version "
                    "of the lecture's first-price auction, where two bidders with values on U[0, 1] bid v/2.")

    with card("2 · VCG: buying k rides so that truth is the best report",
              "The k cheapest reports win. Each winner is paid the harm its presence spares the others "
              "(Clarke pivot rule), which works out as the (k+1)-th lowest report."):
        k = st.slider("Rides the platform buys k", 1, n - 1, min(3, n - 1), key="4_k",
                      help="k = 1 is the second-price (Vickrey) auction.")
        rng = np.random.default_rng(int(st.number_input("Example draw", 1, 999, 1, key="4_seed")))
        theta = dist.sample(n, rng)
        res = m4.vcg(theta, k)
        order = np.argsort(theta)
        st.dataframe(pd.DataFrame({
            "Driver": [f"D{i + 1}" for i in order], "True cost θᵢ (Rs)": theta[order].round(0),
            "Wins a ride": ["yes" if i in res.winners else "" for i in order],
            "VCG payment (Rs)": [f"{res.payments[i]:,.0f}" if i in res.winners else "" for i in order],
            "Profit (Rs)": [f"{res.utilities[i]:,.0f}" if i in res.winners else "0" for i in order],
        }), hide_index=True, width="stretch", height=min(38 * (n + 1), 420))
        st.latex(r"p_i=\underbrace{\min_{x}\sum_{j\ne i}\hat\theta_j x_j}_{\text{others' cost without } i}"
                 r"-\underbrace{\sum_{j\ne i}\hat\theta_j x^*_j}_{\text{others' cost with } i},\qquad "
                 r"u_i=p_i-\theta_i\ \text{if } i \text{ wins, else } 0")

        g, Uv, Up = _grids(n, k, dist)
        truthful_best = bool(np.all(Uv.diagonal() >= Uv.max(axis=1) - 1e-6))
        ir = bool(Uv.diagonal().min() >= -1e-9)
        c1, c2 = st.columns(2)
        with c1:
            show_badge(truthful_best, "Truthful report is optimal for every true cost (DSIC)")
        with c2:
            show_badge(ir, "Truthful drivers never lose money (IR)")
        c1, c2 = st.columns(2)
        with c1:
            zmax = float(np.abs(Uv).max()) or 1.0
            fig = go.Figure(go.Heatmap(x=g, y=g, z=Uv, colorscale=DIV_SCALE, zmid=0, zmin=-zmax, zmax=zmax,
                                       colorbar=dict(title="Rs", thickness=12),
                                       hovertemplate="true Rs %{y:,.0f}<br>report Rs %{x:,.0f}<br>"
                                                     "expected profit Rs %{z:,.1f}<extra></extra>"))
            fig.add_scatter(x=g, y=g, mode="lines", name="Truthful report", line=dict(color=INK, dash="dash"))
            best_r = g[Uv.argmax(axis=1)]
            fig.add_scatter(x=best_r, y=g, mode="markers", name="Best report", marker=dict(color=INK, size=5))
            fig.update_layout(title="VCG: expected profit, true cost × report", xaxis_title="Reported cost θ̂ (Rs)",
                              yaxis_title="True cost θ (Rs)")
            chart(fig, 420, key="4_grid")
        with c2:
            row = int(np.argmin(np.abs(g - theta_i)))
            fig = go.Figure()
            fig.add_scatter(x=g, y=Uv[row], name="VCG", line=dict(color=BLUE, width=2.5))
            fig.add_scatter(x=g, y=Up[row], name="Pay your own report", line=dict(color=ORANGE, width=2))
            fig.add_vline(x=g[row], line=dict(color=INK, dash="dash", width=1.5), annotation_text="truth",
                          annotation_font_color=INK)
            fig.add_hline(y=0, line=dict(color=MUTED, width=1))
            fig.update_layout(title=f"Driver with true cost Rs {g[row]:,.0f}", xaxis_title="Reported cost θ̂ (Rs)",
                              yaxis_title="Expected profit (Rs)", hovermode="x unified")
            chart(fig, 420, key="4_line")
        how_to_read("Rivals report honestly and are redrawn 3,000 times. Under VCG every row of the heatmap peaks "
                    "on the dashed diagonal: reporting your true cost is best whatever it is, because the report "
                    "only decides whether you win, never what you are paid. If winners are paid their own report "
                    "instead (orange line), the truthful report earns exactly 0, so drivers overstate their cost. "
                    "That mechanism is not truthful.")

    with card("3 · Pigouvian tolls fix the Module 1C Price of Anarchy",
              "Charge every road the delay one more car imposes on everyone already on it, at the optimal flow."):
        c1, c2, c3 = st.columns([2, 1, 1])
        d = c1.slider("Drivers per hour", 100, 5000, 1500, 50, key="4_d")
        vot = c2.slider("Value of time (Rs/min)", 1, 30, 8, key="4_vot")
        fly = c3.toggle("Flyover open", value=True, key="4_fly")
        edges, out = _tolls(fly, float(d), p.cap_scale)
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("PoA without tolls", f"{out.poa_before:.3f}")
        k2.metric("PoA with tolls", f"{out.poa_after:.4f}", delta=f"{out.poa_after - out.poa_before:+.3f}",
                  delta_color="inverse")
        k3.metric("Average trip with tolls", f"{out.tolled.total_cost / d:.1f} min",
                  delta=f"{(out.tolled.total_cost - out.untolled.total_cost) / d:+.1f} min", delta_color="inverse")
        k4.metric("Toll revenue", f"Rs {float(out.tolls_min @ out.tolled.edge_flow) * vot:,.0f}/h")
        show_badge(abs(out.poa_after - 1) < 1e-3, "Tolled selfish routing matches the central planner")
        st.latex(r"\tau_e=x_e^*\,t_e'(x_e^*),\qquad \text{each driver minimises }\sum_{e\in P}\bigl(t_e(x_e)+\tau_e\bigr)"
                 r"\ \Rightarrow\ f^{NE}(\tau)=f^{OPT},\quad PoA=1")
        st.dataframe(pd.DataFrame({
            "Road": [e.name for e in edges],
            "Flow, no toll (veh/h)": out.untolled.edge_flow.round(0).astype(int),
            "Flow, tolled (veh/h)": out.tolled.edge_flow.round(0).astype(int),
            "Optimal flow (veh/h)": out.optimum.edge_flow.round(0).astype(int),
            "Toll (min)": out.tolls_min.round(2),
            "Toll (Rs)": (out.tolls_min * vot).round(0).astype(int),
        }), hide_index=True, width="stretch")

        ds, sw = _toll_sweep(p.cap_scale)
        c1, c2 = st.columns(2)
        with c1:
            fig = go.Figure()
            fig.add_scatter(x=ds, y=sw["poa_base"], name="No flyover, no toll", line=dict(color=BLUE, width=2))
            fig.add_scatter(x=ds, y=sw["poa_fly"], name="Flyover, no toll", line=dict(color=ORANGE, width=2))
            fig.add_scatter(x=ds, y=sw["poa_toll_fly"], name="Flyover, tolled", line=dict(color=AQUA, width=3))
            fig.add_scatter(x=ds, y=sw["poa_toll_base"], name="No flyover, tolled",
                            line=dict(color=INK_2, width=1.5, dash="dot"))
            fig.add_vline(x=d, line=dict(color=MUTED, width=1, dash="dot"))
            fig.update_layout(title="Price of Anarchy across the day", xaxis_title="Drivers per hour",
                              yaxis_title="PoA", xaxis_tickformat=",", hovermode="x unified")
            fig.update_traces(hovertemplate="%{y:.4f}")
            chart(fig, 380, key="4_poa")
        with c2:
            fig = go.Figure()
            fig.add_scatter(x=ds, y=sw["ne_base"] / ds, name="Selfish, no flyover", line=dict(color=BLUE, width=2))
            fig.add_scatter(x=ds, y=sw["ne_fly"] / ds, name="Selfish, with flyover", line=dict(color=ORANGE, width=2))
            fig.add_scatter(x=ds, y=sw["toll_fly"] / ds, name="Tolled, with flyover", line=dict(color=AQUA, width=3))
            fig.add_scatter(x=ds, y=sw["toll_base"] / ds, name="Tolled, no flyover",
                            line=dict(color=INK_2, width=1.5, dash="dot"))
            fig.add_vline(x=d, line=dict(color=MUTED, width=1, dash="dot"))
            fig.update_layout(title="Average trip time (travel only, tolls excluded)", xaxis_title="Drivers per hour",
                              yaxis_title="Minutes", xaxis_tickformat=",", hovermode="x unified")
            fig.update_traces(hovertemplate="%{y:.1f} min")
            chart(fig, 380, key="4_trip")
        how_to_read("Without tolls each driver ignores the delay it adds for others, so the flyover draws too many "
                    "cars and the PoA rises above 1 (Braess's paradox in Module 1C). With the toll τₑ every driver "
                    "pays for that extra delay, the selfish flow becomes the optimal flow at every demand level, and "
                    "the PoA line sits on 1. With tolls in place the flyover never makes trips longer. Tolls are "
                    "shown in minutes and converted to rupees with the value of time.")
