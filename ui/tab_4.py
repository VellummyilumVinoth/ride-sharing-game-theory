import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from gt import m4_mechanism as m4
from gt.params import DomainParams
from ui import diagrams
from ui.style import (AQUA, BLUE, GREEN, INK, MUTED, ORANGE, card, chart, coming_soon, how_it_works, how_to_read,
                      module_header, show_badge)


@st.cache_data(show_spinner="Simulating auctions over the type draws...")
def _auctions(n, dist, draws):
    return m4.simulate_auctions(n, dist, draws)


@st.cache_data(show_spinner=False)
def _best_response(theta_i, n, dist):
    bids = np.linspace(theta_i, dist.hi, 121)
    mc, exact = m4.expected_utility_vs_bid(theta_i, bids, n, dist)
    return bids, mc, exact, m4.win_probability(bids, n, dist)


def render(p: DomainParams) -> None:
    module_header("4", "Bayesian games: the first-price ride auction",
                  "Drivers know their own trip cost but nobody else's. How should a driver bid when the platform "
                  "buys a ride from the cheapest bidder?",
                  ["Incomplete information", "Types θᵢ ~ F", "Strategy sᵢ: Θᵢ → Aᵢ", "Expected utility Uᵢ",
                   "Bayesian Nash equilibrium", "First-price auction"],
                  "Karunarathna W. K.")
    how_it_works(diagrams.M4_BAYES, "Private costs and simultaneous bids, in the lecture's three steps: payoffs, "
                                    "strategies, expected utility.")

    with card("1 · The Bayesian game", "Nature draws every driver's cost θᵢ for one 10 km trip. Each driver sees "
                                      "only its own cost, then all drivers bid at the same time."):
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
                       "cut to the cost range. This is the lecture's 'relaxing constraints' case: any distribution, "
                       "any increasing strategy.")
        s1, s2, s3 = st.columns(3)
        with s1:
            st.markdown("**Step 1 · Payoffs (ex post)**")
            st.latex(r"u_i(b;\theta)=\begin{cases}b_i-\theta_i & b_i<\min_{j\ne i}b_j\\ "
                     r"\tfrac{b_i-\theta_i}{2} & \text{tie}\\ 0 & \text{otherwise}\end{cases}")
        with s2:
            st.markdown("**Step 2 · Strategies**")
            st.latex(r"s_i:\Theta_i\to A_i")
            st.latex(r"\Theta_i=[\theta_{\min},\theta_{\max}],\quad A_i=[0,\infty)")
        with s3:
            st.markdown("**Step 3 · Expected utility**")
            st.latex(r"U_i(b,s_{-i}(\cdot)\mid\theta_i)=(b-\theta_i)\,P\bigl(\min_{j\ne i}s_j(\theta_j)>b\bigr)")

    sim = _auctions(n, dist, draws)
    with card("2 · The Bayesian Nash equilibrium",
              "Every type of every driver bids its best response, given the other drivers' equilibrium strategies."):
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Average payment to the winner", f"Rs {sim.fpa_pay.mean():,.0f}")
        k2.metric("Average cost of the winner", f"Rs {sim.win_cost.mean():,.0f}")
        k3.metric("Average markup", f"Rs {(sim.fpa_pay - sim.win_cost).mean():,.0f}",
                  help="What the winning driver earns above its own cost: the value of private information.")
        k4.metric("Cheapest driver wins", f"{sim.fpa_efficient:.0%}", help=f"Share of {draws:,} type draws.")
        st.latex(r"s_i^*(\theta_i)\in\arg\max_{b}\,U_i\bigl(b,s^*_{-i}(\cdot)\mid\theta_i\bigr)\ \Rightarrow\ "
                 r"b^*(\theta_i)=\theta_i+\frac{\theta_{\max}-\theta_i}{N}\ \text{(Uniform, linear } b=a+c\,\theta)")
        if kind == "Normal":
            st.latex(r"b^*(\theta_i)=\theta_i+\frac{\int_{\theta_i}^{\theta_{\max}}\bigl(1-F(x)\bigr)^{N-1}dx}"
                     r"{\bigl(1-F(\theta_i)\bigr)^{N-1}}\quad\text{(any } F\text{)}")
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
            fig.add_histogram(x=sim.win_cost, name="Winner's cost", marker_color=MUTED, opacity=0.55, nbinsx=40)
            fig.add_histogram(x=sim.fpa_pay, name="Payment (BNE bid)", marker_color=BLUE, opacity=0.7, nbinsx=40)
            fig.update_layout(barmode="overlay", title=f"Monte Carlo over {draws:,} type draws",
                              xaxis_title="Rs per ride", yaxis_title="Draws")
            chart(fig, 360, key="4_pay")
        how_to_read("Each driver bids above its cost. The markup is largest for cheap drivers when few drivers "
                    "compete, and it shrinks as N grows because a high bid is more likely to be undercut. The bid "
                    "rises with the cost, so the cheapest driver always wins.")

    with card("3 · Why b* is a best response",
              "Fix every rival on b*, then let one driver try every bid. This is the lecture's expected payoff "
              "optimisation: chance of winning × surplus if it wins."):
        theta_i = st.slider("Driver's true cost θᵢ (Rs)", int(lo), int(hi) - 10, int(lo + 0.35 * (hi - lo)), 5,
                            key="4_theta_i")
        bids, mc, exact, win = _best_response(float(theta_i), n, dist)
        b_star = float(m4.bne_bid(theta_i, n, dist))
        best = bids[mc.argmax()]
        fig = make_subplots(rows=1, cols=3, horizontal_spacing=0.08,
                            subplot_titles=("1 · Chance of winning P(win | b)", "2 · Surplus if it wins b − θᵢ",
                                            "3 · Expected profit Uᵢ"))
        fig.add_scatter(x=bids, y=win, name="P(win | b)", line=dict(color=BLUE, width=2), row=1, col=1)
        fig.add_scatter(x=bids, y=bids - theta_i, name="b − θᵢ", line=dict(color=ORANGE, width=2), row=1, col=2)
        fig.add_scatter(x=bids, y=exact, name="Exact Uᵢ", line=dict(color=GREEN, width=2), row=1, col=3)
        fig.add_scatter(x=bids, y=mc, name="Monte Carlo (20,000 rival draws)", mode="markers",
                        marker=dict(color=INK, size=4), row=1, col=3)
        for c in (1, 2, 3):
            fig.add_vline(x=b_star, line=dict(color=INK, dash="dash", width=1), row=1, col=c)
            fig.update_xaxes(title_text="Own bid b (Rs)", row=1, col=c)
        fig.update_layout(showlegend=False, hovermode="x unified")
        chart(fig, 330, key="4_br")
        show_badge(abs(best - b_star) <= (bids[1] - bids[0]) * 2 + 1,
                   f"The simulated best bid Rs {best:,.0f} matches the equilibrium bid b* = Rs {b_star:,.0f}")
        how_to_read("Bidding more raises the profit if the driver wins (middle) but lowers the chance of winning "
                    "(left). Their product peaks at b*(θᵢ) (right, dashed line), so no type gains by leaving the "
                    "strategy. This is the procurement version of the lecture's first-price auction, where two "
                    "bidders with values on U[0, 1] bid v/2.")

    coming_soon("Central control: VCG mechanism and Pigouvian tolls", "Mechanism Design & Central Control",
                ["A second-price (VCG) ride auction for 5 to 20 drivers, with a plot of driver utility over every "
                 "misreported cost θ̂ᵢ to show truthfulness and individual rationality.",
                 "Pigouvian tolls τₑ = xₑ* t′ₑ(xₑ*) on the Module 1C roads, to remove the Price of Anarchy."])
