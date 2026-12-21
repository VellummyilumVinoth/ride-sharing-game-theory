import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from gt import m5_coalitions as m5
from gt.params import DomainParams
from ui import diagrams
from ui.style import (AQUA, BLUE, INK_2, MUTED, ORANGE, SERIES, VIOLET, YELLOW, card, chart, how_to_read,
                      module_header, show_badge, how_it_works)


def _carpool(n, max_km, seed, F, r, h, seats) -> m5.Carpool:
    return m5.make_riders(n, max_km, seed, F=F, r=r, h=h, seats=seats)


@st.cache_data(show_spinner="Building every coalition and solving the core LP...")
def _exact(n, max_km, seed, F, r, h, seats):
    cp = _carpool(n, max_km, seed, F, r, h, seats)
    cost, v = m5.coalition_tables(cp)
    phi = m5.shapley_exact(v, n)
    core = m5.core_lp(cost, n, target=cp.standalone() - phi)
    mc = m5.shapley_monte_carlo(cp, 5000, seed=seed)
    return cost, v, core, phi, mc.marginals


@st.cache_data(show_spinner="Timing exact and Monte Carlo Shapley...")
def _benchmark(max_km, seed, F, r, h, seats, n_perm):
    return m5.benchmark(range(4, 19, 2), (8, 12, 25, 35, 50), n_perm, seed, max_km=max_km, F=F, r=r, h=h,
                        seats=seats)


@st.cache_data(show_spinner="Estimating Shapley fares for a large carpool...")
def _large(n, max_km, seed, F, r, h, seats, n_perm):
    cp = _carpool(n, max_km, seed, F, r, h, seats)
    res = m5.shapley_monte_carlo(cp, n_perm, seed=seed)
    return cp, res.phi, res.stderr, res.seconds


@st.cache_data(show_spinner="Testing the core for many rider draws...")
def _core_sweep(max_km, F, r, h, seats, draws=20):
    rows = []
    for n in range(4, 15):
        ok = sum(m5.core_lp(m5.coalition_tables(_carpool(n, max_km, s, F, r, h, seats))[0], n).nonempty
                 for s in range(draws))
        rows.append((n, ok / draws))
    return rows


def _corridor_figure(cp: m5.Carpool) -> go.Figure:
    """Riders on the corridor, coloured by the car that carries them in the grand coalition."""
    order = np.argsort(-cp.x, kind="stable")
    car = np.empty(cp.n, dtype=int)
    car[order] = np.arange(cp.n) // cp.seats
    above = np.empty(cp.n, dtype=bool)
    above[order] = np.arange(cp.n) % 2 == 0    # alternate labels above and below so close riders stay readable
    fig = go.Figure()
    fig.add_shape(type="line", x0=0, x1=cp.x.max() + 1, y0=0, y1=0, line=dict(color=MUTED, width=6))
    for g in range(car.max() + 1):
        idx = np.where(car == g)[0]
        fig.add_scatter(x=cp.x[idx], y=np.zeros(len(idx)), mode="markers+text", name=f"Car {g + 1}",
                        text=[f"R{i + 1}" for i in idx],
                        textposition=["top center" if above[i] else "bottom center" for i in idx],
                        marker=dict(size=16, color=SERIES[g % len(SERIES)], line=dict(color="#fff", width=2)),
                        hovertemplate="%{text}: %{x:.1f} km from Fort<extra>Car " + str(g + 1) + "</extra>")
    fig.add_annotation(x=0, y=0, text="Fort", showarrow=False, xshift=-22, font=dict(color=INK_2))
    fig.update_layout(title="Riders along Galle Road and the car that picks each one up",
                      xaxis=dict(title="Distance from Fort (km)", autorange="reversed", zeroline=False),
                      yaxis=dict(visible=False, range=[-1, 1.4]), hovermode="closest")
    return fig


def render(p: DomainParams) -> None:
    module_header("5", "Carpool fares: the core and the Shapley value",
                  "Riders heading to Fort can share cars and split the bill. Which splits keep every group happy "
                  "to stay in the carpool, and what is each rider's fair share?",
                  ["Characteristic function v(S)", "Core (LP with 2ᴺ − 1 constraints)", "Least core",
                   "Exact Shapley value", "Monte Carlo permutations"], "Vinoth V.")
    how_it_works(diagrams.M5, "From where riders live to what each group saves, then a stable split and a fair split.")

    with card("1 · The carpool", "Riders live along one corridor and all travel to Fort. Fares per km follow the "
                                 "surge multiplier σ in the sidebar."):
        c1, c2, c3 = st.columns(3)
        n = c1.slider("Riders N", 4, 14, 12, key="5_n", help="The brief asks for 8 to 12 riders for the exact methods.")
        seats = c1.slider("Seats per car", 2, 6, 4, key="5_seats")
        max_km = c2.slider("Farthest pickup (km from Fort)", 6, 30, 20, key="5_km")
        seed = c2.number_input("Rider draw (seed)", 0, 999, 1, key="5_seed",
                               help="Changes where the riders live. Try 0, 1 and 2.")
        F = c3.slider("Flag-down fare per car F (Rs)", 100, 300, 150, 10, key="5_F")
        h = c3.slider("Pickup detour per extra rider h (Rs)", 0, 100, 40, 5, key="5_h",
                      help="Kept at or below F, so filling a car is always cheaper than calling another one.")
        r = m5.RATE_PER_KM * p.sigma
        cp = _carpool(n, float(max_km), int(seed), float(F), r, float(h), seats)
        cost, v, core, phi, marg = _exact(n, float(max_km), int(seed), float(F), r, float(h), seats)
        full = 2 ** n - 1
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Everyone rides alone", f"Rs {cp.standalone().sum():,.0f}")
        k2.metric("Carpool bill c(N)", f"Rs {cost[full]:,.0f}")
        k3.metric("Savings v(N)", f"Rs {v[full]:,.0f}",
                  delta=f"{v[full] / cp.standalone().sum():.0%} cheaper")
        k4.metric("Cars needed", f"{-(-n // seats)}", help=f"Fare per km r = σ × Rs 75 = Rs {r:,.0f}.")
        chart(_corridor_figure(cp), 260, key="5_corridor")
        st.latex(r"c(S)=F\,G+r\sum_{g=0}^{G-1}x_{(g\,s+1)}+h\,(|S|-G),\quad G=\left\lceil |S|/s\right\rceil,"
                 r"\qquad v(S)=\sum_{i\in S}c(\{i\})-c(S)")
        how_to_read("A car costs the flag-down fare F, the per-km fare for its farthest rider, and a detour charge h "
                    "for each extra pickup. The cheapest way to carry a group sorts its riders by distance and fills "
                    "cars from the farthest rider inwards (x₍₁₎ ≥ x₍₂₎ ≥ ...). v(S) is what the group S saves "
                    "compared with everyone taking a car alone.")

    with card("2 · Is there a stable split? The core",
              f"A linear program over all {core.n_constraints:,} coalition constraints (2ᴺ − 1 for N = {n})."):
        shap_cost = cp.standalone() - phi
        splits = {"Shapley value": shap_cost, "Least core (LP)": core.allocation,
                  "Equal split": m5.equal_split(cp, cost[full]),
                  "Proportional to solo fare": m5.proportional_split(cp, cost[full])}
        k1, k2, k3 = st.columns(3)
        k1.metric("Least-core ε*", f"Rs {0.0 if abs(core.epsilon) < 0.05 else core.epsilon:,.1f}",
                  help="The smallest amount every coalition must be subsidised so that no group wants to leave. "
                       "The core is non-empty exactly when ε* ≤ 0.")
        k2.metric("Constraints", f"{core.n_constraints:,}")
        k3.metric("LP solve time", f"{core.seconds * 1000:,.0f} ms")
        if core.nonempty:
            show_badge(True, "The core is non-empty: some split of the bill keeps every group of riders in the carpool")
        else:
            ex, mask = m5.max_excess(core.allocation, cost)
            who = [f"R{i + 1}" for i in range(n) if mask >> i & 1]
            show_badge(False, f"The core is empty: whatever the split, some group would save by booking its own cars "
                              f"(the least-core split still overcharges {', '.join(who)} by Rs {ex:,.1f})")
        rows = []
        for name, y in splits.items():
            ex, mask = m5.max_excess(y, cost)
            rows.append({"Split": name, "In the core": "yes" if ex <= 1e-6 else "no",
                         "Worst overcharge y(S) − c(S)": f"Rs {ex:,.1f}",
                         "Group that would leave": "none" if ex <= 1e-6 else
                         ", ".join(f"R{i + 1}" for i in range(n) if mask >> i & 1)})
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        st.latex(r"\min_{y,\varepsilon}\ \varepsilon\quad\text{s.t.}\quad \sum_{i\in S}y_i\le c(S)+\varepsilon\ \ "
                 r"\forall\,\emptyset\ne S\subsetneq N,\qquad \sum_{i\in N}y_i=c(N)")
        with st.expander("How often is the core empty? 20 random rider draws for each N", icon=":material/bar_chart:"):
            sweep = _core_sweep(float(max_km), float(F), r, float(h), seats)
            fig = go.Figure(go.Bar(x=[s[0] for s in sweep], y=[s[1] for s in sweep], marker_color=BLUE,
                                   hovertemplate="N = %{x}<br>non-empty in %{y:.0%} of draws<extra></extra>"))
            fig.update_layout(title=f"Share of draws with a non-empty core ({seats} seats per car)",
                              xaxis_title="Riders N", yaxis_title="Share of draws", yaxis_tickformat=".0%",
                              yaxis_range=[0, 1])
            chart(fig, 320, key="5_core_sweep")
            st.caption("The core tends to be empty when the riders do not fill the cars evenly. A smaller group "
                       "that fills its cars exactly beats the grand carpool's share, so no split can satisfy "
                       "everyone.")

    with card("3 · Fair fares: the Shapley value",
              "Each rider pays their solo fare minus their average contribution to the group's savings."):
        order = np.argsort(-cp.x, kind="stable")
        names = [f"R{i + 1} · {cp.x[i]:.1f} km" for i in order]
        fig = go.Figure()
        fig.add_bar(x=names, y=cp.standalone()[order], name="Solo fare c({i})", marker_color=MUTED, opacity=0.45)
        fig.add_bar(x=names, y=shap_cost[order], name="Shapley fare", marker_color=BLUE)
        fig.add_bar(x=names, y=core.allocation[order], name="Least-core fare closest to Shapley",
                    marker_color=ORANGE)
        fig.update_layout(title="Fare each rider pays (farthest rider first)", yaxis_title="Rs",
                          yaxis_tickformat=",", barmode="group", hovermode="x unified")
        fig.update_traces(hovertemplate="Rs %{y:,.0f}")
        chart(fig, 380, key="5_fares")
        st.dataframe(pd.DataFrame({
            "Rider": [f"R{i + 1}" for i in order], "Distance (km)": cp.x[order],
            "Solo fare (Rs)": cp.standalone()[order].round(0), "Shapley saving φᵢ (Rs)": phi[order].round(1),
            "Shapley fare (Rs)": shap_cost[order].round(1), "Least-core fare (Rs)": core.allocation[order].round(1),
        }), hide_index=True, width="stretch")
        st.latex(r"\varphi_i(v)=\sum_{S\subseteq N\setminus\{i\}}\frac{|S|!\,(N-|S|-1)!}{N!}"
                 r"\bigl[v(S\cup\{i\})-v(S)\bigr],\qquad \text{fare}_i=c(\{i\})-\varphi_i(v)")
        show_badge(abs(phi.sum() - v[full]) < 1e-6,
                   f"Efficiency: the Shapley savings add up to v(N) = Rs {v[full]:,.0f}")
        how_to_read("Riders who live far out pay the most, but they also save the most: their trip sets the route "
                    "that nearer riders join cheaply. The Shapley value is the only split that is efficient, "
                    "symmetric, additive and gives nothing to a rider who adds nothing. Being fair in this sense "
                    "does not guarantee stability, so compare its row in the core table above.")

    with card("4 · Exact vs Monte Carlo Shapley",
              "Exact Shapley needs every one of the 2ᴺ coalitions. Sampling random rider orders scales to large "
              "carpools."):
        c1, c2 = st.columns(2)
        with c1:
            checkpoints = [25, 50, 100, 200, 500, 1000, 2000, 5000]
            err = m5.running_error(marg, phi, checkpoints)
            P = np.array([e[0] for e in err])
            fig = go.Figure()
            fig.add_scatter(x=P, y=[e[1] for e in err], name="Max |error|", mode="lines+markers",
                            line=dict(color=BLUE, width=2))
            fig.add_scatter(x=P, y=[e[2] for e in err], name="RMSE", mode="lines+markers",
                            line=dict(color=ORANGE, width=2))
            fig.add_scatter(x=P, y=err[0][2] * np.sqrt(P[0] / P), name="1/√P reference",
                            line=dict(color=INK_2, dash="dot", width=1))
            fig.update_layout(title=f"Monte Carlo error against exact (N = {n})", xaxis_title="Permutations P",
                              yaxis_title="Error (Rs)", xaxis_type="log", yaxis_type="log", hovermode="x unified")
            chart(fig, 360, key="5_err")
        with c2:
            n_perm = st.select_slider("Permutations for the timing run", [2000, 5000, 10000], 2000, key="5_perm")
            ex, mc = _benchmark(float(max_km), int(seed), float(F), r, float(h), seats, n_perm)
            ne_, te_ = np.array([e[0] for e in ex]), np.array([e[1] for e in ex])
            nx = np.arange(ne_[-1], 51)
            # exact work is N 2^N: scale the largest measured run by that count
            grow = lambda N: te_[-1] * (N * 2.0 ** N) / (ne_[-1] * 2.0 ** ne_[-1])
            fig = go.Figure()
            fig.add_scatter(x=ne_, y=te_, name="Exact (measured)", mode="lines+markers", line=dict(color=BLUE, width=2))
            fig.add_scatter(x=nx, y=grow(nx), name="Exact (extrapolated, N·2ᴺ)",
                            line=dict(color=BLUE, width=1, dash="dot"))
            fig.add_scatter(x=[m[0] for m in mc], y=[m[1] for m in mc], name=f"Monte Carlo, {n_perm:,} permutations",
                            mode="lines+markers", line=dict(color=AQUA, width=2))
            fig.update_layout(title="Runtime", xaxis_title="Riders N", yaxis_title="Seconds", yaxis_type="log",
                              yaxis_exponentformat="power", hovermode="x unified",
                              legend=dict(orientation="v", x=0.02, y=0.98, yanchor="top"))
            chart(fig, 360, key="5_time")
        st.caption(f"At N = 50 the exact method would need about 2⁵⁰ ≈ 10¹⁵ coalitions, roughly "
                   f"{grow(50) / 3.15e7:,.0f} years at the measured speed (and far more memory than a laptop has). "
                   f"The permutation estimator stays efficient (each order's contributions add up to v(N)).")

        c1, c2 = st.columns([1, 3])
        big_n = c1.select_slider("Large carpool N", [25, 30, 40, 50], 50, key="5_big")
        big_p = c1.select_slider("Permutations", [2000, 5000, 10000], 2000, key="5_bigp")
        bcp, bphi, bse, bsec = _large(big_n, float(max_km), int(seed), float(F), r, float(h), seats, big_p)
        c1.metric("Estimation time", f"{bsec:.2f} s")
        c1.metric("Largest 95% interval", f"± Rs {1.96 * bse.max():,.1f}")
        with c2:
            o = np.argsort(-bcp.x, kind="stable")
            fig = go.Figure(go.Scatter(x=bcp.x[o], y=(bcp.standalone() - bphi)[o], mode="markers",
                                       error_y=dict(type="data", array=1.96 * bse[o], color=VIOLET, thickness=1),
                                       marker=dict(color=VIOLET, size=7), name="Shapley fare",
                                       hovertemplate="%{x:.1f} km<br>Rs %{y:,.0f}<extra></extra>"))
            fig.add_scatter(x=bcp.x[o], y=bcp.standalone()[o], mode="lines", name="Solo fare",
                            line=dict(color=YELLOW, width=2))
            fig.update_layout(title=f"Monte Carlo Shapley fares with 95% intervals (N = {big_n})",
                              xaxis_title="Distance from Fort (km)", yaxis_title="Rs", yaxis_tickformat=",")
            chart(fig, 340, key="5_big_chart")
        st.latex(r"\hat\varphi_i=\frac1P\sum_{k=1}^{P}\Bigl[v\bigl(\mathrm{Pre}_i(\pi_k)\cup\{i\}\bigr)-"
                 r"v\bigl(\mathrm{Pre}_i(\pi_k)\bigr)\Bigr],\qquad \mathrm{SE}(\hat\varphi_i)=\frac{s_i}{\sqrt P}")
        how_to_read("Each random rider order π adds riders one by one; a rider's contribution is how much the "
                    "savings grow when they join the riders before them, Preᵢ(π). Averaging over P orders gives "
                    "an unbiased estimate whose error shrinks like 1/√P (the dotted reference line).")
