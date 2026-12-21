"""Page registry: one entry per module, grouped the way the project brief groups them.

app.py turns these into st.Page objects in a top navigation bar. The overview uses the same list for its
module cards, so a module is registered in one place only.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import streamlit as st

from ui import phase2, tab_1a, tab_1b, tab_1c, tab_2a, tab_2b, tab_4


@dataclass
class Entry:
    code: str
    title: str
    icon: str
    section: str
    render: Callable
    question: str
    owner: str
    live: bool = True
    page: object = None   # the st.Page, filled in by build()


ENTRIES = [
    Entry("1A", "Fare game", ":material/grid_on:", "Module 1 · One-shot games", tab_1a.render,
          "Two fleets set fares at once. Which fares survive, and where is the equilibrium?", "Kulathunga W. P. M. W."),
    Entry("1B", "Surge & entry", ":material/account_tree:", "Module 1 · One-shot games", tab_1b.render,
          "The platform sets surge, then fleets decide to enter an event zone. What is the credible plan?",
          "Vishmani P. C."),
    Entry("1C", "Congestion", ":material/traffic:", "Module 1 · One-shot games", tab_1c.render,
          "Every driver takes the fastest road. How much time does selfish routing waste?", "Wijerathne R. M. N. S."),
    Entry("2A", "Repeated geometry", ":material/hexagon:", "Module 2 · Repeated games", tab_2a.render,
          "Fleets meet every day. Which average profits can they sustain?", "Karunarathna W. K."),
    Entry("2B", "Collusion", ":material/handshake:", "Module 2 · Repeated games", tab_2b.render,
          "How patient must fleets be to keep fares high without a contract?", "Vinoth V."),
    Entry("3", "Learning", ":material/model_training:", "Phase 2 · Modules 3–6", phase2.render_3,
          "Fleets learn fares by trial. Do they settle on an equilibrium or keep cycling?", "Wijerathne R. M. N. S.",
          live=False),
    Entry("4", "Bayesian auction", ":material/gavel:", "Phase 2 · Modules 3–6", tab_4.render,
          "Drivers know only their own cost. How should each bid for a ride?", "Karunarathna W. K."),
    Entry("5", "Carpool Shapley", ":material/groups:", "Phase 2 · Modules 3–6", phase2.render_5,
          "Riders share cars. Which fare splits are stable, and which are fair?", "Vinoth V.", live=False),
    Entry("6", "Stress tests", ":material/shield:", "Phase 2 · Modules 3–6", phase2.render_6,
          "Can bidding rings beat the auction, and do learning fleets collude on their own?",
          "Wijesekera H. T. J.", live=False),
]
SECTIONS = ["Module 1 · One-shot games", "Module 2 · Repeated games", "Phase 2 · Modules 3–6"]


def _pager(k: int) -> None:
    """Previous / next links at the bottom of a module page."""
    st.write("")
    c1, _, c2 = st.columns([1, 2, 1])
    if k > 0:
        e = ENTRIES[k - 1]
        c1.page_link(e.page, label=f"{e.code} {e.title}", icon=":material/arrow_back:")
    if k + 1 < len(ENTRIES):
        e = ENTRIES[k + 1]
        c2.page_link(e.page, label=f"{e.code} {e.title}", icon=":material/arrow_forward:")


def build(params, overview_render: Callable) -> dict:
    """st.Page objects grouped by section, for st.navigation."""
    def make(k: int):
        def run():
            ENTRIES[k].render(params)
            _pager(k)
        return run

    for k, e in enumerate(ENTRIES):
        label = f"{e.code} · {e.title}" + ("" if e.live else " (soon)")
        e.page = st.Page(make(k), title=label, icon=e.icon, url_path=f"module-{e.code.lower()}")
    home = st.Page(lambda: overview_render(params), title="Overview", icon=":material/dashboard:",
                   url_path="", default=True)
    pages = {"": [home]}
    for s in SECTIONS:
        pages[s] = [e.page for e in ENTRIES if e.section == s]
    return pages
