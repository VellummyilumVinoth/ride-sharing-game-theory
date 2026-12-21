"""Game-Theoretic Simulation Dashboard: Urban Ride-Sharing Ecosystem (CS5824, Group I).

Run with:  streamlit run app.py
"""
import streamlit as st

st.set_page_config(page_title="Ride-Sharing Strategy Lab", page_icon=":material/local_taxi:", layout="wide",
                   initial_sidebar_state="expanded")

from ui import common, nav, style, tab_overview  # noqa: E402

style.inject_css()
params = common.sidebar()
page = st.navigation(nav.build(params, tab_overview.render), position="top")
page.run()
style.footer()
