import streamlit as st
from fractional_panel import render_fractional_panel

st.set_page_config(
    page_title="B6 Fractional AI",
    page_icon="📊",
    layout="wide",
)

@st.fragment(run_every=2)
def render():
    render_fractional_panel()

render()
