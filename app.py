"""Entry point for the Moodle Learning Analytics Streamlit application."""

from __future__ import annotations

import streamlit as st

from src.ui import render_dashboard


def main() -> None:
    st.set_page_config(
        page_title="Learning Analytics Dashboard | Moodle Risk",
        page_icon="📊",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    render_dashboard()


if __name__ == "__main__":
    main()
