"""Session state helpers for preserving filters and selected student across UI reruns."""

from __future__ import annotations

from datetime import date, time
from typing import Any

import streamlit as st

from src.config import RISK_LEVELS


DEFAULT_STATE: dict[str, Any] = {
    "raw_logs_df": None,
    "parse_stats": None,
    "loaded_source_key": None,
    "loaded_file_name": None,
    "use_sample_data": False,
    "exclude_service_accounts": True,
    "exclude_log_events": True,
    "custom_excluded_text": "",
    "deadline_enabled": False,
    "deadline_date": date(2026, 11, 25),
    "deadline_time": time(23, 59),
    "search_query": "",
    "selected_risk_levels": list(RISK_LEVELS),
    "at_risk_only_table": False,
    "selected_student": None,
    "student_event_component_filter": "Усі компоненти",
    "upload_error": None,
    "uploader_key_version": 0,
}


def init_session_state() -> None:
    """Initialize all required Streamlit session_state keys once."""
    for key, default_val in DEFAULT_STATE.items():
        if key not in st.session_state:
            if isinstance(default_val, list):
                st.session_state[key] = list(default_val)
            else:
                st.session_state[key] = default_val


def sync_selected_student(available_students: list[str]) -> None:
    """Keep selected_student valid if data changes, without resetting unnecessarily."""
    if not available_students:
        st.session_state["selected_student"] = None
        return

    current = st.session_state.get("selected_student")
    if current not in available_students:
        st.session_state["selected_student"] = available_students[0]


def reset_loaded_data(*, clear_uploader: bool = True) -> None:
    """Clear loaded logs, errors, and student selection without dropping user settings."""
    st.session_state["raw_logs_df"] = None
    st.session_state["parse_stats"] = None
    st.session_state["loaded_source_key"] = None
    st.session_state["loaded_file_name"] = None
    st.session_state["use_sample_data"] = False
    st.session_state["selected_student"] = None
    st.session_state["student_event_component_filter"] = "Усі компоненти"
    st.session_state["upload_error"] = None
    if clear_uploader:
        st.session_state["uploader_key_version"] = int(
            st.session_state.get("uploader_key_version", 0)
        ) + 1
