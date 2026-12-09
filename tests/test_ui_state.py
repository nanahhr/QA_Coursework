"""Tests for session_state persistence and UI pipeline helpers."""

from __future__ import annotations

from datetime import datetime
from unittest.mock import patch

import streamlit as st

from scripts.train_model import generate_sample_moodle_logs, train_and_save_model
from src.config import MODEL_PATH, RISK_LEVELS, SAMPLE_DATA_PATH
from src.features import compute_student_features
from src.model import RiskPredictor
from src.parser import filter_moodle_logs, parse_moodle_logs
from src.state import init_session_state, reset_loaded_data, sync_selected_student
from src.ui import _build_student_timeline_figure


def test_session_state_initialization_and_student_persistence() -> None:
    """Verify state defaults and that selected_student persists across filter updates."""
    fake_state: dict[str, object] = {}
    with patch.object(st, "session_state", fake_state):
        init_session_state()
        assert fake_state["exclude_service_accounts"] is True
        assert fake_state["exclude_log_events"] is True
        assert fake_state["selected_risk_levels"] == list(RISK_LEVELS)
        assert fake_state["selected_student"] is None

        students = ["Коваленко Анна", "Петренко Богдан", "Іваненко Тарас"]
        sync_selected_student(students)
        assert fake_state["selected_student"] == "Коваленко Анна"

        # User selects another student and adjusts filters
        fake_state["selected_student"] = "Петренко Богдан"
        fake_state["search_query"] = "Іваненко"
        fake_state["selected_risk_levels"] = ["Red"]
        fake_state["deadline_enabled"] = True

        # Re-initializing on rerun must NOT overwrite existing user choices
        init_session_state()
        sync_selected_student(students)
        assert fake_state["selected_student"] == "Петренко Богдан"
        assert fake_state["search_query"] == "Іваненко"
        assert fake_state["selected_risk_levels"] == ["Red"]
        assert fake_state["deadline_enabled"] is True

        # If selected student disappears from dataset, fall back to first available
        sync_selected_student(["Коваленко Анна", "Іваненко Тарас"])
        assert fake_state["selected_student"] == "Коваленко Анна"


def test_end_to_end_sample_pipeline_all_risk_zones() -> None:
    """Verify sample Moodle logs produce Green, Yellow, and Red predictions end-to-end."""
    if not MODEL_PATH.exists():
        train_and_save_model(model_path=MODEL_PATH, n_per_class=200, seed=42)
    if not SAMPLE_DATA_PATH.exists():
        generate_sample_moodle_logs(output_path=SAMPLE_DATA_PATH, seed=42)

    raw_df, stats = parse_moodle_logs(SAMPLE_DATA_PATH)
    filtered_df, filtered_stats = filter_moodle_logs(
        raw_df,
        base_stats=stats,
        exclude_service_accounts=True,
        exclude_log_events=True,
    )
    assert filtered_stats.excluded_service_rows > 0
    assert filtered_stats.excluded_log_rows > 0

    features_df = compute_student_features(
        filtered_df, deadline=datetime(2026, 11, 25, 23, 59)
    )
    preds = RiskPredictor(MODEL_PATH).predict(features_df)

    zones = set(preds["risk_level"].unique())
    assert {"Green", "Yellow", "Red"}.issubset(zones)


def test_reset_loaded_data_clears_state_and_rotates_uploader_key() -> None:
    """Verify Clear resets loaded data, error, selection, and increments uploader key."""
    fake_state: dict[str, object] = {}
    with patch.object(st, "session_state", fake_state):
        init_session_state()
        assert fake_state["uploader_key_version"] == 0

        fake_state["raw_logs_df"] = "dummy_df"
        fake_state["parse_stats"] = "dummy_stats"
        fake_state["loaded_source_key"] = "upload:logs.csv:123"
        fake_state["loaded_file_name"] = "logs.csv"
        fake_state["use_sample_data"] = True
        fake_state["selected_student"] = "Коваленко Анна"
        fake_state["upload_error"] = ("Помилка", [])
        fake_state["search_query"] = "Анна"

        reset_loaded_data(clear_uploader=True)

        assert fake_state["raw_logs_df"] is None
        assert fake_state["parse_stats"] is None
        assert fake_state["loaded_source_key"] is None
        assert fake_state["loaded_file_name"] is None
        assert fake_state["use_sample_data"] is False
        assert fake_state["selected_student"] is None
        assert fake_state["upload_error"] is None
        assert fake_state["uploader_key_version"] == 1
        assert fake_state["search_query"] == "Анна"


def test_single_day_timeline_figure_has_visible_stacked_bar_width() -> None:
    """Verify 1-day student activity chart sets explicit bar width so bars don't disappear."""
    import pandas as pd

    logs = pd.DataFrame(
        [
            {"Time": pd.Timestamp("2026-11-25 10:00:00"), "Component": "File"},
            {"Time": pd.Timestamp("2026-11-25 10:15:00"), "Component": "File"},
            {"Time": pd.Timestamp("2026-11-25 11:00:00"), "Component": "Assignment"},
        ]
    )
    fig = _build_student_timeline_figure(logs, "Сидоренко Аліна")
    assert fig is not None
    assert fig.layout.barmode == "stack"
    assert len(fig.data) == 2
    assert all(trace.width == 43_200_000 for trace in fig.data)
