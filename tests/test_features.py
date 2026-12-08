"""Unit tests for student feature calculation and procrastination scoring."""

from __future__ import annotations

from datetime import datetime, timedelta

import pandas as pd

from src.features import compute_student_features


def _make_event(user: str, dt: datetime, component: str, event_name: str = "Course module viewed") -> dict[str, object]:
    return {
        "Time": pd.Timestamp(dt),
        "User full name": user,
        "Affected user": "-",
        "Event context": "Course: QA",
        "Component": component,
        "Event name": event_name,
        "Description": "desc",
        "Origin": "web",
        "IP address": "127.0.0.1",
    }


def test_feature_counts_and_procrastination_without_deadline() -> None:
    base = datetime(2026, 11, 1, 10, 0, 0)
    rows: list[dict[str, object]] = []

    # Steady student spread across 10 days
    for d in range(0, 20, 2):
        rows.append(_make_event("Steady Student", base + timedelta(days=d), "File"))
        rows.append(_make_event("Steady Student", base + timedelta(days=d, hours=1), "Assignment"))
    rows.append(_make_event("Steady Student", base + timedelta(days=10), "Quiz"))
    rows.append(_make_event("Steady Student", base + timedelta(days=12), "Forum"))

    # Crammer student: all events in the final 6 hours
    end_dt = base + timedelta(days=20)
    for m in range(6):
        rows.append(_make_event("Crammer Student", end_dt - timedelta(hours=5 - m * 0.5), "File"))
    rows.append(_make_event("Crammer Student", end_dt - timedelta(minutes=20), "Assignment"))

    df = pd.DataFrame(rows)
    features = compute_student_features(df, deadline=None).set_index("student_name")

    steady = features.loc["Steady Student"]
    assert steady["total_events"] == 22
    assert steady["active_days"] == 10
    assert steady["material_views"] == 10
    assert steady["assignment_events"] == 10
    assert steady["quiz_events"] == 1
    assert steady["forum_events"] == 1
    assert steady["interactive_events"] == 12

    crammer = features.loc["Crammer Student"]
    assert crammer["last_24h_share"] == 1.0
    assert crammer["procrastination_index"] > steady["procrastination_index"]
    assert crammer["procrastination_index"] >= 0.6


def test_procrastination_with_explicit_deadline() -> None:
    deadline = datetime(2026, 11, 20, 23, 59, 0)
    rows = [
        # Early student: works 6-8 days before deadline
        _make_event("Early Bird", deadline - timedelta(days=8), "File"),
        _make_event("Early Bird", deadline - timedelta(days=6), "Assignment"),
        _make_event("Early Bird", deadline - timedelta(days=5), "Quiz"),
        # Late student: works only 2 hours before and 1 hour after deadline
        _make_event("Last Minute", deadline - timedelta(hours=2), "File"),
        _make_event("Last Minute", deadline - timedelta(minutes=30), "Assignment"),
        _make_event("Last Minute", deadline + timedelta(hours=1), "Quiz"),
    ]
    df = pd.DataFrame(rows)
    features = compute_student_features(df, deadline=deadline).set_index("student_name")

    assert features.loc["Early Bird", "last_24h_share"] == 0.0
    assert features.loc["Last Minute", "last_24h_share"] == 1.0
    assert features.loc["Last Minute", "procrastination_index"] > 0.85
    assert features.loc["Early Bird", "procrastination_index"] < 0.20


def test_short_logs_identical_timestamps_and_nat_handling() -> None:
    single_ts = datetime(2026, 11, 25, 12, 0, 0)
    # 1. Single event log (log_start == log_end)
    single_df = pd.DataFrame([_make_event("Single Event Student", single_ts, "File")])
    single_features = compute_student_features(single_df)
    assert len(single_features) == 1
    row = single_features.iloc[0]
    assert row["total_events"] == 1
    assert row["active_days"] == 1
    assert row["procrastination_index"] == 0.85
    assert row["avg_gap_hours"] > 0

    # 2. Two events at exact same timestamp + one NaT row
    same_ts_df = pd.DataFrame(
        [
            _make_event("Twin Event Student", single_ts, "File"),
            _make_event("Twin Event Student", single_ts, "Assignment"),
            {
                **_make_event("Twin Event Student", single_ts, "Quiz"),
                "Time": pd.NaT,
            },
        ]
    )
    twin_features = compute_student_features(same_ts_df)
    assert len(twin_features) == 1
    twin_row = twin_features.iloc[0]
    assert twin_row["total_events"] == 2
    assert twin_row["avg_gap_hours"] == 0.0
    assert twin_row["max_gap_days"] == 0.0

    # 3. All-NaT DataFrame returns empty feature table cleanly
    all_nat_df = pd.DataFrame([{**_make_event("Ghost", single_ts, "File"), "Time": pd.NaT}])
    assert compute_student_features(all_nat_df).empty
