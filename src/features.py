"""Feature engineering for Moodle student activity logs."""

from __future__ import annotations

from datetime import datetime
from typing import Iterable

import numpy as np
import pandas as pd

from src.config import (
    ASSIGNMENT_COMPONENTS,
    FEATURE_COLUMNS,
    FORUM_COMPONENTS,
    MATERIAL_COMPONENTS,
    QUIZ_COMPONENTS,
)


def _contains_any(series: pd.Series, tokens: Iterable[str]) -> pd.Series:
    """Case-insensitive substring check against a collection of tokens."""
    lowered = series.astype(str).str.lower()
    mask = pd.Series(False, index=series.index)
    for token in tokens:
        mask = mask | lowered.str.contains(token, regex=False)
    return mask


def _classify_events(df: pd.DataFrame) -> pd.DataFrame:
    """Annotate raw Moodle events with activity category booleans."""
    annotated = df.copy()
    comp = annotated["Component"].fillna("").astype(str)
    event_name = annotated["Event name"].fillna("").astype(str).str.lower()

    is_assignment = _contains_any(comp, ASSIGNMENT_COMPONENTS)
    is_quiz = _contains_any(comp, QUIZ_COMPONENTS)
    is_forum = _contains_any(comp, FORUM_COMPONENTS)
    is_logs = comp.str.strip().str.lower().eq("logs")

    is_material_comp = _contains_any(comp, MATERIAL_COMPONENTS)
    is_generic_view = event_name.str.contains("viewed", regex=False) & ~(
        is_assignment | is_quiz | is_forum | is_logs
    )
    is_material = is_material_comp | is_generic_view

    annotated["_is_assignment"] = is_assignment
    annotated["_is_quiz"] = is_quiz
    annotated["_is_forum"] = is_forum
    annotated["_is_material"] = is_material
    return annotated


def _compute_procrastination_metrics(
    times: pd.Series,
    log_start: pd.Timestamp,
    log_end: pd.Timestamp,
    active_days: int,
    deadline_ts: pd.Timestamp | None,
) -> tuple[float, float, float, float, float]:
    """Compute last_24h_share, avg_gap_hours, max_gap_days, procrastination_index, days_since_last."""
    sorted_times = times.dropna().sort_values().reset_index(drop=True)
    n_events = len(sorted_times)
    if n_events == 0 or pd.isna(log_start) or pd.isna(log_end):
        return 0.0, 0.0, 0.0, 0.0, 0.0

    course_span_days = max((log_end - log_start).total_seconds() / 86400.0, 1.0)

    if n_events > 1:
        diffs_hours = sorted_times.diff().dropna().dt.total_seconds() / 3600.0
        if not diffs_hours.empty:
            avg_gap_hours = float(diffs_hours.mean())
            max_inter_gap_days = float(diffs_hours.max() / 24.0)
        else:
            avg_gap_hours = 0.0
            max_inter_gap_days = 0.0
    else:
        avg_gap_hours = float(min(course_span_days * 24.0, 168.0))
        max_inter_gap_days = float(min(course_span_days, 14.0))

    last_event = sorted_times.iloc[-1]
    reference_end = deadline_ts if (deadline_ts is not None and deadline_ts > log_end) else log_end
    days_since_last = max((reference_end - last_event).total_seconds() / 86400.0, 0.0)
    max_gap_days = max(max_inter_gap_days, days_since_last)

    if deadline_ts is not None:
        window_start = deadline_ts - pd.Timedelta(hours=24)
        last_24h_or_late = sorted_times >= window_start
        after_deadline = sorted_times > deadline_ts

        last_24h_share = float(last_24h_or_late.mean())
        after_share = float(after_deadline.mean())

        hours_before_deadline = (deadline_ts - sorted_times).dt.total_seconds() / 3600.0
        median_hours_before = float(hours_before_deadline.median())
        proximity_score = float(np.clip(1.0 - (median_hours_before / 120.0), 0.0, 1.0))

        procrastination = float(
            np.clip(
                0.55 * last_24h_share
                + 0.30 * proximity_score
                + 0.15 * min(after_share * 2.0, 1.0),
                0.0,
                1.0,
            )
        )
    else:
        window_start = log_end - pd.Timedelta(hours=24)
        last_24h_share = float((sorted_times >= window_start).mean())

        student_end = sorted_times.iloc[-1]
        student_last_24h_share = float(
            (sorted_times >= (student_end - pd.Timedelta(hours=24))).mean()
        )

        if n_events == 1:
            procrastination = 0.85
        else:
            cramming_signal = max(last_24h_share, 0.70 * student_last_24h_share)
            gap_signal = float(np.clip(max_gap_days / 14.0, 0.0, 1.0))
            spread_ratio = active_days / course_span_days
            low_spread_signal = float(np.clip(1.0 - spread_ratio * 2.0, 0.0, 1.0))
            procrastination = float(
                np.clip(
                    0.45 * cramming_signal
                    + 0.35 * gap_signal
                    + 0.20 * low_spread_signal,
                    0.0,
                    1.0,
                )
            )

    return (
        round(last_24h_share, 4),
        round(avg_gap_hours, 2),
        round(max_gap_days, 2),
        round(procrastination, 4),
        round(days_since_last, 2),
    )


def compute_student_features(
    df: pd.DataFrame,
    deadline: datetime | pd.Timestamp | str | None = None,
) -> pd.DataFrame:
    """Aggregate cleaned Moodle log events into per-student ML features."""
    columns = [
        "student_name",
        *FEATURE_COLUMNS,
        "first_activity",
        "last_activity",
        "procrastination_mode",
    ]
    if df.empty:
        return pd.DataFrame(columns=columns)

    work = _classify_events(df)
    work["Time"] = pd.to_datetime(work["Time"], errors="coerce")
    work = work.dropna(subset=["Time", "User full name"]).copy()
    work["User full name"] = work["User full name"].astype(str).str.strip()
    work = work[work["User full name"].ne("")].copy()
    if work.empty:
        return pd.DataFrame(columns=columns)

    deadline_ts: pd.Timestamp | None = None
    if deadline is not None and str(deadline).strip() != "":
        try:
            candidate = pd.Timestamp(deadline)
            if not pd.isna(candidate):
                deadline_ts = candidate
        except (ValueError, TypeError):
            deadline_ts = None

    log_start = work["Time"].min()
    log_end = work["Time"].max()
    mode_label = (
        f"Дедлайн ({deadline_ts.strftime('%d.%m.%Y %H:%M')})"
        if deadline_ts is not None
        else "Часові інтервали та останні 24 год"
    )

    records: list[dict[str, object]] = []
    for student_name, group in work.groupby("User full name", sort=True):
        valid_times = group["Time"].dropna()
        if valid_times.empty:
            continue
        total_events = int(len(group))
        active_days = int(valid_times.dt.date.nunique())
        material_views = int(group["_is_material"].sum())
        assignment_events = int(group["_is_assignment"].sum())
        quiz_events = int(group["_is_quiz"].sum())
        forum_events = int(group["_is_forum"].sum())
        interactive_events = assignment_events + quiz_events + forum_events

        (
            last_24h_share,
            avg_gap_hours,
            max_gap_days,
            procrastination_index,
            days_since_last,
        ) = _compute_procrastination_metrics(
            times=valid_times,
            log_start=log_start,
            log_end=log_end,
            active_days=active_days,
            deadline_ts=deadline_ts,
        )

        records.append(
            {
                "student_name": str(student_name),
                "total_events": total_events,
                "active_days": active_days,
                "material_views": material_views,
                "assignment_events": assignment_events,
                "quiz_events": quiz_events,
                "forum_events": forum_events,
                "interactive_events": interactive_events,
                "last_24h_share": last_24h_share,
                "avg_gap_hours": avg_gap_hours,
                "max_gap_days": max_gap_days,
                "procrastination_index": procrastination_index,
                "days_since_last_activity": days_since_last,
                "first_activity": valid_times.min(),
                "last_activity": valid_times.max(),
                "procrastination_mode": mode_label,
            }
        )

    result = pd.DataFrame(records, columns=columns)
    return result.sort_values("student_name", kind="mergesort").reset_index(drop=True)
