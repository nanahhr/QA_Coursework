"""Unit tests for Random Forest model, fallback predictor, and CSV/XLSX export."""

from __future__ import annotations

import io
from pathlib import Path

import openpyxl
import pandas as pd

from scripts.train_model import train_and_save_model
from src.exporter import export_to_csv_bytes, export_to_xlsx_bytes
from src.model import RiskPredictor


def _sample_feature_rows() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "student_name": "Top Student",
                "total_events": 85,
                "active_days": 14,
                "material_views": 38,
                "assignment_events": 12,
                "quiz_events": 14,
                "forum_events": 8,
                "interactive_events": 34,
                "last_24h_share": 0.08,
                "avg_gap_hours": 14.0,
                "max_gap_days": 1.8,
                "procrastination_index": 0.12,
                "days_since_last_activity": 0.5,
                "first_activity": pd.Timestamp("2026-11-01 10:00:00"),
                "last_activity": pd.Timestamp("2026-11-25 10:00:00"),
                "procrastination_mode": "Інтервали",
            },
            {
                "student_name": "Borderline Student",
                "total_events": 26,
                "active_days": 5,
                "material_views": 11,
                "assignment_events": 3,
                "quiz_events": 3,
                "forum_events": 1,
                "interactive_events": 7,
                "last_24h_share": 0.35,
                "avg_gap_hours": 45.0,
                "max_gap_days": 6.0,
                "procrastination_index": 0.48,
                "days_since_last_activity": 4.0,
                "first_activity": pd.Timestamp("2026-11-05 10:00:00"),
                "last_activity": pd.Timestamp("2026-11-21 10:00:00"),
                "procrastination_mode": "Інтервали",
            },
            {
                "student_name": "High Risk Student",
                "total_events": 5,
                "active_days": 1,
                "material_views": 3,
                "assignment_events": 0,
                "quiz_events": 0,
                "forum_events": 0,
                "interactive_events": 0,
                "last_24h_share": 0.0,
                "avg_gap_hours": 120.0,
                "max_gap_days": 16.0,
                "procrastination_index": 0.85,
                "days_since_last_activity": 16.0,
                "first_activity": pd.Timestamp("2026-11-02 10:00:00"),
                "last_activity": pd.Timestamp("2026-11-02 11:00:00"),
                "procrastination_mode": "Інтервали",
            },
        ]
    )


def test_fallback_predictor_when_model_missing(tmp_path: Path) -> None:
    missing_model = tmp_path / "missing.joblib"
    predictor = RiskPredictor(missing_model)

    assert predictor.status.is_trained is False
    assert predictor.status.mode == "fallback"

    preds = predictor.predict(_sample_feature_rows()).set_index("student_name")
    assert preds.loc["Top Student", "risk_level"] == "Green"
    assert preds.loc["Borderline Student", "risk_level"] == "Yellow"
    assert preds.loc["High Risk Student", "risk_level"] == "Red"
    assert preds.loc["High Risk Student", "prediction_source"] == "Fallback (евристика)"


def test_trained_random_forest_and_exports(tmp_path: Path) -> None:
    model_path = tmp_path / "rf_model.joblib"
    metrics = train_and_save_model(model_path=model_path, n_per_class=200, seed=42)
    assert metrics["accuracy"] >= 0.90

    predictor = RiskPredictor(model_path)
    assert predictor.status.is_trained is True
    assert predictor.status.mode == "random_forest"

    preds = predictor.predict(_sample_feature_rows())
    indexed = preds.set_index("student_name")
    assert indexed.loc["Top Student", "risk_level"] == "Green"
    assert indexed.loc["Borderline Student", "risk_level"] == "Yellow"
    assert indexed.loc["High Risk Student", "risk_level"] == "Red"
    assert indexed.loc["Top Student", "prediction_source"] == "Random Forest"

    csv_bytes = export_to_csv_bytes(preds)
    csv_df = pd.read_csv(io.BytesIO(csv_bytes))
    assert len(csv_df) == 3
    assert "Студент" in csv_df.columns
    assert "Рівень ризику" in csv_df.columns

    xlsx_bytes = export_to_xlsx_bytes(preds)
    wb = openpyxl.load_workbook(io.BytesIO(xlsx_bytes))
    assert "Ризик студентів" in wb.sheetnames
    assert "Зведення" in wb.sheetnames


def test_predictor_handles_empty_and_nan_features(tmp_path: Path) -> None:
    nan_row = pd.DataFrame(
        [
            {
                "student_name": "Incomplete Student",
                "total_events": float("nan"),
                "active_days": 1,
                "material_views": None,
                "assignment_events": 0,
                "quiz_events": 0,
                "forum_events": 0,
                "interactive_events": 0,
                "last_24h_share": float("inf"),
                "avg_gap_hours": 0.0,
                "max_gap_days": 0.0,
                "procrastination_index": float("nan"),
                "days_since_last_activity": 0.0,
                "first_activity": pd.NaT,
                "last_activity": pd.NaT,
                "procrastination_mode": "Інтервали",
            }
        ]
    )

    fallback = RiskPredictor(tmp_path / "missing.joblib")
    assert fallback.predict(nan_row.iloc[0:0]).empty
    fb_pred = fallback.predict(nan_row)
    assert fb_pred["risk_level"].iloc[0] in {"Green", "Yellow", "Red"}
    assert pd.notna(fb_pred["risk_score"].iloc[0])
    assert isinstance(fb_pred["risk_reasons"].iloc[0], str)

    model_path = tmp_path / "rf_nan.joblib"
    train_and_save_model(model_path=model_path, n_per_class=100, seed=42)
    rf = RiskPredictor(model_path)
    assert rf.predict(nan_row.iloc[0:0]).empty
    rf_pred = rf.predict(nan_row)
    assert rf_pred["risk_level"].iloc[0] in {"Green", "Yellow", "Red"}
    assert pd.notna(rf_pred["risk_score"].iloc[0])


def test_export_preserves_full_long_risk_reasons() -> None:
    long_reason = (
        "Дуже низька загальна активність; мало активних днів; "
        "відсутня активність у Assignment та Quiz; неактивний 16.0 дн."
    )
    df = pd.DataFrame(
        [
            {
                "student_name": "Тестовий Студент",
                "risk_level": "Red",
                "risk_score": 92.5,
                "total_events": 3,
                "active_days": 1,
                "procrastination_index": 0.85,
                "risk_reasons": long_reason,
            }
        ]
    )

    csv_df = pd.read_csv(io.BytesIO(export_to_csv_bytes(df)))
    assert csv_df["Фактори ризику"].iloc[0] == long_reason

    wb = openpyxl.load_workbook(io.BytesIO(export_to_xlsx_bytes(df)))
    ws = wb["Ризик студентів"]
    headers = [cell.value for cell in ws[1]]
    reason_col_idx = headers.index("Фактори ризику") + 1
    assert ws.cell(row=2, column=reason_col_idx).value == long_reason


def test_risk_explanation_prioritizes_actionable_factors() -> None:
    df = _sample_feature_rows()
    preds = RiskPredictor().predict(df).set_index("student_name")
    high_risk_reason = preds.loc["High Risk Student", "risk_reasons"].lower()
    assert "assignment та quiz" in high_risk_reason
    assert "прокрастинації" in high_risk_reason
