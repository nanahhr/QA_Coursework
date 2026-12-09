"""Risk classification model (Random Forest with heuristic fallback)."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from src.config import FEATURE_COLUMNS, MODEL_PATH, RISK_LEVELS


@dataclass
class ModelStatus:
    """Metadata describing whether the Random Forest or fallback heuristic is active."""

    is_trained: bool
    mode: str
    model_path: str
    message: str
    metrics: dict[str, Any] = field(default_factory=dict)
    feature_importances: dict[str, float] = field(default_factory=dict)


def _safe_float(value: object, default: float = 0.0) -> float:
    """Convert numeric feature value safely, substituting default on NaN/None/inf."""
    try:
        num = float(value)
    except (TypeError, ValueError):
        return default
    if not np.isfinite(num):
        return default
    return num


def _explain_student_risk(row: pd.Series) -> str:
    """Generate concise Ukrainian explanation factors for a student's risk profile."""
    reasons: list[str] = []
    total_events = _safe_float(row.get("total_events"), 0.0)
    active_days = _safe_float(row.get("active_days"), 0.0)
    material_views = _safe_float(row.get("material_views"), 0.0)
    assignment_events = _safe_float(row.get("assignment_events"), 0.0)
    quiz_events = _safe_float(row.get("quiz_events"), 0.0)
    interactive_events = _safe_float(row.get("interactive_events"), 0.0)
    procrastination_index = _safe_float(row.get("procrastination_index"), 0.0)
    days_since_last = _safe_float(row.get("days_since_last_activity"), 0.0)

    if total_events < 15:
        reasons.append("дуже низька загальна активність")
    elif total_events < 35:
        reasons.append("помірна/знижена активність")

    if assignment_events == 0 and quiz_events == 0:
        reasons.append("відсутня активність у Assignment та Quiz")
    elif interactive_events < 6:
        reasons.append("низька активність в інтерактивних елементах")

    if procrastination_index >= 0.65:
        reasons.append("високий рівень прокрастинації")
    elif procrastination_index >= 0.42:
        reasons.append("ознаки відкладання роботи")

    if days_since_last >= 7:
        reasons.append(f"без активності {days_since_last:.1f} дн.")

    if active_days <= 2:
        reasons.append("мало активних днів")

    if material_views < 5:
        reasons.append("мало переглядів навчальних матеріалів")

    if not reasons:
        return "Стабільна регулярна навчальна активність"
    return "; ".join(reasons[:3]).capitalize()


def _fallback_predict_row(row: pd.Series) -> tuple[str, float, float, float]:
    """Deterministic scoring fallback when a trained Random Forest model is unavailable."""
    # Higher penalty => higher risk (0..1)
    total_events = _safe_float(row.get("total_events"), 0.0)
    active_days = _safe_float(row.get("active_days"), 0.0)
    interactive_events = _safe_float(row.get("interactive_events"), 0.0)
    material_views = _safe_float(row.get("material_views"), 0.0)
    days_since_last = _safe_float(row.get("days_since_last_activity"), 0.0)
    procrastination_index = _safe_float(row.get("procrastination_index"), 0.0)

    activity_penalty = float(np.clip(1.0 - (total_events / 55.0), 0.0, 1.0))
    days_penalty = float(np.clip(1.0 - (active_days / 9.0), 0.0, 1.0))
    interactive_penalty = float(np.clip(1.0 - (interactive_events / 16.0), 0.0, 1.0))
    material_penalty = float(np.clip(1.0 - (material_views / 20.0), 0.0, 1.0))
    inactivity_penalty = float(np.clip(days_since_last / 14.0, 0.0, 1.0))
    procrastination_penalty = float(np.clip(procrastination_index, 0.0, 1.0))

    raw_risk = (
        0.24 * activity_penalty
        + 0.16 * days_penalty
        + 0.22 * interactive_penalty
        + 0.10 * material_penalty
        + 0.14 * procrastination_penalty
        + 0.14 * inactivity_penalty
    )
    raw_risk = float(np.clip(raw_risk, 0.0, 1.0))

    if raw_risk >= 0.60:
        label = "Red"
        prob_red = float(np.clip(0.55 + (raw_risk - 0.60) * 1.1, 0.55, 0.96))
        prob_yellow = float(np.clip(1.0 - prob_red - 0.03, 0.03, 0.42))
        prob_green = float(max(0.0, 1.0 - prob_red - prob_yellow))
    elif raw_risk >= 0.34:
        label = "Yellow"
        prob_yellow = float(np.clip(0.52 + (0.15 - abs(raw_risk - 0.47)), 0.45, 0.80))
        rem = 1.0 - prob_yellow
        red_share = float(np.clip((raw_risk - 0.34) / 0.26, 0.15, 0.85))
        prob_red = rem * red_share
        prob_green = rem * (1.0 - red_share)
    else:
        label = "Green"
        prob_green = float(np.clip(0.60 + (0.34 - raw_risk) * 1.1, 0.60, 0.97))
        prob_yellow = float(np.clip(1.0 - prob_green - 0.02, 0.02, 0.38))
        prob_red = float(max(0.0, 1.0 - prob_green - prob_yellow))

    return label, round(prob_green, 4), round(prob_yellow, 4), round(prob_red, 4)


class RiskPredictor:
    """Loads a trained Random Forest model or falls back to rule-based scoring."""

    def __init__(self, model_path: Path | str = MODEL_PATH) -> None:
        self.model_path = Path(model_path)
        self._estimator: Any = None
        self._feature_columns: tuple[str, ...] = FEATURE_COLUMNS
        self._classes: list[str] = list(RISK_LEVELS)
        self.status = self._load_model()

    def _load_model(self) -> ModelStatus:
        if not self.model_path.exists():
            return ModelStatus(
                is_trained=False,
                mode="fallback",
                model_path=str(self.model_path),
                message=(
                    "Навчена модель Random Forest не знайдена. "
                    "Використовується резервна евристична оцінка ризику (Fallback). "
                    "Запустіть scripts/train_model.py для навчання моделі."
                ),
            )

        try:
            bundle = joblib.load(self.model_path)
            estimator = bundle["model"]
            feature_cols = tuple(bundle.get("feature_columns", FEATURE_COLUMNS))
            classes = [str(c) for c in getattr(estimator, "classes_", RISK_LEVELS)]
            metadata = bundle.get("metadata", {})

            importances_raw = getattr(estimator, "feature_importances_", None)
            importances: dict[str, float] = {}
            if importances_raw is not None and len(importances_raw) == len(feature_cols):
                importances = {
                    col: round(float(val), 4)
                    for col, val in zip(feature_cols, importances_raw)
                }

            self._estimator = estimator
            self._feature_columns = feature_cols
            self._classes = classes
            return ModelStatus(
                is_trained=True,
                mode="random_forest",
                model_path=str(self.model_path),
                message="Активна ML-модель: Random Forest Classifier.",
                metrics=metadata,
                feature_importances=importances,
            )
        except Exception as exc:
            self._estimator = None
            return ModelStatus(
                is_trained=False,
                mode="fallback",
                model_path=str(self.model_path),
                message=(
                    f"Не вдалося завантажити модель ({exc}). "
                    "Активовано резервну евристичну оцінку ризику (Fallback)."
                ),
            )

    def predict(self, features_df: pd.DataFrame) -> pd.DataFrame:
        """Predict risk zones (Green/Yellow/Red), probabilities, and explanations."""
        output = features_df.copy()
        if output.empty:
            for col in (
                "risk_level",
                "prob_green",
                "prob_yellow",
                "prob_red",
                "risk_score",
                "risk_reasons",
                "prediction_source",
            ):
                output[col] = pd.Series(dtype="object" if col in {"risk_level", "risk_reasons", "prediction_source"} else "float64")
            return output

        if self.status.is_trained and self._estimator is not None:
            X = (
                output.reindex(columns=list(self._feature_columns), fill_value=0.0)
                .apply(pd.to_numeric, errors="coerce")
                .replace([np.inf, -np.inf], np.nan)
                .fillna(0.0)
                .astype(float)
            )
            probs = self._estimator.predict_proba(X)
            class_to_idx = {cls_name: idx for idx, cls_name in enumerate(self._classes)}

            prob_green = probs[:, class_to_idx["Green"]] if "Green" in class_to_idx else np.zeros(len(output))
            prob_yellow = probs[:, class_to_idx["Yellow"]] if "Yellow" in class_to_idx else np.zeros(len(output))
            prob_red = probs[:, class_to_idx["Red"]] if "Red" in class_to_idx else np.zeros(len(output))

            preds = self._estimator.predict(X)
            output["risk_level"] = [str(p) for p in preds]
            output["prob_green"] = np.round(prob_green, 4)
            output["prob_yellow"] = np.round(prob_yellow, 4)
            output["prob_red"] = np.round(prob_red, 4)
            output["prediction_source"] = "Random Forest"
        else:
            fallback_results = [_fallback_predict_row(row) for _, row in output.iterrows()]
            output["risk_level"] = [r[0] for r in fallback_results]
            output["prob_green"] = [r[1] for r in fallback_results]
            output["prob_yellow"] = [r[2] for r in fallback_results]
            output["prob_red"] = [r[3] for r in fallback_results]
            output["prediction_source"] = "Fallback (евристика)"

        output["risk_score"] = np.round(
            output["prob_red"] * 100.0 + output["prob_yellow"] * 50.0, 1
        )
        output["risk_reasons"] = [
            _explain_student_risk(row) for _, row in output.iterrows()
        ]

        risk_order = {"Red": 0, "Yellow": 1, "Green": 2}
        output["_sort_order"] = output["risk_level"].map(risk_order).fillna(3)
        output = (
            output.sort_values(
                by=["_sort_order", "risk_score", "student_name"],
                ascending=[True, False, True],
                kind="mergesort",
            )
            .drop(columns=["_sort_order"])
            .reset_index(drop=True)
        )
        return output
