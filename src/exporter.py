"""Export utilities for student risk analytics results (CSV & XLSX)."""

from __future__ import annotations

import io

import pandas as pd

EXPORT_COLUMN_NAMES_UA: dict[str, str] = {
    "student_name": "Студент",
    "risk_level": "Рівень ризику",
    "risk_score": "Індекс ризику (0-100)",
    "prob_red": "Ймовірність Red",
    "prob_yellow": "Ймовірність Yellow",
    "prob_green": "Ймовірність Green",
    "total_events": "Загальна активність",
    "active_days": "Активні дні",
    "material_views": "Перегляди матеріалів",
    "assignment_events": "Assignment",
    "quiz_events": "Quiz",
    "forum_events": "Forum",
    "interactive_events": "Інтерактивні події",
    "last_24h_share": "Частка останніх 24 год",
    "avg_gap_hours": "Середній інтервал (год)",
    "max_gap_days": "Макс. перерва (днів)",
    "procrastination_index": "Індекс прокрастинації",
    "days_since_last_activity": "Днів без активності",
    "first_activity": "Перша активність",
    "last_activity": "Остання активність",
    "risk_reasons": "Фактори ризику",
    "prediction_source": "Джерело прогнозу",
    "procrastination_mode": "Режим розрахунку прокрастинації",
}


def prepare_export_dataframe(predictions_df: pd.DataFrame) -> pd.DataFrame:
    """Format prediction DataFrame with readable Ukrainian headers for export."""
    ordered_cols = [c for c in EXPORT_COLUMN_NAMES_UA if c in predictions_df.columns]
    export_df = predictions_df[ordered_cols].copy()

    for dt_col in ("first_activity", "last_activity"):
        if dt_col in export_df.columns:
            export_df[dt_col] = pd.to_datetime(
                export_df[dt_col], errors="coerce"
            ).dt.strftime("%Y-%m-%d %H:%M:%S")

    return export_df.rename(columns=EXPORT_COLUMN_NAMES_UA)


def export_to_csv_bytes(predictions_df: pd.DataFrame) -> bytes:
    """Serialize predictions DataFrame to UTF-8-SIG CSV bytes (Excel-friendly)."""
    export_df = prepare_export_dataframe(predictions_df)
    return export_df.to_csv(index=False).encode("utf-8-sig")


def export_to_xlsx_bytes(predictions_df: pd.DataFrame) -> bytes:
    """Serialize predictions DataFrame to a formatted XLSX workbook in memory."""
    export_df = prepare_export_dataframe(predictions_df)
    buffer = io.BytesIO()

    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        export_df.to_excel(writer, index=False, sheet_name="Ризик студентів")

        # Add summary sheet by risk zone
        if "risk_level" in predictions_df.columns:
            counts = (
                predictions_df["risk_level"]
                .value_counts()
                .reindex(["Red", "Yellow", "Green"], fill_value=0)
                .rename_axis("Зона ризику")
                .reset_index(name="Кількість студентів")
            )
            total = max(len(predictions_df), 1)
            counts["Частка (%)"] = (counts["Кількість студентів"] / total * 100).round(1)
            counts.to_excel(writer, index=False, sheet_name="Зведення")

        # Auto-adjust column widths on all sheets
        for sheet in writer.sheets.values():
            for column_cells in sheet.columns:
                max_len = max(
                    (len(str(cell.value or "")) for cell in column_cells),
                    default=10,
                )
                col_letter = column_cells[0].column_letter
                sheet.column_dimensions[col_letter].width = min(max(max_len + 3, 12), 80)

    buffer.seek(0)
    return buffer.getvalue()
