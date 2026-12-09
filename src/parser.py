"""Moodle CSV/XLSX log parser, validator, and cleaner."""

from __future__ import annotations

import csv
import io
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import BinaryIO, Iterable

import pandas as pd

from src.config import (
    DEFAULT_EXCLUDED_ACCOUNTS,
    LOG_VIEW_COMPONENTS,
    REQUIRED_COLUMNS,
)

SUPPORTED_ENCODINGS: tuple[str, ...] = (
    "utf-8-sig",
    "utf-8",
    "cp1251",
    "cp1252",
    "latin-1",
)

CANDIDATE_DELIMITERS: tuple[str, ...] = (",", ";", "\t")

TIME_FORMATS: tuple[str, ...] = (
    "%d/%m/%y, %H:%M:%S",
    "%d/%m/%Y, %H:%M:%S",
    "%d/%m/%y, %H:%M",
    "%d/%m/%Y, %H:%M",
    "%d/%m/%y %H:%M:%S",
    "%d/%m/%Y %H:%M:%S",
    "%Y-%m-%d %H:%M:%S",
    "%d.%m.%Y %H:%M:%S",
    "%d.%m.%y %H:%M:%S",
    "%d.%m.%Y, %H:%M:%S",
)


class MoodleLogValidationError(ValueError):
    """Raised when an uploaded Moodle log fails format or schema validation."""

    def __init__(self, message: str, details: list[str] | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.details = details or []


@dataclass
class ParseStats:
    """Summary of log parsing, cleaning, and filtering steps."""

    total_raw_rows: int = 0
    valid_time_rows: int = 0
    invalid_time_rows: int = 0
    excluded_empty_user_rows: int = 0
    excluded_service_rows: int = 0
    excluded_log_rows: int = 0
    final_rows: int = 0
    unique_users: int = 0
    detected_encoding: str | None = None
    detected_delimiter: str | None = None
    file_type: str = "csv"
    warnings: list[str] = field(default_factory=list)


def _normalize_whitespace(text: str) -> str:
    """Strip outer whitespace and collapse internal/non-breaking spaces."""
    cleaned = text.replace("\xa0", " ").strip()
    return re.sub(r"[ \t]+", " ", cleaned)


def _read_raw_bytes(source: str | Path | BinaryIO, filename: str | None = None) -> tuple[bytes, str]:
    """Read raw bytes from path or binary stream and infer filename."""
    if isinstance(source, (str, Path)):
        path = Path(source)
        if not path.exists():
            raise MoodleLogValidationError(f"Файл не знайдено: {path}")
        return path.read_bytes(), filename or path.name

    inferred_name = filename or getattr(source, "name", "uploaded_logs.csv")
    if hasattr(source, "seek"):
        source.seek(0)
    raw = source.read()
    if isinstance(raw, str):
        raw = raw.encode("utf-8")
    return raw, inferred_name


def _decode_text(raw: bytes) -> tuple[str, str]:
    """Try decoding CSV bytes using common encodings (UTF-8, UTF-16 BOM, CP1251, Latin-1)."""
    if raw.startswith((b"\xff\xfe", b"\xfe\xff")):
        try:
            return raw.decode("utf-16"), "utf-16"
        except UnicodeDecodeError as exc:
            raise MoodleLogValidationError(
                "Не вдалося прочитати файл у кодуванні UTF-16. Збережіть CSV у UTF-8 або Windows-1251.",
                details=[str(exc)],
            ) from exc

    if b"\x00" in raw:
        raise MoodleLogValidationError(
            "Файл містить нульові байти та не є коректним текстовим CSV. "
            "Перевірте формат файлу (підтримуються CSV у UTF-8/Windows-1251 та Excel XLSX)."
        )

    last_error: Exception | None = None
    for encoding in SUPPORTED_ENCODINGS:
        try:
            text = raw.decode(encoding)
            return text, encoding
        except UnicodeDecodeError as exc:
            last_error = exc

    raise MoodleLogValidationError(
        "Не вдалося прочитати кодування файлу. Збережіть CSV у кодуванні UTF-8 або Windows-1251.",
        details=[str(last_error)] if last_error else [],
    )


def _detect_delimiter(text: str) -> str:
    """Detect CSV delimiter by matching header names against Moodle columns."""
    lines = [line for line in text.splitlines() if line.strip()][:15]
    if not lines:
        raise MoodleLogValidationError("CSV-файл не містить жодного непорожнього рядка.")

    required_lower = {col.lower() for col in REQUIRED_COLUMNS}
    best_delimiter = ","
    best_score = -1

    for delim in CANDIDATE_DELIMITERS:
        try:
            reader = csv.reader(io.StringIO(lines[0]), delimiter=delim)
            header = next(reader, [])
        except csv.Error:
            continue

        normalized_header = {_normalize_whitespace(cell).lower() for cell in header}
        matched = len(normalized_header & required_lower)
        score = matched * 100 + min(len(header), 20)
        if matched == len(required_lower):
            return delim
        if score > best_score:
            best_score = score
            best_delimiter = delim

    # Fallback to csv.Sniffer if header didn't clearly disambiguate
    if best_score <= 10:
        sample = "\n".join(lines[:5])
        try:
            dialect = csv.Sniffer().sniff(sample, delimiters="".join(CANDIDATE_DELIMITERS))
            if dialect.delimiter in CANDIDATE_DELIMITERS:
                return dialect.delimiter
        except csv.Error:
            pass

    return best_delimiter


def _canonicalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Clean column headers and map case-insensitive matches to canonical names."""
    canonical_lookup = {col.lower(): col for col in REQUIRED_COLUMNS}
    renamed: dict[str, str] = {}
    seen_targets: set[str] = set()

    for col in df.columns:
        cleaned = _normalize_whitespace(str(col))
        target = canonical_lookup.get(cleaned.lower(), cleaned)
        if target in seen_targets and target in canonical_lookup.values():
            raise MoodleLogValidationError(
                f"Виявлено дублювання обов'язкової колонки '{target}' у файлі."
            )
        seen_targets.add(target)
        renamed[col] = target

    return df.rename(columns=renamed)


def _validate_required_columns(df: pd.DataFrame) -> None:
    """Ensure all mandatory Moodle log columns exist."""
    missing = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing:
        missing_str = ", ".join(missing)
        found_str = ", ".join(str(c) for c in df.columns[:12])
        raise MoodleLogValidationError(
            f"У файлі відсутні обов'язкові колонки Moodle: {missing_str}.",
            details=[
                "Очікувані колонки: " + ", ".join(REQUIRED_COLUMNS),
                f"Знайдені колонки: {found_str}" if found_str else "Колонки не знайдено.",
            ],
        )


def _clean_string_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Clean leading/trailing and non-breaking spaces in string columns."""
    cleaned_df = df.copy()
    for col in REQUIRED_COLUMNS:
        series = cleaned_df[col]
        cleaned_series = (
            series.where(series.notna(), "")
            .astype(str)
            .map(_normalize_whitespace)
        )
        cleaned_series = cleaned_series.replace({"nan": "", "None": "", "NaT": ""})
        cleaned_df[col] = cleaned_series
    return cleaned_df


def _parse_moodle_timestamps(series: pd.Series) -> pd.Series:
    """Parse Moodle 'Time' strings, prioritizing '25/11/26, 17:52:38' format."""
    text_series = series.astype(str).map(_normalize_whitespace)
    parsed = pd.Series(pd.NaT, index=series.index, dtype="datetime64[ns]")

    for fmt in TIME_FORMATS:
        mask = parsed.isna() & text_series.ne("")
        if not mask.any():
            break
        attempt = pd.to_datetime(text_series[mask], format=fmt, errors="coerce")
        parsed.loc[mask] = attempt

    remaining = parsed.isna() & text_series.ne("")
    if remaining.any():
        fallback = pd.to_datetime(
            text_series[remaining], format="mixed", dayfirst=True, errors="coerce"
        )
        parsed.loc[remaining] = fallback

    return parsed


def parse_moodle_logs(
    source: str | Path | BinaryIO,
    filename: str | None = None,
) -> tuple[pd.DataFrame, ParseStats]:
    """Read, validate, and clean raw Moodle logs from CSV or XLSX.

    Returns:
        Tuple of (cleaned DataFrame sorted by Time ascending, ParseStats).
    """
    raw_bytes, resolved_name = _read_raw_bytes(source, filename=filename)
    if not raw_bytes or not raw_bytes.strip():
        raise MoodleLogValidationError(
            "Завантажений файл порожній. Оберіть коректний файл експорту логів Moodle (CSV або XLSX)."
        )

    suffix = Path(resolved_name).suffix.lower()
    stats = ParseStats()

    if suffix in {".xlsx", ".xlsm", ".xls"}:
        stats.file_type = "xlsx"
        try:
            raw_df = pd.read_excel(io.BytesIO(raw_bytes), engine="openpyxl", dtype=str)
        except ImportError as exc:
            raise MoodleLogValidationError(
                "Для читання XLSX-файлів потрібна бібліотека openpyxl."
            ) from exc
        except Exception as exc:
            raise MoodleLogValidationError(
                "Не вдалося прочитати Excel-файл. Переконайтеся, що файл не пошкоджений і має формат .xlsx.",
                details=[str(exc)],
            ) from exc
    else:
        stats.file_type = "csv"
        text, encoding = _decode_text(raw_bytes)
        stats.detected_encoding = encoding

        # Strip optional Excel 'sep=;' / 'sep=,' directive on the first line
        lines = text.splitlines()
        if lines and re.match(r"^\s*sep\s*=\s*[,;\t]\s*$", lines[0], flags=re.IGNORECASE):
            explicit_sep = lines[0].split("=", 1)[1].strip()
            text = "\n".join(lines[1:])
            delimiter = explicit_sep if explicit_sep in CANDIDATE_DELIMITERS else _detect_delimiter(text)
        else:
            delimiter = _detect_delimiter(text)

        stats.detected_delimiter = delimiter
        try:
            raw_df = pd.read_csv(
                io.StringIO(text),
                sep=delimiter,
                dtype=str,
                keep_default_na=False,
                engine="python",
            )
        except Exception as exc:
            raise MoodleLogValidationError(
                "Помилка розбору CSV-файлу. Перевірте структуру роздільників та лапок.",
                details=[str(exc)],
            ) from exc

    if raw_df.empty and len(raw_df.columns) == 0:
        raise MoodleLogValidationError("Файл не містить даних або заголовків колонок.")

    df = _canonicalize_columns(raw_df)
    _validate_required_columns(df)

    # Keep required columns in canonical order, preserving any extra columns if present.
    extra_cols = [c for c in df.columns if c not in REQUIRED_COLUMNS]
    df = df[list(REQUIRED_COLUMNS) + extra_cols]
    df = _clean_string_columns(df)

    stats.total_raw_rows = len(df)
    if stats.total_raw_rows == 0:
        raise MoodleLogValidationError(
            "Файл містить заголовки Moodle, але не містить жодного рядка подій."
        )

    df["Time_raw"] = df["Time"]
    df["Time"] = _parse_moodle_timestamps(df["Time"])

    invalid_mask = df["Time"].isna()
    stats.invalid_time_rows = int(invalid_mask.sum())
    stats.valid_time_rows = int((~invalid_mask).sum())

    if stats.valid_time_rows == 0:
        sample_vals = df["Time_raw"].head(3).tolist()
        raise MoodleLogValidationError(
            "Не вдалося розпізнати жодної дати у колонці 'Time'. "
            "Очікуваний формат Moodle: 25/11/26, 17:52:38.",
            details=[f"Приклади значень у колонці Time: {sample_vals}"],
        )

    if stats.invalid_time_rows > 0:
        stats.warnings.append(
            f"Пропущено рядків з некоректним форматом часу: {stats.invalid_time_rows}."
        )
        df = df.loc[~invalid_mask].copy()

    df = df.sort_values("Time", kind="mergesort").reset_index(drop=True)
    stats.final_rows = len(df)
    stats.unique_users = int(df["User full name"].replace("", pd.NA).dropna().nunique())
    return df, stats


def filter_moodle_logs(
    df: pd.DataFrame,
    base_stats: ParseStats | None = None,
    *,
    exclude_service_accounts: bool = True,
    exclude_log_events: bool = True,
    custom_excluded_accounts: Iterable[str] = (),
) -> tuple[pd.DataFrame, ParseStats]:
    """Filter out empty users, service/guest accounts, and log-viewing events."""
    stats = ParseStats(
        total_raw_rows=base_stats.total_raw_rows if base_stats else len(df),
        valid_time_rows=base_stats.valid_time_rows if base_stats else len(df),
        invalid_time_rows=base_stats.invalid_time_rows if base_stats else 0,
        detected_encoding=base_stats.detected_encoding if base_stats else None,
        detected_delimiter=base_stats.detected_delimiter if base_stats else None,
        file_type=base_stats.file_type if base_stats else "csv",
        warnings=list(base_stats.warnings) if base_stats else [],
    )

    filtered = df.copy()

    # Always remove rows without a user full name.
    empty_user_mask = filtered["User full name"].astype(str).str.strip().eq("")
    stats.excluded_empty_user_rows = int(empty_user_mask.sum())
    if stats.excluded_empty_user_rows > 0:
        filtered = filtered.loc[~empty_user_mask].copy()

    if exclude_service_accounts and not filtered.empty:
        excluded_lower = {
            _normalize_whitespace(name).lower()
            for name in DEFAULT_EXCLUDED_ACCOUNTS
            if name.strip()
        }
        excluded_lower.update(
            _normalize_whitespace(name).lower()
            for name in custom_excluded_accounts
            if name and name.strip()
        )
        user_lower = filtered["User full name"].astype(str).map(_normalize_whitespace).str.lower()
        service_mask = (
            user_lower.isin(excluded_lower)
            | user_lower.str.startswith("admin user")
            | user_lower.str.contains("guest user", regex=False)
        )
        stats.excluded_service_rows = int(service_mask.sum())
        filtered = filtered.loc[~service_mask].copy()

    if exclude_log_events and not filtered.empty:
        comp_lower = filtered["Component"].astype(str).str.strip().str.lower()
        log_mask = comp_lower.isin(LOG_VIEW_COMPONENTS)
        stats.excluded_log_rows = int(log_mask.sum())
        filtered = filtered.loc[~log_mask].copy()

    filtered = filtered.sort_values("Time", kind="mergesort").reset_index(drop=True)
    stats.final_rows = len(filtered)
    stats.unique_users = int(filtered["User full name"].nunique()) if not filtered.empty else 0
    return filtered, stats
