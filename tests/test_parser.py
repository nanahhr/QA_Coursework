"""Unit tests for Moodle log parser, validator, and filters."""

from __future__ import annotations

import io
from pathlib import Path

import pandas as pd
import pytest

from src.config import REQUIRED_COLUMNS
from src.parser import MoodleLogValidationError, filter_moodle_logs, parse_moodle_logs


def _sample_rows() -> list[dict[str, str]]:
    return [
        {
            "Time": " 25/11/26, 17:52:38 ",
            "User full name": " Коваленко   Анна ",
            "Affected user": "-",
            "Event context": "Course: QA",
            "Component": " Assignment ",
            "Event name": "A submission has been submitted.",
            "Description": "Submitted",
            "Origin": "web",
            "IP address": "192.168.0.10",
        },
        {
            "Time": "24/11/26, 10:15:00",
            "User full name": "Guest user",
            "Affected user": "-",
            "Event context": "Course: QA",
            "Component": "File",
            "Event name": "Course module viewed",
            "Description": "Viewed file",
            "Origin": "web",
            "IP address": "10.0.0.2",
        },
        {
            "Time": "24/11/26, 11:00:00",
            "User full name": "Коваленко Анна",
            "Affected user": "-",
            "Event context": "Course: QA",
            "Component": "Logs",
            "Event name": "Log report viewed",
            "Description": "Viewed logs",
            "Origin": "web",
            "IP address": "192.168.0.10",
        },
    ]


def test_parse_csv_cp1251_semicolon_and_whitespace() -> None:
    df_in = pd.DataFrame(_sample_rows())
    # Rename columns with extra spaces to test header normalization
    df_in = df_in.rename(columns={"Time": " Time ", "User full name": " User full name "})
    csv_bytes = df_in.to_csv(index=False, sep=";").encode("cp1251")

    parsed_df, stats = parse_moodle_logs(io.BytesIO(csv_bytes), filename="logs_cp1251.csv")
    assert stats.detected_delimiter == ";"
    assert stats.detected_encoding == "cp1251"
    assert stats.final_rows == 3
    assert list(parsed_df.columns[:9]) == list(REQUIRED_COLUMNS)
    assert parsed_df.loc[parsed_df["Component"] == "Assignment", "User full name"].iloc[0] == "Коваленко Анна"
    assert parsed_df["Time"].max() == pd.Timestamp("2026-11-25 17:52:38")


def test_parse_xlsx_and_filter_service_and_logs(tmp_path: Path) -> None:
    xlsx_path = tmp_path / "moodle_logs.xlsx"
    pd.DataFrame(_sample_rows()).to_excel(xlsx_path, index=False, engine="openpyxl")

    parsed_df, stats = parse_moodle_logs(xlsx_path)
    assert stats.file_type == "xlsx"
    assert len(parsed_df) == 3

    filtered_df, f_stats = filter_moodle_logs(
        parsed_df,
        base_stats=stats,
        exclude_service_accounts=True,
        exclude_log_events=True,
    )
    assert f_stats.excluded_service_rows == 1
    assert f_stats.excluded_log_rows == 1
    assert len(filtered_df) == 1
    assert filtered_df.iloc[0]["User full name"] == "Коваленко Анна"

    unfiltered_df, _ = filter_moodle_logs(
        parsed_df,
        base_stats=stats,
        exclude_service_accounts=False,
        exclude_log_events=False,
    )
    assert len(unfiltered_df) == 3


def test_missing_columns_raises_clear_error() -> None:
    bad_csv = "Time,User full name,Component\n25/11/26, 17:52:38,Анна,File\n".encode("utf-8")
    with pytest.raises(MoodleLogValidationError) as exc_info:
        parse_moodle_logs(io.BytesIO(bad_csv), filename="bad.csv")
    assert "відсутні обов'язкові колонки" in exc_info.value.message.lower()


def test_empty_file_raises_error() -> None:
    with pytest.raises(MoodleLogValidationError):
        parse_moodle_logs(io.BytesIO(b"   "), filename="empty.csv")


def test_invalid_time_raises_error() -> None:
    df = pd.DataFrame(_sample_rows())
    df["Time"] = "not-a-date"
    csv_bytes = df.to_csv(index=False).encode("utf-8")
    with pytest.raises(MoodleLogValidationError) as exc_info:
        parse_moodle_logs(io.BytesIO(csv_bytes), filename="bad_time.csv")
    assert "Time" in exc_info.value.message


def test_filter_admin_prefix_and_guest_substring_case_and_spaces() -> None:
    df = pd.DataFrame(
        [
            {
                "Time": pd.Timestamp("2026-11-25 10:00:00"),
                "User full name": "  admin   user (Викладач) ",
                "Affected user": "-",
                "Event context": "Course: QA",
                "Component": "File",
                "Event name": "Course module viewed",
                "Description": "d",
                "Origin": "web",
                "IP address": "127.0.0.1",
            },
            {
                "Time": pd.Timestamp("2026-11-25 10:05:00"),
                "User full name": "Admin User",
                "Affected user": "-",
                "Event context": "Course: QA",
                "Component": "File",
                "Event name": "Course module viewed",
                "Description": "d",
                "Origin": "web",
                "IP address": "127.0.0.1",
            },
            {
                "Time": pd.Timestamp("2026-11-25 10:10:00"),
                "User full name": "Temporary   GUEST   USER 2",
                "Affected user": "-",
                "Event context": "Course: QA",
                "Component": "File",
                "Event name": "Course module viewed",
                "Description": "d",
                "Origin": "web",
                "IP address": "127.0.0.1",
            },
            {
                "Time": pd.Timestamp("2026-11-25 10:15:00"),
                "User full name": "Коваленко Анна",
                "Affected user": "-",
                "Event context": "Course: QA",
                "Component": "File",
                "Event name": "Course module viewed",
                "Description": "d",
                "Origin": "web",
                "IP address": "127.0.0.1",
            },
        ]
    )

    filtered_df, f_stats = filter_moodle_logs(df, exclude_service_accounts=True, exclude_log_events=True)
    assert f_stats.excluded_service_rows == 3
    assert filtered_df["User full name"].tolist() == ["Коваленко Анна"]


def test_corrupted_xlsx_and_binary_csv_raise_validation_error() -> None:
    with pytest.raises(MoodleLogValidationError) as xlsx_exc:
        parse_moodle_logs(io.BytesIO(b"corrupted-not-a-zip"), filename="broken.xlsx")
    assert "excel" in xlsx_exc.value.message.lower()

    with pytest.raises(MoodleLogValidationError) as bin_exc:
        parse_moodle_logs(io.BytesIO(b"\x00\x01\x02bad-binary-data"), filename="binary.csv")
    assert "нульові байти" in bin_exc.value.message.lower()


def test_parse_csv_with_excel_sep_directive() -> None:
    df_in = pd.DataFrame(_sample_rows())
    csv_text = "sep=;\n" + df_in.to_csv(index=False, sep=";")
    parsed_df, stats = parse_moodle_logs(
        io.BytesIO(csv_text.encode("utf-8-sig")), filename="excel_sep.csv"
    )
    assert stats.detected_delimiter == ";"
    assert len(parsed_df) == 3
