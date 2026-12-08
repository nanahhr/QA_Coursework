"""Generate synthetic training data, train the Random Forest risk model, and create sample Moodle logs."""

from __future__ import annotations

import argparse
import sys
from datetime import datetime, timedelta
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import train_test_split

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import FEATURE_COLUMNS, MODEL_PATH, SAMPLE_DATA_PATH


def generate_synthetic_dataset(n_per_class: int = 600, seed: int = 42) -> pd.DataFrame:
    """Create a realistic synthetic dataset of student behavioral features for Green/Yellow/Red zones."""
    rng = np.random.default_rng(seed)
    rows: list[dict[str, float | str]] = []

    # 1. Green: consistent, engaged learners
    for _ in range(n_per_class):
        active_days = int(rng.integers(7, 22))
        material_views = int(rng.integers(14, 58))
        assignment_events = int(rng.integers(4, 18))
        quiz_events = int(rng.integers(4, 20))
        forum_events = int(rng.integers(2, 14))
        interactive_events = assignment_events + quiz_events + forum_events
        extra_system = int(rng.integers(4, 18))
        total_events = material_views + interactive_events + extra_system

        last_24h_share = float(np.clip(rng.normal(0.10, 0.06), 0.0, 0.30))
        avg_gap_hours = float(np.clip(rng.normal(18.0, 8.0), 2.0, 48.0))
        max_gap_days = float(np.clip(rng.normal(2.2, 1.0), 0.3, 5.0))
        days_since_last = float(np.clip(rng.normal(1.2, 0.9), 0.0, 3.8))
        procrastination = float(
            np.clip(0.45 * last_24h_share + 0.35 * (max_gap_days / 14.0) + rng.normal(0.06, 0.04), 0.02, 0.36)
        )

        rows.append(
            {
                "total_events": float(total_events),
                "active_days": float(active_days),
                "material_views": float(material_views),
                "assignment_events": float(assignment_events),
                "quiz_events": float(quiz_events),
                "forum_events": float(forum_events),
                "interactive_events": float(interactive_events),
                "last_24h_share": round(last_24h_share, 4),
                "avg_gap_hours": round(avg_gap_hours, 2),
                "max_gap_days": round(max_gap_days, 2),
                "procrastination_index": round(procrastination, 4),
                "days_since_last_activity": round(days_since_last, 2),
                "risk_level": "Green",
            }
        )

    # 2. Yellow: moderate / borderline engagement or noticeable procrastination
    for _ in range(n_per_class):
        active_days = int(rng.integers(3, 9))
        material_views = int(rng.integers(6, 24))
        assignment_events = int(rng.integers(1, 7))
        quiz_events = int(rng.integers(1, 7))
        forum_events = int(rng.integers(0, 4))
        interactive_events = assignment_events + quiz_events + forum_events
        extra_system = int(rng.integers(2, 10))
        total_events = material_views + interactive_events + extra_system

        last_24h_share = float(np.clip(rng.normal(0.32, 0.14), 0.05, 0.65))
        avg_gap_hours = float(np.clip(rng.normal(46.0, 18.0), 10.0, 110.0))
        max_gap_days = float(np.clip(rng.normal(5.8, 1.8), 2.5, 10.5))
        days_since_last = float(np.clip(rng.normal(4.2, 1.8), 0.5, 8.5))
        procrastination = float(
            np.clip(0.45 * last_24h_share + 0.35 * (max_gap_days / 14.0) + rng.normal(0.18, 0.07), 0.30, 0.68)
        )

        rows.append(
            {
                "total_events": float(total_events),
                "active_days": float(active_days),
                "material_views": float(material_views),
                "assignment_events": float(assignment_events),
                "quiz_events": float(quiz_events),
                "forum_events": float(forum_events),
                "interactive_events": float(interactive_events),
                "last_24h_share": round(last_24h_share, 4),
                "avg_gap_hours": round(avg_gap_hours, 2),
                "max_gap_days": round(max_gap_days, 2),
                "procrastination_index": round(procrastination, 4),
                "days_since_last_activity": round(days_since_last, 2),
                "risk_level": "Yellow",
            }
        )

    # 3. Red: disengaged / silent dropouts OR extreme last-minute crammers
    for idx in range(n_per_class):
        if idx % 2 == 0:
            # Disengaged / silent dropout profile
            active_days = int(rng.integers(1, 4))
            material_views = int(rng.integers(1, 9))
            assignment_events = int(rng.integers(0, 2))
            quiz_events = int(rng.integers(0, 2))
            forum_events = int(rng.integers(0, 2))
            interactive_events = assignment_events + quiz_events + forum_events
            extra_system = int(rng.integers(0, 4))
            total_events = max(1, material_views + interactive_events + extra_system)

            last_24h_share = float(np.clip(rng.normal(0.05, 0.06), 0.0, 0.25))
            avg_gap_hours = float(np.clip(rng.normal(95.0, 35.0), 24.0, 180.0))
            days_since_last = float(np.clip(rng.normal(12.5, 3.5), 6.5, 24.0))
            max_gap_days = float(max(days_since_last, rng.normal(11.0, 3.0)))
            procrastination = float(np.clip(rng.normal(0.72, 0.10), 0.52, 0.96))
        else:
            # Extreme cramming / single-burst late profile
            active_days = int(rng.integers(1, 3))
            material_views = int(rng.integers(2, 12))
            assignment_events = int(rng.integers(0, 3))
            quiz_events = int(rng.integers(0, 3))
            forum_events = 0
            interactive_events = assignment_events + quiz_events
            extra_system = int(rng.integers(1, 5))
            total_events = max(2, material_views + interactive_events + extra_system)

            last_24h_share = float(np.clip(rng.normal(0.82, 0.12), 0.55, 1.0))
            avg_gap_hours = float(np.clip(rng.normal(38.0, 28.0), 0.5, 150.0))
            days_since_last = float(np.clip(rng.normal(1.5, 1.5), 0.0, 6.0))
            max_gap_days = float(np.clip(rng.normal(9.5, 3.2), 3.0, 18.0))
            procrastination = float(np.clip(rng.normal(0.82, 0.08), 0.62, 0.99))

        rows.append(
            {
                "total_events": float(total_events),
                "active_days": float(active_days),
                "material_views": float(material_views),
                "assignment_events": float(assignment_events),
                "quiz_events": float(quiz_events),
                "forum_events": float(forum_events),
                "interactive_events": float(interactive_events),
                "last_24h_share": round(last_24h_share, 4),
                "avg_gap_hours": round(avg_gap_hours, 2),
                "max_gap_days": round(max_gap_days, 2),
                "procrastination_index": round(procrastination, 4),
                "days_since_last_activity": round(days_since_last, 2),
                "risk_level": "Red",
            }
        )

    return pd.DataFrame(rows)


def train_and_save_model(
    model_path: Path = MODEL_PATH,
    n_per_class: int = 600,
    seed: int = 42,
) -> dict[str, object]:
    """Train RandomForestClassifier on synthetic dataset and persist model bundle."""
    dataset = generate_synthetic_dataset(n_per_class=n_per_class, seed=seed)
    X = dataset[list(FEATURE_COLUMNS)].astype(float)
    y = dataset["risk_level"].astype(str)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=seed
    )

    clf = RandomForestClassifier(
        n_estimators=250,
        max_depth=10,
        min_samples_leaf=3,
        class_weight="balanced",
        random_state=seed,
        n_jobs=1,
    )
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)

    acc = float(accuracy_score(y_test, y_pred))
    macro_f1 = float(f1_score(y_test, y_pred, average="macro"))
    report = classification_report(y_test, y_pred, digits=3)

    # Refit on full synthetic dataset for production inference
    clf.fit(X, y)

    metadata = {
        "accuracy": round(acc, 4),
        "macro_f1": round(macro_f1, 4),
        "n_samples": len(dataset),
        "trained_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }

    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "model": clf,
            "feature_columns": list(FEATURE_COLUMNS),
            "metadata": metadata,
        },
        model_path,
    )

    print(f"Model saved to: {model_path}")
    print(f"Holdout Accuracy: {acc:.4f} | Macro F1: {macro_f1:.4f}")
    print(report)
    return metadata


def generate_sample_moodle_logs(output_path: Path = SAMPLE_DATA_PATH, seed: int = 42) -> Path:
    """Create a realistic Moodle CSV log file with Green, Yellow, Red students and noise rows."""
    rng = np.random.default_rng(seed)
    course_start = datetime(2026, 11, 1, 9, 0, 0)
    course_end = datetime(2026, 11, 25, 20, 0, 0)
    total_hours = int((course_end - course_start).total_seconds() // 3600)

    students_profiles: list[tuple[str, str]] = [
        ("Коваленко Анна", "Green"),
        ("Бондаренко Максим", "Green"),
        ("Шевченко Ірина", "Green"),
        ("Мельник Дмитро", "Green"),
        ("Ткаченко Олена", "Green"),
        ("Савченко Артем", "Green"),
        ("Кравченко Софія", "Green"),
        ("Поліщук Назар", "Green"),
        ("Олійник Вікторія", "Yellow"),
        ("Лисенко Владислав", "Yellow"),
        ("Романенко Катерина", "Yellow"),
        ("Петренко Богдан", "Yellow"),
        ("Мороз Юлія", "Yellow"),
        ("Павленко Денис", "Yellow"),
        ("Іваненко Тарас", "Red"),
        ("Сидоренко Аліна", "Red"),
        ("Гриценко Олег", "Red"),
        ("Марченко Дарина", "Red"),
        ("Козак Микита", "Red"),
        ("Руденко Вероніка", "Red"),
    ]

    material_templates = [
        ("File", "Course module viewed", "The user viewed the 'file' activity with course module id '104'."),
        ("Page", "Course module viewed", "The user viewed the 'page' activity with course module id '108'."),
        ("URL", "Course module viewed", "The user viewed the 'url' activity with course module id '112'."),
        ("Book", "Chapter viewed", "The user viewed chapter '3' of the book with course module id '115'."),
        ("System", "Course viewed", "The user viewed the course with id '42'."),
    ]
    assignment_templates = [
        ("Assignment", "Course module viewed", "The user viewed the 'assign' activity with course module id '201'."),
        ("Assignment", "Submission status viewed", "The user viewed the submission status page for assignment '201'."),
        ("Assignment", "A submission has been submitted.", "The user submitted work for assignment with course module id '201'."),
    ]
    quiz_templates = [
        ("Quiz", "Course module viewed", "The user viewed the 'quiz' activity with course module id '301'."),
        ("Quiz", "Quiz attempt started", "The user started an attempt on quiz '301'."),
        ("Quiz", "Quiz attempt submitted", "The user submitted an attempt on quiz '301'."),
        ("Quiz", "Quiz attempt reviewed", "The user reviewed attempt on quiz '301'."),
    ]
    forum_templates = [
        ("Forum", "Course module viewed", "The user viewed the 'forum' activity with course module id '401'."),
        ("Forum", "Discussion viewed", "The user viewed discussion 'Лабораторна робота №2'."),
        ("Forum", "Some content has been posted.", "The user posted a reply in forum '401'."),
    ]

    events: list[dict[str, str | datetime]] = []

    def add_event(user: str, dt: datetime, template: tuple[str, str, str], ip: str) -> None:
        comp, ev_name, desc = template
        events.append(
            {
                "dt": dt,
                "Time": dt.strftime("%d/%m/%y, %H:%M:%S"),
                "User full name": user,
                "Affected user": "-",
                "Event context": "Course: Інженерія якості ПЗ",
                "Component": comp,
                "Event name": ev_name,
                "Description": desc,
                "Origin": "web",
                "IP address": ip,
            }
        )

    for idx, (name, tier) in enumerate(students_profiles):
        ip = f"192.168.1.{20 + idx}"
        if tier == "Green":
            n_mat = int(rng.integers(22, 38))
            n_ass = int(rng.integers(6, 12))
            n_quiz = int(rng.integers(7, 14))
            n_for = int(rng.integers(3, 8))
            hours_pool = rng.integers(0, total_hours, size=n_mat + n_ass + n_quiz + n_for)
        elif tier == "Yellow":
            n_mat = int(rng.integers(10, 18))
            n_ass = int(rng.integers(2, 5))
            n_quiz = int(rng.integers(2, 5))
            n_for = int(rng.integers(0, 3))
            # Sporadic activity clustered into 4-6 distinct days with multi-day gaps
            total_ev = n_mat + n_ass + n_quiz + n_for
            n_burst_days = int(rng.integers(4, 7))
            chosen_days = sorted(rng.choice(range(4, 23), size=n_burst_days, replace=False))
            hours_pool = [
                int(day) * 24 + int(rng.integers(1, 10))
                for day in rng.choice(chosen_days, size=total_ev)
            ]
        else:
            if idx % 2 == 0:
                # Early dropout: few events only in the first 5 days
                n_mat = int(rng.integers(3, 7))
                n_ass = int(rng.integers(0, 2))
                n_quiz = 0
                n_for = 0
                hours_pool = rng.integers(0, 24 * 5, size=n_mat + n_ass + n_quiz + n_for)
            else:
                # Last-minute crammer: almost all activity in final 24h
                n_mat = int(rng.integers(4, 9))
                n_ass = int(rng.integers(1, 3))
                n_quiz = int(rng.integers(0, 2))
                n_for = 0
                hours_pool = rng.integers(total_hours - 22, total_hours, size=n_mat + n_ass + n_quiz + n_for)

        templates_list = (
            [material_templates[int(rng.integers(0, len(material_templates)))] for _ in range(n_mat)]
            + [assignment_templates[int(rng.integers(0, len(assignment_templates)))] for _ in range(n_ass)]
            + [quiz_templates[int(rng.integers(0, len(quiz_templates)))] for _ in range(n_quiz)]
            + [forum_templates[int(rng.integers(0, len(forum_templates)))] for _ in range(n_for)]
        )
        for h, tmpl in zip(hours_pool, templates_list):
            minute = int(rng.integers(0, 60))
            sec = int(rng.integers(0, 60))
            dt = course_start + timedelta(hours=int(h), minutes=minute, seconds=sec)
            add_event(name, dt, tmpl, ip)

    # Add service/guest account events and log-viewing events to demonstrate filtering
    for i in range(8):
        dt = course_start + timedelta(days=int(rng.integers(0, 24)), hours=int(rng.integers(8, 20)))
        add_event("Guest user", dt, material_templates[0], "10.0.0.5")
    for i in range(6):
        dt = course_start + timedelta(days=int(rng.integers(1, 24)), hours=int(rng.integers(9, 18)))
        add_event(
            "Коваленко Анна",
            dt,
            ("Logs", "Log report viewed", "The user viewed the log report for the course."),
            "192.168.1.20",
        )
    add_event(
        "Admin User",
        course_end - timedelta(hours=3),
        ("Logs", "Log report viewed", "The user viewed the log report for the course."),
        "127.0.0.1",
    )

    out_df = pd.DataFrame(events).sort_values("dt", ascending=False).drop(columns=["dt"])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(output_path, index=False, encoding="utf-8-sig")
    print(f"Sample Moodle logs saved to: {output_path} ({len(out_df)} rows)")
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train Random Forest model for Moodle Learning Analytics and generate sample logs."
    )
    parser.add_argument("--samples-per-class", type=int, default=600)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--skip-sample-logs", action="store_true")
    args = parser.parse_args()

    train_and_save_model(n_per_class=args.samples_per_class, seed=args.seed)
    if not args.skip_sample_logs:
        generate_sample_moodle_logs(seed=args.seed)


if __name__ == "__main__":
    main()
