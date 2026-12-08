"""Project-wide configuration, constants, and schemas."""

from __future__ import annotations

from pathlib import Path

BASE_DIR: Path = Path(__file__).resolve().parent.parent
MODELS_DIR: Path = BASE_DIR / "models"
DATA_DIR: Path = BASE_DIR / "data"
MODEL_PATH: Path = MODELS_DIR / "risk_model.joblib"
SAMPLE_DATA_PATH: Path = DATA_DIR / "sample_moodle_logs.csv"

REQUIRED_COLUMNS: tuple[str, ...] = (
    "Time",
    "User full name",
    "Affected user",
    "Event context",
    "Component",
    "Event name",
    "Description",
    "Origin",
    "IP address",
)

# Service/guest accounts excluded when the corresponding option is enabled.
DEFAULT_EXCLUDED_ACCOUNTS: tuple[str, ...] = (
    "Guest user",
    "Гостьовий користувач",
    "Guest",
    "System",
    "Admin User",
    "-",
)

# Components considered "log viewing" events in Moodle.
LOG_VIEW_COMPONENTS: tuple[str, ...] = ("logs",)

# Moodle component classification rules (case-insensitive substring/exact checks).
MATERIAL_COMPONENTS: tuple[str, ...] = (
    "file",
    "page",
    "url",
    "folder",
    "book",
    "lesson",
    "label",
    "resource",
    "scorm",
    "imscp",
    "lti",
    "h5p",
)
ASSIGNMENT_COMPONENTS: tuple[str, ...] = ("assignment", "assign", "mod_assign")
QUIZ_COMPONENTS: tuple[str, ...] = ("quiz", "mod_quiz")
FORUM_COMPONENTS: tuple[str, ...] = ("forum", "mod_forum")

RISK_LEVELS: tuple[str, ...] = ("Green", "Yellow", "Red")

RISK_LABELS_UA: dict[str, str] = {
    "Green": "Green — Низький ризик",
    "Yellow": "Yellow — Середній ризик",
    "Red": "Red — Високий ризик",
}

RISK_SHORT_UA: dict[str, str] = {
    "Green": "Низький ризик",
    "Yellow": "Середній ризик",
    "Red": "Високий ризик",
}

RISK_COLORS: dict[str, str] = {
    "Green": "#2E9F5E",
    "Yellow": "#E6A100",
    "Red": "#D9383A",
}

FEATURE_COLUMNS: tuple[str, ...] = (
    "total_events",
    "active_days",
    "material_views",
    "assignment_events",
    "quiz_events",
    "forum_events",
    "interactive_events",
    "last_24h_share",
    "avg_gap_hours",
    "max_gap_days",
    "procrastination_index",
    "days_since_last_activity",
)

FEATURE_LABELS_UA: dict[str, str] = {
    "total_events": "Загальна активність",
    "active_days": "Активні дні",
    "material_views": "Перегляди матеріалів/модулів",
    "assignment_events": "Активність в Assignment",
    "quiz_events": "Активність у Quiz",
    "forum_events": "Активність у Forum",
    "interactive_events": "Інтерактивна активність (A+Q+F)",
    "last_24h_share": "Частка подій за останні 24 год",
    "avg_gap_hours": "Середній інтервал між подіями (год)",
    "max_gap_days": "Максимальна перерва (днів)",
    "procrastination_index": "Індекс прокрастинації",
    "days_since_last_activity": "Днів без активності",
}
