"""Streamlit UI components for the Moodle Learning Analytics Dashboard."""

from __future__ import annotations

import html
from datetime import datetime, timedelta
from typing import Any

import pandas as pd
import plotly.express as px
import streamlit as st

from src.config import (
    MODEL_PATH,
    REQUIRED_COLUMNS,
    RISK_COLORS,
    RISK_LEVELS,
    RISK_SHORT_UA,
    SAMPLE_DATA_PATH,
)
from src.exporter import export_to_csv_bytes, export_to_xlsx_bytes
from src.features import compute_student_features
from src.model import RiskPredictor
from src.parser import MoodleLogValidationError, filter_moodle_logs, parse_moodle_logs
from src.state import init_session_state, reset_loaded_data, sync_selected_student


def _inject_styles() -> None:
    """Apply clean visual styling for risk badges and metric cards."""
    st.markdown(
        """
        <style>
        .risk-badge {
            display: inline-block;
            padding: 0.22rem 0.65rem;
            border-radius: 999px;
            font-weight: 600;
            font-size: 0.85rem;
            color: #ffffff;
        }
        .risk-Green { background-color: #2E9F5E; }
        .risk-Yellow { background-color: #E6A100; color: #1f1f1f; }
        .risk-Red { background-color: #D9383A; }
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_resource(show_spinner=False)
def _get_predictor(model_mtime: float) -> RiskPredictor:
    """Load RiskPredictor, invalidating cache automatically when model file changes."""
    _ = model_mtime
    return RiskPredictor(MODEL_PATH)


def _load_predictor() -> RiskPredictor:
    mtime = MODEL_PATH.stat().st_mtime if MODEL_PATH.exists() else -1.0
    return _get_predictor(mtime)


def _handle_data_input() -> None:
    """Render sidebar file upload, sample loader, filtering, and deadline controls."""
    with st.sidebar:
        st.header("1. Вхідні дані Moodle")
        uploaded_file = st.file_uploader(
            "Завантажте лог-файл (CSV або XLSX)",
            type=["csv", "xlsx", "xlsm"],
            key=f"moodle_file_uploader_{st.session_state['uploader_key_version']}",
        )

        col_demo, col_clear = st.columns(2)
        with col_demo:
            if st.button("Демо-дані", use_container_width=True):
                reset_loaded_data(clear_uploader=True)
                st.session_state["use_sample_data"] = True
                st.rerun()

        with col_clear:
            if st.button("Очистити", use_container_width=True):
                reset_loaded_data(clear_uploader=True)
                st.rerun()

        # Parse uploaded file or demo file only when source changes
        if uploaded_file is not None:
            source_key = f"upload:{uploaded_file.name}:{uploaded_file.size}"
            if st.session_state["loaded_source_key"] != source_key:
                try:
                    raw_df, stats = parse_moodle_logs(
                        uploaded_file, filename=uploaded_file.name)
                    st.session_state["raw_logs_df"] = raw_df
                    st.session_state["parse_stats"] = stats
                    st.session_state["loaded_source_key"] = source_key
                    st.session_state["loaded_file_name"] = uploaded_file.name
                    st.session_state["use_sample_data"] = False
                    st.session_state["upload_error"] = None
                    if not st.session_state.get("deadline_enabled") and not raw_df.empty:
                        st.session_state["deadline_date"] = raw_df["Time"].max().date()
                except MoodleLogValidationError as exc:
                    st.session_state["upload_error"] = (
                        exc.message, exc.details)
                    st.session_state["raw_logs_df"] = None
                    st.session_state["parse_stats"] = None
                    st.session_state["loaded_source_key"] = source_key
                    st.session_state["loaded_file_name"] = None
                except Exception as exc:
                    st.session_state["upload_error"] = (
                        "Не вдалося обробити завантажений файл. Перевірте його формат і структуру колонок Moodle.",
                        [str(exc)[:250]],
                    )
                    st.session_state["raw_logs_df"] = None
                    st.session_state["parse_stats"] = None
                    st.session_state["loaded_source_key"] = source_key
                    st.session_state["loaded_file_name"] = None
        elif st.session_state.get("use_sample_data"):
            source_key = "sample:moodle_logs"
            if st.session_state["loaded_source_key"] != source_key:
                if SAMPLE_DATA_PATH.exists():
                    try:
                        raw_df, stats = parse_moodle_logs(SAMPLE_DATA_PATH)
                        st.session_state["raw_logs_df"] = raw_df
                        st.session_state["parse_stats"] = stats
                        st.session_state["loaded_source_key"] = source_key
                        st.session_state["loaded_file_name"] = SAMPLE_DATA_PATH.name
                        st.session_state["upload_error"] = None
                        if not st.session_state.get("deadline_enabled") and not raw_df.empty:
                            st.session_state["deadline_date"] = raw_df["Time"].max().date()
                    except MoodleLogValidationError as exc:
                        st.session_state["upload_error"] = (
                            exc.message, exc.details)
                        st.session_state["raw_logs_df"] = None
                        st.session_state["parse_stats"] = None
                        st.session_state["loaded_file_name"] = None
                        st.session_state["use_sample_data"] = False
                    except Exception as exc:
                        st.session_state["upload_error"] = (
                            "Не вдалося прочитати демонстраційний файл логів.",
                            [str(exc)[:250]],
                        )
                        st.session_state["raw_logs_df"] = None
                        st.session_state["parse_stats"] = None
                        st.session_state["loaded_file_name"] = None
                        st.session_state["use_sample_data"] = False
                else:
                    st.session_state["upload_error"] = (
                        "Демонстраційний файл data/sample_moodle_logs.csv не знайдено.",
                        ["Запустіть python scripts/train_model.py для генерації демо-даних."],
                    )
                    st.session_state["raw_logs_df"] = None
                    st.session_state["parse_stats"] = None
                    st.session_state["loaded_file_name"] = None
                    st.session_state["use_sample_data"] = False

        st.divider()
        st.header("2. Фільтрація логів")
        st.checkbox(
            "Виключати службові/гостьові акаунти",
            key="exclude_service_accounts",
        )
        with st.expander("Додаткові налаштування", expanded=False):
            st.text_input(
                "Додаткові акаунти для виключення",
                key="custom_excluded_text",
                placeholder="Напр.: Викладач Іванов, Тест",
            )
            st.checkbox(
                "Виключати події перегляду логів (Component == 'Logs')",
                key="exclude_log_events",
            )

        st.divider()
        st.header("3. Оцінка прокрастинації")
        st.checkbox(
            "Вказати дедлайн курсу/завдання",
            key="deadline_enabled",
        )
        if st.session_state["deadline_enabled"]:
            d_col, t_col = st.columns(2)
            with d_col:
                st.date_input("Дата дедлайну", key="deadline_date")
            with t_col:
                st.time_input("Час дедлайну", key="deadline_time")


def _render_empty_state() -> None:
    """Display instructions and quick-start action when no dataset is loaded."""
    st.info(
        "Завантажте експорт логів LMS Moodle (CSV або XLSX) на бічній панелі ліворуч "
        "або натисніть кнопку нижче, щоб завантажити демонстраційний набір даних."
    )
    if st.button("Завантажити демонстраційні логи Moodle", type="primary"):
        reset_loaded_data(clear_uploader=True)
        st.session_state["use_sample_data"] = True
        st.rerun()

    with st.expander("Вимоги до структури логів Moodle"):
        st.markdown(
            "Підтримуються формати **CSV** (кодування UTF-8, роздільники `,`, `;`, `Tab`) "
            "та **XLSX**. Обов'язкові колонки:"
        )
        st.code(", ".join(REQUIRED_COLUMNS), language="text")
        st.caption("Очікуваний формат дати та часу: `25/11/26, 17:52:38`.")


def _render_overview_section(
    predictions_df: pd.DataFrame,
    parse_stats: Any,
) -> None:
    """Render file summary, KPI metrics, and distribution charts."""
    total_students = len(predictions_df)
    file_name = st.session_state.get("loaded_file_name") or "—"
    st.caption(f"Файл: **{file_name}** | Студентів: **{total_students}**")
    if parse_stats is not None:
        for warning_msg in parse_stats.warnings:
            st.warning(warning_msg)

    counts = predictions_df["risk_level"].value_counts().to_dict()
    n_green = int(counts.get("Green", 0))
    n_yellow = int(counts.get("Yellow", 0))
    n_red = int(counts.get("Red", 0))
    avg_proc = float(
        predictions_df["procrastination_index"].mean()) if total_students else 0.0

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Всього студентів", total_students)
    k2.metric(
        "Green (Низький)",
        f"{n_green}",
        delta=f"{(n_green / max(total_students, 1) * 100):.1f}% від групи",
        delta_color="off",
        delta_arrow="off",
    )
    k3.metric(
        "Yellow (Середній)",
        f"{n_yellow}",
        delta=f"{(n_yellow / max(total_students, 1) * 100):.1f}% від групи",
        delta_color="off",
        delta_arrow="off",
    )
    k4.metric(
        "Red (Високий)",
        f"{n_red}",
        delta=f"{(n_red / max(total_students, 1) * 100):.1f}% від групи",
        delta_color="off",
        delta_arrow="off",
    )
    k5.metric("Сер. прокрастинація", f"{avg_proc:.2f}")

    st.subheader("Загальний дашборд ризиків")
    chart_left, chart_right = st.columns([1, 1.35])

    with chart_left:
        dist_df = pd.DataFrame(
            {
                "risk_level": list(RISK_LEVELS),
                "count": [n_green, n_yellow, n_red],
            }
        )
        fig_pie = px.pie(
            dist_df,
            values="count",
            names="risk_level",
            color="risk_level",
            color_discrete_map=RISK_COLORS,
            hole=0.52,
            title="Розподіл студентів за зонами ризику",
        )
        fig_pie.update_traces(textposition="inside", textinfo="value+percent")
        fig_pie.update_layout(margin=dict(
            t=45, b=15, l=15, r=15), legend_title_text="Зона")
        st.plotly_chart(fig_pie, use_container_width=True)

    with chart_right:
        fig_scatter = px.scatter(
            predictions_df,
            x="total_events",
            y="procrastination_index",
            color="risk_level",
            color_discrete_map=RISK_COLORS,
            category_orders={"risk_level": ["Red", "Yellow", "Green"]},
            hover_name="student_name",
            hover_data={
                "total_events": True,
                "procrastination_index": ":.2f",
                "risk_score": ":.1f",
                "risk_level": True,
            },
            labels={
                "total_events": "Загальна активність (подій)",
                "procrastination_index": "Індекс прокрастинації",
                "risk_level": "Зона ризику",
            },
            title="Активність та прокрастинація студентів",
        )
        fig_scatter.update_traces(
            marker=dict(
                size=12,
                opacity=0.9,
                line=dict(width=1, color="rgba(255, 255, 255, 0.7)"),
            )
        )
        fig_scatter.update_layout(
            margin=dict(t=45, b=15, l=15, r=15),
            legend=dict(itemsizing="constant"),
        )
        st.plotly_chart(fig_scatter, use_container_width=True)


def _render_students_table_and_export(predictions_df: pd.DataFrame) -> pd.DataFrame:
    """Render persistent search, risk filter, main student table, and CSV/XLSX export."""
    st.subheader("Список студентів та експорт результатів")

    f1, f2 = st.columns([1.4, 1.6])
    with f1:
        st.text_input(
            "Пошук за ім'ям студента",
            key="search_query",
            placeholder="Введіть ім'я або прізвище...",
        )
    with f2:
        st.multiselect(
            "Фільтр за рівнем ризику",
            options=list(RISK_LEVELS),
            key="selected_risk_levels",
        )

    filtered = predictions_df.copy()
    query = st.session_state["search_query"].strip().lower()
    if query:
        filtered = filtered[
            filtered["student_name"].astype(
                str).str.lower().str.contains(query, regex=False)
        ]

    selected_levels = st.session_state["selected_risk_levels"]
    if selected_levels:
        filtered = filtered[filtered["risk_level"].isin(selected_levels)]
    else:
        filtered = filtered.iloc[0:0]

    filtered = filtered.reset_index(drop=True)

    exp1, exp2, _ = st.columns([1, 1, 2])
    with exp1:
        st.download_button(
            label=f"Експорт CSV ({len(filtered)})",
            data=export_to_csv_bytes(filtered),
            file_name="learning_analytics_risk.csv",
            mime="text/csv",
            disabled=filtered.empty,
            use_container_width=True,
        )
    with exp2:
        st.download_button(
            label=f"Експорт XLSX ({len(filtered)})",
            data=export_to_xlsx_bytes(filtered),
            file_name="learning_analytics_risk.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            disabled=filtered.empty,
            use_container_width=True,
        )

    if filtered.empty:
        st.warning("За заданими фільтрами студентів не знайдено.")
        return filtered

    table_view = filtered[
        [
            "student_name",
            "risk_level",
            "risk_score",
            "total_events",
            "active_days",
            "procrastination_index",
            "risk_reasons",
        ]
    ].rename(
        columns={
            "student_name": "Студент",
            "risk_level": "Рівень ризику",
            "risk_score": "Бал ризику",
            "total_events": "Подій",
            "active_days": "Активні дні",
            "procrastination_index": "Прокрастинація",
            "risk_reasons": "Основні причини",
        }
    )

    st.dataframe(
        table_view,
        use_container_width=True,
        hide_index=True,
        column_config={
            "Студент": st.column_config.TextColumn("Студент", width="medium"),
            "Рівень ризику": st.column_config.TextColumn("Рівень ризику", width="small"),
            "Бал ризику": st.column_config.NumberColumn("Бал ризику", format="%.1f", width="small"),
            "Подій": st.column_config.NumberColumn("Подій", width="small"),
            "Активні дні": st.column_config.NumberColumn("Активні дні", width="small"),
            "Прокрастинація": st.column_config.NumberColumn("Прокрастинація", format="%.2f", width="small"),
            "Основні причини": st.column_config.TextColumn("Основні причини", width=460),
        },
    )
    return filtered


def _build_student_timeline_figure(
    student_logs: pd.DataFrame,
    student_name: str,
):
    """Build daily stacked bar timeline figure, keeping bars visible even for 1 active day."""
    timeline_df = student_logs.copy()
    timeline_df["Time"] = pd.to_datetime(timeline_df["Time"], errors="coerce")
    timeline_df = timeline_df.dropna(subset=["Time"])
    timeline_df["Дата"] = timeline_df["Time"].dt.date
    daily_counts = (
        timeline_df.groupby(["Дата", "Component"], as_index=False)
        .size()
        .rename(columns={"size": "Кількість подій"})
    )
    if daily_counts.empty:
        return None

    fig_timeline = px.bar(
        daily_counts,
        x="Дата",
        y="Кількість подій",
        color="Component",
        barmode="stack",
        title=f"Хронологія навчальної активності: {student_name}",
    )
    # Use explicit 0.5-day width (in ms) on date axis so 1-day bars never collapse to 0 px.
    fig_timeline.update_traces(width=43_200_000)
    if daily_counts["Дата"].nunique() == 1:
        only_day = daily_counts["Дата"].iloc[0]
        fig_timeline.update_xaxes(
            dtick="D1",
            range=[only_day - timedelta(days=1), only_day + timedelta(days=1)],
        )
    fig_timeline.update_layout(
        margin=dict(t=40, b=15, l=15, r=15),
        height=300,
    )
    return fig_timeline


def _render_student_detail_card(
    predictions_df: pd.DataFrame,
    filtered_logs_df: pd.DataFrame,
) -> None:
    """Render persistent detailed student card and chronological Moodle event history."""
    st.subheader("Детальна картка студента та хронологія подій")

    all_students = predictions_df["student_name"].tolist()
    sync_selected_student(all_students)
    if not all_students:
        return

    chosen_student = st.selectbox(
        "Оберіть студента",
        options=all_students,
        key="selected_student",
    )

    row = predictions_df.loc[predictions_df["student_name"]
                             == chosen_student].iloc[0]
    risk_lvl = str(row["risk_level"])
    badge_html = f'<span class="risk-badge risk-{risk_lvl}">{risk_lvl} ({RISK_SHORT_UA.get(risk_lvl, risk_lvl)})</span>'

    with st.container(border=True):
        head_left, head_right = st.columns([2.2, 1.3])
        with head_left:
            safe_student_name = html.escape(str(chosen_student))
            st.markdown(
                f"### {safe_student_name} &nbsp; {badge_html}", unsafe_allow_html=True)
            st.write(f"**Фактори ризику:** {row['risk_reasons']}")
        with head_right:
            st.metric("Індекс ризику (0–100)", f"{row['risk_score']:.1f}")

        m1, m2, m3, m4, m5, m6, m7 = st.columns(7)
        m1.metric("Загальна активність", int(row["total_events"]))
        m2.metric("Активні дні", int(row["active_days"]))
        m3.metric("Матеріали", int(row["material_views"]))
        m4.metric("Assignment", int(row["assignment_events"]))
        m5.metric("Quiz", int(row["quiz_events"]))
        m6.metric("Forum", int(row["forum_events"]))
        m7.metric("Прокрастинація", f"{row['procrastination_index']:.2f}")

    student_logs = filtered_logs_df[
        filtered_logs_df["User full name"] == chosen_student
    ].sort_values("Time", ascending=False)

    if student_logs.empty:
        st.info("Події для цього студента відсутні після поточних фільтрів.")
        return

    # Activity timeline chart by day and component
    fig_timeline = _build_student_timeline_figure(student_logs, chosen_student)
    if fig_timeline is not None:
        st.plotly_chart(fig_timeline, use_container_width=True)

    components_list = ["Усі компоненти"] + sorted(
        student_logs["Component"].replace("", pd.NA).dropna().astype(str).unique().tolist()
    )
    if st.session_state.get("student_event_component_filter") not in components_list:
        st.session_state["student_event_component_filter"] = "Усі компоненти"

    selected_comp = st.selectbox(
        "Фільтр подій студента за компонентом Moodle",
        options=components_list,
        key="student_event_component_filter",
    )

    events_view = student_logs
    if selected_comp != "Усі компоненти":
        events_view = events_view[events_view["Component"] == selected_comp]

    events_display = events_view[
        ["Time", "Component", "Event name", "Event context", "Description"]
    ].copy()
    events_display["Time"] = (
        pd.to_datetime(events_display["Time"], errors="coerce")
        .dt.strftime("%d/%m/%y, %H:%M:%S")
        .fillna("")
    )
    events_display = events_display.rename(
        columns={
            "Time": "Час",
            "Component": "Компонент",
            "Event name": "Подія",
            "Event context": "Контекст",
            "Description": "Опис",
        }
    )
    st.dataframe(
        events_display,
        use_container_width=True,
        hide_index=True,
        column_config={
            "Час": st.column_config.TextColumn("Час", width="small"),
            "Компонент": st.column_config.TextColumn("Компонент", width="small"),
            "Подія": st.column_config.TextColumn("Подія", width="medium"),
            "Контекст": st.column_config.TextColumn("Контекст", width="medium"),
            "Опис": st.column_config.TextColumn("Опис", width=400),
        },
    )


def render_dashboard() -> None:
    """Main Streamlit dashboard orchestration."""
    init_session_state()
    _inject_styles()

    st.title("Learning Analytics Dashboard")
    st.caption(
        "Аналіз активності студентів за логами LMS Moodle та класифікація зон ризику (Green / Yellow / Red)."
    )

    _handle_data_input()

    upload_err = st.session_state.get("upload_error")
    if upload_err:
        msg, details = upload_err
        st.error(msg)
        for detail in details:
            st.caption(detail)

    raw_logs_df = st.session_state.get("raw_logs_df")
    parse_stats = st.session_state.get("parse_stats")

    if raw_logs_df is None or raw_logs_df.empty:
        _render_empty_state()
        return

    custom_excluded = [
        part.strip()
        for part in st.session_state["custom_excluded_text"].split(",")
        if part.strip()
    ]
    filtered_logs_df, filtered_stats = filter_moodle_logs(
        raw_logs_df,
        base_stats=parse_stats,
        exclude_service_accounts=st.session_state["exclude_service_accounts"],
        exclude_log_events=st.session_state["exclude_log_events"],
        custom_excluded_accounts=custom_excluded,
    )

    if filtered_logs_df.empty:
        st.warning(
            "Після виключення службових акаунтів та подій перегляду логів записів не залишилося. "
            "Змініть параметри фільтрації на бічній панелі."
        )
        return

    deadline_dt: datetime | None = None
    if st.session_state["deadline_enabled"]:
        deadline_dt = datetime.combine(
            st.session_state["deadline_date"],
            st.session_state["deadline_time"],
        )

    features_df = compute_student_features(
        filtered_logs_df, deadline=deadline_dt)
    predictor = _load_predictor()
    predictions_df = predictor.predict(features_df)

    _render_overview_section(predictions_df, filtered_stats)
    st.divider()
    _render_students_table_and_export(predictions_df)
    st.divider()
    _render_student_detail_card(predictions_df, filtered_logs_df)
