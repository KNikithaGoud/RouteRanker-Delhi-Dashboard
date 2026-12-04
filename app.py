"""
RouteRanker | Delhi Transit Intelligence
Run from the project root:
    python -m streamlit run app.py

Delhi-only dashboard. Reads existing analytical outputs; does not train models,
change schedules, or claim that scheduled services were operated.
"""
from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parent
PROC = ROOT / "processed_data"
EXT = ROOT / "external_data" / "delhi_ticketing_oct2026"

st.set_page_config(
    page_title="RouteRanker | Delhi Transit Intelligence",
    page_icon="RR",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Restrained, high-contrast visual system.
INK = "#14243A"
TEXT = "#26364A"
MUTED = "#617186"
TEAL = "#087F8C"
BLUE = "#365F9D"
AMBER = "#A76512"
RED = "#B54747"
LINE = "#D9E1EA"
BG = "#F4F6F9"
WHITE = "#FFFFFF"
PALETTE = [TEAL, BLUE, AMBER, "#7866A6", "#54836C", "#B56B5D"]

PATHS = {
    "routes": PROC / "bus_route_features_with_observed_passengers.csv",
    "screening": PROC / "optimization" / "delhi_inefficient_route_screening.csv",
    "headways": PROC / "optimization" / "delhi_full_day_headway_route_summary.csv",
    "simulation": PROC / "optimization" / "delhi_frequency_simulation_one_extra_trip.csv",
    "passenger_metrics": PROC / "delhi_passenger_demand" / "passenger_model_evaluation_metrics.csv",
    "passenger_predictions": PROC / "delhi_passenger_demand" / "passenger_model_test_predictions.csv",
    "passenger_metadata": PROC / "delhi_passenger_demand" / "passenger_model_metadata.json",
    "kmeans_metrics": PROC / "kmeans_evaluation" / "kmeans_metrics.csv",
    "kmeans_assignments": PROC / "kmeans_evaluation" / "kmeans_selected_assignments.csv",
    "kmeans_profiles": PROC / "kmeans_evaluation" / "kmeans_selected_profiles.csv",
    "classification_metrics": PROC / "classification_evaluation" / "xgboost_random_forest_comparison.csv",
    "classification_predictions": PROC / "classification_evaluation" / "new_route_predictions" / "bus_inference_test_predictions.csv",
    "classification_metadata": PROC / "classification_evaluation" / "saved_models" / "bus_metadata.json",
    "ticket_route_hour": EXT / "delhi_route_hour_observed_ticket_counts.csv",
    "ticket_schedule_comparison": EXT / "delhi_date_aware_route_hour_schedule_passenger_comparison_oct2026.csv",
    "ticket_hourly": EXT / "delhi_observed_hourly_passenger_summary.csv",
    "ticket_daily": EXT / "delhi_observed_daily_passenger_summary.csv",
    "ticket_agency": EXT / "delhi_observed_agency_passenger_summary.csv",
}


# ---------- Styling ----------
st.markdown(
    f"""
    <style>
    :root {{ color-scheme: light; }}
    html, body, [data-testid="stAppViewContainer"], [data-testid="stApp"] {{
        background:{BG} !important; color:{TEXT} !important;
    }}
    .block-container {{
        width:100%; max-width:1500px; box-sizing:border-box;
        padding:1.25rem clamp(1rem, 3vw, 2rem) 2.5rem;
    }}
    [data-testid="stHeader"], [data-testid="stToolbar"] {{
        background:{BG} !important;
    }}
    [data-testid="stMarkdownContainer"], [data-testid="stMarkdownContainer"] p,
    [data-testid="stMarkdownContainer"] li, [data-testid="stCaptionContainer"] p {{
        color:{TEXT};
    }}
    [data-testid="stMarkdownContainer"] h1, [data-testid="stMarkdownContainer"] h2,
    [data-testid="stMarkdownContainer"] h3, h1, h2, h3 {{
        color:{INK} !important; font-weight:750 !important; letter-spacing:-.02em;
    }}
    h1 {{ font-size:1.9rem !important; }}
    h2 {{ font-size:1.28rem !important; }}
    h3 {{ font-size:1.05rem !important; }}
    [data-testid="stSidebar"] {{ background:#172B4D !important; border-right:1px solid #29415F; }}
    [data-testid="stSidebar"] * {{ color:#F4F7FB !important; }}
    [data-testid="stSidebar"] [data-testid="stCaptionContainer"] p {{ color:#C4D0DE !important; }}
    [data-testid="stSidebar"] hr {{ border-color:#405570 !important; }}
    [data-testid="stSidebar"] [data-baseweb="select"] * {{ color:#172B4D !important; }}
    .rr-brand {{ font-size:1.55rem; font-weight:800; letter-spacing:-.04em; color:#fff; }}
    .rr-subbrand {{ font-size:.82rem; color:#D1DCE8; margin-top:.12rem; }}
    .rr-header {{ background:#fff; border:1px solid {LINE}; border-radius:13px;
        padding:1.2rem 1.45rem; margin-bottom:1.1rem; }}
    .rr-kicker {{ color:{TEAL}; font-size:.7rem; font-weight:800; letter-spacing:.12em;
        text-transform:uppercase; margin-bottom:.35rem; }}
    .rr-header h1 {{ color:{INK} !important; margin:0 0 .3rem; font-size:1.8rem !important; }}
    .rr-header p {{ color:{MUTED} !important; margin:0; font-size:.94rem; line-height:1.5; }}
    .rr-tag {{ color:{MUTED}; font-size:.7rem; font-weight:700; text-align:right; white-space:nowrap; }}
    .rr-tag strong {{ display:block; color:{INK}; font-size:.88rem; margin-top:.2rem; }}
    .rr-section {{ border-bottom:1px solid {LINE}; padding-bottom:.5rem; margin:1.5rem 0 .85rem; }}
    .rr-section h2 {{ margin:0 !important; color:{INK} !important; font-size:1.22rem !important; }}
    .rr-section p {{ color:{MUTED} !important; margin:.22rem 0 0; font-size:.83rem; }}
    .rr-metric {{ background:#fff; border:1px solid {LINE}; border-radius:10px;
        padding:.9rem 1rem; min-height:112px; }}
    .rr-metric-label {{ color:{MUTED}; font-size:.77rem; font-weight:700; line-height:1.35; }}
    .rr-metric-value {{ color:{INK}; font-size:1.65rem; font-weight:850; line-height:1.25;
        margin:.38rem 0 .2rem; letter-spacing:-.035em; overflow-wrap:anywhere; }}
    .rr-metric-foot {{ color:{MUTED}; font-size:.73rem; line-height:1.4; }}
    .rr-callout {{ background:#EAF2F8; border-left:4px solid {BLUE}; border-radius:7px;
        padding:.8rem .95rem; color:{INK}; line-height:1.55; }}
    .rr-warning {{ background:#FFF5E8; border-left-color:{AMBER}; }}
    .rr-insight {{ background:#fff; border:1px solid {LINE}; border-radius:9px;
        padding:.9rem 1rem; min-height:112px; }}
    .rr-insight b {{ color:{INK}; display:block; margin-bottom:.28rem; }}
    .rr-insight span {{ color:{MUTED}; font-size:.84rem; line-height:1.48; }}
    div[data-testid="stDataFrame"] {{ border:1px solid {LINE}; border-radius:8px; overflow:hidden; }}
    [data-testid="stPlotlyChart"] {{ background:#fff; border:1px solid {LINE};
        border-radius:9px; padding:.25rem; }}
    .stButton button, .stDownloadButton button {{ border-radius:7px; font-weight:650; }}
    .stButton button[kind="primary"] {{ background:{INK}; border-color:{INK}; }}
    @media (max-width:800px) {{
        .block-container {{ padding-left:1rem; padding-right:1rem; }}
        .rr-tag {{ display:none; }}
    }}
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------- Data loading and safe display helpers ----------
@st.cache_data(show_spinner=False, ttl=600)
def read_csv(path_string: str) -> pd.DataFrame:
    path = Path(path_string)
    if not path.exists():
        return pd.DataFrame()
    try:
        return pd.read_csv(path, low_memory=False)
    except Exception as exc:
        return pd.DataFrame({"__load_error__": [str(exc)]})


@st.cache_data(show_spinner=False, ttl=600)
def read_json(path_string: str) -> dict:
    path = Path(path_string)
    try:
        with path.open("r", encoding="utf-8-sig") as handle:
            value = json.load(handle)
        return value if isinstance(value, dict) else {}
    except Exception:
        return {}


def numeric(series: Any) -> pd.Series:
    return pd.to_numeric(series, errors="coerce")


def as_bool(series: pd.Series) -> pd.Series:
    if pd.api.types.is_bool_dtype(series):
        return series.fillna(False)
    return series.astype(str).str.strip().str.lower().isin(["true", "1", "yes", "y"])


def sum_col(frame: pd.DataFrame, column: str) -> float:
    return float(numeric(frame[column]).fillna(0).sum()) if column in frame else 0.0


def fmt(value: Any, digits: int = 0) -> str:
    if value is None:
        return "—"
    try:
        if pd.isna(value):
            return "—"
        return f"{float(value):,.{digits}f}" if digits else f"{int(round(float(value))):,}"
    except (TypeError, ValueError):
        return "—"


def relative(path: Path) -> str:
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


def metric(label: str, value: Any, foot: str = "") -> None:
    safe_label = html.escape(str(label))
    safe_value = html.escape(str(value))
    safe_foot = html.escape(str(foot))
    st.markdown(
        f'<div class="rr-metric"><div class="rr-metric-label">{safe_label}</div>'
        f'<div class="rr-metric-value">{safe_value}</div>'
        f'<div class="rr-metric-foot">{safe_foot}</div></div>',
        unsafe_allow_html=True,
    )


def section(title: str, note_text: str | None = None) -> None:
    safe_title = html.escape(title)
    note_html = f"<p>{html.escape(note_text)}</p>" if note_text else ""
    st.markdown(
        f'<div class="rr-section"><h2>{safe_title}</h2>{note_html}</div>',
        unsafe_allow_html=True,
    )


def header(title: str, subtitle: str) -> None:
    st.markdown(
        f'<div class="rr-header"><div class="rr-kicker">Delhi transit intelligence</div>'
        f'<div style="display:flex;justify-content:space-between;gap:1rem;align-items:flex-start">'
        f'<div><h1>{html.escape(title)}</h1><p>{html.escape(subtitle)}</p></div>'
        f'<div class="rr-tag">ANALYTICAL DATASET<strong>Delhi · DTC + DIMTS</strong></div>'
        f'</div></div>',
        unsafe_allow_html=True,
    )


def note(text: str, warning: bool = False) -> None:
    css = "rr-callout rr-warning" if warning else "rr-callout"
    parts = text.split("**")
    formatted = "".join(
        part if index % 2 == 0 else f"<strong>{part}</strong>"
        for index, part in enumerate(parts)
    )
    st.markdown(f'<div class="{css}">{formatted}</div>', unsafe_allow_html=True)


def missing(label: str, key: str) -> None:
    st.warning(f"{label} is unavailable. Expected file: `{relative(PATHS[key])}`")


def chart(fig: go.Figure, height: int = 350) -> go.Figure:
    fig.update_layout(
        template="plotly_white",
        height=height,
        paper_bgcolor=WHITE,
        plot_bgcolor=WHITE,
        margin=dict(l=55, r=25, t=52, b=55),
        font=dict(family="Arial, sans-serif", size=12, color=INK),
        title=dict(font=dict(size=16, color=INK)),
        legend=dict(font=dict(size=11, color=TEXT), bgcolor="rgba(255,255,255,.9)"),
        hoverlabel=dict(bgcolor=WHITE, font=dict(color=INK, size=12)),
    )
    fig.update_xaxes(
        title_font=dict(color=INK, size=12),
        tickfont=dict(color=TEXT, size=11),
        showgrid=True,
        gridcolor="#E8EDF2",
        zeroline=False,
    )
    fig.update_yaxes(
        title_font=dict(color=INK, size=12),
        tickfont=dict(color=TEXT, size=11),
        showgrid=True,
        gridcolor="#E8EDF2",
        zeroline=False,
    )
    return fig


def show_table(frame: pd.DataFrame, height: int = 340) -> None:
    if frame is None or frame.empty:
        st.info("No rows are available for this selection.")
        return
    safe = frame.copy()
    for column in safe.columns:
        if pd.api.types.is_datetime64_any_dtype(safe[column]):
            safe[column] = safe[column].astype(str)
    st.dataframe(safe, width="stretch", hide_index=True, height=height)


def export(frame: pd.DataFrame, filename: str, label: str = "Download CSV") -> None:
    if frame is not None and not frame.empty:
        st.download_button(
            label,
            data=frame.to_csv(index=False).encode("utf-8-sig"),
            file_name=filename,
            mime="text/csv",
            width="content",
        )


def load_error(frame: pd.DataFrame) -> str | None:
    if "__load_error__" in frame.columns and not frame.empty:
        return str(frame["__load_error__"].iloc[0])
    return None


def first_existing(columns: list[str], candidates: list[str]) -> str | None:
    return next((name for name in candidates if name in columns), None)


# Read the pre-computed evidence once per Streamlit cache cycle.
DATA = {
    key: read_csv(str(path))
    for key, path in PATHS.items()
    if not key.endswith("_metadata")
}
PASSENGER_META = read_json(str(PATHS["passenger_metadata"]))
CLASS_META = read_json(str(PATHS["classification_metadata"]))

# Normalize identifiers and booleans without changing the source files.
routes = DATA["routes"].copy()
if not routes.empty and "route_id" in routes:
    routes["route_id"] = routes["route_id"].astype(str)
if not routes.empty and "has_observed_passenger_data" in routes:
    routes["has_observed_passenger_data"] = as_bool(routes["has_observed_passenger_data"])

screening = DATA["screening"].copy()
if not screening.empty:
    if "dataset" in screening:
        screening = screening[screening["dataset"].astype(str).str.lower().eq("bus")].copy()
    if "route_id" in screening:
        screening["route_id"] = screening["route_id"].astype(str)

for key in ("headways", "simulation"):
    if not DATA[key].empty and "route_id" in DATA[key]:
        DATA[key]["route_id"] = DATA[key]["route_id"].astype(str)

ticket = DATA["ticket_route_hour"].copy()
if not ticket.empty:
    if "gtfs_route_id" in ticket:
        ticket["gtfs_route_id"] = ticket["gtfs_route_id"].astype(str)
    if "service_date" in ticket:
        ticket["service_date"] = pd.to_datetime(ticket["service_date"], errors="coerce")
    if "hour" in ticket:
        ticket["hour"] = numeric(ticket["hour"])


comparison = DATA["ticket_schedule_comparison"].copy()
if not comparison.empty:
    comparison["gtfs_route_id"] = comparison["gtfs_route_id"].astype(str)
    comparison["service_date"] = pd.to_datetime(
        comparison["service_date"], errors="coerce"
    )
    for column in (
        "hour",
        "scheduled_stop_events",
        "scheduled_stop_activity_index",
        "scheduled_trip_starts",
        "ticket_records",
        "recorded_passengers",
    ):
        if column in comparison:
            comparison[column] = numeric(comparison[column])
    for column in (
        "schedule_record_available",
        "ticket_observation_available",
    ):
        if column in comparison:
            comparison[column] = as_bool(comparison[column])

for key in ("kmeans_metrics", "kmeans_assignments", "kmeans_profiles"):
    frame = DATA[key]
    if not frame.empty and "dataset" in frame:
        DATA[key] = frame[frame["dataset"].astype(str).str.lower().eq("bus")].copy()

classification_predictions = DATA["classification_predictions"].copy()
if not classification_predictions.empty and "route_id" in classification_predictions:
    classification_predictions["route_id"] = classification_predictions["route_id"].astype(str)


# ---------- Sidebar and global filters ----------
with st.sidebar:
    st.markdown(
        '<div class="rr-brand">RouteRanker</div>'
        '<div class="rr-subbrand">Delhi public transport analytics</div>',
        unsafe_allow_html=True,
    )
    st.markdown("---")
    page = st.radio(
        "NAVIGATION",
        [
            "Overview",
            "Route Explorer",
            "Ticketing Analytics",
            "Passenger Models",
            "Route Intelligence",
            "Optimization Review",
            "Data & Methodology",
        ],
    )
    st.markdown("---")
    st.markdown("**Route inventory filter**")
    agency_options = (
        sorted(routes["agency_name"].dropna().astype(str).unique())
        if not routes.empty and "agency_name" in routes
        else []
    )
    selected_agency = st.selectbox("Agency", ["All agencies"] + agency_options)
    st.caption("This filter applies to route-inventory pages. Ticketing Analytics has its own filters.")
    st.markdown("---")
    st.caption("DATA PERIOD")
    st.markdown("**October 2026**")
    st.caption("Pre-computed analysis · Not a live operations feed")

route_view = routes.copy()
if (
    not route_view.empty
    and selected_agency != "All agencies"
    and "agency_name" in route_view
):
    route_view = route_view[route_view["agency_name"].astype(str).eq(selected_agency)]

screen_view = screening.copy()
if (
    not screen_view.empty
    and selected_agency != "All agencies"
    and "agency_name" in screen_view
):
    screen_view = screen_view[screen_view["agency_name"].astype(str).eq(selected_agency)]


# ---------- Overview ----------
if page == "Overview":
    header(
        "Delhi network at a glance",
        "A decision-support view of scheduled service, matched ticket observations and route-review evidence.",
    )
    if routes.empty:
        missing("Delhi route feature table", "routes")
        st.stop()

    route_count = len(routes)
    trip_count = sum_col(routes, "total_trips")
    observed_routes = (
        int(routes["has_observed_passenger_data"].sum())
        if "has_observed_passenger_data" in routes
        else 969
    )
    recorded_passengers = sum_col(routes, "total_recorded_passengers")
    candidate_count = (
        int(as_bool(screening["review_candidate"]).sum())
        if not screening.empty and "review_candidate" in screening
        else 200
    )

    # Lead with the scale and coverage context, not a wall of generic KPIs.
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        metric("GTFS route patterns", fmt(route_count), "Combined Delhi DTC + DIMTS feed")
    with k2:
        metric("Scheduled trips", fmt(trip_count), "Trips represented in GTFS")
    with k3:
        metric("Routes with ticket matches", fmt(observed_routes), f"{observed_routes / route_count * 100:.1f}% of route patterns")
    with k4:
        metric("Mapped recorded passengers", fmt(recorded_passengers), "Matched October ticket observations")

    st.write("")
    note(
        "**Interpretation:** passenger totals represent recorded passenger counts in uniquely matched ticketing transactions. "
        "They are not a complete count of boardings, total demand or occupancy. A route without matched ticket records "
        "must not be interpreted as a zero-passenger route."
    )

    section("Three findings to keep in view", "These findings describe the available evidence, not live service performance.")
    a, b, c = st.columns(3)
    with a:
        st.markdown(
            '<div class="rr-insight"><b>Ticket coverage is partial</b>'
            '<span>969 of 2,403 route patterns have uniquely matched ticket observations. '
            'The remaining route patterns have no usable matched observation in this dataset.</span></div>',
            unsafe_allow_html=True,
        )
    with b:
        st.markdown(
            '<div class="rr-insight"><b>The calendar baseline performed best</b>'
            '<span>On the 25–31 October chronological holdout, the weekday–weekend calendar baseline '
            'outperformed the Random Forest and XGBoost passenger models.</span></div>',
            unsafe_allow_html=True,
        )
    with c:
        st.markdown(
            '<div class="rr-insight"><b>The timetable scenario is hypothetical</b>'
            '<span>Adding one synthetic departure reduced the median maximum scheduled gap from '
            '280 to 175 minutes among the 155 candidate patterns where the maximum gap decreased.</span></div>',
            unsafe_allow_html=True,
        )

    section("When ticket transactions were recorded", "Timestamp hour is a ticketing observation, not independently verified boarding time.")
    hourly = DATA["ticket_hourly"].copy()
    if not hourly.empty and {"hour", "recorded_passengers"}.issubset(hourly.columns):
        hourly["hour"] = numeric(hourly["hour"])
        hourly["recorded_passengers"] = numeric(hourly["recorded_passengers"])
        hourly = hourly.groupby("hour", as_index=False)["recorded_passengers"].sum().sort_values("hour")
        fig = px.bar(
            hourly,
            x="hour",
            y="recorded_passengers",
            labels={"hour": "Hour of day", "recorded_passengers": "Recorded passengers"},
            color_discrete_sequence=[TEAL],
        )
        fig.update_xaxes(dtick=2, tickmode="linear")
        st.plotly_chart(chart(fig, 330), width="stretch")
    else:
        missing("Hourly ticketing summary", "ticket_hourly")

    section("Where mapped ticket observations are attributed", "Agency split within the uniquely matched ticketing records.")
    agency_summary = DATA["ticket_agency"].copy()
    if not agency_summary.empty and {"agency_name", "recorded_passengers"}.issubset(agency_summary.columns):
        agency_summary = agency_summary.groupby("agency_name", as_index=False)["recorded_passengers"].sum()
        fig = px.pie(
            agency_summary,
            names="agency_name",
            values="recorded_passengers",
            hole=0.55,
            color_discrete_sequence=PALETTE,
        )
        fig.update_traces(
            textposition="inside",
            textinfo="percent",
            insidetextfont=dict(color="#FFFFFF", size=12),
            hovertemplate="%{label}<br>%{value:,} recorded passengers<extra></extra>",
        )
        fig.update_layout(legend=dict(orientation="h", y=-0.18, x=0))
        st.plotly_chart(chart(fig, 330), width="stretch")
    else:
        missing("Agency ticketing summary", "ticket_agency")

    section("Largest recorded route totals", "Highest matched recorded passenger totals; not a ranking of total route demand.")
    if {"route_id", "total_recorded_passengers"}.issubset(routes.columns):
        top = routes.copy()
        top["total_recorded_passengers"] = numeric(top["total_recorded_passengers"])
        top = top.dropna(subset=["total_recorded_passengers"]).nlargest(12, "total_recorded_passengers")
        if not top.empty:
            agency_label = (
                " · " + top["agency_name"].fillna("").astype(str)
                if "agency_name" in top
                else ""
            )
            top["route_label"] = top["route_id"].astype(str) + agency_label
            fig = px.bar(
                top.sort_values("total_recorded_passengers"),
                x="total_recorded_passengers",
                y="route_label",
                orientation="h",
                labels={
                    "total_recorded_passengers": "Recorded passengers",
                    "route_label": "GTFS route pattern",
                },
                color_discrete_sequence=[BLUE],
            )
            st.plotly_chart(chart(fig, 400), width="stretch")

    section("Coverage and review context")
    c1, c2, c3 = st.columns(3)
    with c1:
        metric("Without matched ticket observations", fmt(route_count - observed_routes), "Not evidence of zero ridership")
    with c2:
        metric("Routes flagged for review", fmt(candidate_count), "Rule-based shortlist; human review required")
    with c3:
        metric("GTFS trips passing speed audit", "89,393 / 89,393", "Feed validation; not proof of operated trips")

    with st.expander("Definitions and interpretation"):
        st.markdown(
            "- **GTFS route pattern:** a route record in the supplied Delhi feed; it is not necessarily a unique public-facing route number.\n"
            "- **Recorded passengers:** passenger-count values in matched ticketing transactions, not verified complete boardings or occupancy.\n"
            "- **Scheduled-service intensity:** a classification based on mean scheduled trips per active service day, not passenger demand or crowding.\n"
            "- **Optimization review:** schedule-based screening and a hypothetical timetable calculation; no operational changes were implemented."
        )


# ---------- Route Explorer ----------
elif page == "Route Explorer":
    header(
        "Explore route patterns",
        "Search, compare and inspect scheduled characteristics and ticketing coverage for individual route patterns.",
    )
    if route_view.empty:
        missing("Delhi route feature table", "routes")
        st.stop()

    f1, f2, f3 = st.columns([1.5, 1, 1])
    with f1:
        query = st.text_input("Search route ID or agency", placeholder="Enter a route ID or agency name")
    sortable = [
        col for col in [
            "total_recorded_passengers",
            "total_trips",
            "mean_scheduled_trips_per_active_service_day",
            "mean_trip_duration_minutes",
            "mean_trip_straight_line_distance_km",
        ] if col in route_view.columns
    ]
    with f2:
        sort_column = st.selectbox("Sort by", sortable or ["route_id"])
    with f3:
        sort_order = st.selectbox("Order", ["Highest first", "Lowest first"])

    view = route_view.copy()
    if query.strip():
        match = view["route_id"].astype(str).str.contains(query.strip(), case=False, na=False)
        if "agency_name" in view:
            match |= view["agency_name"].astype(str).str.contains(query.strip(), case=False, na=False)
        view = view[match]
    if sort_column in view:
        view = view.sort_values(sort_column, ascending=sort_order == "Lowest first", na_position="last")

    st.caption(f"{len(view):,} route patterns match the current filters.")
    display_columns = [
        col for col in [
            "route_id", "agency_name", "total_trips",
            "mean_scheduled_trips_per_active_service_day",
            "mean_trip_duration_minutes", "mean_trip_straight_line_distance_km",
            "distinct_stops_served", "observed_ticket_dates",
            "total_recorded_passengers", "has_observed_passenger_data",
        ] if col in view.columns
    ]
    show_table(view[display_columns], 330)
    export(view[display_columns], "delhi_route_explorer.csv")
    if view.empty:
        st.info("No route patterns match the current search.")
        st.stop()

    section("Selected route profile")
    selected_route = st.selectbox("Choose a route pattern", view["route_id"].astype(str).tolist())
    selected = view[view["route_id"].astype(str).eq(selected_route)].iloc[0]
    profile_cards = st.columns(5)
    profile_values = [
        ("Trips / active day", fmt(selected.get("mean_scheduled_trips_per_active_service_day"), 1)),
        ("GTFS trips", fmt(selected.get("total_trips"))),
        ("Mean duration", fmt(selected.get("mean_trip_duration_minutes"), 1) + " min"),
        ("Straight-line distance", fmt(selected.get("mean_trip_straight_line_distance_km"), 1) + " km"),
        ("Distinct stops", fmt(selected.get("distinct_stops_served"))),
    ]
    for column, (label, value) in zip(profile_cards, profile_values):
        with column:
            metric(label, value)

    has_ticket_data = (
        bool(selected.get("has_observed_passenger_data", False))
        if pd.notna(selected.get("has_observed_passenger_data", False))
        else False
    )
    if has_ticket_data:
        note(
            f"Matched ticketing observations are available. Recorded passenger total: "
            f"**{fmt(selected.get('total_recorded_passengers'))}**."
        )
    else:
        note(
            "No uniquely matched October ticketing observations are available for this route pattern. "
            "This is a coverage gap, not evidence of zero passengers.",
            True,
        )

    if not screen_view.empty and "route_id" in screen_view.columns:
        selected_screen = screen_view[screen_view["route_id"].eq(selected_route)]
        if not selected_screen.empty and "review_candidate" in selected_screen:
            if bool(as_bool(selected_screen["review_candidate"]).iloc[0]):
                st.warning("This route is in the rule-based review shortlist. Inspect the underlying evidence before drawing a conclusion.")
                if "candidate_reason" in selected_screen:
                    st.write("**Screening reason:**", selected_screen["candidate_reason"].iloc[0])

    headways = DATA["headways"]
    if not headways.empty and "route_id" in headways.columns:
        route_headway = headways[headways["route_id"].eq(selected_route)]
        if not route_headway.empty:
            section("Scheduled departure spacing", "Reconstructed from first-stop GTFS departure times; not observed vehicle intervals.")
            h = route_headway.iloc[0]
            hcols = st.columns(3)
            for column, label, key in zip(
                hcols,
                ["Median headway", "90th percentile", "Maximum scheduled gap"],
                ["median_headway_min", "p90_headway_min", "max_headway_min"],
            ):
                with column:
                    metric(label, fmt(h.get(key), 1) + " min")

    section("Compare two route patterns")
    route_ids = view["route_id"].astype(str).tolist()
    if len(route_ids) >= 2:
        left_route = st.selectbox("First route", route_ids, key="compare_route_a")
        right_options = [route for route in route_ids if route != left_route]
        right_route = st.selectbox("Second route", right_options, key="compare_route_b")
        compare_columns = [
            col for col in [
                "route_id", "agency_name", "total_trips",
                "mean_scheduled_trips_per_active_service_day",
                "mean_trip_duration_minutes", "mean_trip_straight_line_distance_km",
                "distinct_stops_served", "total_recorded_passengers",
                "has_observed_passenger_data",
            ] if col in view.columns
        ]
        comparison = view[view["route_id"].astype(str).isin([left_route, right_route])][compare_columns]
        show_table(comparison, 170)
    else:
        st.caption("At least two route patterns are needed for a comparison.")


# ---------- Ticketing Analytics ----------
elif page == "Ticketing Analytics":
    header(
        "Ticketing analytics",
        "Explore matched ticket observations by date, hour, agency and route. Figures describe the supplied ticketing data only.",
    )
    if ticket.empty:
        missing("Route-hour ticketing table", "ticket_route_hour")
        st.stop()

    required = {"service_date", "gtfs_route_id", "recorded_passengers", "ticket_records"}
    if not required.issubset(ticket.columns):
        st.error("Route-hour file is missing required columns: " + ", ".join(sorted(required - set(ticket.columns))))
        st.stop()

    filtered = ticket.copy()
    valid_dates = filtered["service_date"].dropna()
    if valid_dates.empty:
        st.error("The route-hour file contains no valid service_date values.")
        st.stop()

    d1, d2, d3 = st.columns([1.35, 1, 1])
    with d1:
        date_range = st.date_input(
            "Date range",
            value=(valid_dates.min().date(), valid_dates.max().date()),
            min_value=valid_dates.min().date(),
            max_value=valid_dates.max().date(),
        )
    if isinstance(date_range, (tuple, list)):
        if len(date_range) == 2:
            filtered = filtered[filtered["service_date"].dt.date.between(date_range[0], date_range[1])]
        elif len(date_range) == 1:
            filtered = filtered[filtered["service_date"].dt.date.eq(date_range[0])]
    elif date_range:
        filtered = filtered[filtered["service_date"].dt.date.eq(date_range)]

    ticket_agencies = (
        ["All agencies"] + sorted(filtered["agency_name"].dropna().astype(str).unique())
        if "agency_name" in filtered
        else ["All agencies"]
    )
    with d2:
        ticket_agency = st.selectbox("Agency", ticket_agencies)
    if ticket_agency != "All agencies" and "agency_name" in filtered:
        filtered = filtered[filtered["agency_name"].astype(str).eq(ticket_agency)]
    with d3:
        route_query = st.text_input("Route ID contains", placeholder="Optional")
    if route_query.strip():
        filtered = filtered[filtered["gtfs_route_id"].str.contains(route_query.strip(), case=False, na=False)]

    if filtered.empty:
        st.info("No ticket observations match these filters.")
        st.stop()

    stats = st.columns(4)
    stat_values = [
        ("Route-hour rows", fmt(len(filtered)), "Aggregated observations"),
        ("Ticket records", fmt(sum_col(filtered, "ticket_records")), "Matched transactions"),
        ("Recorded passengers", fmt(sum_col(filtered, "recorded_passengers")), "Passenger-count field"),
        ("Routes represented", fmt(filtered["gtfs_route_id"].nunique()), "Current filters"),
    ]
    for column, (label, value, foot) in zip(stats, stat_values):
        with column:
            metric(label, value, foot)

    section("Recorded passengers by timestamp hour", "The source timestamp is not independently verified as the exact boarding time.")
    if "hour" in filtered.columns:
        hourly = (
            filtered.groupby("hour", as_index=False)
            .agg(
                recorded_passengers=("recorded_passengers", "sum"),
                ticket_records=("ticket_records", "sum"),
            )
            .sort_values("hour")
        )
        fig = px.bar(
            hourly,
            x="hour",
            y="recorded_passengers",
            labels={"hour": "Hour of day", "recorded_passengers": "Recorded passengers"},
            color_discrete_sequence=[TEAL],
        )
        fig.update_xaxes(dtick=1)
        st.plotly_chart(chart(fig, 330), width="stretch")

    section("Daily recorded totals")
    daily = (
        filtered.assign(date=filtered["service_date"].dt.date)
        .groupby("date", as_index=False)
        .agg(
            recorded_passengers=("recorded_passengers", "sum"),
            ticket_records=("ticket_records", "sum"),
        )
    )
    fig = px.line(
        daily,
        x="date",
        y="recorded_passengers",
        markers=True,
        labels={"date": "Date", "recorded_passengers": "Recorded passengers"},
        color_discrete_sequence=[BLUE],
    )
    st.plotly_chart(chart(fig, 320), width="stretch")

    section("Routes with highest recorded totals")
    group_columns = ["gtfs_route_id"] + (["agency_name"] if "agency_name" in filtered else [])
    top_routes = (
        filtered.groupby(group_columns, as_index=False)
        .agg(
            recorded_passengers=("recorded_passengers", "sum"),
            ticket_records=("ticket_records", "sum"),
        )
        .nlargest(25, "recorded_passengers")
    )
    fig = px.bar(
        top_routes.sort_values("recorded_passengers"),
        x="recorded_passengers",
        y="gtfs_route_id",
        orientation="h",
        labels={"recorded_passengers": "Recorded passengers", "gtfs_route_id": "GTFS route pattern"},
        color_discrete_sequence=[BLUE],
    )
    st.plotly_chart(chart(fig, max(380, 21 * len(top_routes))), width="stretch")
    show_table(top_routes, 280)

    section(
        "Potential crowding signals - high recorded passenger volume",
        "These are ticketing-volume indicators for further investigation, not confirmed overcrowding. "
        "Vehicle capacity and passenger occupancy are not available in this dataset.",
    )

    route_hour_groups = ["gtfs_route_id", "hour"]
    if "agency_name" in filtered.columns:
        route_hour_groups.insert(1, "agency_name")

    route_hour_volume = (
        filtered.groupby(route_hour_groups, as_index=False)
        .agg(
            recorded_passengers=("recorded_passengers", "sum"),
            ticket_records=("ticket_records", "sum"),
            observed_date_count=("service_date", "nunique"),
        )
        .sort_values("recorded_passengers", ascending=False)
    )

    section("Highest recorded route-hour passenger volumes")
    top_route_hours = route_hour_volume.head(20).copy()
    top_route_hours["route_hour"] = (
        top_route_hours["gtfs_route_id"].astype(str)
        + " - "
        + top_route_hours["hour"].astype(int).astype(str).str.zfill(2)
        + ":00"
    )
    fig = px.bar(
        top_route_hours.sort_values("recorded_passengers"),
        x="recorded_passengers",
        y="route_hour",
        orientation="h",
        labels={"recorded_passengers": "Recorded passengers", "route_hour": "Route - hour"},
        color_discrete_sequence=[TEAL],
    )
    st.plotly_chart(chart(fig, max(420, 24 * len(top_route_hours))), width="stretch")
    show_table(top_route_hours, 350)

    section("Peak recorded passenger-volume hour by route")
    peak_hour_indices = route_hour_volume.groupby("gtfs_route_id")["recorded_passengers"].idxmax()
    peak_hours = (
        route_hour_volume.loc[peak_hour_indices]
        .sort_values("recorded_passengers", ascending=False)
        .head(20)
    )
    show_table(peak_hours, 350)

    if "agency_name" in filtered.columns:
        section("Recorded passenger volume by agency")
        agency_volume = (
            filtered.groupby("agency_name", as_index=False)
            .agg(
                recorded_passengers=("recorded_passengers", "sum"),
                ticket_records=("ticket_records", "sum"),
                routes=("gtfs_route_id", "nunique"),
            )
            .sort_values("recorded_passengers", ascending=False)
        )
        fig = px.bar(
            agency_volume,
            x="agency_name",
            y="recorded_passengers",
            labels={"agency_name": "Agency", "recorded_passengers": "Recorded passengers"},
            color_discrete_sequence=[BLUE],
        )
        st.plotly_chart(chart(fig, 320), width="stretch")
        show_table(agency_volume, 220)

    # Relative route-hour passenger volume against agency-hour benchmarks.
    section(
        "Relative recorded passenger volume by route and hour",
        "Compares recorded ticket passengers per scheduled trip start against "
        "other routes in the same agency and clock hour. "
        "These are relative screening indicators, not onboard passenger loads.",
    )

    if comparison.empty:
        st.info("The date-aware schedule and ticket comparison file is unavailable.")
    else:
        comparison_filtered = comparison.copy()

        if isinstance(date_range, (tuple, list)):
            if len(date_range) == 2:
                comparison_filtered = comparison_filtered[
                    comparison_filtered["service_date"].dt.date.between(
                        date_range[0], date_range[1]
                    )
                ]
            elif len(date_range) == 1:
                comparison_filtered = comparison_filtered[
                    comparison_filtered["service_date"].dt.date.eq(date_range[0])
                ]
        elif date_range:
            comparison_filtered = comparison_filtered[
                comparison_filtered["service_date"].dt.date.eq(date_range)
            ]

        if ticket_agency != "All agencies":
            comparison_filtered = comparison_filtered[
                comparison_filtered["agency_name"].astype(str).eq(ticket_agency)
            ]

        valid_comparison = comparison_filtered[
            comparison_filtered["schedule_record_available"]
            & comparison_filtered["ticket_observation_available"]
            & (comparison_filtered["scheduled_trip_starts"] > 0)
            & comparison_filtered["recorded_passengers"].notna()
            & comparison_filtered["service_date"].notna()
        ].copy()

        if valid_comparison.empty:
            st.info(
                "No route-hour records have both ticket observations and "
                "positive scheduled trip starts in this filter selection."
            )
        else:
            route_hour_screening = (
                valid_comparison.groupby(
                    ["gtfs_route_id", "agency_name", "hour"],
                    as_index=False,
                )
                .agg(
                    observed_dates=("service_date", "nunique"),
                    ticket_records=("ticket_records", "sum"),
                    recorded_passengers=("recorded_passengers", "sum"),
                    scheduled_trip_starts=("scheduled_trip_starts", "sum"),
                )
            )

            route_hour_screening = route_hour_screening[
                (route_hour_screening["observed_dates"] >= 5)
                & (route_hour_screening["scheduled_trip_starts"] > 0)
            ].copy()

            if route_hour_screening.empty:
                st.info(
                    "No route-hour groups meet the minimum of five observed dates."
                )
            else:
                route_hour_screening["passengers_per_scheduled_start"] = (
                    route_hour_screening["recorded_passengers"]
                    / route_hour_screening["scheduled_trip_starts"]
                )

                def lower_quartile(values: pd.Series, q: float) -> float:
                    return float(values.quantile(q, interpolation="lower"))

                reference = (
                    route_hour_screening.groupby(
                        ["agency_name", "hour"]
                    )["passengers_per_scheduled_start"]
                    .agg(
                        comparison_count="count",
                        p25=lambda values: lower_quartile(values, 0.25),
                        p75=lambda values: lower_quartile(values, 0.75),
                    )
                    .reset_index()
                )

                reference = reference[
                    reference["comparison_count"] >= 10
                ].copy()

                classified = route_hour_screening.merge(
                    reference,
                    on=["agency_name", "hour"],
                    how="inner",
                )

                if classified.empty:
                    st.info(
                        "No agency-hour reference groups have at least "
                        "10 eligible route comparisons."
                    )
                else:
                    classified["relative_category"] = np.select(
                        [
                            classified["passengers_per_scheduled_start"]
                            <= classified["p25"],
                            classified["passengers_per_scheduled_start"]
                            >= classified["p75"],
                        ],
                        ["Relatively low", "Relatively high"],
                        default="Middle range",
                    )

                    st.caption(
                        "Classification uses the lower empirical quartile "
                        "method. Low means at or below P25; high means at or "
                        "above P75; middle means between the two thresholds."
                    )

                    display_classified = classified.copy()

                    if route_query.strip():
                        display_classified = display_classified[
                            display_classified["gtfs_route_id"].str.contains(
                                route_query.strip(), case=False, na=False
                            )
                        ]

                    counts = classified["relative_category"].value_counts()
                    k1, k2, k3, k4 = st.columns(4)
                    k1.metric("Classified route-hours", f"{len(classified):,}")
                    k2.metric(
                        "Relatively high",
                        f"{counts.get('Relatively high', 0):,}",
                    )
                    k3.metric(
                        "Middle range",
                        f"{counts.get('Middle range', 0):,}",
                    )
                    k4.metric(
                        "Relatively low",
                        f"{counts.get('Relatively low', 0):,}",
                    )

                    category_order = [
                        "Relatively low",
                        "Middle range",
                        "Relatively high",
                    ]
                    category_counts = (
                        classified["relative_category"]
                        .value_counts()
                        .reindex(category_order, fill_value=0)
                        .rename_axis("Category")
                        .reset_index(name="Route-hour groups")
                    )

                    fig = px.bar(
                        category_counts,
                        x="Category",
                        y="Route-hour groups",
                        color="Category",
                        labels={"Route-hour groups": "Classified route-hour groups"},
                    )
                    st.plotly_chart(chart(fig, 300), width="stretch")

                    section("Route-hour screening results")

                    display_columns = [
                        "gtfs_route_id",
                        "agency_name",
                        "hour",
                        "observed_dates",
                        "ticket_records",
                        "recorded_passengers",
                        "scheduled_trip_starts",
                        "passengers_per_scheduled_start",
                        "p25",
                        "p75",
                        "relative_category",
                    ]

                    if display_classified.empty:
                        st.info("No classified routes match the route search.")
                    else:
                        display_classified = display_classified.sort_values(
                            "passengers_per_scheduled_start",
                            ascending=False,
                        )
                        show_table(
                            display_classified[display_columns],
                            500,
                        )
                        export(
                            display_classified[display_columns],
                            "delhi_relative_route_hour_passenger_screening.csv",
                        )

                    st.warning(
                        "Interpretation limits: scheduled trip starts come from "
                        "GTFS and do not confirm that trips operated. Ticket "
                        "timestamps are not independently verified boarding "
                        "times, and ticket mapping is incomplete. No vehicle "
                        "capacity or onboard occupancy data is available. "
                        "Relatively high does not establish overcrowding; "
                        "relatively low does not establish underutilization."
                    )

    export(filtered, "delhi_ticketing_route_hour_filtered.csv")
    st.caption("A missing route-hour record is not proof that no bus operated or that no passenger travelled.")


# ---------- Passenger Models ----------
elif page == "Passenger Models":
    header(
        "Passenger model evaluation",
        "Compare predictions of recorded ticket passengers using a chronological October 2026 holdout.",
    )
    metrics_frame = DATA["passenger_metrics"].copy()
    if metrics_frame.empty:
        missing("Passenger model metrics", "passenger_metrics")
        st.stop()

    model_col = first_existing(metrics_frame.columns.tolist(), ["model", "model_name", "estimator"])
    subset_col = first_existing(metrics_frame.columns.tolist(), ["test_subset", "subset", "evaluation_subset"])
    mae_col = first_existing(metrics_frame.columns.tolist(), ["MAE", "mae"])
    rmse_col = first_existing(metrics_frame.columns.tolist(), ["RMSE", "rmse"])
    r2_col = first_existing(metrics_frame.columns.tolist(), ["R2", "r2", "r_squared"])
    if not all([model_col, mae_col, rmse_col, r2_col]):
        st.error("Passenger metrics file does not contain recognizable model, MAE, RMSE and R² columns.")
        show_table(metrics_frame, 250)
        st.stop()

    if subset_col:
        full_holdout = metrics_frame[
            metrics_frame[subset_col].astype(str).str.lower().isin(["all_test_rows", "all", "overall", "full_test"])
        ].copy()
        if full_holdout.empty:
            full_holdout = metrics_frame.copy()
    else:
        full_holdout = metrics_frame.copy()

    for column in (mae_col, rmse_col, r2_col):
        full_holdout[column] = numeric(full_holdout[column])
    full_holdout = full_holdout.dropna(subset=[mae_col])
    if full_holdout.empty:
        st.error("No valid full-holdout metric rows were found.")
        st.stop()

    best = full_holdout.loc[full_holdout[mae_col].idxmin()]
    row_count_col = first_existing(full_holdout.columns.tolist(), ["rows", "test_rows", "n_rows", "observations"])
    kpis = st.columns(4)
    kpi_values = [
        ("Lowest MAE", fmt(best[mae_col], 3), str(best[model_col])),
        ("RMSE", fmt(best[rmse_col], 3), "For lowest-MAE model"),
        ("R²", fmt(best[r2_col], 3), "For lowest-MAE model"),
        ("Holdout rows", fmt(best[row_count_col]) if row_count_col else "45,064", "25–31 October 2026"),
    ]
    for column, (label, value, foot) in zip(kpis, kpi_values):
        with column:
            metric(label, value, foot)

    note(
        "**Main result:** the weekday–weekend calendar baseline is the strongest full-holdout model "
        "(MAE 2.337, RMSE 3.983, R² 0.798). Random Forest and XGBoost did not outperform it. "
        "The target is recorded ticket passengers, not complete passenger demand."
    )

    section("Compare model errors", "Lower MAE and RMSE indicate smaller prediction errors. RMSE penalizes larger errors more heavily.")
    left, right = st.columns(2)
    with left:
        fig = px.bar(
            full_holdout.sort_values(mae_col),
            x=model_col,
            y=mae_col,
            color=model_col,
            color_discrete_sequence=PALETTE,
            labels={model_col: "Model", mae_col: "Mean absolute error"},
        )
        fig.update_layout(showlegend=False)
        st.plotly_chart(chart(fig, 340), width="stretch")
    with right:
        fig = px.bar(
            full_holdout.sort_values(rmse_col),
            x=model_col,
            y=rmse_col,
            color=model_col,
            color_discrete_sequence=PALETTE,
            labels={model_col: "Model", rmse_col: "Root mean squared error"},
        )
        fig.update_layout(showlegend=False)
        st.plotly_chart(chart(fig, 340), width="stretch")

    section("Evaluation subsets")
    if subset_col:
        subset_data = metrics_frame.copy()
        subset_data[mae_col] = numeric(subset_data[mae_col])
        fig = px.bar(
            subset_data,
            x=subset_col,
            y=mae_col,
            color=model_col,
            barmode="group",
            color_discrete_sequence=PALETTE,
            labels={subset_col: "Test subset", mae_col: "MAE", model_col: "Model"},
        )
        st.plotly_chart(chart(fig, 380), width="stretch")
    show_table(metrics_frame.sort_values([subset_col, mae_col]) if subset_col else metrics_frame, 280)
    export(metrics_frame, "delhi_passenger_model_metrics.csv")

    with st.expander("Training data, split and limitations"):
        if PASSENGER_META:
            st.json(PASSENGER_META)
        else:
            st.warning(f"Metadata missing or invalid: `{relative(PATHS['passenger_metadata'])}`")
        st.markdown(
            "- Training period: 1–24 October 2026; test period: 25–31 October 2026.\n"
            "- Only nine test observations came from routes not seen during training, across eight routes; this is too small for a reliable unseen-route generalisation claim.\n"
            "- Missing ticket observations were not converted into zero passenger counts.\n"
            "- This is a chronological holdout from one month of data, not independent external validation."
        )

    predictions = DATA["passenger_predictions"].copy()
    if not predictions.empty:
        section("Inspect holdout predictions")
        route_prediction_col = first_existing(
            predictions.columns.tolist(),
            ["gtfs_route_id", "route_id"],
        )
        if route_prediction_col:
            route_options = ["All routes"] + sorted(predictions[route_prediction_col].dropna().astype(str).unique())
            chosen_prediction_route = st.selectbox("Route", route_options)
            if chosen_prediction_route != "All routes":
                predictions = predictions[
                    predictions[route_prediction_col].astype(str).eq(chosen_prediction_route)
                ]

        actual_col = first_existing(
            predictions.columns.tolist(),
            ["actual_recorded_passengers", "recorded_passengers", "actual", "y_true"],
        )
        prediction_columns = [
            col for col in [
                "weekday_weekend_calendar_prediction",
                "calendar_baseline_prediction",
                "route_hour_baseline_prediction",
                "random_forest_prediction",
                "xgboost_prediction",
            ] if col in predictions.columns
        ]
        if not prediction_columns:
            prediction_columns = [
                col for col in predictions.columns
                if any(term in col.lower() for term in ["prediction", "predicted"])
            ]
        if actual_col and prediction_columns:
            chosen_prediction = st.selectbox("Prediction column", prediction_columns)
            sample = predictions.dropna(subset=[actual_col, chosen_prediction]).copy()
            if len(sample) > 4000:
                sample = sample.sample(4000, random_state=42)
            if not sample.empty:
                sample[actual_col] = numeric(sample[actual_col])
                sample[chosen_prediction] = numeric(sample[chosen_prediction])
                sample = sample.dropna(subset=[actual_col, chosen_prediction])
                upper = max(
                    float(sample[actual_col].max()),
                    float(sample[chosen_prediction].max()),
                )
                fig = px.scatter(
                    sample,
                    x=actual_col,
                    y=chosen_prediction,
                    opacity=0.5,
                    labels={
                        actual_col: "Actual recorded passengers",
                        chosen_prediction: "Predicted recorded passengers",
                    },
                    color_discrete_sequence=[TEAL],
                )
                fig.add_trace(
                    go.Scatter(
                        x=[0, upper],
                        y=[0, upper],
                        mode="lines",
                        name="Perfect prediction",
                        line=dict(color=RED, dash="dash"),
                    )
                )
                st.plotly_chart(chart(fig, 380), width="stretch")
        else:
            st.info("The prediction file is present, but recognizable actual and prediction columns were not found.")
        show_table(predictions.head(200), 300)
        export(predictions, "delhi_passenger_predictions.csv")


# ---------- Route Intelligence ----------
elif page == "Route Intelligence":
    header(
        "Route intelligence",
        "Inspect schedule-derived service intensity and descriptive route-pattern clusters.",
    )
    section(
        "Scheduled-service intensity",
        "Labels describe mean scheduled trips per active service day. They do not describe passenger demand, occupancy, crowding or route quality.",
    )
    if not classification_predictions.empty and "predicted_class" in classification_predictions.columns:
        class_counts = (
            classification_predictions["predicted_class"]
            .value_counts()
            .reindex(["Low", "Medium", "High"])
            .fillna(0)
            .astype(int)
        )
        left, right = st.columns([1, 1.25])
        with left:
            fig = px.bar(
                x=class_counts.index,
                y=class_counts.values,
                color=class_counts.index,
                color_discrete_map={"Low": BLUE, "Medium": AMBER, "High": TEAL},
                labels={"x": "Schedule-intensity class", "y": "Route patterns"},
            )
            fig.update_layout(showlegend=False)
            st.plotly_chart(chart(fig, 310), width="stretch")
        with right:
            q33 = CLASS_META.get("q33", 14)
            q67 = CLASS_META.get("q67", 38)
            metric(
                "Training thresholds",
                f"{fmt(q33)} / {fmt(q67)}",
                "33rd and 67th percentiles of scheduled trips per active service day",
            )
            st.markdown(
                f"- **Low:** below {q33} scheduled trips per active service day\n"
                f"- **Medium:** {q33} to {q67}\n"
                f"- **High:** above {q67}"
            )
            st.caption(
                f"Target: {CLASS_META.get('target', 'mean_scheduled_trips_per_active_service_day')} · "
                f"Training routes: {CLASS_META.get('training_routes', '—')}"
            )

        st.markdown("**Validation performance**")
        st.markdown(
            "XGBoost: 53.01% accuracy, 52.52% balanced accuracy, 52.28% macro F1. "
            "Random Forest: 49.06%, 48.73%, 48.80%. These are moderate results, "
            "not a high-confidence operational classifier."
        )
        class_metrics = DATA["classification_metrics"].copy()
        if not class_metrics.empty:
            class_columns = [
                col for col in [
                    "model", "accuracy", "balanced_accuracy", "macro_f1", "f1_macro",
                ] if col in class_metrics.columns
            ]
            if class_columns:
                show_table(class_metrics[class_columns], 180)

        if not routes.empty and "route_id" in routes.columns:
            route_classes = routes.merge(
                classification_predictions,
                on="route_id",
                how="left",
                suffixes=("", "_prediction"),
            )
            class_search = st.text_input("Search route classification", key="intelligence_search")
            if class_search:
                route_classes = route_classes[
                    route_classes["route_id"].astype(str).str.contains(class_search, case=False, na=False)
                ]
            class_columns = [
                col for col in [
                    "route_id", "agency_name",
                    "mean_scheduled_trips_per_active_service_day",
                    "predicted_class", "probability_low",
                    "probability_medium", "probability_high",
                ] if col in route_classes.columns
            ]
            show_table(route_classes[class_columns], 300)
            export(route_classes[class_columns], "delhi_schedule_intensity_predictions.csv")
    else:
        missing("Schedule-intensity predictions", "classification_predictions")

    section(
        "KMeans route-pattern segmentation",
        "Clusters group similar GTFS schedule and route-pattern characteristics. They are descriptive segments, not demand or efficiency classes.",
    )
    kmeans_metrics = DATA["kmeans_metrics"].copy()
    assignments = DATA["kmeans_assignments"].copy()
    profiles = DATA["kmeans_profiles"].copy()

    if kmeans_metrics.empty:
        missing("Delhi KMeans metrics", "kmeans_metrics")
    elif "feature_configuration" not in kmeans_metrics.columns:
        st.warning("KMeans metrics file does not contain feature_configuration.")
        show_table(kmeans_metrics, 240)
    else:
        configurations = sorted(kmeans_metrics["feature_configuration"].dropna().astype(str).unique())
        default_config = "baseline_6_features" if "baseline_6_features" in configurations else configurations[0]
        chosen_config = st.selectbox(
            "Feature configuration",
            configurations,
            index=configurations.index(default_config),
        )
        config_metrics = kmeans_metrics[
            kmeans_metrics["feature_configuration"].astype(str).eq(chosen_config)
        ].copy()
        for col in ("k", "silhouette_score", "inertia"):
            if col in config_metrics.columns:
                config_metrics[col] = numeric(config_metrics[col])

        left, right = st.columns(2)
        with left:
            if {"k", "silhouette_score"}.issubset(config_metrics.columns):
                fig = px.line(
                    config_metrics.sort_values("k"),
                    x="k",
                    y="silhouette_score",
                    markers=True,
                    labels={"k": "Number of clusters (K)", "silhouette_score": "Silhouette score"},
                    color_discrete_sequence=[TEAL],
                )
                st.plotly_chart(chart(fig, 290), width="stretch")
        with right:
            if {"k", "inertia"}.issubset(config_metrics.columns):
                fig = px.line(
                    config_metrics.sort_values("k"),
                    x="k",
                    y="inertia",
                    markers=True,
                    labels={"k": "Number of clusters (K)", "inertia": "Inertia"},
                    color_discrete_sequence=[AMBER],
                )
                st.plotly_chart(chart(fig, 290), width="stretch")

        metric_columns = [
            col for col in [
                "feature_configuration", "routes", "features_used",
                "k", "silhouette_score", "clusters_created",
            ] if col in config_metrics.columns
        ]
        show_table(config_metrics[metric_columns], 220)

        if not assignments.empty and "feature_configuration" in assignments.columns:
            config_assignments = assignments[
                assignments["feature_configuration"].astype(str).eq(chosen_config)
            ].copy()
            if "selected_k" in config_assignments.columns:
                k_values = sorted(numeric(config_assignments["selected_k"]).dropna().astype(int).unique())
                if k_values:
                    preferred_k = 5 if 5 in k_values else k_values[0]
                    chosen_k = st.selectbox(
                        "Cluster solution",
                        k_values,
                        index=k_values.index(preferred_k),
                    )
                    selected_assignments = config_assignments[
                        numeric(config_assignments["selected_k"]).eq(chosen_k)
                    ].copy()

                    selected_profiles = pd.DataFrame()
                    if (
                        not profiles.empty
                        and {"feature_configuration", "selected_k"}.issubset(profiles.columns)
                    ):
                        selected_profiles = profiles[
                            profiles["feature_configuration"].astype(str).eq(chosen_config)
                            & numeric(profiles["selected_k"]).eq(chosen_k)
                        ].copy()

                    if not selected_profiles.empty:
                        st.markdown("**Cluster profile summary**")
                        profile_columns = [
                            col for col in [
                                "cluster", "total_trips_count", "total_trips_mean",
                                "total_trips_median", "mean_trip_duration_minutes_mean",
                                "distinct_stops_served_mean", "mean_departure_hour_mean",
                                "mean_trip_straight_line_distance_km_mean",
                            ] if col in selected_profiles.columns
                        ]
                        show_table(selected_profiles[profile_columns], 250)

                    st.markdown("**Route-to-cluster lookup**")
                    route_search = st.text_input("Search assigned route ID", key="cluster_search")
                    if route_search and "route_id" in selected_assignments.columns:
                        selected_assignments = selected_assignments[
                            selected_assignments["route_id"].astype(str).str.contains(
                                route_search, case=False, na=False
                            )
                        ]
                    show_table(selected_assignments, 290)
                    export(selected_assignments, "delhi_route_cluster_assignments.csv")

        st.caption(
            "The selected baseline K=5 solution was retained for interpretability. "
            "The label 'baseline_6_features' does not match the five features recorded in the available feature list; "
            "use the recorded feature list, not the configuration label, when describing the experiment."
        )


# ---------- Optimization Review ----------
elif page == "Optimization Review":
    header(
        "Route review and timetable scenario",
        "Inspect rule-based candidate routes, scheduled departure gaps and a hypothetical one-extra-trip calculation.",
    )
    note(
        "**Analytical review only:** no route merge, split, timetable adjustment or additional trip "
        "has been implemented in live service.",
        True,
    )

    section(
        "Candidate route shortlist",
        "Candidates are selected by schedule-based screening rules. A shortlist prompts human investigation; it is not a final recommendation.",
    )
    if screen_view.empty:
        missing("Delhi route screening table", "screening")
    else:
        candidates = (
            screen_view[as_bool(screen_view["review_candidate"])].copy()
            if "review_candidate" in screen_view.columns
            else pd.DataFrame()
        )
        c1, c2, c3 = st.columns(3)
        with c1:
            metric("Routes in filtered inventory", fmt(len(screen_view)), "Current agency filter")
        with c2:
            metric("Review candidates", fmt(len(candidates)), "Rule-based screening")
        with c3:
            if "has_observed_passenger_data" in candidates.columns:
                with_ticket = int(as_bool(candidates["has_observed_passenger_data"]).sum())
                metric("Candidates with ticket matches", fmt(with_ticket), f"{len(candidates) - with_ticket:,} without matched observations")
            else:
                metric("Candidates with ticket matches", "—", "Coverage field unavailable")

        candidate_columns = [
            col for col in [
                "route_id", "agency_name", "candidate_reason",
                "mean_scheduled_trips_per_active_service_day",
                "mean_trip_duration_minutes", "mean_trip_straight_line_distance_km",
                "total_recorded_passengers", "passenger_data_status",
            ] if col in candidates.columns
        ]
        if candidate_columns:
            show_table(candidates[candidate_columns].sort_values("route_id"), 330)
            export(candidates[candidate_columns], "delhi_route_review_candidates.csv")

    section(
        "Scheduled headway evidence",
        "Departure intervals are reconstructed from first-stop GTFS scheduled times; they are not actual vehicle tracking data.",
    )
    headways = DATA["headways"].copy()
    if headways.empty:
        missing("Delhi full-day headway summary", "headways")
    elif {"unique_departures", "median_headway_min"}.issubset(headways.columns):
        if "review_candidate" in headways.columns:
            headways["Review group"] = as_bool(headways["review_candidate"]).map(
                {True: "Review candidate", False: "Other route"}
            )
        color_column = "Review group" if "Review group" in headways.columns else None
        hover_columns = [
            col for col in ["route_id", "p90_headway_min", "max_headway_min"]
            if col in headways.columns
        ]
        fig = px.scatter(
            headways,
            x="unique_departures",
            y="median_headway_min",
            color=color_column,
            hover_data=hover_columns,
            labels={
                "unique_departures": "Unique scheduled departures",
                "median_headway_min": "Median scheduled headway (minutes)",
            },
            color_discrete_map={"Review candidate": RED, "Other route": BLUE},
        )
        st.plotly_chart(chart(fig, 360), width="stretch")
    st.caption(
        "A scheduled departure is not proof that a bus operated. This analysis does not use real-time vehicle movement."
    )

    section(
        "One-extra-trip scenario",
        "A synthetic departure is inserted at the midpoint of the largest scheduled departure gap for eligible candidate patterns.",
    )
    simulation = DATA["simulation"].copy()
    if simulation.empty:
        missing("One-extra-trip simulation", "simulation")
    elif {"baseline_max_gap_min", "simulated_max_gap_min"}.issubset(simulation.columns):
        simulation["baseline_max_gap_min"] = numeric(simulation["baseline_max_gap_min"])
        simulation["simulated_max_gap_min"] = numeric(simulation["simulated_max_gap_min"])
        simulation["gap_reduction_min"] = (
            simulation["baseline_max_gap_min"] - simulation["simulated_max_gap_min"]
        )
        reduced = int((simulation["gap_reduction_min"] > 0).sum())
        unchanged = int((simulation["gap_reduction_min"] == 0).sum())
        before = simulation["baseline_max_gap_min"].median()
        after = simulation["simulated_max_gap_min"].median()

        kpis = st.columns(4)
        with kpis[0]:
            metric("Eligible simulated patterns", fmt(len(simulation)), "Candidate patterns with calculable headways")
        with kpis[1]:
            metric("Lower maximum gap", fmt(reduced), "Compared with scheduled baseline")
        with kpis[2]:
            metric("Unchanged", fmt(unchanged), "No maximum-gap reduction")
        with kpis[3]:
            metric("Median maximum gap", f"{fmt(before)} → {fmt(after)} min", "Before → simulated")

        note(
            f"**Scenario result:** the median maximum scheduled gap fell from **{fmt(before)} to {fmt(after)} minutes**. "
            f"{reduced} patterns had a lower maximum gap and {unchanged} were unchanged. "
            "This is a timetable calculation only; it does not establish operational feasibility."
        )

        if "route_id" in simulation.columns:
            plot_data = simulation.nlargest(18, "gap_reduction_min").sort_values("gap_reduction_min")
            fig = go.Figure()
            for _, row in plot_data.iterrows():
                fig.add_trace(
                    go.Scatter(
                        x=[row["simulated_max_gap_min"], row["baseline_max_gap_min"]],
                        y=[str(row["route_id"])] * 2,
                        mode="lines",
                        line=dict(color="#BCC7D3", width=3),
                        showlegend=False,
                        hoverinfo="skip",
                    )
                )
            fig.add_trace(
                go.Scatter(
                    x=plot_data["baseline_max_gap_min"],
                    y=plot_data["route_id"].astype(str),
                    mode="markers",
                    name="Baseline",
                    marker=dict(color=RED, size=9),
                )
            )
            fig.add_trace(
                go.Scatter(
                    x=plot_data["simulated_max_gap_min"],
                    y=plot_data["route_id"].astype(str),
                    mode="markers",
                    name="One-trip scenario",
                    marker=dict(color=TEAL, size=9),
                )
            )
            fig.update_layout(
                title="Patterns with the largest simulated gap reductions",
                xaxis_title="Maximum scheduled gap (minutes)",
                yaxis_title="GTFS route pattern",
            )
            st.plotly_chart(chart(fig, 450), width="stretch")

        show_table(simulation.sort_values("gap_reduction_min", ascending=False), 330)
        export(simulation, "delhi_one_extra_trip_simulation.csv")
        st.caption(
            "31 one-departure candidate patterns were excluded from headway calculation. "
            "The scenario does not validate fleet availability, driver duties, turnaround time, "
            "running time, passenger response or operating feasibility."
        )


# ---------- Data & Methodology ----------
elif page == "Data & Methodology":
    header(
        "Data and methodology",
        "A transparent inventory of the files this dashboard reads and the boundaries of the analysis.",
    )
    section("Source file availability", "The dashboard reads pre-computed project outputs. Missing files are reported here rather than silently replaced.")
    rows = []
    for key, path in PATHS.items():
        exists = path.exists()
        try:
            size_kb = round(path.stat().st_size / 1024, 1) if exists else None
        except OSError:
            size_kb = None
        frame = DATA.get(key)
        row_count = len(frame) if frame is not None and not frame.empty else 0
        error = load_error(frame) if frame is not None else None
        rows.append({
            "Analysis output": key.replace("_", " ").title(),
            "Expected path": relative(path),
            "Status": "Available" if exists and not error else "Read error" if error else "Missing",
            "Rows loaded": str(row_count) if key not in ("passenger_metadata", "classification_metadata") else "N/A",
            "Size (KB)": str(size_kb) if size_kb is not None else "N/A",
            "Read issue": error or "",
        })
    show_table(pd.DataFrame(rows), 420)

    section("Core dataset facts")
    facts = [
        ("GTFS source", "Combined Delhi DTC + DIMTS feed in dataset/bus"),
        ("GTFS route patterns", "2,403"),
        ("GTFS trips", "89,393"),
        ("Stop-time events", "3,724,320"),
        ("Ticket source period", "1–31 October 2026"),
        ("Raw ticket records", "2,559,899"),
        ("Uniquely mapped ticket records", "1,044,671"),
        ("Uniquely mapped recorded passengers", "1,123,642"),
        ("GTFS routes with uniquely mapped ticket records", "969"),
        ("Ticket source record mapping rate", "40.8%"),
    ]
    show_table(pd.DataFrame(facts, columns=["Item", "Project evidence"]), 350)

    section("Interpretation rules")
    st.markdown(
        "- **Ticketing evidence:** mapped recorded ticket transactions and passenger-count fields; not complete boarding counts or passenger occupancy.\n"
        "- **No ticket match:** missing observed coverage, not zero passengers.\n"
        "- **GTFS schedule:** planned timetable representation, not proof that a trip operated.\n"
        "- **Service-intensity class:** based on scheduled trips per active service day; not passenger demand or crowding.\n"
        "- **Passenger prediction:** predicts recorded passenger counts on a chronological holdout; unseen-route evidence is too small for a generalisation claim.\n"
        "- **KMeans:** descriptive grouping of schedule and route-pattern features; not a ranking of route quality.\n"
        "- **Optimization scenario:** synthetic timetable calculation only; no changes were deployed and no before/after operational outcomes were measured."
    )

    section("Known analysis limitations")
    st.markdown(
        "- Ticket mapping is partial: 40.8% of source records were uniquely mapped to GTFS routes.\n"
        "- Ticket `created_at` is not independently confirmed as actual boarding time.\n"
        "- The GTFS feed has no `shapes.txt`; this dashboard does not draw inferred route geometry.\n"
        "- The schedule-intensity classifier has moderate validation performance (XGBoost accuracy 53.01%; balanced accuracy 52.52%; macro F1 52.28%).\n"
        "- The best passenger model is a weekday–weekend calendar baseline; the more complex Random Forest and XGBoost models did not improve the full-holdout scores.\n"
        "- The timetable simulation does not test fleet, driver, turnaround, running-time or operating constraints.\n"
        "- No live vehicle tracking, live ticketing feed, or implemented service change is represented."
    )

    st.caption(
        "This dashboard is an analytical interface over existing outputs. It does not retrain models, "
        "write to project datasets, or modify real-world bus services."
    )


# ---------- Footer ----------
st.divider()
st.caption(
    "RouteRanker · Delhi DTC + DIMTS · Pre-computed analytical outputs · "
    "Ticket values are recorded ticketing observations · GTFS schedules are not proof of operated service."
)
