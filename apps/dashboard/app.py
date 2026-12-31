"""TraceLens Streamlit Dashboard entrypoint (Phase 6 — pure Python, API-only).

Connects exclusively to the authenticated TraceLens FastAPI REST API.
Never accesses PostgreSQL or ClickHouse directly.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any

import streamlit as st

from apps.dashboard.api_client import DashboardConfig, TraceLensAPIClient, TraceLensAPIError
from apps.dashboard.components import inject_custom_css
from apps.dashboard.pages_impl.alerts import render_alerts
from apps.dashboard.pages_impl.cost_analytics import render_cost_analytics
from apps.dashboard.pages_impl.drift_monitoring import render_drift_monitoring
from apps.dashboard.pages_impl.evaluations import render_evaluations
from apps.dashboard.pages_impl.overview import render_overview
from apps.dashboard.pages_impl.trace_explorer import render_trace_explorer

st.set_page_config(
    page_title="TraceLens — LLM Observability",
    page_icon="🔭",
    layout="wide",
    initial_sidebar_state="expanded",
)
inject_custom_css()

PAGES = [
    "Overview",
    "Trace Explorer",
    "Cost Analytics",
    "Evaluation Dashboard",
    "Drift Monitoring",
    "Alert History",
]

TIME_WINDOWS = {
    "Last 1 hour": timedelta(hours=1),
    "Last 24 hours": timedelta(hours=24),
    "Last 7 days": timedelta(days=7),
    "Last 30 days": timedelta(days=30),
    "All time": None,
}


@st.cache_data(ttl=30, show_spinner=False)
def _cached_fetch(
    base_url: str,
    api_key: str,
    timeout_seconds: float,
    endpoint: str,
    params_tuple: tuple[tuple[str, str], ...],
) -> dict[str, Any]:
    client = TraceLensAPIClient(base_url=base_url, api_key=api_key, timeout_seconds=timeout_seconds)
    params = dict(params_tuple)
    if endpoint == "apps":
        return client.list_apps()
    if endpoint == "traces":
        return client.list_traces(**params)
    if endpoint == "costs":
        return client.get_costs(**params)
    if endpoint == "evals":
        return client.list_evals(**params)
    if endpoint == "drift":
        return client.get_current_drift()
    if endpoint == "drift_history":
        return client.get_drift_history(**params)
    if endpoint == "drift_baselines":
        return client.get_drift_baselines()
    if endpoint == "alerts":
        return client.list_alerts(**params)
    raise TraceLensAPIError(f"Unsupported endpoint alias: {endpoint}")


def main() -> None:
    cfg = DashboardConfig.from_env()

    with st.sidebar:
        st.title("TraceLens")
        st.caption("Self-hosted LLM Observability")
        page = st.radio("Navigation", PAGES, index=0)
        st.divider()

        window_label = st.selectbox("Time Range", list(TIME_WINDOWS.keys()), index=1)
        api_key_input = st.text_input(
            "Read API Key",
            value=cfg.api_key,
            type="password",
            help="Scoped X-API-Key (read or admin). Never logged or persisted.",
        ).strip()
        if st.button("Refresh Data", use_container_width=True):
            st.cache_data.clear()

    if not api_key_input:
        st.title("TraceLens Dashboard")
        st.info(
            "Enter a scoped **read** (or **admin**) API key in the sidebar, or set "
            "`TRACELENS_DASHBOARD_API_KEY` in your environment to view telemetry."
        )
        return

    delta = TIME_WINDOWS[window_label]
    start_iso = (datetime.now(UTC) - delta).isoformat() if delta is not None else None
    client = TraceLensAPIClient(
        base_url=cfg.api_base_url,
        api_key=api_key_input,
        timeout_seconds=cfg.timeout_seconds,
    )

    try:
        with st.spinner("Loading authenticated workspace..."):
            apps_resp = _cached_fetch(
                cfg.api_base_url, api_key_input, cfg.timeout_seconds, "apps", ()
            )
    except TraceLensAPIError as exc:
        st.error(str(exc))
        return

    apps_items = apps_resp.get("items", [])
    app_keys = [str(a["app_key"]) for a in apps_items if a.get("app_key")]
    if not app_keys:
        st.warning("No active applications are accessible with this API key.")
        return

    with st.sidebar:
        selected_app = st.selectbox("Application (Key Scope)", app_keys, index=0)
        st.caption(f"API: `{cfg.api_base_url}`")

    time_params: tuple[tuple[str, str], ...] = (("start_time", start_iso),) if start_iso else ()

    def _safe_fetch(endpoint: str, extra: tuple[tuple[str, str], ...] = ()) -> dict[str, Any]:
        try:
            return _cached_fetch(
                cfg.api_base_url, api_key_input, cfg.timeout_seconds, endpoint, extra
            )
        except TraceLensAPIError as exc:
            st.error(f"Failed loading `{endpoint}`: {exc}")
            return {"items": [], "total": 0}

    with st.spinner(f"Fetching {page}..."):
        if page == "Overview":
            traces_p = _safe_fetch("traces", time_params)
            try:
                costs_p: dict[str, Any] | None = _cached_fetch(
                    cfg.api_base_url, api_key_input, cfg.timeout_seconds, "costs", time_params
                )
            except TraceLensAPIError as exc:
                st.error(f"Failed loading `costs`: {exc}")
                costs_p = None
            evals_p = _safe_fetch("evals", time_params)
            drift_p = _safe_fetch("drift")
            alerts_p = _safe_fetch("alerts")
            render_overview(
                app_key=selected_app,
                traces_payload=traces_p,
                costs_payload=costs_p,
                evals_payload=evals_p,
                drift_payload=drift_p,
                alerts_payload=alerts_p,
            )
        elif page == "Trace Explorer":
            traces_p = _safe_fetch("traces", time_params)
            render_trace_explorer(client=client, traces_payload=traces_p)
        elif page == "Cost Analytics":
            traces_p = _safe_fetch("traces", time_params)
            try:
                costs_p = _cached_fetch(
                    cfg.api_base_url, api_key_input, cfg.timeout_seconds, "costs", time_params
                )
            except TraceLensAPIError as exc:
                st.error(f"Failed loading `costs`: {exc}")
                costs_p = None
            render_cost_analytics(
                app_key=selected_app, costs_payload=costs_p, traces_payload=traces_p
            )
        elif page == "Evaluation Dashboard":
            evals_p = _safe_fetch("evals", time_params)
            render_evaluations(app_key=selected_app, evals_payload=evals_p)
        elif page == "Drift Monitoring":
            drift_p = _safe_fetch("drift")
            hist_p = _safe_fetch("drift_history", time_params)
            base_p = _safe_fetch("drift_baselines")
            render_drift_monitoring(
                app_key=selected_app,
                drift_payload=drift_p,
                history_payload=hist_p,
                baselines_payload=base_p,
            )
        elif page == "Alert History":
            alerts_p = _safe_fetch("alerts")
            render_alerts(app_key=selected_app, alerts_payload=alerts_p)


if __name__ == "__main__":
    main()
