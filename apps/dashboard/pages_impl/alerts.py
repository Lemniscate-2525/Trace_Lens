"""Section F — Alert History (firing/resolved status, severity filters, safe descriptions)."""

from __future__ import annotations

from typing import Any

import pandas as pd
import streamlit as st

from apps.dashboard.components import render_empty_state, render_kpi_card


def render_alerts(
    *,
    app_key: str,
    alerts_payload: dict[str, Any],
) -> None:
    st.subheader(f"Alert History — `{app_key}`")
    items = alerts_payload.get("items", [])

    if not items:
        render_empty_state(
            "No alerts recorded",
            "No drift or safety alerts have fired for the authenticated application.",
        )
        return

    df = pd.DataFrame(items)
    df["alert_status"] = df["resolved_at"].apply(lambda v: "RESOLVED" if v else "FIRING")

    c1, c2 = st.columns(2)
    with c1:
        sev_opts = sorted(df["severity"].dropna().unique().tolist())
        sel_sev = st.multiselect("Severity", sev_opts, default=sev_opts)
    with c2:
        st_opts = sorted(df["alert_status"].dropna().unique().tolist())
        sel_st = st.multiselect("Alert Status", st_opts, default=st_opts)

    filtered = df[df["severity"].isin(sel_sev) & df["alert_status"].isin(sel_st)]

    k1, k2, k3 = st.columns(3)
    with k1:
        render_kpi_card("Firing", str(int((filtered["alert_status"] == "FIRING").sum())))
    with k2:
        render_kpi_card("Resolved", str(int((filtered["alert_status"] == "RESOLVED").sum())))
    with k3:
        render_kpi_card("Critical", str(int((filtered["severity"] == "critical").sum())))

    if filtered.empty:
        render_empty_state("No matching alerts", "Adjust the severity or status filters.")
        return

    cols = [
        c
        for c in (
            "alert_status",
            "severity",
            "alert_name",
            "app_id",
            "summary_redacted",
            "fired_at",
            "resolved_at",
        )
        if c in filtered.columns
    ]
    st.dataframe(filtered[cols], use_container_width=True, hide_index=True)
