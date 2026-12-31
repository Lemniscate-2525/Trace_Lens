"""Section A — Overview KPIs, evaluation/drift summary, and recent alerts."""

from __future__ import annotations

from typing import Any

import pandas as pd
import plotly.express as px
import streamlit as st

from apps.dashboard.components import (
    apply_dark_plotly_theme,
    render_empty_state,
    render_kpi_card,
    render_status_badge,
)
from apps.dashboard.transforms import compute_overview_kpis, scrub_records


def render_overview(
    *,
    app_key: str,
    traces_payload: dict[str, Any],
    costs_payload: dict[str, Any] | None,
    evals_payload: dict[str, Any],
    drift_payload: dict[str, Any],
    alerts_payload: dict[str, Any],
) -> None:
    st.subheader(f"Overview — `{app_key}`")
    spans = scrub_records(traces_payload.get("items", []))
    evals = scrub_records(evals_payload.get("items", []))
    drift_items = drift_payload.get("items", [])
    alerts = alerts_payload.get("items", [])

    kpis = compute_overview_kpis(
        spans=spans,
        total_spans_api=int(traces_payload.get("total", len(spans))),
        costs=costs_payload,
        evals=evals,
        drift_items=drift_items,
        alerts=alerts,
    )

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_kpi_card(
            "Spans (Total)",
            f"{kpis['total_spans']:,}",
            f"{kpis['unique_traces']:,} unique traces in window",
        )
    with c2:
        if kpis["total_known_cost_usd"] is None:
            render_kpi_card("Known Cost", "N/A", "Cost endpoint unavailable")
        else:
            unk = kpis["unknown_cost_spans"] or 0
            sub = f"{unk} span(s) with unknown pricing" if unk else "All spans priced"
            render_kpi_card("Known Cost (USD)", f"${kpis['total_known_cost_usd']:.6f}", sub)
    with c3:
        avg_lat = (
            f"{kpis['avg_latency_ms']:.1f} ms" if kpis["avg_latency_ms"] is not None else "N/A"
        )
        p95_lat = (
            f"P95: {kpis['p95_latency_ms']:.1f} ms"
            if kpis["p95_latency_ms"] is not None
            else "Insufficient latency data"
        )
        render_kpi_card("Avg Latency", avg_lat, p95_lat)
    with c4:
        err_val = f"{kpis['error_rate_pct']:.2f}%" if kpis["error_rate_pct"] is not None else "N/A"
        render_kpi_card("Error Rate", err_val, f"Sampled {kpis['sampled_spans']} spans")

    c5, c6, c7, c8 = st.columns(4)
    with c5:
        in_tok = kpis["total_input_tokens"]
        out_tok = kpis["total_output_tokens"]
        tok_str = (
            f"{in_tok:,} / {out_tok:,}" if in_tok is not None and out_tok is not None else "N/A"
        )
        render_kpi_card("Input / Output Tokens", tok_str, "Canonical provider spans")
    with c6:
        render_kpi_card(
            "Evaluations",
            f"{kpis['evals_completed']} done",
            f"{kpis['evals_skipped']} skipped · {kpis['evals_failed']} failed",
        )
    with c7:
        drift_badge = render_status_badge(kpis["overall_drift_status"])
        st.markdown(
            f'<div class="tl-kpi"><div class="tl-kpi-label">Drift Status</div>'
            f'<div style="margin-top:0.45rem;">{drift_badge}</div>'
            f'<div class="tl-kpi-sub">{len(drift_items)} metric(s) tracked</div></div>',
            unsafe_allow_html=True,
        )
    with c8:
        render_kpi_card(
            "Alerts (Firing)",
            str(kpis["firing_alerts"]),
            f"{kpis['total_alerts']} total recorded",
        )

    st.divider()
    left, right = st.columns(2)
    with left:
        st.markdown("#### Latency Distribution (ms)")
        if not spans:
            render_empty_state("No traces in window", "Send telemetry or widen the time range.")
        else:
            df_lat = pd.DataFrame(
                [
                    {
                        "duration_ms": float(s.get("duration_ms") or 0.0),
                        "provider": s.get("gen_ai_provider_name", "unknown"),
                    }
                    for s in spans
                ]
            )
            fig = px.histogram(
                df_lat,
                x="duration_ms",
                color="provider",
                nbins=20,
                color_discrete_sequence=["#38bdf8", "#818cf8", "#22c55e", "#f59e0b", "#a78bfa"],
            )
            st.plotly_chart(apply_dark_plotly_theme(fig), use_container_width=True)

    with right:
        st.markdown("#### Recent Alerts")
        if not alerts:
            render_empty_state("No alerts recorded", "No drift or safety alerts for this app.")
        else:
            df_alerts = pd.DataFrame(alerts[:10])[
                [
                    c
                    for c in ("fired_at", "alert_name", "severity", "summary_redacted")
                    if c in alerts[0]
                ]
            ]
            st.dataframe(df_alerts, use_container_width=True, hide_index=True)
