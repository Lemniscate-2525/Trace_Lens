"""Section E — Drift Monitoring (operational, quality, semantic PSI, baselines, config diff)."""

from __future__ import annotations

from typing import Any

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from apps.dashboard.components import (
    apply_dark_plotly_theme,
    render_empty_state,
    render_status_badge,
)


def render_drift_monitoring(
    *,
    app_key: str,
    drift_payload: dict[str, Any],
    history_payload: dict[str, Any],
    baselines_payload: dict[str, Any],
) -> None:
    st.subheader(f"Drift Monitoring — `{app_key}`")
    st.info(
        "**Interpreting PSI:** `< 0.10` stable (`ok`), `0.10 – 0.25` moderate shift (`warning`), "
        "`>= 0.25` significant shift (`critical`). PSI measures distributional divergence only — "
        "it does **not** prove causation or model degradation by itself."
    )

    items = drift_payload.get("items", [])
    history = history_payload.get("items", [])
    baselines = baselines_payload.get("items", [])

    if not items:
        render_empty_state(
            "No drift snapshots",
            "Wait for the drift worker cycle to evaluate this application's baseline.",
        )
        return

    df_curr = pd.DataFrame(items)
    st.markdown("#### Latest Drift Status by Metric")
    cols = st.columns(3)
    for idx, row in enumerate(items):
        with cols[idx % 3]:
            psi_val = f"{row['psi_value']:.4f}" if row.get("psi_value") is not None else "N/A"
            skip_note = f" · {row['skip_reason']}" if row.get("skip_reason") else ""
            model_note = " · <b>model/config changed</b>" if row.get("model_changed") else ""
            badge_html = render_status_badge(str(row.get("status", "unknown")))
            label_text = f"{row.get('category', '')} · {row.get('metric_name', '')}"
            st.markdown(
                f"""
                <div class="tl-kpi">
                    <div class="tl-kpi-label">{label_text}</div>
                    <div class="tl-kpi-value">{psi_val}</div>
                    <div style="margin-top:0.35rem;">{badge_html}</div>
                    <div class="tl-kpi-sub">
                        n_base={row.get("sample_count_baseline", 0)} ·
                        n_curr={row.get("sample_count_current", 0)}{skip_note}{model_note}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.divider()
    st.markdown("#### Baseline vs Current Distribution Comparison")
    metric_names = [str(r["metric_name"]) for r in items]
    chosen = st.selectbox("Select metric to inspect bins", metric_names)
    chosen_row = next((r for r in items if r["metric_name"] == chosen), None)
    if chosen_row:
        bins = chosen_row.get("bins") or {}
        base_p = bins.get("baseline_proportions") or []
        curr_p = bins.get("current_proportions") or []
        cats = bins.get("categories") or [f"bin_{i}" for i in range(len(base_p))]
        if not base_p or not curr_p:
            render_empty_state(
                "No distribution bins available",
                f"Metric `{chosen}` status is `{chosen_row.get('status')}` "
                f"({chosen_row.get('skip_reason') or 'no bins computed'}).",
            )
        else:
            fig = go.Figure(
                data=[
                    go.Bar(name="Baseline", x=cats, y=base_p, marker_color="#38bdf8"),
                    go.Bar(name="Current", x=cats, y=curr_p, marker_color="#f59e0b"),
                ]
            )
            fig.update_layout(barmode="group")
            st.plotly_chart(
                apply_dark_plotly_theme(fig, title=f"{chosen} — Baseline vs Current Proportions"),
                use_container_width=True,
            )

    if history:
        st.markdown("#### Drift History Trend")
        df_hist = pd.DataFrame(history)
        scored_hist = df_hist[df_hist["psi_value"].notna()]
        if not scored_hist.empty:
            fig_h = px.line(
                scored_hist.sort_values("created_at"),
                x="created_at",
                y="psi_value",
                color="metric_name",
                markers=True,
            )
            fig_h.add_hline(
                y=0.10, line_dash="dash", line_color="#f59e0b", annotation_text="Warning 0.10"
            )
            fig_h.add_hline(
                y=0.25, line_dash="dash", line_color="#ef4444", annotation_text="Critical 0.25"
            )
            st.plotly_chart(apply_dark_plotly_theme(fig_h), use_container_width=True)

    st.markdown("#### Active Versioned Baselines")
    if not baselines:
        render_empty_state(
            "No baselines stored yet", "Baselines are created once minimum sample size is met."
        )
    else:
        df_b = pd.DataFrame(baselines)[
            [
                c
                for c in (
                    "metric_name",
                    "category",
                    "baseline_version",
                    "sample_count",
                    "embedding_model",
                    "window_start",
                    "window_end",
                )
                if c in baselines[0]
            ]
        ]
        st.dataframe(df_b, use_container_width=True, hide_index=True)

    with st.expander("Raw Snapshot Table (Safe Metadata Only)"):
        st.dataframe(
            df_curr[
                [
                    c
                    for c in (
                        "metric_name",
                        "category",
                        "status",
                        "psi_value",
                        "sample_count_baseline",
                        "sample_count_current",
                        "model_changed",
                        "skip_reason",
                        "created_at",
                    )
                    if c in df_curr.columns
                ]
            ],
            use_container_width=True,
            hide_index=True,
        )
