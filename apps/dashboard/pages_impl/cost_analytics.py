"""Section C — Cost Analytics (known vs unknown pricing, per-model, per-user, over time)."""

from __future__ import annotations

from typing import Any

import pandas as pd
import plotly.express as px
import streamlit as st

from apps.dashboard.components import apply_dark_plotly_theme, render_empty_state, render_kpi_card
from apps.dashboard.transforms import build_cost_timeseries, scrub_records


def render_cost_analytics(
    *,
    app_key: str,
    costs_payload: dict[str, Any] | None,
    traces_payload: dict[str, Any],
) -> None:
    st.subheader(f"Cost Analytics — `{app_key}`")
    if not costs_payload:
        render_empty_state("Cost data unavailable", "Unable to retrieve `/v1/costs`.")
        return

    groups = costs_payload.get("groups", [])
    spans = scrub_records(traces_payload.get("items", []))
    total_known = float(costs_payload.get("total_known_cost_usd", 0.0))
    unk_spans = int(costs_payload.get("unknown_cost_span_count", 0))
    total_spans = int(costs_payload.get("total_spans", 0))
    in_tok = int(costs_payload.get("total_input_tokens", 0))
    out_tok = int(costs_payload.get("total_output_tokens", 0))

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_kpi_card("Known Total Cost", f"${total_known:.6f}", f"App: {app_key}")
    with c2:
        render_kpi_card(
            "Unpriced Spans",
            str(unk_spans),
            f"out of {total_spans} total (marked unknown, never $0)",
        )
    with c3:
        render_kpi_card("Input Tokens", f"{in_tok:,}", "Canonical provider spans")
    with c4:
        render_kpi_card("Output Tokens", f"{out_tok:,}", "Canonical provider spans")

    st.caption(
        "Attribution is strictly scoped to the authenticated application API key (`"
        f"{app_key}`). Cross-application comparison requires switching API keys."
    )

    if not groups:
        render_empty_state("No cost records", "No spans match the selected filters/window.")
        return

    df_groups = pd.DataFrame(groups)

    col_left, col_right = st.columns(2)
    with col_left:
        st.markdown("#### Known Cost by Model")
        df_model = df_groups.groupby(["provider", "model"], as_index=False)[
            ["known_cost_usd", "span_count", "unknown_cost_spans"]
        ].sum()
        fig_model = px.bar(
            df_model,
            x="model",
            y="known_cost_usd",
            color="provider",
            color_discrete_sequence=["#38bdf8", "#818cf8", "#22c55e", "#f59e0b", "#a78bfa"],
        )
        fig_model.update_traces(
            hovertemplate="model=%{x}<br>known_cost_usd=$%{y:.6f}<extra></extra>"
        )
        st.plotly_chart(apply_dark_plotly_theme(fig_model), use_container_width=True)

    with col_right:
        st.markdown("#### Input vs Output Tokens by User")
        df_user = df_groups.groupby("user_id", as_index=False)[
            ["input_tokens", "output_tokens", "known_cost_usd"]
        ].sum()
        df_melt = df_user.melt(
            id_vars=["user_id"],
            value_vars=["input_tokens", "output_tokens"],
            var_name="token_type",
            value_name="tokens",
        )
        fig_tok = px.bar(df_melt, x="user_id", y="tokens", color="token_type", barmode="group")
        st.plotly_chart(apply_dark_plotly_theme(fig_tok), use_container_width=True)

    st.markdown("#### Known Cost Over Time (Hourly Buckets from Window Spans)")
    ts_df = build_cost_timeseries(spans)
    if ts_df.empty:
        render_empty_state(
            "No priced time-series points",
            "Available window spans have unknown pricing or no timestamps.",
        )
    else:
        fig_ts = px.line(ts_df, x="bucket", y="known_cost_usd", markers=True)
        st.plotly_chart(apply_dark_plotly_theme(fig_ts), use_container_width=True)

    st.markdown("#### Cost Attribution Breakdown Table")
    st.dataframe(df_groups, use_container_width=True, hide_index=True)
