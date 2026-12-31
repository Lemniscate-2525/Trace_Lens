"""Section B — Trace Explorer with hierarchy-preserving waterfall and evaluation spans."""

from __future__ import annotations

import plotly.graph_objects as go
import streamlit as st

from apps.dashboard.api_client import TraceLensAPIClient, TraceLensAPIError
from apps.dashboard.components import apply_dark_plotly_theme, render_empty_state
from apps.dashboard.transforms import build_waterfall_dataframe, scrub_records


def render_trace_explorer(
    *,
    client: TraceLensAPIClient,
    traces_payload: dict,
) -> None:
    st.subheader("Trace Explorer")
    items = scrub_records(traces_payload.get("items", []))

    col_search, col_btn = st.columns([4, 1])
    with col_search:
        trace_id_input = st.text_input(
            "Trace ID",
            placeholder="Paste a 32-char trace_id or select from recent traces below",
        ).strip()
    with col_btn:
        st.write("")
        lookup_clicked = st.button("Load Trace", use_container_width=True)

    recent_ids = sorted({str(i.get("trace_id")) for i in items if i.get("trace_id")})
    selected_recent = ""
    if recent_ids:
        selected_recent = st.selectbox(
            "Recent traces in selected window",
            options=["", *recent_ids],
            format_func=lambda v: "Select a recent trace..." if v == "" else v,
        )

    target_trace_id = trace_id_input or selected_recent
    if not target_trace_id and not lookup_clicked:
        if not items:
            render_empty_state("No traces found", "No telemetry exists for this API key / window.")
        else:
            st.markdown("#### Recent Spans")
            display_cols = [
                c
                for c in (
                    "start_time",
                    "trace_id",
                    "span_name",
                    "gen_ai_provider_name",
                    "gen_ai_request_model",
                    "status_code",
                    "duration_ms",
                    "gen_ai_input_tokens",
                    "gen_ai_output_tokens",
                    "cost_status",
                    "total_cost_usd",
                    "pii_detected",
                )
                if c in items[0]
            ]
            st.dataframe(
                [{k: row.get(k) for k in display_cols} for row in items],
                use_container_width=True,
                hide_index=True,
            )
        return

    if not target_trace_id:
        st.warning("Enter or select a `trace_id`.")
        return

    try:
        detail = client.get_trace_detail(target_trace_id)
    except TraceLensAPIError as exc:
        st.error(str(exc))
        return

    spans = scrub_records(detail.get("spans", []))
    eval_spans = scrub_records(detail.get("eval_spans", []))

    if not spans:
        render_empty_state("Trace empty", f"No spans returned for trace `{target_trace_id}`.")
        return

    st.caption(
        f"Trace `{detail.get('trace_id')}` · App `{detail.get('app_id')}` · "
        f"{len(spans)} span(s) · {len(eval_spans)} evaluation span(s) "
        "*(raw prompts/completions intentionally hidden)*"
    )

    wf = build_waterfall_dataframe(spans)
    if not wf.empty:
        st.markdown("#### Nested Span Waterfall")
        color_map = {"OK": "#22c55e", "ERROR": "#ef4444", "UNSET": "#38bdf8"}
        bar_colors = [color_map.get(str(s), "#38bdf8") for s in wf["status_code"]]

        fig = go.Figure(
            go.Bar(
                y=wf["label"],
                x=wf["duration_ms"],
                base=wf["start_offset_ms"],
                orientation="h",
                marker_color=bar_colors,
                customdata=wf[
                    [
                        "span_id",
                        "parent_span_id",
                        "provider",
                        "model",
                        "status_code",
                        "actual_duration_ms",
                        "input_tokens",
                        "output_tokens",
                    ]
                ].values,
                hovertemplate=(
                    "<b>%{y}</b><br>"
                    "span_id: %{customdata[0]}<br>"
                    "parent_span_id: %{customdata[1]}<br>"
                    "provider: %{customdata[2]} | model: %{customdata[3]}<br>"
                    "status: %{customdata[4]} | duration: %{customdata[5]} ms<br>"
                    "tokens (in/out): %{customdata[6]} / %{customdata[7]}<extra></extra>"
                ),
            )
        )
        fig.update_yaxes(autorange="reversed")
        fig.update_xaxes(title_text="Relative time (ms)")
        st.plotly_chart(apply_dark_plotly_theme(fig), use_container_width=True)

        st.markdown("#### Span Details")
        st.dataframe(
            wf[
                [
                    "label",
                    "span_id",
                    "parent_span_id",
                    "provider",
                    "model",
                    "status_code",
                    "actual_duration_ms",
                    "input_tokens",
                    "output_tokens",
                    "cost_status",
                    "total_cost_usd",
                    "pii_detected",
                    "start_time",
                    "end_time",
                ]
            ],
            use_container_width=True,
            hide_index=True,
        )

    st.markdown("#### Linked Evaluation Spans")
    if not eval_spans:
        render_empty_state(
            "No evaluations yet",
            "This trace has no linked evaluation spans (may not be sampled or worker pending).",
        )
    else:
        st.dataframe(eval_spans, use_container_width=True, hide_index=True)
