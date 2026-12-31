"""Section D — Evaluation Dashboard (faithfulness, relevance, toxicity, PII)."""

from __future__ import annotations

from typing import Any

import pandas as pd
import plotly.express as px
import streamlit as st

from apps.dashboard.components import apply_dark_plotly_theme, render_empty_state, render_kpi_card
from apps.dashboard.transforms import eval_framework_label, scrub_records


def render_evaluations(
    *,
    app_key: str,
    evals_payload: dict[str, Any],
) -> None:
    st.subheader(f"Evaluation Dashboard — `{app_key}`")
    st.warning(
        "**Evaluation Methodology Notice:** Default `offline_rubric` scores (faithfulness, "
        "answer_relevancy, toxicity) are **deterministic heuristic baselines**, not authoritative "
        "semantic LLM judgments. Optional `deepeval` / `ragas` integrations are labeled separately "
        "whenever enabled."
    )

    items = scrub_records(evals_payload.get("items", []))
    if not items:
        render_empty_state(
            "No evaluation results",
            "No evaluation spans recorded for the selected filters or time window.",
        )
        return

    df = pd.DataFrame(items)
    df["evaluator_type"] = df["framework"].astype(str).apply(eval_framework_label)

    c_fw, c_st = st.columns(2)
    with c_fw:
        fw_opts = sorted(df["framework"].dropna().unique().tolist())
        sel_fw = st.multiselect("Framework", fw_opts, default=fw_opts)
    with c_st:
        st_opts = sorted(df["eval_status"].dropna().unique().tolist())
        sel_st = st.multiselect("Status", st_opts, default=st_opts)

    filtered = df[df["framework"].isin(sel_fw) & df["eval_status"].isin(sel_st)]
    if filtered.empty:
        render_empty_state("No matching evaluations", "Adjust the framework or status filters.")
        return

    completed = filtered[filtered["eval_status"] == "completed"]
    skipped = filtered[filtered["eval_status"] == "skipped"]
    failed = filtered[filtered["eval_status"] == "failed"]

    def _mean_metric(name: str) -> str:
        sub = completed[(completed["metric_name"] == name) & completed["score"].notna()]
        return f"{sub['score'].mean():.3f}" if not sub.empty else "N/A"

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_card("Avg Faithfulness", _mean_metric("faithfulness"), "Completed only")
    with k2:
        render_kpi_card("Avg Relevance", _mean_metric("answer_relevancy"), "Completed only")
    with k3:
        tox_flag = int(
            ((completed["metric_name"] == "toxicity") & (completed["category"] == "toxic")).sum()
        )
        render_kpi_card("Toxicity Findings", str(tox_flag), "Lexical baseline flags")
    with k4:
        pii_flag = int(
            (
                (completed["metric_name"] == "pii_leakage") & (completed["category"] == "flagged")
            ).sum()
        )
        render_kpi_card(
            "PII Findings",
            str(pii_flag),
            f"{len(skipped)} skipped · {len(failed)} failed",
        )

    left, right = st.columns(2)
    with left:
        st.markdown("#### Score Distributions (Completed Metrics)")
        scored = completed[completed["score"].notna()]
        if scored.empty:
            render_empty_state(
                "No numeric scores",
                "Evaluations may be skipped because raw content capture is disabled.",
            )
        else:
            fig_box = px.box(
                scored,
                x="metric_name",
                y="score",
                color="evaluator_type",
                points="all",
                color_discrete_sequence=["#38bdf8", "#818cf8", "#22c55e", "#f59e0b"],
            )
            fig_box.update_yaxes(range=[-0.05, 1.05])
            st.plotly_chart(apply_dark_plotly_theme(fig_box), use_container_width=True)

    with right:
        st.markdown("#### Evaluation Status Breakdown")
        counts = filtered.groupby(["metric_name", "eval_status"], as_index=False).size()
        fig_st = px.bar(counts, x="metric_name", y="size", color="eval_status", barmode="stack")
        st.plotly_chart(apply_dark_plotly_theme(fig_st), use_container_width=True)

    st.markdown("#### Evaluation Results (Redacted Metadata Only)")
    cols = [
        c
        for c in (
            "created_at",
            "trace_id",
            "parent_span_id",
            "evaluator_type",
            "metric_name",
            "eval_status",
            "score",
            "category",
            "passed",
            "reason_redacted",
            "duration_ms",
        )
        if c in filtered.columns
    ]
    st.dataframe(filtered[cols], use_container_width=True, hide_index=True)
