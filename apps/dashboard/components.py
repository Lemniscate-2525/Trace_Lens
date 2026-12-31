"""Shared Streamlit dark-theme UI components and chart helpers."""

from __future__ import annotations

from typing import Any

import plotly.graph_objects as go
import streamlit as st

DARK_COLOR_SEQUENCE: list[str] = [
    "#38bdf8",
    "#818cf8",
    "#22c55e",
    "#f59e0b",
    "#a78bfa",
    "#2dd4bf",
]

DARK_LAYOUT: dict[str, Any] = {
    "template": "plotly_dark",
    "paper_bgcolor": "#0b1120",
    "plot_bgcolor": "#111827",
    "colorway": DARK_COLOR_SEQUENCE,
    "font": {"color": "#e5e7eb", "family": "sans-serif"},
    "margin": {"l": 44, "r": 24, "t": 44, "b": 44},
}

STATUS_BADGE_COLORS: dict[str, str] = {
    "ok": "#22c55e",
    "pass": "#22c55e",
    "safe": "#22c55e",
    "clean": "#22c55e",
    "completed": "#38bdf8",
    "warning": "#f59e0b",
    "insufficient_data": "#94a3b8",
    "skipped": "#64748b",
    "unavailable": "#64748b",
    "critical": "#ef4444",
    "fail": "#ef4444",
    "toxic": "#ef4444",
    "flagged": "#ef4444",
    "error": "#ef4444",
}


def apply_dark_plotly_theme(fig: go.Figure, title: str = "") -> go.Figure:
    fig.update_layout(**DARK_LAYOUT, title=title)
    fig.update_xaxes(gridcolor="#1f2937", zerolinecolor="#374151")
    fig.update_yaxes(gridcolor="#1f2937", zerolinecolor="#374151")
    return fig


def inject_custom_css() -> None:
    st.markdown(
        """
        <style>
        .block-container { padding-top: 3.4rem; padding-bottom: 2.5rem; }
        .tl-kpi {
            background: #111827;
            border: 1px solid #1f2937;
            border-radius: 10px;
            padding: 0.9rem 1rem;
            margin-bottom: 0.6rem;
            min-height: 112px;
        }
        .tl-kpi-label {
            font-size: 0.78rem;
            color: #94a3b8;
            text-transform: uppercase;
            letter-spacing: 0.04em;
        }
        .tl-kpi-value { font-size: 1.55rem; font-weight: 600; color: #f8fafc; margin-top: 0.2rem; }
        .tl-kpi-sub { font-size: 0.78rem; color: #64748b; margin-top: 0.15rem; }
        .tl-badge {
            display: inline-block;
            padding: 0.15rem 0.55rem;
            border-radius: 999px;
            font-size: 0.75rem;
            font-weight: 600;
            color: #0b1120;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_card(label: str, value: str, subtitle: str = "") -> None:
    sub_html = f'<div class="tl-kpi-sub">{subtitle}</div>' if subtitle else ""
    st.markdown(
        f"""
        <div class="tl-kpi">
            <div class="tl-kpi-label">{label}</div>
            <div class="tl-kpi-value">{value}</div>
            {sub_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_status_badge(status: str) -> str:
    color = STATUS_BADGE_COLORS.get(status.lower(), "#94a3b8")
    return f'<span class="tl-badge" style="background:{color};">{status.upper()}</span>'


def render_empty_state(title: str, detail: str) -> None:
    st.info(f"**{title}** — {detail}")
