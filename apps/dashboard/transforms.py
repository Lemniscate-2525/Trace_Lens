"""Pure Python/pandas data transformations and privacy scrubbing for the dashboard.

Never displays raw/redacted prompts, completions, API keys, or embedding vectors.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

import pandas as pd

_FORBIDDEN_UI_FIELDS = frozenset(
    {
        "prompt_redacted",
        "completion_redacted",
        "prompt",
        "completion",
        "embedding",
        "embeddings",
        "api_key",
        "key_hash",
    }
)


def scrub_record(record: dict[str, Any]) -> dict[str, Any]:
    """Strip any prompt, completion, secret, or embedding vector keys before UI display."""
    return {k: v for k, v in record.items() if k.lower() not in _FORBIDDEN_UI_FIELDS}


def scrub_records(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [scrub_record(r) for r in records]


def _parse_ts(value: str | None) -> float | None:
    if not value:
        return None
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00")).timestamp()
    except ValueError:
        return None


def compute_overview_kpis(
    *,
    spans: list[dict[str, Any]],
    total_spans_api: int,
    costs: dict[str, Any] | None,
    evals: list[dict[str, Any]],
    drift_items: list[dict[str, Any]],
    alerts: list[dict[str, Any]],
) -> dict[str, Any]:
    """Aggregate KPI card metrics strictly from actual API payloads (None when unavailable)."""
    unique_traces = len({s.get("trace_id") for s in spans if s.get("trace_id")})
    durations = [float(s["duration_ms"]) for s in spans if s.get("duration_ms") is not None]
    avg_latency = round(sum(durations) / len(durations), 2) if durations else None
    p95_latency = (
        round(float(pd.Series(durations).quantile(0.95)), 2) if len(durations) >= 2 else avg_latency
    )
    error_count = sum(1 for s in spans if str(s.get("status_code", "")).upper() == "ERROR")
    error_rate_pct = round((error_count / len(spans)) * 100.0, 2) if spans else None

    completed_evals = [e for e in evals if e.get("eval_status") == "completed"]
    skipped_evals = [e for e in evals if e.get("eval_status") == "skipped"]
    failed_evals = [e for e in evals if e.get("eval_status") == "failed"]

    drift_statuses = [str(d.get("status", "unknown")) for d in drift_items]
    if "critical" in drift_statuses:
        overall_drift = "critical"
    elif "warning" in drift_statuses:
        overall_drift = "warning"
    elif "ok" in drift_statuses:
        overall_drift = "ok"
    elif "insufficient_data" in drift_statuses:
        overall_drift = "insufficient_data"
    elif "skipped" in drift_statuses:
        overall_drift = "skipped"
    else:
        overall_drift = "unavailable"

    firing_alerts = sum(1 for a in alerts if not a.get("resolved_at"))

    return {
        "total_spans": total_spans_api,
        "sampled_spans": len(spans),
        "unique_traces": unique_traces,
        "total_input_tokens": int(costs.get("total_input_tokens", 0)) if costs else None,
        "total_output_tokens": int(costs.get("total_output_tokens", 0)) if costs else None,
        "total_known_cost_usd": float(costs.get("total_known_cost_usd", 0.0)) if costs else None,
        "unknown_cost_spans": int(costs.get("unknown_cost_span_count", 0)) if costs else None,
        "avg_latency_ms": avg_latency,
        "p95_latency_ms": p95_latency,
        "error_rate_pct": error_rate_pct,
        "evals_completed": len(completed_evals),
        "evals_skipped": len(skipped_evals),
        "evals_failed": len(failed_evals),
        "overall_drift_status": overall_drift,
        "firing_alerts": firing_alerts,
        "total_alerts": len(alerts),
    }


def build_waterfall_dataframe(spans: list[dict[str, Any]]) -> pd.DataFrame:
    """Build a hierarchy-preserving waterfall table without fabricating parent relationships."""
    if not spans:
        return pd.DataFrame()

    safe_spans = scrub_records(spans)
    by_id = {str(s.get("span_id", "")): s for s in safe_spans}
    children_map: dict[str, list[str]] = {}
    roots: list[str] = []

    for s in safe_spans:
        sid = str(s.get("span_id", ""))
        pid = str(s.get("parent_span_id", "") or "")
        if pid and pid in by_id and pid != sid:
            children_map.setdefault(pid, []).append(sid)
        else:
            roots.append(sid)

    def _sort_key(sid: str) -> float:
        return _parse_ts(by_id[sid].get("start_time")) or 0.0

    roots.sort(key=_sort_key)
    for pid in children_map:
        children_map[pid].sort(key=_sort_key)

    ordered: list[tuple[str, int]] = []
    visited: set[str] = set()

    def _walk(sid: str, depth: int) -> None:
        if sid in visited:
            return
        visited.add(sid)
        ordered.append((sid, depth))
        for child_id in children_map.get(sid, []):
            _walk(child_id, depth + 1)

    for root_id in roots:
        _walk(root_id, 0)
    # Include any disconnected/cyclic nodes defensively
    for sid in by_id:
        if sid not in visited:
            _walk(sid, 0)

    start_times = [_parse_ts(by_id[sid].get("start_time")) for sid, _ in ordered]
    valid_starts = [t for t in start_times if t is not None]
    trace_origin = min(valid_starts) if valid_starts else 0.0

    rows: list[dict[str, Any]] = []
    for sid, depth in ordered:
        s = by_id[sid]
        t_start = _parse_ts(s.get("start_time"))
        offset_ms = ((t_start - trace_origin) * 1000.0) if t_start is not None else 0.0
        duration_ms = float(s.get("duration_ms") or 0.0)
        indent = "  " * depth
        prefix = "↳ " if depth > 0 else ""
        rows.append(
            {
                "label": f"{indent}{prefix}{s.get('span_name', sid)}",
                "span_id": sid,
                "parent_span_id": s.get("parent_span_id") or "",
                "depth": depth,
                "provider": s.get("gen_ai_provider_name", "unknown"),
                "model": s.get("gen_ai_request_model", "unknown"),
                "status_code": s.get("status_code", "UNSET"),
                "start_offset_ms": round(max(0.0, offset_ms), 3),
                "duration_ms": round(max(0.1, duration_ms), 3),
                "actual_duration_ms": round(duration_ms, 3),
                "input_tokens": int(s.get("gen_ai_input_tokens") or 0),
                "output_tokens": int(s.get("gen_ai_output_tokens") or 0),
                "cost_status": s.get("cost_status", "unknown"),
                "total_cost_usd": s.get("total_cost_usd"),
                "pii_detected": bool(s.get("pii_detected")),
                "start_time": s.get("start_time"),
                "end_time": s.get("end_time"),
            }
        )
    return pd.DataFrame(rows)


def build_cost_timeseries(spans: list[dict[str, Any]]) -> pd.DataFrame:
    """Aggregate known span costs over time buckets using actual span timestamps."""
    rows = []
    for s in spans:
        ts = s.get("start_time")
        if not ts or s.get("cost_status") != "known" or s.get("total_cost_usd") is None:
            continue
        rows.append(
            {
                "timestamp": pd.to_datetime(ts, utc=True, errors="coerce"),
                "known_cost_usd": float(s["total_cost_usd"]),
                "input_tokens": int(s.get("gen_ai_input_tokens") or 0),
                "output_tokens": int(s.get("gen_ai_output_tokens") or 0),
                "model": str(s.get("gen_ai_request_model") or "unknown"),
            }
        )
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows).dropna(subset=["timestamp"])
    if df.empty:
        return df
    df["bucket"] = df["timestamp"].dt.floor("h")
    grouped = (
        df.groupby("bucket", as_index=False)[["known_cost_usd", "input_tokens", "output_tokens"]]
        .sum()
        .sort_values("bucket")
    )
    return grouped


def eval_framework_label(framework: str) -> str:
    """Clearly distinguish deterministic heuristic baselines from optional LLM judges."""
    if framework == "offline_rubric":
        return "Deterministic heuristic (offline_rubric)"
    if framework == "custom_pii":
        return "Regex/Luhn PII detector (custom_pii)"
    if framework in {"deepeval", "ragas"}:
        return f"Optional LLM judge ({framework})"
    return framework
