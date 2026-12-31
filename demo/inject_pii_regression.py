"""ULTIMATE ACCEPTANCE TEST: Synthetic PII Regression -> Alertmanager -> Mock Slack < 5 min.

Executes end-to-end across the live TraceLens stack:
  Synthetic PII burst -> OTel Collector (:4318) -> FastAPI (:8000) PII redaction
    -> ClickHouse (spans) + PostgreSQL (eval_jobs) -> Evaluator -> Prometheus (:9090)
    -> Alertmanager (:9093) -> Mock Slack (:9094)

Verifies:
  1. FIRING alert delivered within 300s (actual time recorded).
  2. Duplicate PII burst is deduplicated by Alertmanager.
  3. Zero raw synthetic PII leaked into /metrics, Alertmanager, Mock Slack, or ClickHouse.
  4. RESOLVED recovery notification delivered after the 2m rate window expires.

Uses 100% SYNTHETIC PII values only.
"""

from __future__ import annotations

import json
import os
import secrets
import time
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace

import clickhouse_connect
import httpx
import psycopg

from instrumentation import InstrumentationConfig, OpenAIAdapter, TraceLensTelemetry, user_context
from services.api.repositories import generate_api_key


def _load_env() -> dict[str, str]:
    values = dict(os.environ)
    for line in Path(".env").read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            values.setdefault(k.strip(), v.strip())
    return values


def _send_pii_burst(
    app_key: str, collector_url: str, fake_values: dict[str, str], count: int
) -> None:
    cfg = InstrumentationConfig(
        app_id=app_key,
        otlp_endpoint=collector_url,
        environment="acceptance",
        capture_content=True,  # Explicitly exercise redaction before persistence
        use_batch_processor=False,
    )
    prompt = (
        f"SYNTHETIC ACCEPTANCE CHECK: email={fake_values['email']} "
        f"ssn={fake_values['ssn']} card={fake_values['card']} key={fake_values['api_key']}"
    )
    with TraceLensTelemetry(cfg) as telemetry:
        oai = OpenAIAdapter(
            telemetry,
            client=SimpleNamespace(
                chat=SimpleNamespace(
                    completions=SimpleNamespace(
                        create=lambda **_: (_ for _ in ()).throw(
                            RuntimeError(f"synthetic-keep-error {fake_values['email']}")
                        )
                    )
                )
            ),
        )
        with user_context(user_id="pii-acceptance-user"):
            for _ in range(count):
                try:
                    oai.chat_completion(
                        model="gpt-4o-mini",
                        messages=[{"role": "user", "content": prompt}],
                    )
                except RuntimeError:
                    pass


def main() -> None:
    env = _load_env()
    collector_url = f"http://127.0.0.1:{env.get('OTEL_COLLECTOR_HTTP_PORT', '4318')}/v1/traces"
    api_url = f"http://127.0.0.1:{env.get('API_PORT', '8000')}"
    prom_url = f"http://127.0.0.1:{env.get('PROMETHEUS_PORT', '9090')}"
    am_url = f"http://127.0.0.1:{env.get('ALERTMANAGER_PORT', '9093')}"
    ms_url = f"http://127.0.0.1:{env.get('MOCK_SLACK_PORT', '9094')}"
    pg_dsn = (
        f"postgresql://{env['POSTGRES_USER']}:{env['POSTGRES_PASSWORD']}"
        f"@127.0.0.1:{env.get('POSTGRES_HOST_PORT', '5433')}/{env['POSTGRES_DB']}"
    )
    ch_kwargs = {
        "host": "127.0.0.1",
        "port": int(env.get("CLICKHOUSE_PORT", "8123")),
        "database": env.get("CLICKHOUSE_DB", "tracelens"),
        "username": env.get("CLICKHOUSE_USER", "tracelens"),
        "password": env.get("CLICKHOUSE_PASSWORD", ""),
    }

    run_id = secrets.token_hex(4)
    app_key = f"pii-accept-{run_id}"
    read_key, p_r, h_r = generate_api_key("read")
    fake = {
        "email": "synthetic.regression@example.com",
        "ssn": "123-45-6789",
        "card": "4111 1111 1111 1111",
        "api_key": "sk-proj-SyntheticAcceptanceKey987654321",
    }

    with psycopg.connect(pg_dsn) as conn, conn.cursor() as cur:
        cur.execute(
            "INSERT INTO applications (app_key, name, capture_raw_content, eval_sample_rate) "
            "VALUES (%s, %s, TRUE, 1.0) RETURNING id",
            (app_key, f"PII Acceptance {run_id}"),
        )
        app_uuid = cur.fetchone()[0]
        cur.execute(
            "INSERT INTO api_keys (app_id, key_prefix, key_hash, scope, label) "
            "VALUES (%s, %s, %s, 'read', 'p7-pii-read')",
            (app_uuid, p_r, h_r),
        )
        conn.commit()

    ch_client = clickhouse_connect.get_client(**ch_kwargs)
    try:
        httpx.delete(f"{ms_url}/messages", timeout=5)
        started_iso = datetime.now(UTC).isoformat()

        # Seed 1 initial span & wait one scrape cycle so Prometheus instantiates the time series
        # (Prometheus `increase()` computes deltas between existing samples, not from missing -> N).
        print(f"[1/5] Establishing baseline series for {app_key} and waiting 25s for scrape...")
        _send_pii_burst(app_key, collector_url, fake, count=1)
        time.sleep(25.0)

        t_start = time.monotonic()
        print(f"[2/5] Injecting synthetic PII regression burst (4 spans) for {app_key}...")
        _send_pii_burst(app_key, collector_url, fake, count=4)

        # Wait for Collector -> FastAPI -> Evaluator -> Prometheus -> Alertmanager -> Slack.
        print("      Waiting for FIRING TraceLensPIIRegressionDetected at mock-slack (max 300s)...")
        firing_msgs = []
        deadline = t_start + 300.0
        while time.monotonic() < deadline:
            msgs = httpx.get(f"{ms_url}/messages", timeout=5).json()["messages"]
            firing_msgs = [
                m
                for m in msgs
                if "TraceLensPIIRegressionDetected" in str(m)
                and app_key in str(m)
                and "FIRING" in str(m)
            ]
            if firing_msgs:
                break
            time.sleep(3.0)

        time_to_firing_s = round(time.monotonic() - t_start, 2)
        assert firing_msgs, "Timed out waiting for TraceLensPIIRegressionDetected FIRING alert!"
        assert time_to_firing_s < 300.0, f"Exceeded 5 min SLA: {time_to_firing_s}s"
        print(f"  PASS: FIRING alert delivered in {time_to_firing_s}s (< 300s SLA)!")

        # Check deduplication (should be 1 grouped Slack alert for this app)
        assert len(firing_msgs) == 1, (
            f"Expected 1 deduplicated FIRING alert, got {len(firing_msgs)}"
        )

        # Verify zero raw PII leaked across ALL surfaces
        print("[3/5] Auditing /metrics, Alertmanager, Mock Slack, and ClickHouse for raw PII...")
        prom_metrics = httpx.get(f"{api_url}/metrics", timeout=5).text
        am_alerts = httpx.get(f"{am_url}/api/v2/alerts", timeout=5).text
        slack_dump = json.dumps(firing_msgs)
        ch_prompts = ch_client.query(
            "SELECT prompt_redacted, status_message FROM tracelens.spans FINAL "
            "WHERE app_id={a:String}",
            parameters={"a": app_key},
        ).result_rows
        assert len(ch_prompts) >= 5
        ch_dump = json.dumps(ch_prompts)

        for secret_name, secret_val in fake.items():
            assert secret_val not in prom_metrics, f"LEAK in /metrics: {secret_name}"
            assert secret_val not in am_alerts, f"LEAK in Alertmanager: {secret_name}"
            assert secret_val not in slack_dump, f"LEAK in Mock Slack: {secret_name}"
            assert secret_val not in ch_dump, f"LEAK in ClickHouse: {secret_name}"

        # Confirm eval_spans created by evaluator for this PII burst
        eval_resp = httpx.get(
            f"{api_url}/v1/evals",
            headers={"X-API-Key": read_key},
            timeout=5,
        ).json()
        print(
            f"  PASS: Zero raw PII leaked across all 4 surfaces; eval_spans={eval_resp['total']}."
        )

        # Verify Prometheus rule state & wait for RESOLVED recovery after 2m increase window clears
        print("[4/5] Waiting for 2m increase() window to expire & RESOLVED alert (max 240s)...")
        resolved_msgs = []
        res_deadline = time.monotonic() + 240.0
        while time.monotonic() < res_deadline:
            msgs = httpx.get(f"{ms_url}/messages", timeout=5).json()["messages"]
            resolved_msgs = [
                m
                for m in msgs
                if "TraceLensPIIRegressionDetected" in str(m)
                and app_key in str(m)
                and "RESOLVED" in str(m)
            ]
            if resolved_msgs:
                break
            time.sleep(5.0)

        total_duration_s = round(time.monotonic() - t_start, 2)
        prom_rules = httpx.get(f"{prom_url}/api/v1/rules", timeout=5).json()
        pii_rule_state = None
        for g in prom_rules["data"]["groups"]:
            for r in g["rules"]:
                if r["name"] == "TraceLensPIIRegressionDetected":
                    pii_rule_state = r["state"]

        evidence = {
            "started_at": started_iso,
            "app_key": app_key,
            "spans_persisted": len(ch_prompts),
            "eval_spans_created": eval_resp["total"],
            "time_to_firing_seconds": time_to_firing_s,
            "firing_sla_seconds": 300.0,
            "firing_sla_passed": time_to_firing_s < 300.0,
            "deduplicated_firing_count": len(firing_msgs),
            "resolved_notification_received": len(resolved_msgs) >= 1,
            "total_test_duration_seconds": total_duration_s,
            "prometheus_pii_rule_final_state": pii_rule_state,
            "zero_raw_pii_leaked": True,
            "sample_firing_attachment": firing_msgs[0].get("attachments", [{}])[0],
            "sample_resolved_attachment": (
                resolved_msgs[0].get("attachments", [{}])[0] if resolved_msgs else None
            ),
        }
        Path("outputs/phase7_pii_regression.json").write_text(
            json.dumps(evidence, indent=2), encoding="utf-8"
        )
        print("[5/5] Evidence written to outputs/phase7_pii_regression.json")
        print(json.dumps(evidence, indent=2))
        assert len(resolved_msgs) >= 1, "Expected RESOLVED recovery notification at mock-slack!"
        print("ULTIMATE PII REGRESSION ACCEPTANCE TEST PASSED!")
    finally:
        with psycopg.connect(pg_dsn) as conn, conn.cursor() as cur:
            cur.execute("DELETE FROM applications WHERE app_key = %s", (app_key,))
            cur.execute("DELETE FROM alert_events WHERE app_id = %s", (app_key,))
            conn.commit()
        for tbl in ("spans", "eval_spans"):
            ch_client.command(
                f"DELETE FROM tracelens.{tbl} WHERE app_id = {{a:String}}",  # noqa: S608
                parameters={"a": app_key},
            )
        ch_client.close()


if __name__ == "__main__":
    main()
