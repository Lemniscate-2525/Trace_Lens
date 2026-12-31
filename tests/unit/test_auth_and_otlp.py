"""Unit tests for authentication, cross-app isolation, and strict OTLP decoding."""

from __future__ import annotations

import gzip
from decimal import Decimal

import pytest
from fastapi.testclient import TestClient
from google.protobuf.json_format import MessageToJson
from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import (
    ExportTraceServiceRequest,
    ExportTraceServiceResponse,
)
from opentelemetry.proto.common.v1.common_pb2 import AnyValue, KeyValue
from opentelemetry.proto.trace.v1.trace_pb2 import ResourceSpans, ScopeSpans, Span, Status

from common.config import Settings
from common.models import ApplicationRecord, AuthContext, PricingEntry
from services.api.auth import resolve_resource_application, verify_collector_token
from services.api.main import create_app
from services.api.otlp import (
    JSON_CONTENT_TYPE,
    PROTOBUF_CONTENT_TYPE,
    OTLPDecodeError,
    OTLPPayloadTooLargeError,
    OTLPUnsupportedMediaError,
    decode_otlp_request,
)
from services.api.repositories import generate_api_key, hash_api_key


def _make_sample_request(
    app_id: str, trace_hex: str = "11" * 16, span_hex: str = "22" * 8
) -> ExportTraceServiceRequest:
    req = ExportTraceServiceRequest()
    rs = ResourceSpans()
    rs.resource.attributes.append(
        KeyValue(key="tracelens.app_id", value=AnyValue(string_value=app_id))
    )
    ss = ScopeSpans()
    ss.scope.name = "test-scope"
    ss.scope.version = "1.0.0"
    span = Span(
        trace_id=bytes.fromhex(trace_hex),
        span_id=bytes.fromhex(span_hex),
        name="chat gpt-4o-mini",
        start_time_unix_nano=1_700_000_000_000_000_000,
        end_time_unix_nano=1_700_000_000_250_000_000,
        status=Status(code=Status.STATUS_CODE_OK),
    )
    span.attributes.append(KeyValue(key="gen_ai.system", value=AnyValue(string_value="openai")))
    span.attributes.append(
        KeyValue(key="gen_ai.request.model", value=AnyValue(string_value="gpt-4o-mini"))
    )
    span.attributes.append(KeyValue(key="gen_ai.usage.input_tokens", value=AnyValue(int_value=100)))
    span.attributes.append(KeyValue(key="gen_ai.usage.output_tokens", value=AnyValue(int_value=50)))
    span.attributes.append(
        KeyValue(key="gen_ai.prompt", value=AnyValue(string_value="Contact me at test@example.com"))
    )
    ss.spans.append(span)
    rs.scope_spans.append(ss)
    req.resource_spans.append(rs)
    return req


class _FakePG:
    def __init__(self) -> None:
        self.app_a = ApplicationRecord(
            id="id-a", app_key="app-a", name="App A", eval_sample_rate=1.0
        )
        self.app_b = ApplicationRecord(
            id="id-b", app_key="app-b", name="App B", eval_sample_rate=1.0
        )
        self.keys: dict[str, AuthContext] = {}
        self.jobs: list[tuple] = []
        self.job_set: set[tuple] = set()

    def register_key(self, raw: str, scope: str, app: ApplicationRecord) -> None:
        self.keys[hash_api_key(raw)] = AuthContext(
            key_id="k1", key_prefix=raw[:12], scope=scope, app=app
        )

    def ping(self) -> bool:
        return True

    def close(self) -> None:
        return None

    def authenticate_api_key(self, raw_key: str) -> AuthContext | None:
        return self.keys.get(hash_api_key(raw_key))

    def get_application_by_key(self, app_key: str) -> ApplicationRecord | None:
        return {"app-a": self.app_a, "app-b": self.app_b}.get(app_key)

    def list_applications(self, *, only_app_key: str | None = None):
        if only_app_key:
            app = self.get_application_by_key(only_app_key)
            return [app] if app else []
        return [self.app_a, self.app_b]

    def get_pricing_catalog(self, *, force_refresh: bool = False):
        return [
            PricingEntry(
                provider="openai",
                model="gpt-4o-mini",
                input_per_1m_usd=Decimal("0.15"),
                output_per_1m_usd=Decimal("0.60"),
                version="v1-test",
            )
        ]

    def enqueue_eval_jobs(self, jobs):
        newly = []
        for job in jobs:
            dedupe = (job[0], job[2], job[3], job[6])
            if dedupe not in self.job_set:
                self.job_set.add(dedupe)
                self.jobs.append(job)
                newly.append((job[0], job[6]))
        return newly


class _FakeCH:
    def __init__(self) -> None:
        self.rows = []

    def ping(self) -> bool:
        return True

    def insert_spans(self, spans):
        self.rows.extend(spans)
        return len(spans)

    def query_traces(self, *, app_id: str, **kwargs):
        matched = [s.model_dump() for s in self.rows if s.app_id == app_id]
        return matched, len(matched)

    def get_trace_detail(self, *, app_id: str, trace_id: str, user_id: str | None = None):
        matched = [
            s.model_dump() for s in self.rows if s.app_id == app_id and s.trace_id == trace_id
        ]
        return matched, []

    def query_costs(self, *, app_id: str, **kwargs):
        return {
            "app_id": app_id,
            "total_known_cost_usd": 0.0,
            "unknown_cost_span_count": 0,
            "total_spans": len([s for s in self.rows if s.app_id == app_id]),
            "total_input_tokens": 0,
            "total_output_tokens": 0,
            "groups": [],
        }


def test_collector_token_constant_time_check() -> None:
    assert verify_collector_token("secret-token", "secret-token") is True
    assert verify_collector_token("wrong-token", "secret-token") is False
    assert verify_collector_token(None, "secret-token") is False
    assert verify_collector_token("secret-token", "") is False


def test_otlp_strict_json_and_protobuf_validation() -> None:
    req = _make_sample_request("app-a")
    proto_bytes = req.SerializeToString()
    parsed, media = decode_otlp_request(
        body=proto_bytes,
        content_type=PROTOBUF_CONTENT_TYPE,
        content_encoding="",
        max_payload_bytes=1024 * 1024,
        max_spans=100,
    )
    assert media == PROTOBUF_CONTENT_TYPE
    assert len(parsed) == 1 and parsed[0].spans[0].duration_ms == 250.0

    # Official OTLP JSON parses cleanly
    json_bytes = MessageToJson(req).encode("utf-8")
    parsed_j, media_j = decode_otlp_request(
        body=json_bytes,
        content_type=JSON_CONTENT_TYPE,
        content_encoding="",
        max_payload_bytes=1024 * 1024,
        max_spans=100,
    )
    assert media_j == JSON_CONTENT_TYPE
    assert len(parsed_j) == 1

    # Arbitrary JSON must be rejected
    with pytest.raises(OTLPDecodeError):
        decode_otlp_request(
            body=b'{"hello": "not-otlp"}',
            content_type=JSON_CONTENT_TYPE,
            content_encoding="",
            max_payload_bytes=1024,
            max_spans=10,
        )

    # Unsupported media type rejected
    with pytest.raises(OTLPUnsupportedMediaError):
        decode_otlp_request(
            body=b"plain text",
            content_type="text/plain",
            content_encoding="",
            max_payload_bytes=1024,
            max_spans=10,
        )

    # Gzip bomb limit enforced
    bomb = gzip.compress(b"A" * 5000)
    with pytest.raises(OTLPPayloadTooLargeError):
        decode_otlp_request(
            body=bomb,
            content_type=PROTOBUF_CONTENT_TYPE,
            content_encoding="gzip",
            max_payload_bytes=512,
            max_spans=10,
        )


def test_resolve_application_rejects_mismatch_and_unknown() -> None:
    pg = _FakePG()
    raw_a, _, _ = generate_api_key("ingest")
    pg.register_key(raw_a, "ingest", pg.app_a)
    auth_a = pg.authenticate_api_key(raw_a)

    # Matching direct key succeeds
    app, src, err = resolve_resource_application(
        pg_repo=pg, collector_trusted=False, direct_auth=auth_a, claimed_app_id="app-a"
    )
    assert app is not None and app.app_key == "app-a" and src == "direct_api_key" and err is None

    # Spoofed app_id rejected
    app, _, err = resolve_resource_application(
        pg_repo=pg, collector_trusted=False, direct_auth=auth_a, claimed_app_id="app-b"
    )
    assert app is None and err == "app_id_mismatch"

    # Trusted collector with unknown app rejected (never defaults to a single tenant)
    app, _, err = resolve_resource_application(
        pg_repo=pg, collector_trusted=True, direct_auth=None, claimed_app_id="nonexistent"
    )
    assert app is None and err == "unknown_app_id"


def test_api_auth_isolation_and_otlp_ingest_contract() -> None:
    pg = _FakePG()
    ch = _FakeCH()
    ing_a, _, _ = generate_api_key("ingest")
    read_a, _, _ = generate_api_key("read")
    read_b, _, _ = generate_api_key("read")
    pg.register_key(ing_a, "ingest", pg.app_a)
    pg.register_key(read_a, "read", pg.app_a)
    pg.register_key(read_b, "read", pg.app_b)

    settings = Settings(tracelens_collector_token="internal-collector-secret")
    app = create_app(settings=settings, pg_repo=pg, ch_repo=ch)

    with TestClient(app) as client:
        req_a = _make_sample_request("app-a")
        body = req_a.SerializeToString()

        # Unauthenticated rejected
        assert (
            client.post(
                "/v1/traces", content=body, headers={"Content-Type": PROTOBUF_CONTENT_TYPE}
            ).status_code
            == 401
        )
        # Wrong scope rejected
        assert (
            client.post(
                "/v1/traces",
                content=body,
                headers={"Content-Type": PROTOBUF_CONTENT_TYPE, "X-API-Key": read_a},
            ).status_code
            == 403
        )
        # Spoofed app_id rejected
        spoof = _make_sample_request("app-b").SerializeToString()
        assert (
            client.post(
                "/v1/traces",
                content=spoof,
                headers={"Content-Type": PROTOBUF_CONTENT_TYPE, "X-API-Key": ing_a},
            ).status_code
            == 403
        )

        # Valid direct ingest returns OTLP protobuf response
        resp = client.post(
            "/v1/traces",
            content=body,
            headers={"Content-Type": PROTOBUF_CONTENT_TYPE, "X-API-Key": ing_a},
        )
        assert resp.status_code == 200
        assert resp.headers["content-type"].startswith(PROTOBUF_CONTENT_TYPE)
        parsed_resp = ExportTraceServiceResponse()
        parsed_resp.ParseFromString(resp.content)
        assert parsed_resp.partial_success.rejected_spans == 0

        # Raw prompt not captured by default, PII flag preserved, eval job enqueued
        assert len(ch.rows) == 1
        assert ch.rows[0].prompt_redacted is None
        assert ch.rows[0].pii_detected is True
        assert "EMAIL" in ch.rows[0].pii_entity_types
        assert len(pg.jobs) == 1

        # Cross-app read isolation
        assert (
            client.get(f"/v1/traces/{'11' * 16}", headers={"X-API-Key": read_a}).status_code == 200
        )
        assert (
            client.get(f"/v1/traces/{'11' * 16}", headers={"X-API-Key": read_b}).status_code == 404
        )
        assert client.get("/v1/traces", headers={"X-API-Key": read_b}).json()["total"] == 0
