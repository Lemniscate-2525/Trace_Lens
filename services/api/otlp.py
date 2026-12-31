"""Strict OTLP/HTTP trace request parser and response serializer.

Supports:
  - `application/x-protobuf` (canonical protobuf wire format)
  - `application/json` (official OTLP Protobuf-JSON mapping via `google.protobuf.json_format`)
  - Optional `Content-Encoding: gzip` with bounded decompression (gzip-bomb defense).
"""

from __future__ import annotations

import gzip
import io
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

from google.protobuf.json_format import MessageToJson, Parse, ParseError
from google.protobuf.message import DecodeError
from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import (
    ExportTracePartialSuccess,
    ExportTraceServiceRequest,
    ExportTraceServiceResponse,
)
from opentelemetry.proto.common.v1.common_pb2 import AnyValue, KeyValue
from opentelemetry.proto.trace.v1.trace_pb2 import Span, Status

from common.models import StatusCode

PROTOBUF_CONTENT_TYPE = "application/x-protobuf"
JSON_CONTENT_TYPE = "application/json"

_SPAN_KIND_MAP: dict[int, str] = {
    Span.SPAN_KIND_UNSPECIFIED: "UNSPECIFIED",
    Span.SPAN_KIND_INTERNAL: "INTERNAL",
    Span.SPAN_KIND_SERVER: "SERVER",
    Span.SPAN_KIND_CLIENT: "CLIENT",
    Span.SPAN_KIND_PRODUCER: "PRODUCER",
    Span.SPAN_KIND_CONSUMER: "CONSUMER",
}

_STATUS_CODE_MAP: dict[int, StatusCode] = {
    Status.STATUS_CODE_UNSET: "UNSET",
    Status.STATUS_CODE_OK: "OK",
    Status.STATUS_CODE_ERROR: "ERROR",
}

_PROMPT_EVENT_NAMES = frozenset(
    {"gen_ai.content.prompt", "gen_ai.user.message", "gen_ai.system.message"}
)
_COMPLETION_EVENT_NAMES = frozenset(
    {"gen_ai.content.completion", "gen_ai.choice", "gen_ai.assistant.message"}
)


class OTLPDecodeError(ValueError):
    """Raised when an incoming OTLP request body cannot be decoded or validated."""


class OTLPUnsupportedMediaError(ValueError):
    """Raised when Content-Type is not OTLP protobuf or JSON."""


class OTLPPayloadTooLargeError(ValueError):
    """Raised when raw or decompressed body exceeds configured byte limits."""


@dataclass
class ParsedSpan:
    trace_id: str
    span_id: str
    parent_span_id: str
    scope_name: str
    scope_version: str
    span_name: str
    span_kind: str
    status_code: StatusCode
    status_message: str
    start_time: datetime
    end_time: datetime
    duration_ms: float
    attributes: dict[str, Any] = field(default_factory=dict)
    event_prompts: list[str] = field(default_factory=list)
    event_completions: list[str] = field(default_factory=list)


@dataclass
class ParsedResourceSpans:
    resource_attributes: dict[str, Any]
    spans: list[ParsedSpan]


def _decode_any_value(value: AnyValue) -> Any:
    which = value.WhichOneof("value")
    if which == "string_value":
        return value.string_value
    if which == "bool_value":
        return value.bool_value
    if which == "int_value":
        return int(value.int_value)
    if which == "double_value":
        return float(value.double_value)
    if which == "array_value":
        return [_decode_any_value(v) for v in value.array_value.values]
    if which == "kvlist_value":
        return {kv.key: _decode_any_value(kv.value) for kv in value.kvlist_value.values}
    if which == "bytes_value":
        return value.bytes_value.hex()
    return None


def _kv_to_dict(kvs: list[KeyValue] | Any) -> dict[str, Any]:
    return {kv.key: _decode_any_value(kv.value) for kv in kvs}


def _ns_to_datetime(ns: int) -> datetime:
    if ns <= 0:
        return datetime.now(UTC)
    seconds, rem_ns = divmod(ns, 1_000_000_000)
    microseconds = rem_ns // 1_000
    return datetime.fromtimestamp(seconds, tz=UTC).replace(microsecond=microseconds)


def _decompress_if_gzip(body: bytes, content_encoding: str, max_bytes: int) -> bytes:
    enc = content_encoding.strip().lower()
    if not enc or enc == "identity":
        return body
    if enc != "gzip":
        raise OTLPDecodeError(f"Unsupported Content-Encoding: {enc}")
    # Bounded read prevents gzip bombs from exhausting container memory.
    with gzip.GzipFile(fileobj=io.BytesIO(body)) as gz:
        data = gz.read(max_bytes + 1)
    if len(data) > max_bytes:
        raise OTLPPayloadTooLargeError("Decompressed OTLP payload exceeds limit")
    return data


def _extract_event_content(attrs: dict[str, Any], event_kind: str) -> str | None:
    if event_kind == "prompt":
        for key in ("gen_ai.prompt", "content", "message"):
            if key in attrs and attrs[key] not in (None, ""):
                return str(attrs[key])
    else:
        for key in ("gen_ai.completion", "message", "content"):
            if key in attrs and attrs[key] not in (None, ""):
                return str(attrs[key])
    return None


def decode_otlp_request(
    *,
    body: bytes,
    content_type: str,
    content_encoding: str,
    max_payload_bytes: int,
    max_spans: int,
) -> tuple[list[ParsedResourceSpans], str]:
    """Decode and strictly validate an OTLP/HTTP ExportTraceServiceRequest.

    Returns `(resource_spans_list, response_media_type)`.
    """
    if len(body) > max_payload_bytes:
        raise OTLPPayloadTooLargeError("Request payload exceeds maximum allowed size")

    media_type = content_type.split(";", 1)[0].strip().lower()
    if media_type not in (PROTOBUF_CONTENT_TYPE, JSON_CONTENT_TYPE):
        raise OTLPUnsupportedMediaError(
            f"Unsupported Content-Type '{media_type}'. "
            f"Expected '{PROTOBUF_CONTENT_TYPE}' or '{JSON_CONTENT_TYPE}'."
        )

    raw = _decompress_if_gzip(body, content_encoding, max_payload_bytes)
    if not raw:
        raise OTLPDecodeError("Empty OTLP request body")

    request = ExportTraceServiceRequest()
    try:
        if media_type == PROTOBUF_CONTENT_TYPE:
            request.ParseFromString(raw)
        else:
            # Strict official OTLP protobuf-JSON parsing rejects arbitrary JSON.
            Parse(raw.decode("utf-8"), request, ignore_unknown_fields=False)
    except (DecodeError, ParseError, UnicodeDecodeError, ValueError) as exc:
        raise OTLPDecodeError(f"Invalid OTLP trace payload: {exc}") from exc

    parsed_groups: list[ParsedResourceSpans] = []
    total_spans = 0

    for resource_spans in request.resource_spans:
        res_attrs = _kv_to_dict(resource_spans.resource.attributes)
        spans_out: list[ParsedSpan] = []

        for scope_spans in resource_spans.scope_spans:
            scope_name = scope_spans.scope.name or ""
            scope_version = scope_spans.scope.version or ""

            for span in scope_spans.spans:
                total_spans += 1
                if total_spans > max_spans:
                    raise OTLPPayloadTooLargeError(
                        f"Request exceeds maximum span count ({max_spans})"
                    )

                trace_id = span.trace_id.hex()
                span_id = span.span_id.hex()
                if not trace_id or len(trace_id) != 32 or trace_id == "0" * 32:
                    raise OTLPDecodeError("Span has missing or invalid trace_id")
                if not span_id or len(span_id) != 16 or span_id == "0" * 16:
                    raise OTLPDecodeError("Span has missing or invalid span_id")

                parent_span_id = span.parent_span_id.hex() if span.parent_span_id else ""
                if parent_span_id == "0" * 16:
                    parent_span_id = ""

                start_ns = int(span.start_time_unix_nano)
                end_ns = int(span.end_time_unix_nano)
                if end_ns < start_ns:
                    end_ns = start_ns
                duration_ms = (end_ns - start_ns) / 1_000_000.0

                event_prompts: list[str] = []
                event_completions: list[str] = []
                for event in span.events:
                    ev_attrs = _kv_to_dict(event.attributes)
                    if event.name in _PROMPT_EVENT_NAMES:
                        text = _extract_event_content(ev_attrs, "prompt")
                        if text:
                            event_prompts.append(text)
                    elif event.name in _COMPLETION_EVENT_NAMES:
                        text = _extract_event_content(ev_attrs, "completion")
                        if text:
                            event_completions.append(text)

                spans_out.append(
                    ParsedSpan(
                        trace_id=trace_id,
                        span_id=span_id,
                        parent_span_id=parent_span_id,
                        scope_name=scope_name,
                        scope_version=scope_version,
                        span_name=span.name or "unnamed_span",
                        span_kind=_SPAN_KIND_MAP.get(span.kind, "UNSPECIFIED"),
                        status_code=_STATUS_CODE_MAP.get(span.status.code, "UNSET"),
                        status_message=span.status.message or "",
                        start_time=_ns_to_datetime(start_ns),
                        end_time=_ns_to_datetime(end_ns),
                        duration_ms=round(duration_ms, 4),
                        attributes=_kv_to_dict(span.attributes),
                        event_prompts=event_prompts,
                        event_completions=event_completions,
                    )
                )

        if spans_out:
            parsed_groups.append(
                ParsedResourceSpans(resource_attributes=res_attrs, spans=spans_out)
            )

    return parsed_groups, media_type


def encode_otlp_response(
    *,
    response_media_type: str,
    rejected_spans: int = 0,
    error_message: str = "",
) -> tuple[bytes, str]:
    """Serialize an OTLP-compliant ExportTraceServiceResponse."""
    response = ExportTraceServiceResponse()
    if rejected_spans > 0 or error_message:
        response.partial_success.CopyFrom(
            ExportTracePartialSuccess(
                rejected_spans=rejected_spans,
                error_message=error_message[:512],
            )
        )
    if response_media_type == JSON_CONTENT_TYPE:
        return MessageToJson(response, preserving_proto_field_name=False).encode(
            "utf-8"
        ), JSON_CONTENT_TYPE
    return response.SerializeToString(), PROTOBUF_CONTENT_TYPE
