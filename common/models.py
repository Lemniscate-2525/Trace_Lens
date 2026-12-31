"""Canonical Pydantic models shared across TraceLens ingestion and query layers."""

from __future__ import annotations

from datetime import datetime
from decimal import Decimal
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

IdentitySource = Literal["direct_api_key", "collector_resource", "collector_forwarded_key"]
ApiScope = Literal["ingest", "read", "admin"]
CostStatus = Literal["known", "unknown"]
StatusCode = Literal["UNSET", "OK", "ERROR"]
AppSamplingReason = Literal["pii_force", "error_force", "eval_sample", "none"]
TriggerReason = Literal["pii_force", "error_force", "eval_sample", "manual"]


class RedactionResult(BaseModel):
    """Output of deterministic PII scanning and masking."""

    redacted_text: str
    pii_detected: bool
    entity_types: list[str] = Field(default_factory=list)
    entity_counts: dict[str, int] = Field(default_factory=dict)
    pii_score: float = Field(default=0.0, ge=0.0, le=1.0)


class PricingEntry(BaseModel):
    """Versioned token pricing entry loaded from PostgreSQL `model_pricing`."""

    model_config = ConfigDict(frozen=True)

    provider: str
    model: str
    input_per_1m_usd: Decimal
    output_per_1m_usd: Decimal
    version: str


class CostResult(BaseModel):
    """Token-based cost calculation result (explicitly marks unknown pricing)."""

    cost_status: CostStatus
    input_cost_usd: float | None = None
    output_cost_usd: float | None = None
    total_cost_usd: float | None = None
    pricing_version: str = "unknown"


class ApplicationRecord(BaseModel):
    """Active registered application metadata from PostgreSQL."""

    id: str
    app_key: str
    name: str
    description: str = ""
    capture_raw_content: bool = False
    eval_sample_rate: float = Field(default=0.2, ge=0.0, le=1.0)
    pii_threshold: float = Field(default=0.0, ge=0.0, le=1.0)
    is_active: bool = True


class AuthContext(BaseModel):
    """Authenticated caller identity resolved strictly from hashed API keys."""

    key_id: str
    key_prefix: str
    scope: ApiScope
    app: ApplicationRecord
    scoped_external_user_id: str | None = None


class SamplingDecision(BaseModel):
    """Application-level sampling decision executed after PII inspection."""

    persist: bool = True
    enqueue_eval: bool = False
    app_sampling_reason: AppSamplingReason = "none"
    trigger_reason: TriggerReason | None = None
    priority: int = 5
    frameworks: list[str] = Field(default_factory=list)


class NormalizedSpan(BaseModel):
    """Canonical TraceLens span ready for ClickHouse persistence."""

    trace_id: str
    span_id: str
    parent_span_id: str = ""

    app_id: str
    user_id: str = "anonymous"
    environment: str = "development"
    identity_source: IdentitySource = "direct_api_key"

    scope_name: str = ""
    scope_version: str = ""
    span_name: str
    span_kind: str = "CLIENT"
    status_code: StatusCode = "UNSET"
    status_message: str = ""

    start_time: datetime
    end_time: datetime
    duration_ms: float

    gen_ai_provider_name: str = "unknown"
    gen_ai_operation_name: str = "chat"
    gen_ai_request_model: str = "unknown"
    gen_ai_response_model: str = "unknown"
    gen_ai_input_tokens: int = 0
    gen_ai_output_tokens: int = 0
    gen_ai_total_tokens: int = 0
    gen_ai_finish_reason: str = ""

    cost_status: CostStatus = "unknown"
    input_cost_usd: float | None = None
    output_cost_usd: float | None = None
    total_cost_usd: float | None = None
    pricing_version: str = "unknown"

    collector_tail_policy: str = "unspecified"
    app_sampling_reason: AppSamplingReason = "none"

    content_captured: bool = False
    prompt_redacted: str | None = None
    completion_redacted: str | None = None
    pii_detected: bool = False
    pii_entity_types: list[str] = Field(default_factory=list)
    pii_score: float = 0.0

    attributes: dict[str, str] = Field(default_factory=dict)
    attributes_truncated: bool = False


class PaginatedTracesResponse(BaseModel):
    """Paginated response returned by GET /v1/traces."""

    items: list[dict]
    total: int
    limit: int
    offset: int


class TraceDetailResponse(BaseModel):
    """Trace tree and linked evaluation child spans returned by GET /v1/traces/{trace_id}."""

    trace_id: str
    app_id: str
    spans: list[dict]
    eval_spans: list[dict] = Field(default_factory=list)


class CostBreakdownResponse(BaseModel):
    """Per-app, per-user, per-model cost attribution summary."""

    app_id: str
    total_known_cost_usd: float
    unknown_cost_span_count: int
    total_spans: int
    total_input_tokens: int
    total_output_tokens: int
    groups: list[dict]


class PaginatedEvalsResponse(BaseModel):
    """Paginated response returned by GET /v1/evals."""

    items: list[dict]
    total: int
    limit: int
    offset: int


class EvalTriggerRequest(BaseModel):
    """Request body for POST /v1/evals/trigger."""

    trace_id: str = Field(min_length=16, max_length=64)
    span_id: str | None = Field(default=None, max_length=64)
    frameworks: list[str] = Field(default_factory=lambda: ["offline_rubric", "custom_pii"])
    requeue: bool = False
