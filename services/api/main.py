"""TraceLens FastAPI ingestion and query service (Phase 2)."""

from __future__ import annotations

import logging
import time
from contextlib import asynccontextmanager
from datetime import datetime
from typing import Annotated, Any

from fastapi import Depends, FastAPI, HTTPException, Query, Request, Response, status
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from common.config import Settings, get_settings
from common.cost import calculate_cost, lookup_pricing
from common.logging import configure_logging, log_event
from common.models import (
    AuthContext,
    CostBreakdownResponse,
    EvalTriggerRequest,
    NormalizedSpan,
    PaginatedEvalsResponse,
    PaginatedTracesResponse,
    TraceDetailResponse,
    TriggerReason,
)
from common.normalizer import normalize_genai_attributes
from common.pii import merge_redaction_results, redact_text
from common.sampling import decide_app_sampling
from services.api.auth import (
    get_pg_repo,
    has_scope,
    require_scope,
    resolve_resource_application,
    verify_collector_token,
)
from services.api.metrics import (
    EVAL_JOBS_ENQUEUED,
    INGESTION_ERRORS,
    INGESTION_LATENCY,
    PII_DETECTED,
    SPANS_DROPPED,
    SPANS_PERSISTED,
    SPANS_RECEIVED,
)
from services.api.otlp import (
    OTLPDecodeError,
    OTLPPayloadTooLargeError,
    OTLPUnsupportedMediaError,
    decode_otlp_request,
    encode_otlp_response,
)
from services.api.repositories import ClickHouseRepository, PostgresRepository

logger = logging.getLogger("tracelens.api")


def create_app(
    *,
    settings: Settings | None = None,
    pg_repo: PostgresRepository | None = None,
    ch_repo: ClickHouseRepository | None = None,
) -> FastAPI:
    cfg = settings or get_settings()
    configure_logging(cfg.tracelens_log_level)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        owns_pg = pg_repo is None
        app.state.settings = cfg
        app.state.pg_repo = pg_repo or PostgresRepository(
            dsn=cfg.postgres_dsn,
            pricing_cache_ttl_seconds=cfg.tracelens_pricing_cache_ttl_seconds,
        )
        app.state.ch_repo = ch_repo or ClickHouseRepository(
            host=cfg.clickhouse_host,
            port=cfg.clickhouse_port,
            database=cfg.clickhouse_db,
            user=cfg.clickhouse_user,
            password=cfg.clickhouse_password,
        )
        log_event(logger, logging.INFO, "tracelens_api_started", env=cfg.tracelens_env)
        try:
            yield
        finally:
            if owns_pg:
                app.state.pg_repo.close()
            log_event(logger, logging.INFO, "tracelens_api_stopped")

    app = FastAPI(
        title="TraceLens Ingestion & Query API",
        version="0.2.0",
        lifespan=lifespan,
    )

    @app.get("/health/live")
    def health_live() -> dict[str, str]:
        return {"status": "alive"}

    @app.get("/health/ready")
    def health_ready(request: Request, response: Response) -> dict[str, Any]:
        pg_ok = False
        ch_ok = False
        try:
            pg_ok = request.app.state.pg_repo.ping()
        except Exception as exc:  # noqa: BLE001
            log_event(logger, logging.WARNING, "pg_ready_check_failed", error=str(exc))
        try:
            ch_ok = request.app.state.ch_repo.ping()
        except Exception as exc:  # noqa: BLE001
            log_event(logger, logging.WARNING, "ch_ready_check_failed", error=str(exc))
        ready = pg_ok and ch_ok
        if not ready:
            response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
        return {"status": "ready" if ready else "degraded", "postgres": pg_ok, "clickhouse": ch_ok}

    @app.get("/metrics")
    def metrics() -> Response:
        return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)

    @app.post("/v1/traces")
    async def ingest_traces(request: Request) -> Response:
        start_monotonic = time.monotonic()
        pg: PostgresRepository = request.app.state.pg_repo
        ch: ClickHouseRepository = request.app.state.ch_repo
        app_cfg: Settings = request.app.state.settings

        # 1. Authenticate caller (Collector trust token and/or scoped ingest API key).
        collector_token = request.headers.get("X-Collector-Token")
        collector_trusted = verify_collector_token(
            collector_token, app_cfg.tracelens_collector_token
        )
        raw_api_key = request.headers.get("X-API-Key")
        direct_auth: AuthContext | None = None

        if raw_api_key:
            direct_auth = pg.authenticate_api_key(raw_api_key)
            if direct_auth is None:
                if not collector_trusted:
                    INGESTION_ERRORS.labels(stage="auth", reason="invalid_api_key").inc()
                    raise HTTPException(
                        status_code=status.HTTP_401_UNAUTHORIZED,
                        detail="Invalid or revoked API key",
                    )
            elif not has_scope(direct_auth.scope, "ingest"):
                INGESTION_ERRORS.labels(stage="auth", reason="insufficient_scope").inc()
                raise HTTPException(
                    status_code=status.HTTP_403_FORBIDDEN,
                    detail="API key lacks ingest scope",
                )

        if not collector_trusted and direct_auth is None:
            INGESTION_ERRORS.labels(stage="auth", reason="missing_credentials").inc()
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Missing valid X-API-Key or trusted X-Collector-Token",
            )

        # 2. Decode & strictly validate OTLP payload (protobuf or JSON).
        body = await request.body()
        content_type = request.headers.get("Content-Type", "")
        content_encoding = request.headers.get("Content-Encoding", "")
        try:
            resource_groups, media_type = decode_otlp_request(
                body=body,
                content_type=content_type,
                content_encoding=content_encoding,
                max_payload_bytes=app_cfg.tracelens_max_payload_bytes,
                max_spans=app_cfg.tracelens_max_spans_per_request,
            )
        except OTLPUnsupportedMediaError as exc:
            INGESTION_ERRORS.labels(stage="decode", reason="unsupported_media_type").inc()
            raise HTTPException(
                status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE, detail=str(exc)
            ) from exc
        except OTLPPayloadTooLargeError as exc:
            INGESTION_ERRORS.labels(stage="decode", reason="payload_too_large").inc()
            raise HTTPException(
                status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE, detail=str(exc)
            ) from exc
        except OTLPDecodeError as exc:
            INGESTION_ERRORS.labels(stage="decode", reason="invalid_otlp").inc()
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

        pricing_catalog = pg.get_pricing_catalog()
        accepted_spans: list[NormalizedSpan] = []
        eval_jobs_to_enqueue: list[tuple[str, str, str, str, list[str], int, TriggerReason]] = []
        pii_metric_increments: list[tuple[str, str]] = []
        rejected_count = 0
        rejection_reasons: set[str] = set()
        seen_in_batch: set[tuple[str, str, str]] = set()

        # 3. Process each ResourceSpans independently (prevents cross-app leakage in batches).
        for group in resource_groups:
            claimed_app_id = (
                group.resource_attributes.get("tracelens.app_id")
                or group.resource_attributes.get("tracelens.app.id")
                or group.resource_attributes.get("service.name")
            )
            claimed_app_str = str(claimed_app_id).strip() if claimed_app_id is not None else None

            resolved_app, identity_source, err_reason = resolve_resource_application(
                pg_repo=pg,
                collector_trusted=collector_trusted,
                direct_auth=direct_auth,
                claimed_app_id=claimed_app_str,
            )
            if resolved_app is None or identity_source is None:
                # If a direct single-tenant caller lied about app_id, return HTTP 403 immediately.
                if err_reason == "app_id_mismatch" and not collector_trusted:
                    SPANS_DROPPED.labels(reason=err_reason).inc(len(group.spans))
                    INGESTION_ERRORS.labels(stage="auth", reason=err_reason).inc()
                    raise HTTPException(
                        status_code=status.HTTP_403_FORBIDDEN,
                        detail="Claimed tracelens.app_id does not match authenticated API key",
                    )
                rejected_count += len(group.spans)
                rejection_reasons.add(err_reason or "rejected")
                SPANS_DROPPED.labels(reason=err_reason or "rejected").inc(len(group.spans))
                continue

            capture_allowed = (
                app_cfg.tracelens_capture_raw_content or resolved_app.capture_raw_content
            )
            SPANS_RECEIVED.labels(app_id=resolved_app.app_key).inc(len(group.spans))

            for raw_span in group.spans:
                # Deduplicate identical spans inside a single retry batch.
                dedupe_key = (resolved_app.app_key, raw_span.trace_id, raw_span.span_id)
                if dedupe_key in seen_in_batch:
                    SPANS_DROPPED.labels(reason="duplicate_in_batch").inc()
                    continue
                seen_in_batch.add(dedupe_key)

                norm = normalize_genai_attributes(
                    group.resource_attributes,
                    raw_span.attributes,
                    event_prompts=raw_span.event_prompts,
                    event_completions=raw_span.event_completions,
                    max_extra_attributes=app_cfg.tracelens_max_extra_attributes,
                    max_value_len=app_cfg.tracelens_max_attribute_value_len,
                )

                # Pre-persistence PII scanning & redaction (runs even when raw capture is OFF).
                prompt_res = redact_text(norm.prompt_raw or "")
                completion_res = redact_text(norm.completion_raw or "")
                status_res = redact_text(raw_span.status_message)
                attr_results = []
                safe_extra_attrs: dict[str, str] = {}
                for k, v in norm.extra_attributes.items():
                    v_res = redact_text(v)
                    attr_results.append(v_res)
                    safe_extra_attrs[k] = v_res.redacted_text

                pii_detected, pii_entities, pii_score = merge_redaction_results(
                    prompt_res, completion_res, status_res, *attr_results
                )
                for entity in pii_entities:
                    pii_metric_increments.append((resolved_app.app_key, entity))

                # Token-based cost calculation (unknown pricing explicitly marked 'unknown').
                pricing = lookup_pricing(pricing_catalog, norm.provider_name, norm.request_model)
                cost = calculate_cost(
                    input_tokens=norm.input_tokens,
                    output_tokens=norm.output_tokens,
                    pricing=pricing,
                )

                # Application-level PII-aware & deterministic eval sampling.
                decision = decide_app_sampling(
                    app_id=resolved_app.app_key,
                    trace_id=raw_span.trace_id,
                    status_code=raw_span.status_code,
                    pii_detected=pii_detected,
                    eval_sample_rate=resolved_app.eval_sample_rate,
                )
                if not decision.persist:
                    SPANS_DROPPED.labels(reason="app_sampling").inc()
                    continue

                # Persist prompt/completion ONLY when opt-in enabled AND already redacted.
                prompt_to_store = (
                    prompt_res.redacted_text
                    if (capture_allowed and norm.prompt_raw is not None)
                    else None
                )
                completion_to_store = (
                    completion_res.redacted_text
                    if (capture_allowed and norm.completion_raw is not None)
                    else None
                )

                accepted_spans.append(
                    NormalizedSpan(
                        trace_id=raw_span.trace_id,
                        span_id=raw_span.span_id,
                        parent_span_id=raw_span.parent_span_id,
                        app_id=resolved_app.app_key,
                        user_id=norm.user_id,
                        environment=norm.environment,
                        identity_source=identity_source,
                        scope_name=raw_span.scope_name,
                        scope_version=raw_span.scope_version,
                        span_name=raw_span.span_name,
                        span_kind=raw_span.span_kind,
                        status_code=raw_span.status_code,
                        status_message=status_res.redacted_text,
                        start_time=raw_span.start_time,
                        end_time=raw_span.end_time,
                        duration_ms=raw_span.duration_ms,
                        gen_ai_provider_name=norm.provider_name,
                        gen_ai_operation_name=norm.operation_name,
                        gen_ai_request_model=norm.request_model,
                        gen_ai_response_model=norm.response_model,
                        gen_ai_input_tokens=norm.input_tokens,
                        gen_ai_output_tokens=norm.output_tokens,
                        gen_ai_total_tokens=norm.total_tokens,
                        gen_ai_finish_reason=norm.finish_reason,
                        cost_status=cost.cost_status,
                        input_cost_usd=cost.input_cost_usd,
                        output_cost_usd=cost.output_cost_usd,
                        total_cost_usd=cost.total_cost_usd,
                        pricing_version=cost.pricing_version,
                        collector_tail_policy=norm.collector_tail_policy,
                        app_sampling_reason=decision.app_sampling_reason,
                        content_captured=bool(
                            capture_allowed and (norm.prompt_raw or norm.completion_raw)
                        ),
                        prompt_redacted=prompt_to_store,
                        completion_redacted=completion_to_store,
                        pii_detected=pii_detected,
                        pii_entity_types=pii_entities,
                        pii_score=pii_score,
                        attributes=safe_extra_attrs,
                        attributes_truncated=norm.attributes_truncated,
                    )
                )

                if decision.enqueue_eval and decision.trigger_reason is not None:
                    eval_jobs_to_enqueue.append(
                        (
                            resolved_app.app_key,
                            norm.user_id,
                            raw_span.trace_id,
                            raw_span.span_id,
                            decision.frameworks,
                            decision.priority,
                            decision.trigger_reason,
                        )
                    )

        # 4. Persist accepted spans to ClickHouse first (fail request with 503 if CH fails).
        if accepted_spans:
            try:
                ch.insert_spans(accepted_spans)
            except Exception as exc:  # noqa: BLE001
                INGESTION_ERRORS.labels(stage="clickhouse", reason="write_failed").inc()
                log_event(logger, logging.ERROR, "clickhouse_insert_failed", error=str(exc))
                raise HTTPException(
                    status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                    detail="Failed to persist spans to ClickHouse",
                ) from exc

            for span in accepted_spans:
                SPANS_PERSISTED.labels(app_id=span.app_id, status_code=span.status_code).inc()
            for app_key, entity in pii_metric_increments:
                PII_DETECTED.labels(app_id=app_key, entity_type=entity).inc()

        # 5. Enqueue eligible eval jobs into PostgreSQL (retry-safe ON CONFLICT DO NOTHING).
        enqueued_jobs: list[tuple[str, TriggerReason]] = []
        if eval_jobs_to_enqueue:
            try:
                enqueued_jobs = pg.enqueue_eval_jobs(eval_jobs_to_enqueue)
            except Exception as exc:  # noqa: BLE001
                # Spans are already durably in ClickHouse; surface 503 so Collector retries safely
                # (eval_jobs deduplicates on retry).
                INGESTION_ERRORS.labels(stage="postgres", reason="enqueue_failed").inc()
                log_event(logger, logging.ERROR, "eval_jobs_enqueue_failed", error=str(exc))
                raise HTTPException(
                    status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                    detail="Spans persisted but evaluation job enqueue failed; retry safely",
                ) from exc

            for app_key, trigger_reason in enqueued_jobs:
                EVAL_JOBS_ENQUEUED.labels(app_id=app_key, trigger_reason=trigger_reason).inc()

        INGESTION_LATENCY.observe(time.monotonic() - start_monotonic)
        log_event(
            logger,
            logging.INFO,
            "otlp_batch_processed",
            accepted=len(accepted_spans),
            rejected=rejected_count,
            eval_jobs_enqueued=len(enqueued_jobs),
            encoding=media_type,
        )

        err_msg = (
            f"Rejected spans reasons: {', '.join(sorted(rejection_reasons))}"
            if rejected_count > 0
            else ""
        )
        payload, resp_media = encode_otlp_response(
            response_media_type=media_type,
            rejected_spans=rejected_count,
            error_message=err_msg,
        )
        return Response(content=payload, media_type=resp_media, status_code=status.HTTP_200_OK)

    @app.get("/v1/traces", response_model=PaginatedTracesResponse)
    def list_traces(
        request: Request,
        auth: Annotated[AuthContext, Depends(require_scope("read"))],
        user_id: str | None = Query(default=None),
        provider: str | None = Query(default=None),
        model: str | None = Query(default=None),
        status_code: str | None = Query(default=None, alias="status"),
        trace_id: str | None = Query(default=None),
        start_time: Annotated[datetime | None, Query()] = None,
        end_time: Annotated[datetime | None, Query()] = None,
        limit: int = Query(default=50, ge=1, le=200),
        offset: int = Query(default=0, ge=0),
    ) -> PaginatedTracesResponse:
        effective_user = auth.scoped_external_user_id or user_id
        if auth.scoped_external_user_id and user_id and user_id != auth.scoped_external_user_id:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="API key is scoped to a different user_id",
            )
        ch: ClickHouseRepository = request.app.state.ch_repo
        items, total = ch.query_traces(
            app_id=auth.app.app_key,
            user_id=effective_user,
            provider=provider,
            model=model,
            status_code=status_code,
            trace_id=trace_id,
            start_time=start_time,
            end_time=end_time,
            limit=limit,
            offset=offset,
        )
        return PaginatedTracesResponse(items=items, total=total, limit=limit, offset=offset)

    @app.get("/v1/traces/{trace_id}", response_model=TraceDetailResponse)
    def get_trace(
        trace_id: str,
        request: Request,
        auth: Annotated[AuthContext, Depends(require_scope("read"))],
    ) -> TraceDetailResponse:
        ch: ClickHouseRepository = request.app.state.ch_repo
        spans, eval_spans = ch.get_trace_detail(
            app_id=auth.app.app_key,
            trace_id=trace_id,
            user_id=auth.scoped_external_user_id,
        )
        if not spans:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Trace not found for authenticated application",
            )
        return TraceDetailResponse(
            trace_id=trace_id,
            app_id=auth.app.app_key,
            spans=spans,
            eval_spans=eval_spans,
        )

    @app.get("/v1/costs", response_model=CostBreakdownResponse)
    def get_costs(
        request: Request,
        auth: Annotated[AuthContext, Depends(require_scope("read"))],
        user_id: str | None = Query(default=None),
        provider: str | None = Query(default=None),
        model: str | None = Query(default=None),
        start_time: Annotated[datetime | None, Query()] = None,
        end_time: Annotated[datetime | None, Query()] = None,
    ) -> CostBreakdownResponse:
        effective_user = auth.scoped_external_user_id or user_id
        if auth.scoped_external_user_id and user_id and user_id != auth.scoped_external_user_id:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="API key is scoped to a different user_id",
            )
        ch: ClickHouseRepository = request.app.state.ch_repo
        summary = ch.query_costs(
            app_id=auth.app.app_key,
            user_id=effective_user,
            provider=provider,
            model=model,
            start_time=start_time,
            end_time=end_time,
        )
        return CostBreakdownResponse(**summary)

    @app.get("/v1/apps")
    def list_apps(
        auth: Annotated[AuthContext, Depends(require_scope("read"))],
        pg: Annotated[PostgresRepository, Depends(get_pg_repo)],
    ) -> dict[str, Any]:
        # Strict isolation: non-admin keys see ONLY their own application.
        if auth.scope == "admin":
            apps = pg.list_applications(only_app_key=None)
        else:
            apps = pg.list_applications(only_app_key=auth.app.app_key)
        return {"items": [a.model_dump() for a in apps]}

    @app.get("/v1/evals", response_model=PaginatedEvalsResponse)
    def list_evals(
        request: Request,
        auth: Annotated[AuthContext, Depends(require_scope("read"))],
        user_id: str | None = Query(default=None),
        framework: str | None = Query(default=None),
        metric_name: str | None = Query(default=None),
        eval_status: str | None = Query(default=None),
        trace_id: str | None = Query(default=None),
        start_time: Annotated[datetime | None, Query()] = None,
        end_time: Annotated[datetime | None, Query()] = None,
        limit: int = Query(default=50, ge=1, le=200),
        offset: int = Query(default=0, ge=0),
    ) -> PaginatedEvalsResponse:
        effective_user = auth.scoped_external_user_id or user_id
        if auth.scoped_external_user_id and user_id and user_id != auth.scoped_external_user_id:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="API key is scoped to a different user_id",
            )
        ch: ClickHouseRepository = request.app.state.ch_repo
        items, total = ch.query_evals(
            app_id=auth.app.app_key,
            user_id=effective_user,
            framework=framework,
            metric_name=metric_name,
            eval_status=eval_status,
            trace_id=trace_id,
            start_time=start_time,
            end_time=end_time,
            limit=limit,
            offset=offset,
        )
        return PaginatedEvalsResponse(items=items, total=total, limit=limit, offset=offset)

    @app.get("/v1/evals/{trace_id}")
    def get_evals_for_trace(
        trace_id: str,
        request: Request,
        auth: Annotated[AuthContext, Depends(require_scope("read"))],
    ) -> dict[str, Any]:
        ch: ClickHouseRepository = request.app.state.ch_repo
        items, _ = ch.query_evals(
            app_id=auth.app.app_key,
            user_id=auth.scoped_external_user_id,
            trace_id=trace_id,
            limit=200,
            offset=0,
        )
        if not items:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="No evaluations found for trace under authenticated application",
            )
        return {"trace_id": trace_id, "app_id": auth.app.app_key, "eval_spans": items}

    @app.post("/v1/evals/trigger")
    def trigger_eval(
        payload: EvalTriggerRequest,
        request: Request,
        auth: Annotated[AuthContext, Depends(require_scope("admin"))],
        pg: Annotated[PostgresRepository, Depends(get_pg_repo)],
    ) -> dict[str, Any]:
        allowed_frameworks = {"offline_rubric", "custom_pii", "deepeval", "ragas"}
        frameworks = [f for f in payload.frameworks if f in allowed_frameworks]
        if not frameworks:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="No valid evaluation frameworks requested",
            )

        ch: ClickHouseRepository = request.app.state.ch_repo
        spans, _ = ch.get_trace_detail(app_id=auth.app.app_key, trace_id=payload.trace_id)
        if not spans:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Trace not found for authenticated application",
            )
        target_spans = (
            [s for s in spans if s["span_id"] == payload.span_id] if payload.span_id else spans
        )
        if not target_spans:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Target span not found in trace for authenticated application",
            )

        job_ids: list[str] = []
        if payload.requeue:
            for sp in target_spans:
                jid = pg.requeue_manual_eval_job(
                    app_id=auth.app.app_key,
                    user_id=sp["user_id"],
                    trace_id=sp["trace_id"],
                    span_id=sp["span_id"],
                    frameworks=frameworks,
                )
                job_ids.append(jid)
                EVAL_JOBS_ENQUEUED.labels(app_id=auth.app.app_key, trigger_reason="manual").inc()
            return {"app_id": auth.app.app_key, "requeued": len(job_ids), "job_ids": job_ids}

        jobs = [
            (
                auth.app.app_key,
                sp["user_id"],
                sp["trace_id"],
                sp["span_id"],
                frameworks,
                3,
                "manual",
            )
            for sp in target_spans
        ]
        newly = pg.enqueue_eval_jobs(jobs)
        for app_key, trigger_reason in newly:
            EVAL_JOBS_ENQUEUED.labels(app_id=app_key, trigger_reason=trigger_reason).inc()
        return {
            "app_id": auth.app.app_key,
            "requested": len(jobs),
            "enqueued": len(newly),
        }

    @app.get("/v1/drift")
    def get_current_drift(
        auth: Annotated[AuthContext, Depends(require_scope("read"))],
        pg: Annotated[PostgresRepository, Depends(get_pg_repo)],
    ) -> dict[str, Any]:
        return {
            "app_id": auth.app.app_key,
            "items": pg.query_latest_drift(app_id=auth.app.app_key),
        }

    @app.get("/v1/drift/history")
    def get_drift_history(
        auth: Annotated[AuthContext, Depends(require_scope("read"))],
        pg: Annotated[PostgresRepository, Depends(get_pg_repo)],
        category: str | None = Query(default=None),
        metric_name: str | None = Query(default=None),
        drift_status: str | None = Query(default=None, alias="status"),
        start_time: Annotated[datetime | None, Query()] = None,
        end_time: Annotated[datetime | None, Query()] = None,
        limit: int = Query(default=50, ge=1, le=200),
        offset: int = Query(default=0, ge=0),
    ) -> dict[str, Any]:
        items, total = pg.query_drift_history(
            app_id=auth.app.app_key,
            category=category,
            metric_name=metric_name,
            status=drift_status,
            start_time=start_time,
            end_time=end_time,
            limit=limit,
            offset=offset,
        )
        return {
            "app_id": auth.app.app_key,
            "items": items,
            "total": total,
            "limit": limit,
            "offset": offset,
        }

    @app.get("/v1/drift/baselines")
    def get_drift_baselines(
        auth: Annotated[AuthContext, Depends(require_scope("read"))],
        pg: Annotated[PostgresRepository, Depends(get_pg_repo)],
    ) -> dict[str, Any]:
        return {
            "app_id": auth.app.app_key,
            "items": pg.query_drift_baselines(app_id=auth.app.app_key),
        }

    @app.get("/v1/alerts")
    def list_alerts(
        auth: Annotated[AuthContext, Depends(require_scope("read"))],
        pg: Annotated[PostgresRepository, Depends(get_pg_repo)],
        severity: str | None = Query(default=None),
        limit: int = Query(default=50, ge=1, le=200),
        offset: int = Query(default=0, ge=0),
    ) -> dict[str, Any]:
        items, total = pg.query_alerts(
            app_id=auth.app.app_key,
            severity=severity,
            limit=limit,
            offset=offset,
        )
        return {
            "app_id": auth.app.app_key,
            "items": items,
            "total": total,
            "limit": limit,
            "offset": offset,
        }

    return app


app = create_app()
