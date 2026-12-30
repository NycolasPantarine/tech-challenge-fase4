"""API de scoring com logs estruturados, metricas Prometheus e monitoramento de drift.

Seguranca (ver docs/observabilidade.md):
* nenhuma resposta nem log carrega valores de variaveis; o contrato devolve so contagens;
* erros internos viram `{"error": "internal_error", "request_id": ...}`, sem mensagem de excecao;
* sem autenticacao: foi feita para rodar atras de rede privada (o Compose publica so em 127.0.0.1).
"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import logging
import os
import time
from collections.abc import AsyncIterator
from typing import Any, Literal

import pandas as pd
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response
from prometheus_client import CONTENT_TYPE_LATEST
from pydantic import BaseModel, Field

from credito import config
from credito.contract import Status, validate_batch
from credito.data import load_split
from credito.metrics import Metrics
from credito.modeling import load_model, predict_proba
from credito.monitor import DriftMonitor, MonitorResult
from credito.observability import configure_logging, log_event, new_request_id
from credito.performance import PerformanceResult, measure


class PredictRequest(BaseModel):
    rows: list[dict[str, Any]] = Field(min_length=1, max_length=config.API_MAX_ROWS)


class LabelItem(BaseModel):
    id: int
    default: Literal[0, 1]


class LabelsRequest(BaseModel):
    labels: list[LabelItem] = Field(min_length=1, max_length=config.API_MAX_ROWS)


def _result_payload(result: MonitorResult) -> dict[str, Any]:
    drift = None
    if result.summary is not None:
        s = result.summary
        drift = {
            "n_high": s.n_high,
            "n_moderate": s.n_moderate,
            "n_tests_significant": s.n_test_significant,
            "domain_auc": round(s.domain_auc, 4),
            "score_psi": None if s.score_psi is None else round(s.score_psi, 4),
            "drifted_features": s.drifted_features,
        }
    performance = None
    if result.performance is not None:
        p = result.performance
        performance = {
            "roc_auc": round(p.metrics["roc_auc"], 4),
            "auc_ci95": [round(p.auc_ci_low, 4), round(p.auc_ci_high, 4)],
            "auc_drop": None if result.auc_drop is None else round(result.auc_drop, 4),
        }
    return {
        "n_window_rows": result.n_window_rows,
        "n_labeled_rows": result.n_labeled_rows,
        "drift": drift,
        "performance": performance,
        "alerts": [{"rule": a.rule, "active": a.active, "detail": a.detail} for a in result.alerts],
    }


def create_app(
    model: object,
    threshold: float,
    version: str,
    reference: pd.DataFrame,
    control_performance: PerformanceResult | None,
    eval_interval_seconds: float = 0.0,
    metrics: Metrics | None = None,
    monitor: DriftMonitor | None = None,
) -> FastAPI:
    metrics = metrics or Metrics()
    monitor = monitor or DriftMonitor(reference, model, threshold, control_performance)
    metrics.model_info.labels(version=version).set(1)

    def evaluate_and_publish() -> MonitorResult:
        result = monitor.evaluate()
        metrics.publish(result)
        return result

    async def periodic_evaluation() -> None:
        while True:
            await asyncio.sleep(eval_interval_seconds)
            try:
                await asyncio.to_thread(evaluate_and_publish)
            except Exception as exc:  # o laco nao pode morrer por uma avaliacao ruim
                log_event(logging.ERROR, "evaluation_failed", error_type=type(exc).__name__)

    @contextlib.asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        task = asyncio.create_task(periodic_evaluation()) if eval_interval_seconds > 0 else None
        log_event(logging.INFO, "service_started", model_version=version, threshold=threshold)
        try:
            yield
        finally:
            if task is not None:
                task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await task

    app = FastAPI(title="credito-monitor", version="1.0", lifespan=lifespan)
    app.state.metrics = metrics
    app.state.monitor = monitor

    @app.middleware("http")
    async def observe(request: Request, call_next):  # noqa: ANN001, ANN202
        request_id = new_request_id()
        request.state.request_id = request_id
        started = time.perf_counter()
        length = request.headers.get("content-length", "")
        if length.isdigit() and int(length) > config.API_MAX_BODY_BYTES:
            response: Response = JSONResponse(
                {"error": "payload_too_large", "request_id": request_id}, status_code=413
            )
        else:
            try:
                response = await call_next(request)
            except Exception as exc:
                # So o tipo: a mensagem de uma excecao pode conter valores do lote.
                log_event(
                    logging.ERROR,
                    "unhandled_error",
                    request_id=request_id,
                    error_type=type(exc).__name__,
                )
                response = JSONResponse(
                    {"error": "internal_error", "request_id": request_id}, status_code=500
                )
        elapsed = time.perf_counter() - started
        route = request.scope.get("route")
        endpoint = route.path if route is not None else "unmatched"  # evita cardinalidade aberta
        metrics.requests.labels(endpoint=endpoint, status=str(response.status_code)).inc()
        metrics.latency.labels(endpoint=endpoint).observe(elapsed)
        response.headers["X-Request-ID"] = request_id
        log_event(
            logging.INFO,
            "request_completed",
            request_id=request_id,
            method=request.method,
            endpoint=endpoint,
            status=response.status_code,
            latency_ms=round(elapsed * 1000, 2),
        )
        return response

    @app.exception_handler(RequestValidationError)
    async def validation_error(request: Request, exc: RequestValidationError) -> JSONResponse:
        # O corpo padrao devolve o `input` inteiro; aqui so onde e qual regra falhou.
        errors = [{"loc": [str(p) for p in e["loc"]], "type": e["type"]} for e in exc.errors()]
        return JSONResponse(
            {"error": "invalid_request", "request_id": request.state.request_id, "details": errors},
            status_code=422,
        )

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {"status": "ok", "model_version": version}

    @app.get("/metrics")
    def prometheus_metrics() -> Response:
        return Response(metrics.render(), media_type=CONTENT_TYPE_LATEST)

    @app.post("/predict")
    def predict(body: PredictRequest, request: Request) -> JSONResponse:
        request_id = request.state.request_id
        frame = pd.DataFrame.from_records(body.rows)
        report, passed, quarantined = validate_batch(frame, labeled=False)
        metrics.batches.labels(contract_status=report.status.value).inc()

        if report.status is Status.BLOCKED:
            monitor.observe(frame, None, report.status)
            metrics.rows.labels(outcome="rejected").inc(len(frame))
            log_event(
                logging.WARNING,
                "batch_blocked",
                request_id=request_id,
                n_rows=len(frame),
                n_violations=len(report.violations),
                reasons=report.block_reasons,
            )
            return JSONResponse(
                {
                    "request_id": request_id,
                    "contract_status": report.status.value,
                    "block_reasons": report.block_reasons,
                    # sem `examples`: carregam valores reais do lote
                    "violations": [
                        {"layer": v.layer, "column": v.column, "rule": v.rule, "count": v.count}
                        for v in report.violations
                    ],
                },
                status_code=422,
            )

        scores = predict_proba(model, passed)
        monitor.observe(passed, scores, report.status)
        metrics.rows.labels(outcome="scored").inc(len(passed))
        metrics.rows.labels(outcome="quarantined").inc(len(quarantined))
        for score in scores:
            metrics.score.observe(float(score))
        log_event(
            logging.INFO,
            "batch_scored",
            request_id=request_id,
            n_rows=len(frame),
            n_scored=len(passed),
            n_quarantined=len(quarantined),
            contract_status=report.status.value,
            model_version=version,
        )
        return JSONResponse(
            {
                "request_id": request_id,
                "contract_status": report.status.value,
                "model_version": version,
                "threshold": threshold,
                "n_scored": len(passed),
                "n_quarantined": len(quarantined),
                "quarantined_ids": [int(i) for i in quarantined[config.ID_COL].tolist()]
                if config.ID_COL in quarantined
                else [],
                "predictions": [
                    {
                        "id": int(row_id),
                        "score": round(float(score), 6),
                        "default_predicted": bool(score >= threshold),
                    }
                    for row_id, score in zip(passed[config.ID_COL], scores, strict=True)
                ],
            }
        )

    @app.post("/labels")
    def labels(body: LabelsRequest, request: Request) -> dict[str, Any]:
        series = pd.Series(
            [item.default for item in body.labels], index=[item.id for item in body.labels]
        )
        matched = monitor.observe_labels(series[~series.index.duplicated(keep="last")])
        log_event(
            logging.INFO,
            "labels_received",
            request_id=request.state.request_id,
            n_received=len(body.labels),
            n_matched=matched,
        )
        return {
            "request_id": request.state.request_id,
            "n_received": len(body.labels),
            "n_matched": matched,
        }

    @app.post("/monitor/evaluate")
    def monitor_evaluate(request: Request) -> dict[str, Any]:
        result = evaluate_and_publish()
        return {"request_id": request.state.request_id, **_result_payload(result)}

    return app


def _file_sha256(path: Any, chars: int = 12) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:chars]


def build_app() -> FastAPI:
    """Fabrica usada pelo uvicorn: `uvicorn credito.api:build_app --factory`."""
    configure_logging(os.environ.get(config.ENV_LOG_LEVEL, "INFO"))
    model, meta = load_model()
    version = f"{meta.get('chosen_model', config.MODEL_VERSION_FALLBACK)}-" + _file_sha256(
        config.MODELS_DIR / "modelo_base.joblib"
    )
    reference = load_split(config.REFERENCE_NAME)
    control_data = load_split(config.PRODUCTION_CLEAN_NAME)
    control = measure(
        control_data[config.TARGET_COL].to_numpy(),
        predict_proba(model, control_data),
        meta["threshold"],
    )
    return create_app(
        model,
        meta["threshold"],
        version,
        reference,
        control,
        eval_interval_seconds=float(os.environ.get(config.ENV_EVAL_INTERVAL, "0")),
    )
