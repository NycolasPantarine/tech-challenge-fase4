"""API de scoring: contrato, metricas, logs sem dados pessoais e erros opacos (modelo falso)."""

from __future__ import annotations

import io
import time

import numpy as np
import pytest
from fastapi.testclient import TestClient

from credito import config
from credito.api import create_app
from credito.observability import configure_logging

SENTINEL_ID = 987_654_000  # valores que nunca podem aparecer em log
SENTINEL_LIMIT = 777_000


@pytest.fixture
def log_stream() -> io.StringIO:
    buffer = io.StringIO()
    configure_logging("INFO", buffer)
    return buffer


@pytest.fixture
def make_client(clean_frame_factory, stub_model, log_stream):
    reference = clean_frame_factory(4000, 0)

    def make(model=None, eval_interval=0.0) -> TestClient:
        app = create_app(
            model or stub_model,
            0.5,
            "teste-v1",
            reference,
            None,
            eval_interval_seconds=eval_interval,
        )
        return TestClient(app)

    return make


@pytest.fixture
def client(make_client) -> TestClient:
    return make_client()


@pytest.fixture
def rows(clean_frame_factory):
    """Lote de ingestao (sem `default`) com ID e LIMIT_BAL distintivos para rastrear vazamento."""

    def build(n: int = 200, seed: int = 1) -> list[dict]:
        frame = clean_frame_factory(n, seed).drop(columns=[config.TARGET_COL])
        frame[config.ID_COL] = SENTINEL_ID + frame.index
        frame["LIMIT_BAL"] = SENTINEL_LIMIT
        return frame.to_dict("records")

    return build


def _metric(client: TestClient, name: str, **labels: str) -> float | None:
    return client.app.state.metrics.registry.get_sample_value(name, labels)


def test_health_and_metrics_endpoints(client):
    health = client.get("/health").json()
    assert health == {"status": "ok", "model_version": "teste-v1"}
    response = client.get("/metrics")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/plain")
    assert 'credito_model_info{version="teste-v1"} 1.0' in response.text


def test_valid_batch_is_scored(client, rows):
    batch = rows(200)
    response = client.post("/predict", json={"rows": batch})
    assert response.status_code == 200
    body = response.json()
    assert body["contract_status"] == "PASSED"
    assert body["n_scored"] == 200 and body["n_quarantined"] == 0
    assert body["model_version"] == "teste-v1"
    for pred in body["predictions"]:
        assert 0.0 <= pred["score"] <= 1.0
        assert pred["default_predicted"] == (pred["score"] >= body["threshold"])
    assert [p["id"] for p in body["predictions"]] == [r[config.ID_COL] for r in batch]
    assert _metric(client, "credito_rows_total", outcome="scored") == 200.0
    assert _metric(client, "credito_contract_batches_total", contract_status="PASSED") == 1.0
    assert _metric(client, "credito_score_count") == 200.0


def test_request_id_header_matches_body(client, rows):
    response = client.post("/predict", json={"rows": rows(150)})
    assert response.headers["X-Request-ID"] == response.json()["request_id"]


def test_structurally_invalid_batch_is_blocked_and_leaks_nothing(client, rows, log_stream):
    batch = rows(150)
    for row in batch:
        del row["AGE"]  # coluna obrigatoria ausente
    response = client.post("/predict", json={"rows": batch})
    assert response.status_code == 422
    body = response.json()
    assert body["contract_status"] == "BLOCKED"
    assert body["block_reasons"]
    assert all(set(v) == {"layer", "column", "rule", "count"} for v in body["violations"])
    for sentinel in (str(SENTINEL_ID), str(SENTINEL_LIMIT)):
        assert sentinel not in response.text
        assert sentinel not in log_stream.getvalue()
    assert _metric(client, "credito_contract_batches_total", contract_status="BLOCKED") == 1.0
    assert _metric(client, "credito_rows_total", outcome="rejected") == 150.0
    assert _metric(client, "credito_rows_total", outcome="scored") == 0.0


def test_blocked_batch_activates_contract_alert(client, rows):
    batch = rows(150)
    for row in batch:
        row["AGE"] = 5  # todas as linhas fora da faixa: taxa > 1%
    assert client.post("/predict", json={"rows": batch}).status_code == 422
    result = client.post("/monitor/evaluate").json()
    active = {a["rule"] for a in result["alerts"] if a["active"]}
    assert active == {config.ALERT_CONTRACT_BLOCK}
    assert result["n_window_rows"] == 0
    assert _metric(client, "credito_alert_active", rule=config.ALERT_CONTRACT_BLOCK) == 1.0


def test_few_invalid_rows_are_quarantined_not_blocked(client, rows):
    batch = rows(300)
    batch[7]["AGE"] = 5
    response = client.post("/predict", json={"rows": batch})
    assert response.status_code == 200
    body = response.json()
    assert body["contract_status"] == "PASSED_WITH_QUARANTINE"
    assert body["n_scored"] == 299 and body["n_quarantined"] == 1
    assert body["quarantined_ids"] == [batch[7][config.ID_COL]]
    assert _metric(client, "credito_rows_total", outcome="quarantined") == 1.0


def test_logs_never_contain_batch_values(client, rows, log_stream):
    client.post("/predict", json={"rows": rows(200)})
    text = log_stream.getvalue()
    assert "batch_scored" in text and "request_completed" in text
    assert str(SENTINEL_ID) not in text
    assert str(SENTINEL_LIMIT) not in text


def test_too_many_rows_is_rejected_without_echoing_input(client, rows):
    batch = rows(10)
    oversized = [batch[i % 10] for i in range(config.API_MAX_ROWS + 1)]
    response = client.post("/predict", json={"rows": oversized})
    assert response.status_code == 422
    assert response.json()["error"] == "invalid_request"
    assert str(SENTINEL_ID) not in response.text  # o corpo padrao do FastAPI devolveria o input


def test_empty_and_malformed_bodies_are_422(client):
    assert client.post("/predict", json={"rows": []}).status_code == 422
    assert client.post("/predict", json={"linhas": [1]}).status_code == 422
    assert client.post("/predict", content=b"nao e json").status_code == 422


def test_oversized_content_length_is_413(client):
    headers = {"content-length": str(config.API_MAX_BODY_BYTES + 1)}
    response = client.post("/predict", content=b"{}", headers=headers)
    assert response.status_code == 413
    assert response.json()["error"] == "payload_too_large"


def test_internal_error_is_opaque(make_client, rows, log_stream, stub_model):
    class BrokenModel:
        def predict_proba(self, features):
            if len(features) == 4000:  # a referencia, pontuada na subida do monitor
                return stub_model.predict_proba(features)
            raise RuntimeError(f"segredo {SENTINEL_ID} LIMIT_BAL")

    client = make_client(BrokenModel())
    response = client.post("/predict", json={"rows": rows(150)})
    assert response.status_code == 500
    assert response.json()["error"] == "internal_error"
    for text in (response.text, log_stream.getvalue()):
        assert "segredo" not in text and str(SENTINEL_ID) not in text
    assert '"error_type": "RuntimeError"' in log_stream.getvalue()


def test_score_equal_to_threshold_is_predicted_default(make_client, rows, stub_model):
    """Regra documentada: `default_predicted = score >= limiar` (empate conta como default)."""

    class ConstantModel:
        def predict_proba(self, features):
            if len(features) == 4000:  # referencia, pontuada na subida do monitor
                return stub_model.predict_proba(features)
            return np.full((len(features), 2), 0.5)

    client = make_client(ConstantModel())
    body = client.post("/predict", json={"rows": rows(120)}).json()
    assert body["threshold"] == 0.5
    assert all(p["score"] == 0.5 and p["default_predicted"] is True for p in body["predictions"])


def test_unknown_routes_do_not_create_new_metric_series(client):
    for i in range(5):
        assert client.get(f"/nao-existe-{i}").status_code == 404
    assert _metric(client, "credito_requests_total", endpoint="unmatched", status="404") == 5.0


def test_labels_endpoint_matches_window_and_validates_values(client, rows):
    batch = rows(300)
    client.post("/predict", json={"rows": batch})
    labels = [{"id": r[config.ID_COL], "default": i % 2} for i, r in enumerate(batch)]
    ok = client.post("/labels", json={"labels": [*labels, {"id": 1, "default": 0}]})
    assert ok.status_code == 200
    assert ok.json()["n_received"] == 301 and ok.json()["n_matched"] == 300
    assert client.post("/labels", json={"labels": [{"id": 1, "default": 2}]}).status_code == 422


def test_monitor_evaluate_reports_window_and_alerts(client, rows):
    client.post("/predict", json={"rows": rows(600)})
    result = client.post("/monitor/evaluate").json()
    assert result["n_window_rows"] == 600
    assert result["drift"] is not None
    assert {a["rule"] for a in result["alerts"]} == set(config.ALERT_RULES)
    assert _metric(client, "credito_window_rows") == 600.0


def test_periodic_evaluation_updates_metrics_without_a_request(make_client, rows):
    with make_client(eval_interval=0.05) as client:
        client.post("/predict", json={"rows": rows(600)})
        deadline = time.time() + 20
        while time.time() < deadline:
            if _metric(client, "credito_window_rows") == 600.0:
                break
            time.sleep(0.2)
        assert _metric(client, "credito_window_rows") == 600.0
