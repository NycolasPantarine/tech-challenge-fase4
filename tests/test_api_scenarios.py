"""API ponta a ponta com modelo e dados reais (via `build_app`, a mesma fabrica do uvicorn).

Pulado quando dados processados ou modelo nao existem (ex.: CI).
"""

from __future__ import annotations

import numpy as np
import pytest
from fastapi.testclient import TestClient

from credito import config
from credito.api import build_app
from credito.data import load_split
from credito.drift_scenarios import SCENARIOS, scenario_rng
from credito.modeling import load_model, predict_proba

_NEEDED = [
    config.DATA_PROCESSED_DIR / f"{config.REFERENCE_NAME}.csv",
    config.DATA_PROCESSED_DIR / f"{config.PRODUCTION_CLEAN_NAME}.csv",
    config.DATA_PROCESSED_DIR / f"{config.PRODUCTION_DRIFT_NAME}.csv",
    config.MODELS_DIR / "modelo_base.joblib",
]
pytestmark = pytest.mark.skipif(
    not all(p.exists() for p in _NEEDED), reason="dados processados ou modelo ausentes"
)

BY_NAME = {sc.name: sc for sc in SCENARIOS}
CHUNK = 1000


def _ingestion_rows(frame) -> list[dict]:
    return frame.drop(columns=[config.TARGET_COL]).to_dict("records")


def _send(client: TestClient, frame) -> None:
    for start in range(0, len(frame), CHUNK):
        part = frame.iloc[start : start + CHUNK]
        response = client.post("/predict", json={"rows": _ingestion_rows(part)})
        assert response.status_code == 200, response.text
        labels = [
            {"id": int(i), "default": int(y)}
            for i, y in zip(part[config.ID_COL], part[config.TARGET_COL], strict=True)
        ]
        assert client.post("/labels", json={"labels": labels}).status_code == 200


def _scenario_alerts(name: str) -> dict[str, bool]:
    reference = load_split(config.REFERENCE_NAME)
    clean = load_split(config.PRODUCTION_CLEAN_NAME)
    source = load_split(config.PRODUCTION_DRIFT_NAME)
    sc = BY_NAME[name]
    batch = sc.build(reference, clean, source, scenario_rng(sc))
    with TestClient(build_app()) as client:
        _send(client, batch)
        result = client.post("/monitor/evaluate").json()
    return {a["rule"]: a["active"] for a in result["alerts"]}


def test_api_scores_match_the_model_used_offline():
    clean = load_split(config.PRODUCTION_CLEAN_NAME).head(500)
    model, meta = load_model()
    offline = predict_proba(model, clean)
    with TestClient(build_app()) as client:
        body = client.post("/predict", json={"rows": _ingestion_rows(clean)}).json()
    online = np.array([p["score"] for p in body["predictions"]])
    assert body["n_scored"] == 500
    assert np.allclose(online, offline, atol=1e-6)
    assert body["threshold"] == pytest.approx(meta["threshold"])


def test_control_traffic_raises_no_alert():
    assert not any(_scenario_alerts("controle").values())


def test_concept_drift_through_the_api_fires_only_the_auc_alert():
    alerts = _scenario_alerts("conceito")
    assert alerts[config.ALERT_AUC_DROP] is True
    assert alerts[config.ALERT_DRIFT_HIGH] is False


def test_covariate_shift_through_the_api_fires_drift_but_not_auc():
    alerts = _scenario_alerts("covariate_forte")
    assert alerts[config.ALERT_DRIFT_HIGH] is True
    assert alerts[config.ALERT_AUC_DROP] is False
