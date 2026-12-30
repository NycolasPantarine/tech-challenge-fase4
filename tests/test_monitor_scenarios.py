"""Monitor + alertas com modelo e dados reais, alimentado pelos cenarios do Bloco 3.

Pulado quando dados processados ou modelo nao existem (ex.: CI). Cada alerta deve disparar
so no cenario em que e esperado: um alerta que dispara sempre nao informa nada.
"""

from __future__ import annotations

import pandas as pd
import pytest

from credito import config
from credito.contract import Status
from credito.data import load_split
from credito.drift_scenarios import SCENARIOS, scenario_rng
from credito.modeling import load_model, predict_proba
from credito.monitor import DriftMonitor
from credito.performance import measure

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


@pytest.fixture(scope="module")
def world():
    reference = load_split(config.REFERENCE_NAME)
    clean = load_split(config.PRODUCTION_CLEAN_NAME)
    source = load_split(config.PRODUCTION_DRIFT_NAME)
    model, meta = load_model()
    control = measure(
        clean[config.TARGET_COL].to_numpy(), predict_proba(model, clean), meta["threshold"]
    )
    return reference, clean, source, model, meta["threshold"], control


def _run(world, name: str, with_labels: bool = True) -> dict[str, bool]:
    reference, clean, source, model, threshold, control = world
    sc = BY_NAME[name]
    batch = sc.build(reference, clean, source, scenario_rng(sc))
    monitor = DriftMonitor(reference, model, threshold, control)
    monitor.observe(batch, predict_proba(model, batch), Status.PASSED)
    if with_labels:
        monitor.observe_labels(
            pd.Series(batch[config.TARGET_COL].to_numpy(), index=batch[config.ID_COL])
        )
    return {a.rule: a.active for a in monitor.evaluate().alerts}


def test_control_raises_no_alert(world):
    assert _run(world, "controle") == {
        config.ALERT_DRIFT_HIGH: False,
        config.ALERT_AUC_DROP: False,
        config.ALERT_CONTRACT_BLOCK: False,
    }


def test_strong_covariate_shift_fires_drift_but_not_auc_alert(world):
    alerts = _run(world, "covariate_forte")
    assert alerts[config.ALERT_DRIFT_HIGH] is True
    assert alerts[config.ALERT_AUC_DROP] is False  # drift detectado != queda de desempenho


def test_concept_drift_fires_only_the_auc_alert(world):
    alerts = _run(world, "conceito")
    assert alerts[config.ALERT_AUC_DROP] is True
    assert alerts[config.ALERT_DRIFT_HIGH] is False  # X nao mudou


def test_concept_drift_is_invisible_without_labels(world):
    alerts = _run(world, "conceito", with_labels=False)
    assert not any(alerts.values())


def test_unit_error_fires_drift_alert(world):
    assert _run(world, "unidade_errada")[config.ALERT_DRIFT_HIGH] is True


def test_crisis_fires_both_drift_and_auc_alerts(world):
    alerts = _run(world, "crise")
    assert alerts[config.ALERT_DRIFT_HIGH] and alerts[config.ALERT_AUC_DROP]
