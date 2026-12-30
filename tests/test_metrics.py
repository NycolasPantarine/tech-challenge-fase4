"""Metricas Prometheus: medidores existem, valem o esperado e nao colidem entre instancias."""

from __future__ import annotations

import math

import pandas as pd

from credito import config
from credito.alerts import AlertState
from credito.drift import DriftSummary
from credito.metrics import Metrics
from credito.monitor import MonitorResult


def _value(metrics: Metrics, name: str, **labels: str) -> float | None:
    return metrics.registry.get_sample_value(name, labels)


def test_two_instances_do_not_collide():
    Metrics()
    Metrics()  # com o registro global isto levantaria "Duplicated timeseries"


def test_alert_series_exist_from_the_start_with_zero():
    m = Metrics()
    for rule in config.ALERT_RULES:
        assert _value(m, "credito_alert_active", rule=rule) == 0.0


def test_counters_and_histograms_render_in_prometheus_format():
    m = Metrics()
    m.requests.labels(endpoint="/predict", status="200").inc()
    m.batches.labels(contract_status="BLOCKED").inc(2)
    m.score.observe(0.31)
    text = m.render().decode()
    assert 'credito_requests_total{endpoint="/predict",status="200"} 1.0' in text
    assert 'credito_contract_batches_total{contract_status="BLOCKED"} 2.0' in text
    assert "credito_score_bucket" in text


def test_publish_copies_monitor_result_to_gauges():
    m = Metrics()
    table = pd.DataFrame(
        {"feature": ["PAY_1", "AGE"], "psi": [0.48, 0.003], "psi_level": ["alto", "estavel"]}
    )
    summary = DriftSummary(2, 1, 0, 1, ["PAY_1"], 0.65, 0.16)
    result = MonitorResult(
        n_window_rows=2000,
        n_labeled_rows=0,
        summary=summary,
        table=table,
        performance=None,
        auc_drop=None,
        alerts=[AlertState(config.ALERT_DRIFT_HIGH, True, "x")],
    )
    m.publish(result)
    assert _value(m, "credito_drift_psi", feature="PAY_1") == 0.48
    assert _value(m, "credito_drift_features", level="alto") == 1.0
    assert _value(m, "credito_drift_features", level="estavel") == 1.0
    assert _value(m, "credito_drift_domain_auc") == 0.65
    assert _value(m, "credito_window_rows") == 2000.0
    assert _value(m, "credito_alert_active", rule=config.ALERT_DRIFT_HIGH) == 1.0
    assert _value(m, "credito_alert_active", rule=config.ALERT_AUC_DROP) == 0.0


def test_publish_with_small_window_keeps_drift_gauges_unset():
    m = Metrics()
    m.publish(MonitorResult(10, 0, None, None, None, None, []))
    assert _value(m, "credito_window_rows") == 10.0
    assert math.isnan(_value(m, "credito_drift_domain_auc"))


def test_small_window_clears_stale_drift_values():
    m = Metrics()
    table = pd.DataFrame({"feature": ["PAY_1"], "psi": [0.48], "psi_level": ["alto"]})
    full = MonitorResult(
        2000, 0, DriftSummary(1, 1, 0, 1, ["PAY_1"], 0.65, 0.16), table, None, None, []
    )
    m.publish(full)
    m.publish(MonitorResult(10, 0, None, None, None, None, []))
    assert _value(m, "credito_drift_psi", feature="PAY_1") is None
    assert math.isnan(_value(m, "credito_drift_domain_auc"))


def test_gauges_without_data_start_as_nan_not_zero():
    m = Metrics()
    for name in ("credito_drift_domain_auc", "credito_performance_auc", "credito_drift_score_psi"):
        assert math.isnan(_value(m, name))
