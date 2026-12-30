"""Regras de alerta: limites exatos, uma regra por vez."""

from __future__ import annotations

from credito import config
from credito.alerts import auc_drop_alert, contract_alert, drift_alert, evaluate_all
from credito.contract import Status
from credito.drift import DriftSummary
from credito.performance import PerformanceResult


def _summary(n_high: int) -> DriftSummary:
    return DriftSummary(23, n_high, 0, 0, [], 0.5, 0.0)


def _perf(auc: float, low: float, high: float) -> PerformanceResult:
    return PerformanceResult({"roc_auc": auc}, low, high, 0.2, 1000)


def test_drift_alert_fires_exactly_at_the_limit():
    limit = config.ALERT_MIN_HIGH_PSI_FEATURES
    assert not drift_alert(_summary(limit - 1)).active
    assert drift_alert(_summary(limit)).active
    assert drift_alert(_summary(limit + 5)).active


def test_auc_alert_needs_both_drop_and_exit_from_control_interval():
    control = _perf(0.78, 0.76, 0.80)
    assert not auc_drop_alert(control, _perf(0.77, 0.75, 0.79)).active
    assert auc_drop_alert(control, _perf(0.70, 0.68, 0.72)).active


def test_auc_alert_inactive_without_labels_or_control():
    assert not auc_drop_alert(None, _perf(0.5, 0.4, 0.6)).active
    assert not auc_drop_alert(_perf(0.78, 0.76, 0.8), None).active


def test_contract_alert_looks_only_at_recent_window():
    ok = [Status.PASSED] * config.ALERT_CONTRACT_WINDOW
    assert not contract_alert(ok).active
    assert contract_alert([Status.BLOCKED, *ok[:-1]]).active
    old_block = [Status.BLOCKED] + ok  # o bloqueio saiu da janela
    assert not contract_alert(old_block).active


def test_quarantine_alone_does_not_fire_contract_alert():
    assert not contract_alert([Status.PASSED_WITH_QUARANTINE] * 5).active


def test_evaluate_all_returns_every_rule_in_order():
    states = evaluate_all(None, None, None, [])
    assert [s.rule for s in states] == config.ALERT_RULES
    assert not any(s.active for s in states)


def test_documented_thresholds_did_not_change_silently():
    """Os numeros abaixo estao em README/docs. Mudar um exige mudar a doc e este teste."""
    assert config.ALERT_MIN_HIGH_PSI_FEATURES == 2
    assert config.ALERT_CONTRACT_WINDOW == 10
    assert config.PSI_HIGH == 0.25
    assert config.AUC_DROP_ALERT == 0.03
    assert config.ALERT_RULES == ["drift_alto", "queda_auc", "lote_bloqueado"]
