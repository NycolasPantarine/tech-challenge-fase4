"""Regras de alerta: FONTE UNICA dos limiares.

As regras vivem aqui, em Python testado. O Prometheus nao repete limiares: ele so reage ao
medidor `credito_alert_active{rule=...}` (0 ou 1) que sai deste modulo.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

from credito import config
from credito.contract import Status
from credito.drift import DriftSummary
from credito.performance import PerformanceResult, performance_alert


@dataclass(frozen=True)
class AlertState:
    rule: str
    active: bool
    detail: str


def drift_alert(summary: DriftSummary) -> AlertState:
    limit = config.ALERT_MIN_HIGH_PSI_FEATURES
    active = summary.n_high >= limit
    return AlertState(
        config.ALERT_DRIFT_HIGH,
        active,
        f"{summary.n_high} variavel(is) com PSI >= {config.PSI_HIGH} (limite: {limit})",
    )


def auc_drop_alert(
    control: PerformanceResult | None, current: PerformanceResult | None
) -> AlertState:
    if control is None or current is None:
        return AlertState(config.ALERT_AUC_DROP, False, "sem rotulos suficientes para medir")
    drop = control.metrics["roc_auc"] - current.metrics["roc_auc"]
    return AlertState(
        config.ALERT_AUC_DROP,
        performance_alert(control, current),
        f"queda de AUC {drop:+.4f} (limite {config.AUC_DROP_ALERT}, e abaixo do IC95 do controle)",
    )


def contract_alert(recent_statuses: Iterable[Status]) -> AlertState:
    recent = list(recent_statuses)[-config.ALERT_CONTRACT_WINDOW :]
    blocked = sum(s is Status.BLOCKED for s in recent)
    return AlertState(
        config.ALERT_CONTRACT_BLOCK,
        blocked > 0,
        f"{blocked} lote(s) bloqueado(s) nos ultimos {len(recent)}",
    )


def evaluate_all(
    summary: DriftSummary | None,
    control: PerformanceResult | None,
    current: PerformanceResult | None,
    recent_statuses: Iterable[Status],
) -> list[AlertState]:
    """Uma entrada por regra, sempre na ordem de `config.ALERT_RULES`."""
    drift = (
        drift_alert(summary)
        if summary is not None
        else AlertState(config.ALERT_DRIFT_HIGH, False, "janela com poucas linhas")
    )
    return [drift, auc_drop_alert(control, current), contract_alert(recent_statuses)]
