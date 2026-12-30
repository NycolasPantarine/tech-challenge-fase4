"""Monitor de janela deslizante: acumula lotes pontuados e avalia drift, desempenho e alertas.

Sem rotulos, so enxerga mudanca nas entradas e no score. Rotulos chegam depois (`observe_labels`)
e so entao o AUC pode ser medido: e o unico sinal que pega concept drift.
"""

from __future__ import annotations

import logging
import threading
from collections import deque
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from credito import config
from credito.alerts import AlertState, evaluate_all
from credito.contract import Status
from credito.drift import DriftSummary, domain_classifier_auc, feature_drift_table, psi, summarize
from credito.modeling import predict_proba
from credito.observability import log_event
from credito.performance import PerformanceResult, measure

_KEEP_COLS = [config.ID_COL, *config.MONITORED_COLS]


@dataclass
class MonitorResult:
    n_window_rows: int
    n_labeled_rows: int
    summary: DriftSummary | None
    table: pd.DataFrame | None
    performance: PerformanceResult | None
    auc_drop: float | None
    alerts: list[AlertState] = field(default_factory=list)


class DriftMonitor:
    def __init__(
        self,
        reference: pd.DataFrame,
        model: object,
        threshold: float,
        control_performance: PerformanceResult | None = None,
        window_rows: int = config.MONITOR_WINDOW_ROWS,
        min_rows: int = config.MONITOR_MIN_ROWS,
        min_labeled: int = config.MONITOR_MIN_LABELED_ROWS,
    ) -> None:
        self._reference = reference
        self._ref_scores = pd.Series(predict_proba(model, reference))
        self._threshold = threshold
        self._control = control_performance
        self._window_rows, self._min_rows, self._min_labeled = window_rows, min_rows, min_labeled
        self._window = pd.DataFrame(columns=[*_KEEP_COLS, "score"])
        self._labeled = pd.DataFrame(columns=[config.ID_COL, "score", config.TARGET_COL])
        self._statuses: deque[Status] = deque(maxlen=config.ALERT_CONTRACT_WINDOW)
        self._last_alerts: dict[str, bool] = {}
        self._lock = threading.Lock()

    def observe(self, batch: pd.DataFrame, scores: np.ndarray | None, status: Status) -> None:
        """Registra um lote. Lote BLOQUEADO conta no alerta do contrato, mas nao entra na janela."""
        with self._lock:
            self._statuses.append(status)
            if status is Status.BLOCKED or scores is None or batch.empty:
                return
            fresh = batch[_KEEP_COLS].copy()
            fresh["score"] = np.asarray(scores, dtype=float)
            parts = [p for p in (self._window, fresh) if not p.empty]
            self._window = pd.concat(parts, ignore_index=True).tail(self._window_rows)

    def observe_labels(self, labels: pd.Series) -> int:
        """`labels`: Series indexada por ID. Devolve quantas linhas casaram com a janela."""
        with self._lock:
            known = self._window[self._window[config.ID_COL].isin(labels.index)]
            if known.empty:
                return 0
            fresh = pd.DataFrame(
                {
                    config.ID_COL: known[config.ID_COL].to_numpy(),
                    "score": known["score"].to_numpy(),
                    config.TARGET_COL: labels.loc[known[config.ID_COL]].to_numpy(),
                }
            )
            parts = [p for p in (self._labeled, fresh) if not p.empty]
            merged = pd.concat(parts, ignore_index=True)
            merged = merged.drop_duplicates(subset=config.ID_COL, keep="last")
            self._labeled = merged.tail(self._window_rows).reset_index(drop=True)
            return len(known)

    def evaluate(self) -> MonitorResult:
        with self._lock:
            window, labeled = self._window.copy(), self._labeled.copy()
            statuses = list(self._statuses)

        summary = table = None
        if len(window) >= self._min_rows:
            feats = window[config.MONITORED_COLS]
            table = feature_drift_table(self._reference, feats)
            summary = summarize(
                table,
                domain_classifier_auc(self._reference, feats),
                psi(self._ref_scores, window["score"].astype(float), discrete=False),
            )

        performance = auc_drop = None
        if len(labeled) >= self._min_labeled and labeled[config.TARGET_COL].nunique() == 2:
            performance = measure(
                labeled[config.TARGET_COL].astype(int).to_numpy(),
                labeled["score"].astype(float).to_numpy(),
                self._threshold,
            )
            if self._control is not None:
                auc_drop = self._control.metrics["roc_auc"] - performance.metrics["roc_auc"]

        alerts = evaluate_all(summary, self._control, performance, statuses)
        self._log_transitions(alerts)
        return MonitorResult(
            len(window), len(labeled), summary, table, performance, auc_drop, alerts
        )

    def _log_transitions(self, alerts: list[AlertState]) -> None:
        for alert in alerts:
            before = self._last_alerts.get(alert.rule, False)
            if alert.active != before:
                level = logging.WARNING if alert.active else logging.INFO
                log_event(
                    level,
                    "alert_changed",
                    rule=alert.rule,
                    active=alert.active,
                    detail=alert.detail,
                )
            self._last_alerts[alert.rule] = alert.active
