"""Metricas Prometheus. Registro proprio (nao o global): testavel e sem colisao de nomes."""

from __future__ import annotations

from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram, generate_latest

from credito import config
from credito.contract import Status
from credito.monitor import MonitorResult

_LATENCY_BUCKETS = (0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 15.0, 30.0, 60.0)
_SCORE_BUCKETS = tuple(round(i / 20, 2) for i in range(1, 21))
ROW_OUTCOMES = ("scored", "quarantined", "rejected")


class Metrics:
    def __init__(self, registry: CollectorRegistry | None = None) -> None:
        self.registry = registry or CollectorRegistry()
        r = self.registry
        # --- servico ---
        self.requests = Counter(
            "credito_requests",
            "Requisicoes por endpoint e status HTTP",
            ["endpoint", "status"],
            registry=r,
        )
        self.batches = Counter(
            "credito_contract_batches",
            "Lotes por resultado do contrato",
            ["contract_status"],
            registry=r,
        )
        self.rows = Counter("credito_rows", "Linhas por destino", ["outcome"], registry=r)
        self.latency = Histogram(
            "credito_request_latency_seconds",
            "Latencia por endpoint",
            ["endpoint"],
            buckets=_LATENCY_BUCKETS,
            registry=r,
        )
        self.score = Histogram(
            "credito_score",
            "Distribuicao do score de inadimplencia",
            buckets=_SCORE_BUCKETS,
            registry=r,
        )
        self.model_info = Gauge(
            "credito_model_info", "Versao do modelo em uso", ["version"], registry=r
        )
        # --- drift e desempenho ---
        self.window_rows = Gauge("credito_window_rows", "Linhas na janela do monitor", registry=r)
        self.labeled_rows = Gauge("credito_labeled_rows", "Linhas com rotulo na janela", registry=r)
        self.psi = Gauge(
            "credito_drift_psi", "PSI por variavel (janela x referencia)", ["feature"], registry=r
        )
        self.psi_features = Gauge(
            "credito_drift_features", "Variaveis por nivel de PSI", ["level"], registry=r
        )
        self.tests_significant = Gauge(
            "credito_drift_tests_significant", "Testes KS/qui-quadrado significativos", registry=r
        )
        self.domain_auc = Gauge(
            "credito_drift_domain_auc", "AUC do classificador de dominio", registry=r
        )
        self.score_psi = Gauge("credito_drift_score_psi", "PSI do score do modelo", registry=r)
        self.auc = Gauge("credito_performance_auc", "AUC na janela com rotulo", registry=r)
        self.auc_drop = Gauge(
            "credito_performance_auc_drop", "Queda de AUC vs controle", registry=r
        )
        # --- alertas ---
        self.alert_active = Gauge(
            "credito_alert_active", "1 se a regra de alerta esta ativa", ["rule"], registry=r
        )
        for rule in config.ALERT_RULES:  # a serie existe desde o inicio, valendo 0
            self.alert_active.labels(rule=rule).set(0)
        # Contadores com rotulo so existem apos o 1o incremento; criar em 0 evita series ausentes.
        for outcome in ROW_OUTCOMES:
            self.rows.labels(outcome=outcome).inc(0)
        for status in Status:
            self.batches.labels(contract_status=status.value).inc(0)
        self._clear_scalar_gauges()

    def _clear_scalar_gauges(self) -> None:
        """Sem dado e NaN, nao 0: um AUC de dominio igual a 0 seria lido como medicao."""
        for gauge in (
            self.tests_significant,
            self.domain_auc,
            self.score_psi,
            self.auc,
            self.auc_drop,
        ):
            gauge.set(float("nan"))

    def render(self) -> bytes:
        return generate_latest(self.registry)

    def publish(self, result: MonitorResult) -> None:
        """Copia o resultado de `DriftMonitor.evaluate()` para os medidores."""
        self.window_rows.set(result.n_window_rows)
        self.labeled_rows.set(result.n_labeled_rows)
        if result.summary is None or result.table is None:
            # janela pequena demais: valores antigos nao podem ficar parecendo atuais
            self.psi.clear()
            self.psi_features.clear()
            self._clear_scalar_gauges()
        else:
            s = result.summary
            for row in result.table.itertuples():
                self.psi.labels(feature=row.feature).set(row.psi)
            for level, count in (("alto", s.n_high), ("moderado", s.n_moderate)):
                self.psi_features.labels(level=level).set(count)
            self.psi_features.labels(level="estavel").set(s.n_features - s.n_high - s.n_moderate)
            self.tests_significant.set(s.n_test_significant)
            self.domain_auc.set(s.domain_auc)
            if s.score_psi is not None:
                self.score_psi.set(s.score_psi)
        if result.performance is not None:
            self.auc.set(result.performance.metrics["roc_auc"])
        elif result.summary is not None:
            self.auc.set(float("nan"))
        if result.auc_drop is not None:
            self.auc_drop.set(result.auc_drop)
        elif result.summary is not None:
            self.auc_drop.set(float("nan"))
        for alert in result.alerts:
            self.alert_active.labels(rule=alert.rule).set(1 if alert.active else 0)
