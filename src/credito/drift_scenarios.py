"""Cenarios de drift, com o resultado esperado DECLARADO ANTES de rodar e verificado depois.

Cada cenario traz expectativas (nome + predicado). Se a realidade divergir do declarado,
`scripts/run_drift_simulation.py` falha: o detector nao e "ajustado ate dar certo", ele e
confrontado com hipoteses escritas de antemao.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from credito import config
from credito.contract import Status, validate_batch
from credito.drift import DriftSummary, domain_classifier_auc, feature_drift_table, psi, summarize
from credito.modeling import predict_proba
from credito.performance import PerformanceResult, measure, performance_alert
from credito.simulation import relabel_concept_drift, scale_bills, tilt_sample

BILL_COLS = config.BILL_AMT_COLS


@dataclass
class Evaluation:
    """Tudo o que foi medido para um lote em relacao a referencia."""

    table: pd.DataFrame
    summary: DriftSummary
    performance: PerformanceResult
    perf_alert: bool
    contract_status: Status
    contract_warnings: int

    def psi_of(self, col: str) -> float:
        return float(self.table.loc[self.table["feature"] == col, "psi"].iloc[0])


@dataclass
class DriftScenario:
    name: str
    description: str
    build: Callable[[pd.DataFrame, pd.DataFrame, pd.DataFrame, np.random.Generator], pd.DataFrame]
    expectations: list[tuple[str, Callable[[Evaluation], bool]]] = field(default_factory=list)
    seed_offset: int = 0


def _tilt(strength: float):
    def build(reference, clean, source, rng):
        return tilt_sample(source, reference, strength, config.SIM_SOURCE_ROWS, rng)

    return build


def _crisis(reference, clean, source, rng):
    tilted = tilt_sample(
        source, reference, config.TILT_STRENGTH_STRONG, config.SIM_SOURCE_ROWS, rng
    )
    return relabel_concept_drift(tilted, rng)


SCENARIOS: list[DriftScenario] = [
    DriftScenario(
        "controle",
        "Producao sem alteracao (production_clean). Nenhum detector pode disparar.",
        lambda reference, clean, source, rng: clean.copy(),
        [
            ("nenhuma variavel com PSI >= 0,10", lambda e: not e.summary.any_drift),
            (
                "nenhum falso positivo nos testes (0 de 23)",
                lambda e: e.summary.n_test_significant == 0,
            ),
            ("classificador de dominio ~0,5 (< 0,55)", lambda e: e.summary.domain_auc < 0.55),
            ("contrato PASSED", lambda e: e.contract_status is Status.PASSED),
        ],
        0,
    ),
    DriftScenario(
        "covariate_leve",
        "Covariate shift leve: mais atrasos recentes e limites menores (reamostragem ponderada).",
        _tilt(config.TILT_STRENGTH_MILD),
        [
            ("PAY_1 com PSI moderado [0,10; 0,25)", lambda e: 0.10 <= e.psi_of("PAY_1") < 0.25),
            ("nenhuma variavel com PSI alto", lambda e: e.summary.n_high == 0),
            ("classificador de dominio >= 0,55", lambda e: e.summary.domain_auc >= 0.55),
            ("sem alerta de desempenho", lambda e: not e.perf_alert),
            ("contrato PASSED", lambda e: e.contract_status is Status.PASSED),
        ],
        1,
    ),
    DriftScenario(
        "covariate_forte",
        "Covariate shift forte: o mesmo mecanismo, intensidade alta. P(y|X) preservado.",
        _tilt(config.TILT_STRENGTH_STRONG),
        [
            ("PAY_1 com PSI alto (>= 0,25)", lambda e: e.psi_of("PAY_1") >= 0.25),
            ("PAY_2 com PSI alto (>= 0,25)", lambda e: e.psi_of("PAY_2") >= 0.25),
            ("pelo menos 2 variaveis com PSI alto", lambda e: e.summary.n_high >= 2),
            ("classificador de dominio >= 0,60", lambda e: e.summary.domain_auc >= 0.60),
            (
                "PSI do score >= 0,10 (sinal sem rotulo)",
                lambda e: (e.summary.score_psi or 0) >= 0.10,
            ),
            (
                "SEM alerta de desempenho: drift detectado != queda de desempenho",
                lambda e: not e.perf_alert,
            ),
            ("contrato PASSED", lambda e: e.contract_status is Status.PASSED),
        ],
        2,
    ),
    DriftScenario(
        "conceito",
        "Concept drift SIMULADO: X intacto, P(y|X) alterado por regra explicita.",
        lambda reference, clean, source, rng: relabel_concept_drift(source, rng),
        [
            ("nenhuma variavel com PSI >= 0,10 (X nao mudou)", lambda e: not e.summary.any_drift),
            ("nenhum teste de distribuicao dispara", lambda e: e.summary.n_test_significant == 0),
            ("classificador de dominio < 0,55", lambda e: e.summary.domain_auc < 0.55),
            (
                "PSI do score < 0,10 (cego a concept drift)",
                lambda e: (e.summary.score_psi or 0) < 0.10,
            ),
            ("ALERTA de desempenho (unico detector que enxerga)", lambda e: e.perf_alert),
            ("contrato PASSED", lambda e: e.contract_status is Status.PASSED),
        ],
        3,
    ),
    DriftScenario(
        "unidade_errada",
        "Erro de unidade a montante: BILL_AMT1..6 divididos por 100. Passa no contrato.",
        lambda reference, clean, source, rng: scale_bills(source),
        [
            (
                "contrato PASSED (o defeito e semantico, nao de formato)",
                lambda e: e.contract_status is Status.PASSED,
            ),
            ("as 6 BILL_AMT com PSI alto", lambda e: all(e.psi_of(c) >= 0.25 for c in BILL_COLS)),
            ("classificador de dominio >= 0,95", lambda e: e.summary.domain_auc >= 0.95),
            (
                "desempenho quase intacto (queda de AUC < 0,03): falha silenciosa",
                lambda e: not e.perf_alert,
            ),
        ],
        4,
    ),
    DriftScenario(
        "crise",
        "Combinado: covariate shift forte + concept drift (crise economica).",
        _crisis,
        [
            ("pelo menos 2 variaveis com PSI alto", lambda e: e.summary.n_high >= 2),
            ("classificador de dominio >= 0,60", lambda e: e.summary.domain_auc >= 0.60),
            ("ALERTA de desempenho", lambda e: e.perf_alert),
            ("contrato PASSED", lambda e: e.contract_status is Status.PASSED),
        ],
        5,
    ),
]


def evaluate_batch(
    reference: pd.DataFrame,
    batch: pd.DataFrame,
    model: object,
    threshold: float,
    control_performance: PerformanceResult | None = None,
) -> Evaluation:
    """Mede um lote rotulado contra a referencia. Sem `control_performance`, nao alerta."""
    table = feature_drift_table(reference, batch)
    domain = domain_classifier_auc(reference, batch)
    score_psi = psi(
        pd.Series(predict_proba(model, reference)),
        pd.Series(predict_proba(model, batch)),
        discrete=False,
    )
    perf = measure(batch[config.TARGET_COL].to_numpy(), predict_proba(model, batch), threshold)
    alert = control_performance is not None and performance_alert(control_performance, perf)
    report, _, _ = validate_batch(batch, labeled=True)
    return Evaluation(
        table=table,
        summary=summarize(table, domain, score_psi),
        performance=perf,
        perf_alert=alert,
        contract_status=report.status,
        contract_warnings=len(report.warnings),
    )


def scenario_rng(scenario: DriftScenario) -> np.random.Generator:
    return np.random.default_rng(config.RANDOM_SEED + scenario.seed_offset)
