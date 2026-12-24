"""Desempenho do modelo em um lote COM rotulos, com intervalo de confianca por bootstrap.

Em producao os rotulos chegam com atraso: este monitoramento e o unico que enxerga concept
drift. Testes de distribuicao (credito.drift) nao veem uma mudanca em P(y|X).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.metrics import roc_auc_score

from credito import config
from credito.modeling import evaluate


@dataclass
class PerformanceResult:
    metrics: dict[str, float]  # roc_auc, ks, pr_auc, brier, precision, recall no limiar do modelo
    auc_ci_low: float
    auc_ci_high: float
    default_rate: float
    n_rows: int


def bootstrap_auc_ci(
    y_true: np.ndarray,
    y_score: np.ndarray,
    rounds: int = config.BOOTSTRAP_ROUNDS,
    alpha: float = config.BOOTSTRAP_ALPHA,
    seed: int = config.RANDOM_SEED,
) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    n = len(y_true)
    aucs = []
    while len(aucs) < rounds:
        idx = rng.integers(0, n, n)
        if len(np.unique(y_true[idx])) < 2:  # amostra degenerada (so uma classe)
            continue
        aucs.append(roc_auc_score(y_true[idx], y_score[idx]))
    low, high = np.quantile(aucs, [alpha / 2, 1 - alpha / 2])
    return float(low), float(high)


def measure(y_true: np.ndarray, y_score: np.ndarray, threshold: float) -> PerformanceResult:
    low, high = bootstrap_auc_ci(y_true, y_score)
    return PerformanceResult(
        metrics=evaluate(y_true, y_score, threshold),
        auc_ci_low=low,
        auc_ci_high=high,
        default_rate=float(np.mean(y_true)),
        n_rows=len(y_true),
    )


def performance_alert(control: PerformanceResult, current: PerformanceResult) -> bool:
    """Alerta quando o AUC cai mais que o limite E fica abaixo do intervalo do controle.

    A segunda condicao evita alarme por ruido amostral: uma queda dentro do intervalo de
    confianca do controle nao e distinguivel de variacao aleatoria.
    """
    drop = control.metrics["roc_auc"] - current.metrics["roc_auc"]
    return bool(drop > config.AUC_DROP_ALERT and current.metrics["roc_auc"] < control.auc_ci_low)
