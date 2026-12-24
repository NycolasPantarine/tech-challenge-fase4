"""Deteccao de drift: PSI, KS, qui-quadrado, classificador de dominio e PSI do score.

Drift e uma propriedade dos DADOS (distribuicao mudou). Nao implica queda de desempenho:
isso so se mede com rotulos (ver credito.performance). E o inverso tambem vale: concept drift
(a relacao variavel -> resposta muda) pode ocorrer com distribuicao de entrada identica.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score

from credito import config


def _proportions(counts: np.ndarray) -> np.ndarray:
    return np.maximum(counts / counts.sum(), config.PSI_EPSILON)


def psi(reference: pd.Series, current: pd.Series, discrete: bool | None = None) -> float:
    """Population Stability Index entre referencia e atual.

    Variaveis discretas (poucos valores distintos): uma faixa por valor, incluindo valores
    novos que so aparecem na producao. Continuas: faixas por quantis da REFERENCIA.
    """
    ref, cur = np.asarray(reference), np.asarray(current)
    if discrete is None:
        discrete = len(np.unique(ref)) <= config.DISCRETE_MAX_UNIQUE
    if discrete:
        values = np.union1d(np.unique(ref), np.unique(cur))
        p = np.array([(ref == v).sum() for v in values], dtype=float)
        q = np.array([(cur == v).sum() for v in values], dtype=float)
    else:
        edges = np.unique(np.quantile(ref, np.linspace(0, 1, config.PSI_BINS + 1)))
        edges[0], edges[-1] = -np.inf, np.inf
        p = np.histogram(ref, edges)[0].astype(float)
        q = np.histogram(cur, edges)[0].astype(float)
    p, q = _proportions(p), _proportions(q)
    return float(np.sum((q - p) * np.log(q / p)))


def psi_level(value: float) -> str:
    if value >= config.PSI_HIGH:
        return "alto"
    if value >= config.PSI_MODERATE:
        return "moderado"
    return "estavel"


def ks_test(reference: pd.Series, current: pd.Series) -> tuple[float, float]:
    """Retorna (D, p-valor) do KS de duas amostras."""
    res = stats.ks_2samp(reference, current)
    return float(res.statistic), float(res.pvalue)


def chi2_test(reference: pd.Series, current: pd.Series) -> tuple[float, float]:
    """Retorna (V de Cramer, p-valor) do qui-quadrado de homogeneidade."""
    values = np.union1d(reference.unique(), current.unique())
    table = np.array(
        [[(reference == v).sum() for v in values], [(current == v).sum() for v in values]]
    )
    table = table[:, table.sum(axis=0) > 0]
    chi2, p, _, _ = stats.chi2_contingency(table)
    n = table.sum()
    v = float(np.sqrt(chi2 / (n * (min(table.shape) - 1)))) if table.shape[1] > 1 else 0.0
    return v, float(p)


def feature_drift_table(
    reference: pd.DataFrame, current: pd.DataFrame, columns: list[str] | None = None
) -> pd.DataFrame:
    """Uma linha por variavel: PSI, teste estatistico, tamanho de efeito e decisao."""
    columns = columns or config.MONITORED_COLS
    alpha = config.TEST_ALPHA / len(columns)  # Bonferroni
    rows = []
    for col in columns:
        ref, cur = reference[col], current[col]
        nominal = col in config.NOMINAL_COLS
        effect, p = chi2_test(ref, cur) if nominal else ks_test(ref, cur)
        value = psi(ref, cur)
        rows.append(
            {
                "feature": col,
                "psi": value,
                "psi_level": psi_level(value),
                "test": "qui-quadrado" if nominal else "KS",
                "effect_size": effect,
                "p_value": p,
                "test_significant": bool(p < alpha and effect >= config.MIN_EFFECT_SIZE),
            }
        )
    return pd.DataFrame(rows)


def domain_classifier_auc(
    reference: pd.DataFrame,
    current: pd.DataFrame,
    columns: list[str] | None = None,
    seed: int = config.RANDOM_SEED,
) -> float:
    """AUC de um classificador que tenta distinguir referencia de producao (validacao cruzada).

    ~0,5: indistinguiveis (sem drift). Perto de 1: populacoes bem diferentes. Pega mudancas
    multivariadas que PSI/KS por coluna nao veem. Classes balanceadas por subamostragem.
    """
    columns = columns or config.MONITORED_COLS
    n = min(len(reference), len(current))
    ref = reference[columns].sample(n=n, random_state=seed)
    cur = current[columns].sample(n=n, random_state=seed)
    x = pd.concat([ref, cur], ignore_index=True)
    y = np.r_[np.zeros(n), np.ones(n)]
    clf = HistGradientBoostingClassifier(max_iter=100, random_state=seed)
    cv = StratifiedKFold(n_splits=config.DOMAIN_CV_FOLDS, shuffle=True, random_state=seed)
    return float(cross_val_score(clf, x, y, cv=cv, scoring="roc_auc").mean())


@dataclass
class DriftSummary:
    n_features: int
    n_high: int
    n_moderate: int
    n_test_significant: int
    drifted_features: list[str]  # PSI >= moderado
    domain_auc: float
    score_psi: float | None

    @property
    def any_drift(self) -> bool:
        return self.n_high > 0 or self.n_moderate > 0


def summarize(
    table: pd.DataFrame, domain_auc: float, score_psi: float | None = None
) -> DriftSummary:
    flagged = table[table["psi_level"] != "estavel"]
    return DriftSummary(
        n_features=len(table),
        n_high=int((table["psi_level"] == "alto").sum()),
        n_moderate=int((table["psi_level"] == "moderado").sum()),
        n_test_significant=int(table["test_significant"].sum()),
        drifted_features=flagged["feature"].tolist(),
        domain_auc=domain_auc,
        score_psi=score_psi,
    )
