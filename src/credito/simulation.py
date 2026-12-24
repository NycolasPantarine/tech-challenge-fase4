"""Simulacao de drift sobre a base `production_drift_source` (nunca vista no treino).

Dois mecanismos, com semanticas diferentes:

* COVARIATE SHIFT (`tilt_sample`): reamostragem ponderada SEM reposicao. A distribuicao das
  variaveis muda, mas cada linha e seu rotulo sao reais, entao P(y|X) fica intacto.
  Nao se editam valores: editar PAY_1 mantendo o rotulo original quebraria a relacao
  variavel -> resposta e a queda de AUC seria artefato da simulacao.
* CONCEPT DRIFT (`relabel_concept_drift`): variaveis intactas, rotulos regenerados por uma
  regra explicita. E SIMULADO: o dataset nao tem datas, entao nenhum concept drift real e
  observavel.

Mais um defeito de qualidade de dados que PASSA no contrato (`scale_bills`).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from credito import config


def tilt_sample(
    source: pd.DataFrame,
    reference: pd.DataFrame,
    strength: float,
    n_rows: int,
    rng: np.random.Generator,
) -> pd.DataFrame:
    """Seleciona n_rows linhas favorecendo atrasos recentes (PAY_1, PAY_2) e limites baixos.

    Peso = exp(strength * escore), com escore = z(PAY_1) + z(PAY_2) - z(LIMIT_BAL), onde z usa
    media e desvio da REFERENCIA. Selecao ponderada sem reposicao (Efraimidis-Spirakis),
    o que mantem IDs unicos (o contrato continua valido).
    """
    z = lambda col: (source[col] - reference[col].mean()) / reference[col].std()  # noqa: E731
    score = z("PAY_1") + z("PAY_2") - z("LIMIT_BAL")
    weights = np.exp(strength * (score - score.max()))
    keys = np.log(rng.random(len(source))) / weights.to_numpy()
    chosen = np.argsort(-keys)[:n_rows]
    return source.iloc[np.sort(chosen)].reset_index(drop=True)


def relabel_concept_drift(
    df: pd.DataFrame,
    rng: np.random.Generator,
    p_forgive: float = config.CONCEPT_P_FORGIVE,
    p_shock: float = config.CONCEPT_P_SHOCK,
) -> pd.DataFrame:
    """Muda P(y|X) sem tocar em X.

    * Quem esta atrasado (PAY_1 >= 1) e inadimplente passa a ser regularizado com prob.
      `p_forgive` (renegociacao em massa).
    * Quem estava em dia (PAY_1 <= 0) e adimplente passa a inadimplir com prob. `p_shock`
      (choque economico em quem antes pagava).
    """
    out = df.copy()
    delayed = out["PAY_1"] >= 1
    u = rng.random(len(out))
    forgive = delayed & (out[config.TARGET_COL] == 1) & (u < p_forgive)
    shock = ~delayed & (out[config.TARGET_COL] == 0) & (u < p_shock)
    out.loc[forgive, config.TARGET_COL] = 0
    out.loc[shock, config.TARGET_COL] = 1
    return out


def scale_bills(df: pd.DataFrame, divisor: int = config.UNIT_ERROR_DIVISOR) -> pd.DataFrame:
    """Erro de unidade a montante: faturas chegam divididas por `divisor` (ex.: centavos)."""
    out = df.copy()
    for col in config.BILL_AMT_COLS:
        out[col] = np.trunc(out[col] / divisor).astype("int64")
    return out
