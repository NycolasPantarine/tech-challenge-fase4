"""Lotes de teste do contrato: um lote bom e varios lotes ruins, gerados com semente fixa.

Cada cenario declara o status que o contrato DEVE produzir. Sao usados no relatorio de
evidencia (scripts/run_contract_demo.py) e nos testes automatizados.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pandas as pd

from credito import config
from credito.contract import Status


@dataclass(frozen=True)
class Scenario:
    name: str
    description: str
    expected: Status
    build: Callable[[pd.DataFrame, np.random.Generator], pd.DataFrame]
    labeled: bool = False


def _features(base: pd.DataFrame) -> pd.DataFrame:
    """Lote de ingestao: sem o alvo (ele so chega depois, com atraso)."""
    return base.drop(columns=[config.TARGET_COL]).copy()


def _ok(base, rng):
    return _features(base)


def _renamed_column(base, rng):
    return _features(base).rename(columns={"LIMIT_BAL": "LIMIT"})


def _float_instead_of_int(base, rng):
    df = _features(base)
    df["AGE"] = df["AGE"].astype(float) + 0.5
    return df


def _nulls(base, rng):
    df = _features(base)
    df["AGE"] = df["AGE"].astype(float)
    df.loc[rng.choice(len(df), size=200, replace=False), "AGE"] = np.nan
    return df


def _target_leaked(base, rng):
    return base.copy()  # inclui `default` onde so deveriam chegar atributos


def _few_bad_rows(base, rng):
    df = _features(base)
    idx = rng.choice(len(df), size=8, replace=False)
    df.loc[idx[:3], "AGE"] = 5
    df.loc[idx[3:5], "EDUCATION"] = 99
    df.loc[idx[5:7], "PAY_1"] = 15
    df.loc[idx[7], config.ID_COL] = df.loc[0, config.ID_COL] if idx[7] != 0 else 1
    return df


def _many_bad_rows(base, rng):
    df = _features(base)
    idx = rng.choice(len(df), size=int(len(df) * 0.05), replace=False)
    df.loc[idx, "AGE"] = 250
    return df


def _undocumented_surge(base, rng):
    df = _features(base)
    idx = rng.choice(len(df), size=int(len(df) * 0.08), replace=False)
    df.loc[idx, "EDUCATION"] = 5  # valor "valido" no dominio, mas nao documentado
    return df


def _warnings_only(base, rng):
    df = _features(base)
    df.loc[rng.choice(len(df), size=10, replace=False), "BILL_AMT1"] = 3_000_000
    return df


SCENARIOS: list[Scenario] = [
    Scenario("lote_ok", "Lote limpo de produção (sem alteração)", Status.PASSED, _ok),
    Scenario(
        "coluna_renomeada",
        "Upstream renomeou LIMIT_BAL para LIMIT (o desastre citado na aula 05)",
        Status.BLOCKED,
        _renamed_column,
    ),
    Scenario(
        "tipo_decimal",
        "AGE passou de inteiro para decimal",
        Status.BLOCKED,
        _float_instead_of_int,
    ),
    Scenario("nulos", "200 valores nulos em AGE (4,4% do lote)", Status.BLOCKED, _nulls),
    Scenario(
        "alvo_no_lote_de_ingestao",
        "Coluna `default` chegou no lote de ingestão (vazamento de rótulo)",
        Status.BLOCKED,
        _target_leaked,
    ),
    Scenario(
        "poucas_linhas_ruins",
        "8 linhas inválidas em 4.500 (AGE, EDUCATION, PAY_1, ID duplicado)",
        Status.PASSED_WITH_QUARANTINE,
        _few_bad_rows,
    ),
    Scenario(
        "muitas_linhas_ruins",
        "5% das linhas com AGE impossível (250)",
        Status.BLOCKED,
        _many_bad_rows,
    ),
    Scenario(
        "categorias_nao_documentadas",
        "8% das linhas com EDUCATION=5: válido no domínio, mas fora do padrão da base",
        Status.BLOCKED,
        _undocumented_surge,
    ),
    Scenario(
        "somente_alertas",
        "10 faturas de 3 milhões: fora da faixa ampla, mas não inválidas (só alerta)",
        Status.PASSED,
        _warnings_only,
    ),
]


def build_all(base: pd.DataFrame, seed: int = config.RANDOM_SEED) -> dict[str, pd.DataFrame]:
    """Gera todos os lotes a partir de uma base rotulada (ex.: producao limpa)."""
    out = {}
    for i, sc in enumerate(SCENARIOS):
        out[sc.name] = sc.build(base, np.random.default_rng(seed + i))
    return out
