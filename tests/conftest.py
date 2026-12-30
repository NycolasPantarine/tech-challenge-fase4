"""Fixtures compartilhadas: dataset sintetico com o mesmo esquema do dataset UCI."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from credito import config


def make_synthetic_raw(n: int = 2000, seed: int = 0) -> pd.DataFrame:
    """Gera um DataFrame com os nomes ORIGINAIS da UCI (PAY_0, 'default payment next month')."""
    rng = np.random.default_rng(seed)
    pay = rng.choice([-2, -1, 0, 1, 2, 3], size=(n, 6), p=[0.1, 0.2, 0.4, 0.15, 0.1, 0.05])
    bill = rng.integers(-5_000, 300_000, size=(n, 6))
    paid = rng.integers(0, 50_000, size=(n, 6))
    # Alvo depende do atraso recente, para o modelo ter sinal a aprender.
    logit = -1.8 + 0.7 * pay[:, 0] + 0.2 * pay[:, 1]
    y = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
    data = {
        "ID": np.arange(1, n + 1),
        "LIMIT_BAL": rng.integers(10, 500, size=n) * 1000,
        "SEX": rng.choice([1, 2], size=n),
        "EDUCATION": rng.choice(
            [0, 1, 2, 3, 4, 5, 6], size=n, p=[0.002, 0.35, 0.45, 0.19, 0.005, 0.002, 0.001]
        ),
        "MARRIAGE": rng.choice([0, 1, 2, 3], size=n, p=[0.001, 0.45, 0.52, 0.029]),
        "AGE": rng.integers(21, 70, size=n),
    }
    for i, name in enumerate(["PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]):
        data[name] = pay[:, i]
    for i in range(6):
        data[f"BILL_AMT{i + 1}"] = bill[:, i]
    for i in range(6):
        data[f"PAY_AMT{i + 1}"] = paid[:, i]
    data[config.RAW_TARGET_COL] = y
    return pd.DataFrame(data)


@pytest.fixture
def raw_frame() -> pd.DataFrame:
    return make_synthetic_raw()


@pytest.fixture
def clean_frame(raw_frame: pd.DataFrame) -> pd.DataFrame:
    from credito.data import standardize_raw_frame

    return standardize_raw_frame(raw_frame)


@pytest.fixture
def other_clean_frame() -> pd.DataFrame:
    """Outra amostra da MESMA distribuicao sintetica (semente diferente): sem drift real."""
    from credito.data import standardize_raw_frame

    return standardize_raw_frame(make_synthetic_raw(n=2000, seed=99))


@pytest.fixture
def source_frame() -> pd.DataFrame:
    from credito.data import standardize_raw_frame

    return standardize_raw_frame(make_synthetic_raw(n=4000, seed=7))


@pytest.fixture
def clean_frame_factory():
    """Devolve f(n, seed) -> DataFrame padronizado da mesma distribuicao sintetica."""
    from credito.data import standardize_raw_frame

    def make(n: int, seed: int) -> pd.DataFrame:
        return standardize_raw_frame(make_synthetic_raw(n=n, seed=seed))

    return make


class StubModel:
    """Modelo falso para testes sem dataset real: score = sigmoide do atraso recente."""

    def predict_proba(self, features: pd.DataFrame) -> np.ndarray:
        p = 1 / (1 + np.exp(-(features["PAY_1"].to_numpy(dtype=float) - 0.5)))
        return np.column_stack([1 - p, p])


@pytest.fixture
def stub_model() -> StubModel:
    return StubModel()
