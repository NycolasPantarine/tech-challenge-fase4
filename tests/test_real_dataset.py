"""Teste de integracao com o arquivo real da UCI. Pulado quando o arquivo nao existe (ex.: CI)."""

from __future__ import annotations

import pytest

from credito import config
from credito.data import load_raw

pytestmark = pytest.mark.skipif(
    not config.RAW_ZIP_PATH.exists(), reason="dataset real ausente em data/raw/"
)


def test_real_dataset_shape_and_target_rate():
    df = load_raw()
    assert df.shape == (30000, len(config.EXPECTED_COLUMNS))
    assert df[config.ID_COL].is_unique
    assert df[config.TARGET_COL].mean() == pytest.approx(0.2212, abs=0.0005)


def test_real_dataset_known_categories():
    df = load_raw()
    assert set(df["SEX"].unique()) == {1, 2}
    assert set(df["EDUCATION"].unique()) == {0, 1, 2, 3, 4, 5, 6}
    assert set(df["MARRIAGE"].unique()) == {0, 1, 2, 3}
    assert df["AGE"].between(21, 79).all()
