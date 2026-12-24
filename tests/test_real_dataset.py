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


def test_real_dataset_passes_labeled_contract():
    """O contrato nao pode barrar a propria base de referencia (nem a de producao)."""
    from credito.contract import Status, validate_batch

    report, passed, quarantined = validate_batch(load_raw(), labeled=True)
    assert report.status is Status.PASSED, (report.block_reasons, report.violations)
    assert len(passed) == 30000
    assert len(quarantined) == 0


def test_real_splits_pass_contract_in_both_modes():
    from credito.contract import Status, validate_batch
    from credito.data import load_split

    if not (config.DATA_PROCESSED_DIR / f"{config.REFERENCE_NAME}.csv").exists():
        pytest.skip("rode scripts/prepare_data.py antes")
    for name in (
        config.REFERENCE_NAME,
        config.PRODUCTION_CLEAN_NAME,
        config.PRODUCTION_DRIFT_NAME,
    ):
        df = load_split(name)
        assert validate_batch(df, labeled=True)[0].status is Status.PASSED, name
        features_only = df.drop(columns=[config.TARGET_COL])
        assert validate_batch(features_only)[0].status is Status.PASSED, name
