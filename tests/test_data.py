from __future__ import annotations

import pandas as pd
import pytest

from credito import config
from credito.data import SchemaError, split_datasets, split_reference, standardize_raw_frame


def test_standardize_renames_and_orders_columns(raw_frame):
    df = standardize_raw_frame(raw_frame)
    assert list(df.columns) == config.EXPECTED_COLUMNS
    assert "PAY_0" not in df.columns
    assert "PAY_1" in df.columns
    assert config.TARGET_COL in df.columns


def test_standardize_rejects_missing_column(raw_frame):
    with pytest.raises(SchemaError, match="ausentes"):
        standardize_raw_frame(raw_frame.drop(columns=["AGE"]))


def test_standardize_rejects_nulls(raw_frame):
    raw_frame.loc[0, "AGE"] = None
    with pytest.raises(SchemaError, match="nulos"):
        standardize_raw_frame(raw_frame)


def test_split_sizes_are_exact_and_disjoint(clean_frame):
    splits = split_datasets(clean_frame)
    n = len(clean_frame)
    assert len(splits[config.REFERENCE_NAME]) == round(n * 0.70)
    assert len(splits[config.PRODUCTION_CLEAN_NAME]) == round(n * 0.15)
    assert len(splits[config.PRODUCTION_DRIFT_NAME]) == n - round(n * 0.70) - round(n * 0.15)
    ids = pd.concat([s[config.ID_COL] for s in splits.values()])
    assert ids.is_unique
    assert set(ids) == set(clean_frame[config.ID_COL])


def test_split_is_stratified_and_deterministic(clean_frame):
    first = split_datasets(clean_frame)
    second = split_datasets(clean_frame)
    overall = clean_frame[config.TARGET_COL].mean()
    for name, frame in first.items():
        assert frame[config.TARGET_COL].mean() == pytest.approx(overall, abs=0.01)
        pd.testing.assert_frame_equal(frame, second[name])


def test_split_reference_train_valid(clean_frame):
    reference = split_datasets(clean_frame)[config.REFERENCE_NAME]
    train, valid = split_reference(reference)
    assert len(train) + len(valid) == len(reference)
    assert set(train[config.ID_COL]).isdisjoint(valid[config.ID_COL])
