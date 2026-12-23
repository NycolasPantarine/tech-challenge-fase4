from __future__ import annotations

import numpy as np
import pytest

from credito import config
from credito.data import split_datasets, split_reference
from credito.modeling import (
    evaluate,
    fit_and_select,
    ks_statistic,
    load_model,
    predict_proba,
    save_model,
)


def test_ks_perfect_and_random():
    y = np.array([0, 0, 0, 1, 1, 1])
    assert ks_statistic(y, np.array([0.1, 0.2, 0.3, 0.7, 0.8, 0.9]))[0] == pytest.approx(1.0)
    rng = np.random.default_rng(1)
    y_big = rng.integers(0, 2, 5000)
    assert ks_statistic(y_big, rng.random(5000))[0] < 0.08


def test_evaluate_known_values():
    y = np.array([0, 0, 1, 1])
    score = np.array([0.1, 0.4, 0.35, 0.8])
    m = evaluate(y, score, threshold=0.5)
    assert m["roc_auc"] == pytest.approx(0.75)
    assert m["precision"] == pytest.approx(1.0)
    assert m["recall"] == pytest.approx(0.5)
    assert m["positive_rate_pred"] == pytest.approx(0.25)


def test_fit_select_save_load_roundtrip(clean_frame, tmp_path):
    reference = split_datasets(clean_frame)[config.REFERENCE_NAME]
    train, valid = split_reference(reference)
    model, result = fit_and_select(train, valid, n_estimators=30)

    assert result.chosen_model in {"logistic_regression", "xgboost"}
    assert result.validation[result.chosen_model]["roc_auc"] > 0.6
    assert "SEX" not in result.features

    scores = predict_proba(model, valid)
    assert scores.shape == (len(valid),)
    assert ((scores >= 0) & (scores <= 1)).all()

    save_model(model, result, tmp_path)
    loaded, meta = load_model(tmp_path)
    np.testing.assert_allclose(predict_proba(loaded, valid), scores)
    assert meta["chosen_model"] == result.chosen_model


def test_predict_ignores_protected_attribute(clean_frame):
    reference = split_datasets(clean_frame)[config.REFERENCE_NAME]
    train, valid = split_reference(reference)
    model, _ = fit_and_select(train, valid, n_estimators=30)
    flipped = valid.copy()
    flipped["SEX"] = 3 - flipped["SEX"]
    np.testing.assert_allclose(predict_proba(model, valid), predict_proba(model, flipped))
