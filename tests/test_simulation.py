"""Testes da simulacao de drift e do monitoramento de desempenho (dados sinteticos)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from credito import config
from credito.performance import PerformanceResult, bootstrap_auc_ci, measure, performance_alert
from credito.simulation import relabel_concept_drift, scale_bills, tilt_sample


@pytest.fixture
def source(source_frame):
    return source_frame


def _rng(seed: int = 1) -> np.random.Generator:
    return np.random.default_rng(seed)


def test_tilt_sample_size_unique_ids_and_untouched_rows(source):
    out = tilt_sample(source, source, strength=1.0, n_rows=1000, rng=_rng())
    assert len(out) == 1000
    assert out[config.ID_COL].is_unique
    original = source.set_index(config.ID_COL).loc[out[config.ID_COL]].reset_index()
    pd.testing.assert_frame_equal(out, original[out.columns], check_dtype=True)


def test_tilt_sample_is_deterministic_for_same_seed(source):
    a = tilt_sample(source, source, 1.0, 800, _rng(3))
    b = tilt_sample(source, source, 1.0, 800, _rng(3))
    pd.testing.assert_frame_equal(a, b)


def test_tilt_sample_moves_mean_of_pay_1_monotonically(source):
    means = [
        tilt_sample(source, source, s, 1000, _rng(5))["PAY_1"].mean() for s in (0.0, 0.5, 1.0, 2.0)
    ]
    assert means == sorted(means)
    assert means[-1] > means[0] + 0.3


def test_relabel_changes_only_target_and_in_declared_direction(source):
    out = relabel_concept_drift(source, _rng(), p_forgive=0.5, p_shock=0.5)
    x_cols = [c for c in source.columns if c != config.TARGET_COL]
    pd.testing.assert_frame_equal(out[x_cols], source[x_cols])
    delayed = source["PAY_1"] >= 1
    changed = out[config.TARGET_COL] != source[config.TARGET_COL]
    assert changed.sum() > 0
    # quem estava atrasado so pode passar de 1 para 0; os demais so de 0 para 1
    assert (out.loc[changed & delayed, config.TARGET_COL] == 0).all()
    assert (out.loc[changed & ~delayed, config.TARGET_COL] == 1).all()


def test_relabel_with_zero_probability_is_identity(source):
    out = relabel_concept_drift(source, _rng(), p_forgive=0.0, p_shock=0.0)
    pd.testing.assert_frame_equal(out, source)


def test_relabel_does_not_mutate_input(source):
    before = source.copy()
    relabel_concept_drift(source, _rng(), 0.5, 0.5)
    pd.testing.assert_frame_equal(source, before)


def test_scale_bills_only_touches_bill_columns(source):
    out = scale_bills(source, divisor=100)
    other = [c for c in source.columns if c not in config.BILL_AMT_COLS]
    pd.testing.assert_frame_equal(out[other], source[other])
    for col in config.BILL_AMT_COLS:
        assert (out[col] == np.trunc(source[col] / 100)).all()
        assert out[col].dtype == np.int64


def test_bootstrap_ci_contains_point_estimate_and_shrinks_with_n():
    rng = np.random.default_rng(0)

    def draw(n: int) -> tuple[np.ndarray, np.ndarray]:
        y = rng.integers(0, 2, n)
        return y, y * 0.8 + rng.normal(0, 0.6, n)

    from sklearn.metrics import roc_auc_score

    y_small, s_small = draw(400)
    y_big, s_big = draw(8000)
    lo_s, hi_s = bootstrap_auc_ci(y_small, s_small, rounds=200)
    lo_b, hi_b = bootstrap_auc_ci(y_big, s_big, rounds=200)
    assert lo_s <= roc_auc_score(y_small, s_small) <= hi_s
    assert (hi_b - lo_b) < (hi_s - lo_s)


def _perf(auc: float, low: float, high: float) -> PerformanceResult:
    return PerformanceResult({"roc_auc": auc}, low, high, 0.2, 1000)


def test_performance_alert_needs_drop_and_exit_from_control_interval():
    control = _perf(0.78, 0.76, 0.80)
    assert not performance_alert(control, _perf(0.77, 0.75, 0.79))  # queda pequena
    wide = _perf(0.78, 0.70, 0.86)  # controle com IC largo (poucos dados)
    assert not performance_alert(wide, _perf(0.74, 0.68, 0.80))  # queda > 0,03, mas dentro do IC
    assert performance_alert(control, _perf(0.70, 0.68, 0.72))  # >0,03 e abaixo do IC
    assert not performance_alert(control, _perf(0.85, 0.83, 0.87))  # melhora nao alerta


def test_measure_returns_consistent_numbers():
    rng = np.random.default_rng(2)
    y = rng.integers(0, 2, 1500)
    score = np.clip(y * 0.3 + rng.random(1500) * 0.7, 0, 1)
    res = measure(y, score, threshold=0.5)
    assert res.n_rows == 1500
    assert res.default_rate == pytest.approx(y.mean())
    assert res.auc_ci_low <= res.metrics["roc_auc"] <= res.auc_ci_high
