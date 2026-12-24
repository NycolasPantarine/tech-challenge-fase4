"""Testes do nucleo de deteccao de drift (dados sinteticos, sem dependencia do dataset real)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from credito import config
from credito.drift import (
    chi2_test,
    domain_classifier_auc,
    feature_drift_table,
    ks_test,
    psi,
    psi_level,
    summarize,
)


@pytest.fixture
def frames(clean_frame, other_clean_frame):
    return clean_frame, other_clean_frame


def test_psi_identical_is_zero():
    s = pd.Series([0, 0, 1, 1, 2, 2, 2, 3] * 50)
    assert psi(s, s.copy()) == pytest.approx(0.0, abs=1e-12)


def test_psi_matches_hand_calculation():
    ref = pd.Series([0] * 500 + [1] * 500)
    cur = pd.Series([0] * 700 + [1] * 300)
    # (0,7-0,5)*ln(0,7/0,5) + (0,3-0,5)*ln(0,3/0,5) = 0,16946
    assert psi(ref, cur) == pytest.approx(0.16946, abs=1e-4)


def test_psi_is_symmetric():
    ref = pd.Series([0] * 500 + [1] * 500)
    cur = pd.Series([0] * 700 + [1] * 300)
    assert psi(ref, cur) == pytest.approx(psi(cur, ref), abs=1e-9)


def test_psi_new_category_in_production_is_high():
    ref = pd.Series([1, 2, 3] * 300)
    cur = pd.Series([1, 2, 3, 9] * 300)
    assert psi(ref, cur, discrete=True) >= config.PSI_HIGH


def test_psi_continuous_grows_with_shift():
    rng = np.random.default_rng(0)
    ref = pd.Series(rng.normal(0, 1, 5000))
    values = [psi(ref, pd.Series(rng.normal(shift, 1, 5000))) for shift in (0.0, 0.3, 0.6, 1.0)]
    assert values == sorted(values)
    assert values[0] < config.PSI_MODERATE < config.PSI_HIGH < values[-1]


@pytest.mark.parametrize(
    ("value", "level"),
    [
        (0.0, "estavel"),
        (0.0999, "estavel"),
        (0.10, "moderado"),
        (0.2499, "moderado"),
        (0.25, "alto"),
    ],
)
def test_psi_level_boundaries(value: float, level: str):
    assert psi_level(value) == level


def test_ks_detects_shift_and_ignores_noise():
    rng = np.random.default_rng(1)
    a = pd.Series(rng.normal(0, 1, 4000))
    same = pd.Series(rng.normal(0, 1, 4000))
    shifted = pd.Series(rng.normal(0.5, 1, 4000))
    assert ks_test(a, same)[1] > 0.01
    d, p = ks_test(a, shifted)
    assert p < 1e-10
    assert d > 0.15


def test_chi2_cramers_v_in_unit_interval_and_detects_change():
    ref = pd.Series([1] * 600 + [2] * 400)
    cur = pd.Series([1] * 300 + [2] * 700)
    v, p = chi2_test(ref, cur)
    assert 0.0 < v <= 1.0
    assert p < 1e-10
    v0, _ = chi2_test(ref, ref.copy())
    assert v0 == pytest.approx(0.0, abs=1e-9)


def test_feature_drift_table_same_distribution_has_no_alarm(frames):
    ref, other = frames
    table = feature_drift_table(ref, other)
    assert len(table) == len(config.MONITORED_COLS)
    assert set(table["psi_level"]) == {"estavel"}


def test_feature_drift_table_flags_only_the_shifted_column(frames):
    ref, other = frames
    shifted = other.copy()
    shifted["PAY_1"] = shifted["PAY_1"] + 2
    table = feature_drift_table(ref, shifted).set_index("feature")
    assert table.loc["PAY_1", "psi_level"] == "alto"
    assert bool(table.loc["PAY_1", "test_significant"])
    others = table.drop(index="PAY_1")
    assert (others["psi_level"] == "estavel").all()


def test_domain_classifier_auc_near_half_when_same_and_high_when_shifted(frames):
    ref, other = frames
    assert domain_classifier_auc(ref, other) < 0.56
    shifted = other.copy()
    shifted["LIMIT_BAL"] = shifted["LIMIT_BAL"] + 1_000_000
    assert domain_classifier_auc(ref, shifted) > 0.95


def test_summarize_counts(frames):
    ref, other = frames
    shifted = other.copy()
    shifted["PAY_1"] = shifted["PAY_1"] + 2
    summary = summarize(feature_drift_table(ref, shifted), domain_auc=0.8, score_psi=0.2)
    assert summary.n_high == 1
    assert summary.drifted_features == ["PAY_1"]
    assert summary.any_drift
    clean = summarize(feature_drift_table(ref, other), domain_auc=0.5)
    assert not clean.any_drift


def test_bonferroni_keeps_family_wise_false_positive_rate_low(clean_frame, clean_frame_factory):
    """Sem drift real, o alarme de teste deve ser raro: Bonferroni limita a ~5% por lote.

    Com 20 lotes independentes esperam-se ~1 lote com algum alarme por acaso; mais que 3 indicaria
    que a correcao ou o tamanho de efeito minimo deixaram de funcionar. O PSI nunca deve disparar.
    """
    batches_with_alarm = 0
    for seed in range(1, 21):
        table = feature_drift_table(clean_frame, clean_frame_factory(2000, seed))
        assert set(table["psi_level"]) == {"estavel"}
        batches_with_alarm += int(table["test_significant"].any())
    assert batches_with_alarm <= 3


def test_bonferroni_correction_is_applied(clean_frame_factory):
    """Deslocamento cujo p-valor (~0,004) passaria em alfa=0,05, mas nao em 0,05/23."""
    ref = clean_frame_factory(2000, 0)
    cur = clean_frame_factory(2000, 1)
    cur["LIMIT_BAL"] = cur["LIMIT_BAL"] + 25_000
    d, p = ks_test(ref["LIMIT_BAL"], cur["LIMIT_BAL"])
    corrected = config.TEST_ALPHA / len(config.MONITORED_COLS)
    assert corrected < p < config.TEST_ALPHA  # pre-condicao: so a correcao muda a decisao
    assert d >= config.MIN_EFFECT_SIZE
    row = feature_drift_table(ref, cur).set_index("feature").loc["LIMIT_BAL"]
    assert not bool(row["test_significant"])


def test_minimum_effect_size_filters_statistically_significant_but_tiny_shift(clean_frame_factory):
    """Com muitos dados, qualquer diferenca vira 'significativa'; o tamanho de efeito segura."""
    ref = clean_frame_factory(40_000, 0)
    cur = clean_frame_factory(40_000, 1)
    cur["LIMIT_BAL"] = cur["LIMIT_BAL"] + 15_000
    d, p = ks_test(ref["LIMIT_BAL"], cur["LIMIT_BAL"])
    assert p < 1e-6  # pre-condicao: o p-valor sozinho acusaria drift
    assert d < config.MIN_EFFECT_SIZE
    row = feature_drift_table(ref, cur).set_index("feature").loc["LIMIT_BAL"]
    assert not bool(row["test_significant"])
