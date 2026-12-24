"""Confronta cada cenario de drift com as expectativas DECLARADAS (dados e modelo reais).

Pulado quando o dataset processado ou o modelo nao existem (ex.: CI). Cada expectativa vira
um teste individual, entao uma regressao aponta exatamente qual afirmacao deixou de valer.
"""

from __future__ import annotations

import pytest

from credito import config
from credito.data import load_split
from credito.drift_scenarios import SCENARIOS, evaluate_batch, scenario_rng
from credito.modeling import load_model

_NEEDED = [
    config.DATA_PROCESSED_DIR / f"{config.REFERENCE_NAME}.csv",
    config.DATA_PROCESSED_DIR / f"{config.PRODUCTION_CLEAN_NAME}.csv",
    config.DATA_PROCESSED_DIR / f"{config.PRODUCTION_DRIFT_NAME}.csv",
    config.MODELS_DIR / "modelo_base.joblib",
]

pytestmark = pytest.mark.skipif(
    not all(p.exists() for p in _NEEDED), reason="dados processados ou modelo ausentes"
)


@pytest.fixture(scope="module")
def evaluations():
    reference = load_split(config.REFERENCE_NAME)
    clean = load_split(config.PRODUCTION_CLEAN_NAME)
    source = load_split(config.PRODUCTION_DRIFT_NAME)
    model, meta = load_model()
    control = None
    out = {}
    for sc in SCENARIOS:
        batch = sc.build(reference, clean, source, scenario_rng(sc))
        ev = evaluate_batch(reference, batch, model, meta["threshold"], control)
        if sc.name == "controle":
            control = ev.performance
        out[sc.name] = ev
    return out


_CASES = [(sc.name, text, pred) for sc in SCENARIOS for text, pred in sc.expectations]


@pytest.mark.parametrize(
    ("scenario", "text", "predicate"), _CASES, ids=[f"{c[0]}::{c[1]}" for c in _CASES]
)
def test_expectation(evaluations, scenario, text, predicate):
    assert predicate(evaluations[scenario]), f"{scenario}: {text}"
