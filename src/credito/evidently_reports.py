"""Relatorios Evidently (HTML) comparando referencia x producao simulada.

API usada: evidently 0.7.x (`from evidently import Report`, `evidently.presets`). Os exemplos das
aulas usam `evidently.metric_preset`, que NAO existe nesta versao (ver docs/decisoes_tecnicas.md).
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from evidently import BinaryClassification, DataDefinition, Dataset, Report
from evidently.presets import ClassificationPreset, DataDriftPreset

from credito import config
from credito.modeling import predict_proba

SCORE_COL = "score"
PRED_COL = "pred"


def _with_predictions(df: pd.DataFrame, model: object, threshold: float) -> pd.DataFrame:
    out = df[[*config.MONITORED_COLS, config.TARGET_COL]].copy()
    out[SCORE_COL] = predict_proba(model, df)
    out[PRED_COL] = (out[SCORE_COL] >= threshold).astype(int)
    return out


def _dataset(df: pd.DataFrame) -> Dataset:
    nominal = [c for c in config.NOMINAL_COLS if c in df.columns]
    numeric = [c for c in config.MONITORED_COLS if c not in nominal] + [SCORE_COL]
    definition = DataDefinition(
        numerical_columns=numeric,
        categorical_columns=nominal,
        classification=[
            BinaryClassification(
                target=config.TARGET_COL,
                prediction_labels=PRED_COL,
                prediction_probas=SCORE_COL,
                pos_label=1,
            )
        ],
    )
    return Dataset.from_pandas(df, data_definition=definition)


def build_report(
    reference: pd.DataFrame,
    current: pd.DataFrame,
    model: object,
    threshold: float,
    out_path: Path,
) -> dict:
    """Gera o HTML em `out_path` e devolve o dicionario do Evidently (para conferencia)."""
    ref = _dataset(_with_predictions(reference, model, threshold))
    cur = _dataset(_with_predictions(current, model, threshold))
    columns = [*config.MONITORED_COLS, SCORE_COL]
    report = Report([DataDriftPreset(columns=columns), ClassificationPreset()])
    snapshot = report.run(cur, ref)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    snapshot.save_html(str(out_path))
    return snapshot.dict()
