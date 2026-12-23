"""Modelos (regressao logistica e XGBoost), metricas e persistencia do modelo base."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

from credito import config
from credito.preprocess import model_matrix


def ks_statistic(y_true: np.ndarray, y_score: np.ndarray) -> tuple[float, float]:
    """KS (max TPR - FPR) e o limiar de score em que ocorre."""
    fpr, tpr, thresholds = roc_curve(y_true, y_score)
    idx = int(np.argmax(tpr - fpr))
    return float(tpr[idx] - fpr[idx]), float(thresholds[idx])


def evaluate(y_true: np.ndarray, y_score: np.ndarray, threshold: float) -> dict[str, float]:
    """Metricas independentes de limiar (AUC, KS, PR-AUC, Brier) e no limiar dado."""
    ks, _ = ks_statistic(y_true, y_score)
    y_pred = (y_score >= threshold).astype(int)
    return {
        "roc_auc": float(roc_auc_score(y_true, y_score)),
        "ks": ks,
        "pr_auc": float(average_precision_score(y_true, y_score)),
        "brier": float(brier_score_loss(y_true, y_score)),
        "threshold": float(threshold),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "positive_rate_pred": float(y_pred.mean()),
    }


def _preprocessor() -> ColumnTransformer:
    numeric = [c for c in config.MODEL_FEATURES if c not in config.ONE_HOT_COLS]
    return ColumnTransformer(
        [
            ("num", StandardScaler(), numeric),
            ("cat", OneHotEncoder(handle_unknown="ignore"), config.ONE_HOT_COLS),
        ]
    )


def build_logistic_regression(seed: int = config.RANDOM_SEED) -> Pipeline:
    return Pipeline(
        [
            ("prep", _preprocessor()),
            ("clf", LogisticRegression(max_iter=1000, random_state=seed)),
        ]
    )


def build_xgboost(seed: int = config.RANDOM_SEED, n_estimators: int = 400) -> XGBClassifier:
    return XGBClassifier(
        n_estimators=n_estimators,
        learning_rate=0.05,
        max_depth=4,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_weight=5,
        eval_metric="auc",
        early_stopping_rounds=30,
        tree_method="hist",
        n_jobs=2,
        random_state=seed,
    )


@dataclass
class TrainResult:
    chosen_model: str
    threshold: float
    validation: dict[str, dict[str, float]]  # metricas por modelo na validacao
    features: list[str]


def fit_and_select(
    train: pd.DataFrame,
    valid: pd.DataFrame,
    seed: int = config.RANDOM_SEED,
    n_estimators: int = 400,
) -> tuple[object, TrainResult]:
    """Treina os dois candidatos, escolhe pelo AUC de validacao e define o limiar (max KS)."""
    x_train, y_train = model_matrix(train), train[config.TARGET_COL].to_numpy()
    x_valid, y_valid = model_matrix(valid), valid[config.TARGET_COL].to_numpy()

    logreg = build_logistic_regression(seed).fit(x_train, y_train)
    xgb = build_xgboost(seed, n_estimators).fit(
        x_train, y_train, eval_set=[(x_valid, y_valid)], verbose=False
    )
    candidates = {"logistic_regression": logreg, "xgboost": xgb}

    scores = {name: m.predict_proba(x_valid)[:, 1] for name, m in candidates.items()}
    validation: dict[str, dict[str, float]] = {}
    for name, score in scores.items():
        _, thr = ks_statistic(y_valid, score)
        validation[name] = evaluate(y_valid, score, thr)

    chosen = max(validation, key=lambda n: validation[n]["roc_auc"])
    result = TrainResult(
        chosen_model=chosen,
        threshold=validation[chosen]["threshold"],
        validation=validation,
        features=list(config.MODEL_FEATURES),
    )
    return candidates[chosen], result


def predict_proba(model: object, df: pd.DataFrame) -> np.ndarray:
    """Probabilidade de inadimplencia (classe 1) para um lote bruto (aplica a limpeza)."""
    return model.predict_proba(model_matrix(df))[:, 1]  # type: ignore[attr-defined]


def save_model(model: object, result: TrainResult, models_dir: Path = config.MODELS_DIR) -> None:
    models_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, models_dir / "modelo_base.joblib")
    meta = asdict(result)
    (models_dir / "modelo_base.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8"
    )


def load_model(models_dir: Path = config.MODELS_DIR) -> tuple[object, dict]:
    """Carrega o modelo. So carregue arquivos .joblib gerados por este projeto (pickle)."""
    model = joblib.load(models_dir / "modelo_base.joblib")
    meta = json.loads((models_dir / "modelo_base.json").read_text(encoding="utf-8"))
    return model, meta
