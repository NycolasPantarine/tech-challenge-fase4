"""Limpeza de categorias e selecao de colunas para o modelo."""

from __future__ import annotations

import pandas as pd

from credito import config


def clean_categories(df: pd.DataFrame) -> pd.DataFrame:
    """Agrupa categorias nao documentadas na fonte em 'outros'.

    EDUCATION 0/5/6 -> 4 (outros) e MARRIAGE 0 -> 3 (outros). Valores fora do conjunto
    conhecido NAO sao mascarados aqui: o contrato de dados (Bloco 2) deve barra-los
    antes de chegarem ao modelo.
    """
    out = df.copy()
    out["EDUCATION"] = out["EDUCATION"].replace(dict.fromkeys((0, 5, 6), config.EDUCATION_OTHERS))
    out["MARRIAGE"] = out["MARRIAGE"].replace({0: config.MARRIAGE_OTHERS})
    return out


def model_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """Colunas de entrada do modelo (sem ID, sem alvo, sem atributo protegido)."""
    return clean_categories(df)[config.MODEL_FEATURES]
