"""Leitura, padronizacao e divisao do dataset UCI Default of Credit Card Clients."""

from __future__ import annotations

import io
import zipfile
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from credito import config


class SchemaError(ValueError):
    """O arquivo lido nao tem o esquema esperado."""


def standardize_raw_frame(raw: pd.DataFrame) -> pd.DataFrame:
    """Padroniza nomes de colunas e confere o esquema minimo esperado.

    Esta NAO e a validacao de qualidade de dados (isso e o contrato do Bloco 2);
    apenas garante que o arquivo e o dataset certo antes de seguir.
    """
    df = raw.rename(columns=config.RAW_RENAMES)
    missing = [c for c in config.EXPECTED_COLUMNS if c not in df.columns]
    if missing:
        raise SchemaError(f"Colunas ausentes no arquivo: {missing}")
    df = df[config.EXPECTED_COLUMNS].copy()
    if df.isna().any().any():
        raise SchemaError("O arquivo original nao deveria ter nulos; confira a fonte.")
    return df.astype("int64").reset_index(drop=True)


def load_raw(path: Path = config.RAW_ZIP_PATH) -> pd.DataFrame:
    """Le o .xls (dentro do .zip da UCI, ou solto) e devolve o DataFrame padronizado."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"{path} nao encontrado. Rode: poetry run python scripts/download_data.py"
        )
    content: io.BytesIO | Path = path
    if path.suffix.lower() == ".zip":
        with zipfile.ZipFile(path) as zf:
            members = [n for n in zf.namelist() if n.lower().endswith(".xls")]
            if len(members) != 1:
                raise SchemaError(f"Esperava 1 arquivo .xls no zip, achei: {members}")
            content = io.BytesIO(zf.read(members[0]))
    # header=1: a linha 0 do arquivo traz rotulos X1..X23 e a linha 1 os nomes reais.
    raw = pd.read_excel(content, header=1, engine="calamine")
    return standardize_raw_frame(raw)


def split_datasets(df: pd.DataFrame, seed: int = config.RANDOM_SEED) -> dict[str, pd.DataFrame]:
    """Divide em referencia (70%), producao limpa (15%) e fonte da producao com drift (15%).

    Divisao aleatoria estratificada pelo alvo: o dataset nao tem ordem temporal, entao
    nao e possivel um corte por data (limitacao declarada no README).
    """
    # Tamanhos inteiros (round) evitam o erro de ponto flutuante de test_size=0.30
    # (ceil(9000.000000000002) = 9001) e deixam a divisao exata: 70% / 15% / 15%.
    n_total = len(df)
    n_reference = round(n_total * config.REFERENCE_FRAC)
    n_clean = round(n_total * config.PRODUCTION_CLEAN_FRAC)
    reference, holdout = train_test_split(
        df, train_size=n_reference, stratify=df[config.TARGET_COL], random_state=seed
    )
    production_clean, production_drift = train_test_split(
        holdout, train_size=n_clean, stratify=holdout[config.TARGET_COL], random_state=seed
    )
    return {
        config.REFERENCE_NAME: reference.sort_values(config.ID_COL).reset_index(drop=True),
        config.PRODUCTION_CLEAN_NAME: production_clean.sort_values(config.ID_COL).reset_index(
            drop=True
        ),
        config.PRODUCTION_DRIFT_NAME: production_drift.sort_values(config.ID_COL).reset_index(
            drop=True
        ),
    }


def split_reference(
    reference: pd.DataFrame, seed: int = config.RANDOM_SEED
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Separa a referencia em treino e validacao do modelo (estratificado)."""
    train, valid = train_test_split(
        reference,
        test_size=config.VALID_FRAC_OF_REFERENCE,
        stratify=reference[config.TARGET_COL],
        random_state=seed,
    )
    return train.reset_index(drop=True), valid.reset_index(drop=True)


def save_splits(splits: dict[str, pd.DataFrame], out_dir: Path = config.DATA_PROCESSED_DIR) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, frame in splits.items():
        frame.to_csv(out_dir / f"{name}.csv", index=False)


def load_split(name: str, in_dir: Path = config.DATA_PROCESSED_DIR) -> pd.DataFrame:
    path = in_dir / f"{name}.csv"
    if not path.exists():
        raise FileNotFoundError(
            f"{path} nao encontrado. Rode: poetry run python scripts/prepare_data.py"
        )
    return pd.read_csv(path)
