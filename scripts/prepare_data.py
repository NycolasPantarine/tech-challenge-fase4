"""Le o dataset bruto, divide em referencia/producao e salva em data/processed/."""

from __future__ import annotations

import sys

from credito import config
from credito.data import load_raw, save_splits, split_datasets


def main() -> int:
    df = load_raw()
    splits = split_datasets(df)
    save_splits(splits)
    print(f"Total: {len(df)} linhas | taxa de default: {df[config.TARGET_COL].mean():.4f}")
    for name, frame in splits.items():
        print(
            f"  {name:<24} {len(frame):>6} linhas | default: {frame[config.TARGET_COL].mean():.4f}"
        )
    print(f"Salvos em {config.DATA_PROCESSED_DIR}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
