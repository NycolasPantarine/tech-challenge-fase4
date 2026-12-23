"""Valida um arquivo CSV de lote contra o contrato. Codigo de saida 1 se BLOQUEADO.

Uso: python scripts/validate_batch.py caminho.csv [--labeled]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

from credito import config
from credito.contract import Status, validate_batch
from credito.reporting import write_json


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    parser.add_argument("--labeled", action="store_true", help="lote com a coluna `default`")
    args = parser.parse_args()

    report, _, quarantined = validate_batch(pd.read_csv(args.csv), labeled=args.labeled)
    write_json(report, config.VALIDATION_REPORTS_DIR / f"{args.csv.stem}.json")
    if len(quarantined):
        config.QUARANTINE_DIR.mkdir(parents=True, exist_ok=True)
        quarantined.to_csv(config.QUARANTINE_DIR / f"{args.csv.stem}.csv", index=False)

    print(
        f"{args.csv.name}: {report.status.value} | {report.n_rows} linhas | "
        f"aprovadas {report.n_rows_passed} | quarentena {report.n_rows_quarantined}"
    )
    for reason in report.block_reasons:
        print(f"  BLOQUEIO: {reason}")
    return 1 if report.status is Status.BLOCKED else 0


if __name__ == "__main__":
    sys.exit(main())
