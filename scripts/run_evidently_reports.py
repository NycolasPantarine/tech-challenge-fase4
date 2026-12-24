"""Gera os relatorios HTML do Evidently (3 cenarios) e confere o veredito contra o controle.

Pre-requisito: scripts/run_drift_simulation.py (gera data/simulated/*.csv).
Saidas versionadas: reports/evidently/{covariate_forte,conceito,crise}.html (~5 MB cada).
O controle e gerado em arquivo temporario so para conferir que o Evidently nao da falso alarme.
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import pandas as pd

from credito import config
from credito.data import load_split
from credito.evidently_reports import build_report
from credito.modeling import load_model

VERSIONED = ["covariate_forte", "conceito", "crise"]


def drifted_share(snapshot: dict) -> float:
    for metric in snapshot["metrics"]:
        if str(metric["metric_name"]).startswith("DriftedColumnsCount"):
            return float(metric["value"]["share"])
    raise RuntimeError("DriftedColumnsCount nao encontrado no relatorio do Evidently")


def main() -> int:
    reference = load_split(config.REFERENCE_NAME)
    model, meta = load_model()
    threshold = meta["threshold"]
    shares: dict[str, float] = {}

    with tempfile.TemporaryDirectory() as tmp:
        control = load_split(config.PRODUCTION_CLEAN_NAME)
        snap = build_report(reference, control, model, threshold, Path(tmp) / "controle.html")
        shares["controle"] = drifted_share(snap)

    for name in VERSIONED:
        batch = pd.read_csv(config.SIMULATED_DIR / f"{name}.csv")
        out = config.EVIDENTLY_REPORTS_DIR / f"{name}.html"
        snap = build_report(reference, batch, model, threshold, out)
        shares[name] = drifted_share(snap)
        print(f"{name:<16} colunas com drift (Evidently): {shares[name]:.0%}  -> {out}")
    print(f"{'controle':<16} colunas com drift (Evidently): {shares['controle']:.0%}")

    problems = []
    if shares["controle"] > 0.05:
        problems.append("falso alarme no controle")
    if shares["covariate_forte"] < 0.5:
        problems.append("Evidently nao enxergou o covariate shift forte")
    if shares["conceito"] > 0.10:
        problems.append("Evidently marcou drift de variaveis no concept drift (X nao mudou)")
    for p in problems:
        print("FALHA:", p)
    print("RESULTADO:", "OK" if not problems else "FALHA")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
