"""Reproduz trafego de producao contra a API: envia os cenarios de drift em sequencia.

Pre-requisitos: scripts/run_drift_simulation.py (gera data/simulated/*.csv) e a API no ar.
Por cenario: envia o lote em partes de 1000 linhas, envia os rotulos, pede a avaliacao do monitor
e confere se os alertas ativos sao exatamente os esperados. Sai com codigo 1 se divergir.
O cenario `bloqueado` fica por ultimo: o alerta de contrato dura 10 lotes e mascararia os demais.
"""

from __future__ import annotations

import argparse
import sys

import httpx
import pandas as pd

from credito import config

CHUNK = 1000
EXPECTED: dict[str, set[str]] = {
    "controle": set(),
    "covariate_leve": set(),
    "covariate_forte": {config.ALERT_DRIFT_HIGH},
    "conceito": {config.ALERT_AUC_DROP},
    "unidade_errada": {config.ALERT_DRIFT_HIGH},
    "crise": {config.ALERT_DRIFT_HIGH, config.ALERT_AUC_DROP},
}
# `bloqueado` nao tem conjunto fixo: lote bloqueado nao entra na janela, entao os demais alertas
# permanecem como estavam e apenas `lote_bloqueado` e acrescentado (ver main).
BLOCKED = "bloqueado"


def _rows(frame: pd.DataFrame) -> list[dict]:
    return frame.drop(columns=[config.TARGET_COL], errors="ignore").to_dict("records")


def _send_scenario(client: httpx.Client, name: str) -> str:
    path = config.SIMULATED_DIR / f"{name}.csv"
    if not path.exists():
        raise SystemExit(
            f"{path} nao existe. Rode: poetry run python scripts/run_drift_simulation.py"
        )
    frame = pd.read_csv(path)
    statuses: dict[str, int] = {}
    for start in range(0, len(frame), CHUNK):
        part = frame.iloc[start : start + CHUNK]
        response = client.post("/predict", json={"rows": _rows(part)})
        response.raise_for_status()
        status = response.json()["contract_status"]
        statuses[status] = statuses.get(status, 0) + 1
        labels = [
            {"id": int(i), "default": int(y)}
            for i, y in zip(part[config.ID_COL], part[config.TARGET_COL], strict=True)
        ]
        client.post("/labels", json={"labels": labels}).raise_for_status()
    return ", ".join(f"{k}={v}" for k, v in statuses.items())


def _send_blocked(client: httpx.Client) -> str:
    """Lote que viola o contrato: idade 5 em todas as linhas (acima de 1% de linhas invalidas)."""
    frame = pd.read_csv(config.SIMULATED_DIR / "controle.csv").head(300)
    frame["AGE"] = 5
    response = client.post("/predict", json={"rows": _rows(frame)})
    if response.status_code != 422:
        raise SystemExit(f"esperado 422 no lote bloqueado, veio {response.status_code}")
    return f"BLOCKED={1}"


def _active(client: httpx.Client) -> set[str]:
    result = client.post("/monitor/evaluate").json()
    return {a["rule"] for a in result["alerts"] if a["active"]}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--scenarios", nargs="*", default=[*EXPECTED, BLOCKED])
    args = parser.parse_args()

    divergences = 0
    with httpx.Client(base_url=args.url, timeout=120) as client:
        try:
            client.get("/health").raise_for_status()
        except httpx.HTTPError as exc:
            raise SystemExit(f"API inacessivel em {args.url}: {type(exc).__name__}") from exc
        for name in args.scenarios:
            before = _active(client)
            sent = _send_blocked(client) if name == BLOCKED else _send_scenario(client, name)
            active = _active(client)
            expected = before | {config.ALERT_CONTRACT_BLOCK} if name == BLOCKED else EXPECTED[name]
            ok = active == expected
            divergences += not ok
            print(f"[{'OK' if ok else 'DIVERGE'}] {name:<16} lotes: {sent}")
            print(
                f"      alertas ativos: {sorted(active) or '-'}"
                f" (esperado: {sorted(expected) or '-'})"
            )
    print(
        "RESULTADO:",
        "todos os cenarios como esperado" if not divergences else f"{divergences} DIVERGENCIA(S)",
    )
    return 1 if divergences else 0


if __name__ == "__main__":
    sys.exit(main())
