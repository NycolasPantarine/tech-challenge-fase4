"""Roda todos os cenarios do contrato e grava as evidencias (JSON, quarentena e HTML).

Sai com codigo 1 se algum cenario produzir status diferente do esperado.
"""

from __future__ import annotations

import sys

from credito import config
from credito.contract import validate_batch
from credito.data import load_split
from credito.reporting import render_html, write_html, write_json
from credito.scenarios import SCENARIOS, build_all


def main() -> int:
    base = load_split(config.PRODUCTION_CLEAN_NAME)
    batches = build_all(base)
    config.QUARANTINE_DIR.mkdir(parents=True, exist_ok=True)

    results, divergences = [], 0
    for sc in SCENARIOS:
        report, _, quarantined = validate_batch(batches[sc.name], labeled=sc.labeled)
        write_json(report, config.VALIDATION_REPORTS_DIR / f"{sc.name}.json")
        if len(quarantined):
            quarantined.to_csv(config.QUARANTINE_DIR / f"{sc.name}.csv", index=False)
        ok = report.status is sc.expected
        divergences += not ok
        print(f"[{'OK' if ok else 'DIVERGE'}] {sc.name:<30} {report.status.value}")
        results.append((sc.name, sc.description, sc.expected, report))

    out = config.VALIDATION_REPORTS_DIR / "index.html"
    write_html(render_html(results), out)
    print(f"Relatorio HTML: {out}")
    return 1 if divergences else 0


if __name__ == "__main__":
    sys.exit(main())
