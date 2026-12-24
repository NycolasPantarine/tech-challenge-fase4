"""Roda os cenarios de drift, confronta com as expectativas declaradas e grava as evidencias.

Sai com codigo 1 se qualquer expectativa falhar. Saidas: reports/drift/<cenario>.json,
reports/drift/index.html e data/simulated/<cenario>.csv (nao versionado).
"""

from __future__ import annotations

import sys

from credito import config
from credito.data import load_split
from credito.drift_reporting import render_index, scenario_to_dict, write_data_json
from credito.drift_scenarios import SCENARIOS, evaluate_batch, scenario_rng
from credito.modeling import load_model
from credito.reporting import write_html


def main() -> int:
    reference = load_split(config.REFERENCE_NAME)
    clean = load_split(config.PRODUCTION_CLEAN_NAME)
    source = load_split(config.PRODUCTION_DRIFT_NAME)
    model, meta = load_model()
    threshold = meta["threshold"]

    simulated_dir = config.SIMULATED_DIR
    simulated_dir.mkdir(parents=True, exist_ok=True)

    control_performance = None
    results, failures = [], 0
    for sc in SCENARIOS:
        batch = sc.build(reference, clean, source, scenario_rng(sc))
        batch.to_csv(simulated_dir / f"{sc.name}.csv", index=False, lineterminator="\n")
        ev = evaluate_batch(reference, batch, model, threshold, control_performance)
        if sc.name == "controle":  # a base de comparacao do desempenho
            control_performance = ev.performance
        checks = [(text, bool(pred(ev))) for text, pred in sc.expectations]
        data = scenario_to_dict(sc, ev, checks, len(batch))
        write_data_json(data, config.DRIFT_REPORTS_DIR / f"{sc.name}.json")
        results.append(data)

        print(f"\n== {sc.name} (n={len(batch)}) ==")
        for text, ok in checks:
            print(f"  [{'OK' if ok else 'FALHA'}] {text}")
            failures += not ok

    print("\nRESUMO (confira com a tabela da secao 4 do README):")
    header = ["cenario", "alto", "mod", "testes", "dominio", "scorePSI", "AUC", "alerta"]
    print(f"{header[0]:<16}" + "".join(f"{h:>9}" for h in header[1:]))
    for r in results:
        d, p = r["drift"], r["performance"]
        print(
            f"{r['scenario']:<16}{d['n_high']:>9}{d['n_moderate']:>9}{d['n_test_significant']:>9}"
            f"{d['domain_auc']:>9.3f}{d['score_psi']:>9.3f}{p['roc_auc']:>9.3f}"
            f"{'SIM' if p['alert'] else 'nao':>9}"
        )

    write_html(render_index(results), config.DRIFT_REPORTS_DIR / "index.html")
    print(f"\nRelatorio: {config.DRIFT_REPORTS_DIR / 'index.html'}")
    print(
        "RESULTADO:", "todas as expectativas atendidas" if not failures else f"{failures} FALHA(S)"
    )
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
