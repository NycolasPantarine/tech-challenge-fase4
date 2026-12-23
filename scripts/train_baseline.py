"""Treina os candidatos, escolhe o modelo base e grava metricas em reports/."""

from __future__ import annotations

import json
import sys

from credito import config
from credito.data import load_split, split_reference
from credito.modeling import evaluate, fit_and_select, predict_proba, save_model


def main() -> int:
    reference = load_split(config.REFERENCE_NAME)
    clean = load_split(config.PRODUCTION_CLEAN_NAME)
    train, valid = split_reference(reference)

    model, result = fit_and_select(train, valid)
    # Teste final: producao limpa, nunca vista no treino nem na escolha do modelo.
    score = predict_proba(model, clean)
    test_metrics = evaluate(clean[config.TARGET_COL].to_numpy(), score, result.threshold)

    save_model(model, result)
    report = {
        "chosen_model": result.chosen_model,
        "threshold_max_ks_on_validation": result.threshold,
        "features": result.features,
        "sizes": {
            "train": len(train),
            "validation": len(valid),
            "test_production_clean": len(clean),
        },
        "validation": result.validation,
        "test_production_clean": test_metrics,
    }
    config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    out = config.REPORTS_DIR / "baseline_metrics.json"
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"Modelo escolhido: {result.chosen_model}")
    for name, m in result.validation.items():
        print(f"  [validacao] {name:<20} AUC={m['roc_auc']:.4f} KS={m['ks']:.4f}")
    print(
        f"  [teste: producao limpa] AUC={test_metrics['roc_auc']:.4f} KS={test_metrics['ks']:.4f}"
    )
    print(f"Metricas em {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
