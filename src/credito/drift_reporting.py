"""Serializacao e pagina HTML (leve, autoral) dos cenarios de drift."""

from __future__ import annotations

import html
import json
from pathlib import Path

from credito.drift_scenarios import DriftScenario, Evaluation


def scenario_to_dict(
    scenario: DriftScenario, ev: Evaluation, checks: list[tuple[str, bool]], n_rows: int
) -> dict:
    s, p = ev.summary, ev.performance
    return {
        "scenario": scenario.name,
        "description": scenario.description,
        "n_rows": n_rows,
        "contract_status": ev.contract_status.value,
        "contract_warnings": ev.contract_warnings,
        "drift": {
            "n_features": s.n_features,
            "n_high": s.n_high,
            "n_moderate": s.n_moderate,
            "n_test_significant": s.n_test_significant,
            "drifted_features": s.drifted_features,
            "domain_auc": round(s.domain_auc, 4),
            "score_psi": None if s.score_psi is None else round(s.score_psi, 4),
        },
        "performance": {
            **{k: round(v, 4) for k, v in p.metrics.items()},
            "auc_ci95": [round(p.auc_ci_low, 4), round(p.auc_ci_high, 4)],
            "default_rate": round(p.default_rate, 4),
            "alert": ev.perf_alert,
        },
        "features": [
            {
                "feature": r.feature,
                "psi": round(r.psi, 4),
                "level": r.psi_level,
                "test": r.test,
                "effect_size": round(r.effect_size, 4),
                "p_value": float(f"{r.p_value:.3g}"),
                "significant": bool(r.test_significant),
            }
            for r in ev.table.itertuples()
        ],
        "expectations": [{"text": text, "met": ok} for text, ok in checks],
        "all_expectations_met": all(ok for _, ok in checks),
    }


def write_data_json(data: dict | list, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(data, indent=2, ensure_ascii=False) + "\n"
    path.write_text(text, encoding="utf-8", newline="\n")


def render_index(results: list[dict]) -> str:
    rows = []
    for r in results:
        d, p = r["drift"], r["performance"]
        color = "#1a7f37" if r["all_expectations_met"] else "#cf222e"
        checks = "".join(
            f"<li>{'✔' if c['met'] else '✘'} {html.escape(c['text'])}</li>"
            for c in r["expectations"]
        )
        alert = "<b style='color:#cf222e'>ALERTA</b>" if p["alert"] else "ok"
        top = (
            ", ".join(
                f"{f['feature']} ({f['psi']:.2f})"
                for f in sorted(r["features"], key=lambda f: -f["psi"])[:4]
                if f["level"] != "estavel"
            )
            or "—"
        )
        rows.append(
            f"<tr><td><b>{html.escape(r['scenario'])}</b><br>"
            f"<span class='m'>{html.escape(r['description'])}</span></td>"
            f"<td>{d['n_high']} alto / {d['n_moderate']} moderado<br>"
            f"<span class='m'>{html.escape(top)}</span></td>"
            f"<td>{d['n_test_significant']}/{d['n_features']}</td>"
            f"<td>{d['domain_auc']:.3f}</td><td>{d['score_psi']:.3f}</td>"
            f"<td>{p['roc_auc']:.4f}<br><span class='m'>IC95 [{p['auc_ci95'][0]:.3f}; "
            f"{p['auc_ci95'][1]:.3f}]</span><br>{alert}</td>"
            f"<td style='color:{color}'><ul>{checks}</ul></td></tr>"
        )
    return (
        "<!doctype html><html lang='pt-BR'><meta charset='utf-8'>"
        "<title>Simulação de drift — Fase 4</title>"
        "<style>body{font:14px system-ui;margin:2rem;max-width:1200px}"
        "table{border-collapse:collapse;width:100%}td,th{border:1px solid #ccc;padding:6px;"
        "vertical-align:top;text-align:left}th{background:#f3f3f3}.m{color:#666;font-size:12px}"
        "ul{margin:0;padding-left:1rem;list-style:none}</style>"
        "<h1>Simulação de drift — resultado esperado vs. observado</h1>"
        "<p>Limiares: PSI ≥ 0,10 moderado, ≥ 0,25 alto. Testes com Bonferroni e tamanho de "
        "efeito mínimo. Alerta de desempenho: queda de AUC &gt; 0,03 e fora do IC95 do controle. "
        "O concept drift é <b>simulado</b> (o dataset não tem datas).</p>"
        "<table><tr><th>Cenário</th><th>PSI por variável</th><th>Testes significativos</th>"
        "<th>AUC do classificador de domínio</th><th>PSI do score</th><th>AUC do modelo</th>"
        "<th>Expectativas declaradas</th></tr>" + "".join(rows) + "</table></html>\n"
    )
