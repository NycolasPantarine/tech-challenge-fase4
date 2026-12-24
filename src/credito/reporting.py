"""Relatorios de validacao: JSON por lote e uma pagina HTML de evidencia."""

from __future__ import annotations

import html
import json
from datetime import UTC, datetime
from pathlib import Path

from credito.contract import Status, ValidationReport

_COLORS = {
    Status.PASSED: "#1a7f37",
    Status.PASSED_WITH_QUARANTINE: "#9a6700",
    Status.BLOCKED: "#cf222e",
}


def write_json(report: ValidationReport, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(report.to_dict(), indent=2, ensure_ascii=False) + "\n"
    # newline="\n": mesmo conteudo no Windows e no Linux, e termina com linha em branco
    # (exigencia do hook end-of-file-fixer do pre-commit).
    path.write_text(text, encoding="utf-8", newline="\n")


def _violation_rows(items) -> str:
    if not items:
        return "<p class='muted'>Nenhuma.</p>"
    rows = "".join(
        f"<tr><td>{html.escape(v.layer)}</td>"
        f"<td>{html.escape(v.column if v.column else '—')}</td>"
        f"<td>{html.escape(v.rule)}</td><td>{v.count}</td>"
        f"<td>{html.escape(', '.join(v.examples))}</td></tr>"
        for v in items
    )
    return (
        "<table><tr><th>Camada</th><th>Coluna</th><th>Regra</th><th>Qtd</th>"
        f"<th>Exemplos</th></tr>{rows}</table>"
    )


def write_html(page: str, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(page.rstrip("\n") + "\n", encoding="utf-8", newline="\n")


def render_html(results: list[tuple[str, str, Status, ValidationReport]]) -> str:
    """results: (nome, descricao, status esperado, relatorio)."""
    cards = []
    ok_all = True
    for name, desc, expected, rep in results:
        match = rep.status is expected
        ok_all &= match
        color = _COLORS[rep.status]
        reasons = "".join(f"<li>{html.escape(r)}</li>" for r in rep.block_reasons)
        reasons_html = f"<p><b>Motivo do bloqueio:</b></p><ul>{reasons}</ul>" if reasons else ""
        cards.append(
            f"<section><h2>{html.escape(name)} "
            f"<span class='tag' style='background:{color}'>{rep.status.value}</span> "
            f"<span class='muted'>(esperado: {expected.value} {'OK' if match else 'DIVERGENTE'})"
            f"</span></h2><p>{html.escape(desc)}</p>"
            f"<p>Linhas: {rep.n_rows} | aprovadas: {rep.n_rows_passed} | quarentena: "
            f"{rep.n_rows_quarantined} | taxa inválida: {rep.row_violation_rate:.2%}</p>"
            f"{reasons_html}<h3>Violações</h3>{_violation_rows(rep.violations)}"
            f"<h3>Alertas (não bloqueiam)</h3>{_violation_rows(rep.warnings)}</section>"
        )
    stamp = datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC")
    summary = "TODOS os cenários se comportaram como esperado." if ok_all else "HÁ DIVERGÊNCIAS."
    return (
        "<!doctype html><html lang='pt-BR'><head><meta charset='utf-8'>"
        "<title>Contrato de dados - evidência</title><style>"
        "body{font-family:system-ui,sans-serif;max-width:980px;margin:2rem auto;padding:0 1rem;"
        "color:#1f2328}section{border:1px solid #d0d7de;border-radius:8px;padding:1rem 1.25rem;"
        "margin:1rem 0}h2{font-size:1.1rem}.tag{color:#fff;padding:2px 8px;border-radius:12px;"
        "font-size:.8rem}.muted{color:#656d76;font-size:.85rem;font-weight:normal}"
        "table{border-collapse:collapse;width:100%;font-size:.85rem}th,td{border:1px solid #d0d7de;"
        "padding:4px 8px;text-align:left}th{background:#f6f8fa}</style></head><body>"
        f"<h1>Contrato de dados: evidência de bloqueio</h1><p>Gerado em {stamp}. "
        f"<b>{summary}</b></p>{''.join(cards)}</body></html>"
    )
