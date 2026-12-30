"""Verifica o stack em containers (API + Prometheus + Grafana) consultando a API de cada um.

Sem dependencias externas (so biblioteca padrao). Imprime uma linha OK/FALHA por checagem e sai com
codigo 1 se alguma falhar. Com --expect-alerts, confere que exatamente esses alertas estao em
`firing` no Prometheus (rode antes scripts/replay_production.py).
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RULE_NAME = "CreditoAlerta"
DASHBOARD_UID = "credito-monitor"
DASHBOARD_FILE = ROOT / "observability" / "grafana" / "dashboards" / "credito.json"


def parse_env_text(text: str) -> dict[str, str]:
    """Le um .env simples (CHAVE=valor, # comentarios), sem expandir variaveis."""
    values: dict[str, str] = {}
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        values[key.strip()] = value.strip().strip("\"'")
    return values


def dashboard_signature(dashboard: dict) -> dict[str, tuple[str, ...]]:
    """Painel (titulo) -> consultas. E o que importa para saber se dois dashboards sao o mesmo."""
    return {
        panel["title"]: tuple(t["expr"] for t in panel.get("targets", []))
        for panel in dashboard.get("panels", [])
    }


def diff_dashboards(served: dict, versioned: dict) -> list[str]:
    """Titulos dos paineis que diferem entre o dashboard servido e o do repositorio."""
    a, b = dashboard_signature(served), dashboard_signature(versioned)
    return sorted(title for title in a.keys() | b.keys() if a.get(title) != b.get(title))


def compare_alerts(firing: set[str], expected: set[str]) -> tuple[bool, str]:
    missing, extra = sorted(expected - firing), sorted(firing - expected)
    if not missing and not extra:
        return True, f"firing = {sorted(firing) or '-'}"
    return False, f"faltando: {missing or '-'}; a mais: {extra or '-'}"


def _get_json(url: str, headers: dict[str, str] | None = None, timeout: float = 10) -> dict:
    request = urllib.request.Request(url, headers=headers or {})  # noqa: S310 (URL local)
    with urllib.request.urlopen(request, timeout=timeout) as response:  # noqa: S310
        return json.loads(response.read().decode("utf-8"))


def _wait(check: Callable[[], tuple[bool, str]], seconds: float) -> tuple[bool, str]:
    deadline = time.monotonic() + seconds
    last = (False, "sem resposta")
    while True:
        try:
            last = check()
        except (urllib.error.URLError, OSError, ValueError, KeyError) as exc:
            last = (False, f"{type(exc).__name__}")
        if last[0] or time.monotonic() >= deadline:
            return last
        time.sleep(3)


def _prom_query(base: str, query: str) -> list[dict]:
    url = f"{base}/api/v1/query?{urllib.parse.urlencode({'query': query})}"
    return _get_json(url)["data"]["result"]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--api", default="http://127.0.0.1:8000")
    parser.add_argument("--prometheus", default="http://127.0.0.1:9090")
    parser.add_argument("--grafana", default="http://127.0.0.1:3000")
    parser.add_argument("--expect-alerts", default=None, help="lista separada por virgula")
    parser.add_argument("--wait", type=float, default=90, help="segundos de espera por checagem")
    args = parser.parse_args()

    password = os.environ.get("GRAFANA_ADMIN_PASSWORD")
    env_file = ROOT / ".env"
    if not password and env_file.exists():
        password = parse_env_text(env_file.read_text(encoding="utf-8")).get(
            "GRAFANA_ADMIN_PASSWORD"
        )
    auth = {}
    if password:
        token = base64.b64encode(f"admin:{password}".encode()).decode()
        auth = {"Authorization": f"Basic {token}"}

    def api_health() -> tuple[bool, str]:
        body = _get_json(f"{args.api}/health")
        return body.get("status") == "ok", f"modelo {body.get('model_version')}"

    def target_up() -> tuple[bool, str]:
        targets = _get_json(f"{args.prometheus}/api/v1/targets")["data"]["activeTargets"]
        health = {t["labels"]["job"]: t["health"] for t in targets}
        return health.get("credito-api") == "up", f"credito-api = {health.get('credito-api')}"

    def metric_present() -> tuple[bool, str]:
        result = _prom_query(args.prometheus, "credito_model_info")
        return bool(result), f"{len(result)} serie(s)"

    def rule_loaded() -> tuple[bool, str]:
        groups = _get_json(f"{args.prometheus}/api/v1/rules")["data"]["groups"]
        names = {r["name"] for g in groups for r in g["rules"]}
        return RULE_NAME in names, f"regras: {sorted(names)}"

    def grafana_health() -> tuple[bool, str]:
        body = _get_json(f"{args.grafana}/api/health")
        return body.get("database") == "ok", f"versao {body.get('version')}"

    def grafana_datasource() -> tuple[bool, str]:
        items = _get_json(f"{args.grafana}/api/datasources", auth)
        found = [d["name"] for d in items if d.get("uid") == "prometheus"]
        return bool(found), f"datasource(s): {found or '-'}"

    def grafana_dashboard() -> tuple[bool, str]:
        items = _get_json(f"{args.grafana}/api/search?query=cr%C3%A9dito", auth)
        uids = [i["uid"] for i in items]
        return DASHBOARD_UID in uids, f"dashboards: {uids or '-'}"

    def grafana_dashboard_in_sync() -> tuple[bool, str]:
        served = _get_json(f"{args.grafana}/api/dashboards/uid/{DASHBOARD_UID}", auth)["dashboard"]
        versioned = json.loads(DASHBOARD_FILE.read_text(encoding="utf-8"))
        different = diff_dashboards(served, versioned)
        if not different:
            return True, "consultas iguais as do arquivo versionado"
        return False, f"paineis diferentes: {different}. Rode: docker compose restart grafana"

    checks: list[tuple[str, Callable[[], tuple[bool, str]]]] = [
        ("API saudavel", api_health),
        ("Prometheus coleta a API (alvo up)", target_up),
        ("Metrica credito_model_info presente", metric_present),
        ("Regra de alerta carregada", rule_loaded),
        ("Grafana saudavel", grafana_health),
    ]
    if auth:
        checks += [
            ("Grafana: datasource provisionado", grafana_datasource),
            ("Grafana: dashboard provisionado", grafana_dashboard),
            ("Grafana: dashboard servido = arquivo do repositorio", grafana_dashboard_in_sync),
        ]
    else:
        print("[PULADO] checagens autenticadas do Grafana: defina GRAFANA_ADMIN_PASSWORD ou .env")

    if args.expect_alerts is not None:
        expected = {a.strip() for a in args.expect_alerts.split(",") if a.strip()}

        def alerts_firing() -> tuple[bool, str]:
            series = _prom_query(
                args.prometheus, f'ALERTS{{alertname="{RULE_NAME}",alertstate="firing"}}'
            )
            return compare_alerts({s["metric"]["rule"] for s in series}, expected)

        checks.append(("Alertas em firing = esperado", alerts_firing))

    failures = 0
    for position, (name, check) in enumerate(checks):
        ok, detail = _wait(check, args.wait)
        failures += not ok
        print(f"[{'OK' if ok else 'FALHA'}] {name}: {detail}")
        if position == 0 and not ok:  # API fora do ar: o resto so repetiria a espera
            print(
                "RESULTADO: API inacessivel; veja `docker compose ps` e `docker compose logs api`"
            )
            return 1
    print("RESULTADO:", "stack verificado" if not failures else f"{failures} FALHA(S)")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
