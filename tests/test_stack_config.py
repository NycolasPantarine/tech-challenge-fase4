"""Garante, sem Docker, as propriedades de seguranca e consistencia da stack (Bloco 4c)."""

from __future__ import annotations

import importlib.util
import json
import re

import yaml

from credito import config
from credito.metrics import Metrics

ROOT = config.ROOT_DIR
COMPOSE = yaml.safe_load((ROOT / "docker-compose.yml").read_text(encoding="utf-8"))
DASHBOARD = json.loads(
    (ROOT / "observability/grafana/dashboards/credito.json").read_text(encoding="utf-8")
)


def _load_script(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_images_are_pinned_to_an_explicit_version():
    for name, service in COMPOSE["services"].items():
        image = service.get("image", "")
        if "build" in service:
            continue
        assert ":" in image and not image.endswith(":latest"), f"{name}: imagem sem versao fixa"
    dockerfile = (ROOT / "Dockerfile").read_text(encoding="utf-8")
    assert all(":latest" not in line for line in dockerfile.splitlines() if line.startswith("FROM"))


def test_ports_are_published_only_on_loopback():
    for name, service in COMPOSE["services"].items():
        for port in service.get("ports", []):
            assert str(port).startswith("127.0.0.1:"), f"{name}: porta exposta fora do loopback"


def test_every_service_has_a_memory_limit_and_drops_capabilities():
    for name, service in COMPOSE["services"].items():
        assert service.get("mem_limit"), f"{name}: sem limite de memoria"
        assert service.get("cap_drop") == ["ALL"], f"{name}: capabilities nao removidas"
        assert "no-new-privileges:true" in service.get("security_opt", [])


def test_api_mounts_model_and_data_read_only_and_runs_read_only():
    api = COMPOSE["services"]["api"]
    assert api["read_only"] is True
    mounts = [v for v in api["volumes"] if "/app/" in v]
    assert len(mounts) == 2 and all(v.endswith(":ro") for v in mounts)


def test_grafana_password_is_required_and_not_in_the_repo():
    env = COMPOSE["services"]["grafana"]["environment"]
    assert env["GF_SECURITY_ADMIN_PASSWORD"].startswith("${GRAFANA_ADMIN_PASSWORD:?")
    assert env["GF_AUTH_ANONYMOUS_ENABLED"] == "false"
    assert (ROOT / ".env.example").exists()
    gitignore = (ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()
    assert "/.env" in gitignore and "!/.env.example" in gitignore


def test_dockerfile_runs_as_non_root_and_copies_only_source():
    lines = (ROOT / "Dockerfile").read_text(encoding="utf-8").splitlines()
    assert any(line.strip() == "USER app" for line in lines)
    copies = [line for line in lines if line.startswith("COPY") and "--from" not in line]
    assert all("models" not in c and "data" not in c and ". ." not in c for c in copies), (
        "modelo, dados ou o contexto inteiro nao podem ser copiados para a imagem"
    )
    assert "--only main" in "\n".join(lines)
    assert any("https://deb.debian.org" in line for line in lines), "apt precisa usar HTTPS"
    assert not any("apt-get" in line and "http://" in line for line in lines)


def test_dockerignore_keeps_private_material_out_of_the_build_context():
    entries = (ROOT / ".dockerignore").read_text(encoding="utf-8").splitlines()
    for required in (".env", "material_curso", "FASE 4", "data", "models", ".git"):
        assert required in entries, f".dockerignore sem {required}"


def test_prometheus_scrapes_the_api_and_alert_rule_only_reacts_to_the_gauge():
    scrape = yaml.safe_load(
        (ROOT / "observability/prometheus/prometheus.yml").read_text(encoding="utf-8")
    )
    assert scrape["scrape_configs"][0]["static_configs"][0]["targets"] == ["api:8000"]
    rules = yaml.safe_load(
        (ROOT / "observability/prometheus/alert_rules.yml").read_text(encoding="utf-8")
    )
    rule = rules["groups"][0]["rules"][0]
    assert rule["alert"] == "CreditoAlerta"
    assert rule["expr"] == "credito_alert_active == 1"
    assert rule["for"] == "0m"


def test_datasource_uid_matches_the_dashboard_panels():
    source = yaml.safe_load(
        (ROOT / "observability/grafana/provisioning/datasources/prometheus.yml").read_text(
            encoding="utf-8"
        )
    )["datasources"][0]
    assert source["url"] == "http://prometheus:9090"
    for panel in DASHBOARD["panels"]:
        assert panel["datasource"]["uid"] == source["uid"]
        assert all(t["datasource"]["uid"] == source["uid"] for t in panel["targets"])


def test_every_metric_in_the_dashboard_exists_in_the_registry():
    allowed: set[str] = set()
    for family in Metrics().registry.collect():
        for suffix in ("", "_total", "_bucket", "_sum", "_count", "_created"):
            allowed.add(family.name + suffix)
    used: set[str] = set()
    for panel in DASHBOARD["panels"]:
        for target in panel["targets"]:
            used |= set(re.findall(r"\bcredito_[a-z_]+", target["expr"]))
    assert used, "dashboard sem metricas"
    assert used <= allowed, f"metricas inexistentes no dashboard: {sorted(used - allowed)}"


def test_dashboard_has_stable_uid_and_alert_panels_for_every_rule():
    assert DASHBOARD["uid"] == "credito-monitor"
    exprs = " ".join(t["expr"] for p in DASHBOARD["panels"] for t in p["targets"])
    for rule in (config.ALERT_DRIFT_HIGH, config.ALERT_AUC_DROP, config.ALERT_CONTRACT_BLOCK):
        assert f'rule="{rule}"' in exprs


def test_check_stack_helpers():
    check = _load_script("check_stack")
    env = check.parse_env_text("# c\nGRAFANA_ADMIN_PASSWORD='abc=1'\n\nOUTRA=x\nlixo\n")
    assert env == {"GRAFANA_ADMIN_PASSWORD": "abc=1", "OUTRA": "x"}
    assert check.compare_alerts({"a", "b"}, {"a", "b"})[0] is True
    ok, detail = check.compare_alerts({"a", "c"}, {"a", "b"})
    assert not ok and "b" in detail and "c" in detail


def test_label_values_used_in_the_dashboard_are_the_ones_the_code_publishes():
    """Pega o erro `level="high"` (o codigo publica `alto`): nome certo, valor de rotulo errado."""
    metrics = Metrics()
    published_levels = {"alto", "moderado", "estavel"}
    assert published_levels == {
        s.labels["level"]
        for f in _publish_all_levels(metrics)
        for s in f.samples
        if s.name == "credito_drift_features"
    }
    exprs = " ".join(t["expr"] for p in DASHBOARD["panels"] for t in p["targets"])
    used = set(re.findall(r'credito_drift_features\{level="([a-z]+)"\}', exprs))
    assert used and used <= published_levels, f"niveis inexistentes no dashboard: {used}"


def _publish_all_levels(metrics: Metrics):
    from credito.monitor import MonitorResult  # noqa: F401 (documenta o contrato publicado)

    for level in ("alto", "moderado", "estavel"):
        metrics.psi_features.labels(level=level).set(1)
    return metrics.registry.collect()


def test_check_stack_detects_a_stale_dashboard_in_grafana():
    """Caso real: Grafana serviu o dashboard antigo (level="high") apos corrigir o arquivo."""
    check = _load_script("check_stack")
    stale = json.loads(json.dumps(DASHBOARD))
    for panel in stale["panels"]:
        for target in panel["targets"]:
            target["expr"] = target["expr"].replace('level="alto"', 'level="high"')
    assert check.diff_dashboards(DASHBOARD, DASHBOARD) == []
    assert check.diff_dashboards(stale, DASHBOARD) == ["Variáveis com PSI alto"]
    assert check.DASHBOARD_FILE.exists()


def test_api_limits_openmp_and_blas_threads():
    """Sem limite, a avaliacao do monitor chegou a 33-84 s (decisao 58)."""
    env = COMPOSE["services"]["api"]["environment"]
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        assert name in env, f"{name} ausente no servico api"
        assert 1 <= int(env[name]) <= 2, f"{name} deve ser 1 ou 2, esta {env[name]}"
