from __future__ import annotations

import json

import pandas as pd
import pytest

from credito import config
from credito.contract import (
    ContractViolationError,
    Status,
    build_schema,
    enforce,
    validate_batch,
)
from credito.reporting import render_html, write_json
from credito.scenarios import SCENARIOS, build_all


@pytest.fixture
def batches(clean_frame):
    return build_all(clean_frame)


@pytest.mark.parametrize("scenario", SCENARIOS, ids=lambda s: s.name)
def test_scenario_produces_expected_status(scenario, batches):
    report, passed, quarantined = validate_batch(batches[scenario.name], labeled=scenario.labeled)
    assert report.status is scenario.expected, report.block_reasons
    assert len(passed) + len(quarantined) == report.n_rows


def test_clean_batch_passes_in_both_modes(clean_frame):
    labeled, _, _ = validate_batch(clean_frame, labeled=True)
    ingestion, _, _ = validate_batch(clean_frame.drop(columns=[config.TARGET_COL]))
    assert labeled.status is Status.PASSED
    assert ingestion.status is Status.PASSED


def test_ingestion_mode_rejects_target_column(clean_frame):
    report, _, _ = validate_batch(clean_frame, labeled=False)
    assert report.status is Status.BLOCKED
    assert any(v.layer == "estrutural" and "default" in v.examples for v in report.violations)


def test_labeled_mode_requires_target(clean_frame):
    report, _, _ = validate_batch(clean_frame.drop(columns=[config.TARGET_COL]), labeled=True)
    assert report.status is Status.BLOCKED


def test_blocked_batch_approves_no_rows(batches):
    report, passed, quarantined = validate_batch(batches["coluna_renomeada"])
    assert report.status is Status.BLOCKED
    assert len(passed) == 0
    assert len(quarantined) == report.n_rows


def test_wrong_dtype_is_structural_even_when_caused_by_nulls(batches):
    report, _, _ = validate_batch(batches["nulos"])
    assert report.status is Status.BLOCKED
    assert any(v.layer == "estrutural" and v.column == "AGE" for v in report.violations)
    assert "violação estrutural (colunas, nomes ou tipos)" in report.block_reasons


def test_quarantine_isolates_only_bad_rows(batches):
    report, passed, quarantined = validate_batch(batches["poucas_linhas_ruins"])
    assert report.status is Status.PASSED_WITH_QUARANTINE
    assert 0 < len(quarantined) <= 10
    assert validate_batch(passed)[0].status is Status.PASSED  # o que passou esta realmente limpo


def test_row_rate_threshold_blocks_whole_batch(batches):
    report, _, _ = validate_batch(batches["muitas_linhas_ruins"])
    assert report.status is Status.BLOCKED
    assert report.row_violation_rate > config.MAX_ROW_VIOLATION_RATE


def test_undocumented_categories_surge_blocks_even_though_values_are_in_domain(batches):
    report, _, _ = validate_batch(batches["categorias_nao_documentadas"])
    assert report.status is Status.BLOCKED
    assert not any(v.layer == "linha" for v in report.violations)  # nenhuma linha invalida
    assert any(v.layer == "lote" and v.column == "EDUCATION" for v in report.violations)


def test_warnings_never_block(batches):
    report, passed, _ = validate_batch(batches["somente_alertas"])
    assert report.status is Status.PASSED
    assert report.warnings
    assert len(passed) == report.n_rows


def test_undocumented_categories_within_limit_are_accepted(clean_frame):
    df = clean_frame.copy()
    df.loc[:5, "EDUCATION"] = 5  # 6 linhas em 2.000 (0,3%), abaixo do limite
    assert validate_batch(df, labeled=True)[0].status is Status.PASSED


def test_negative_bills_are_valid_credits(clean_frame):
    df = clean_frame.copy()
    df.loc[0, "BILL_AMT1"] = -100_000
    assert validate_batch(df, labeled=True)[0].status is Status.PASSED


def test_enforce_raises_with_report_and_returns_passed_rows(batches):
    with pytest.raises(ContractViolationError) as exc:
        enforce(batches["coluna_renomeada"])
    assert exc.value.report.status is Status.BLOCKED
    assert len(enforce(batches["poucas_linhas_ruins"])) < len(batches["poucas_linhas_ruins"])


def test_schema_is_strict_and_has_no_coercion():
    schema = build_schema(labeled=False)
    assert schema.strict is True
    assert all(not col.coerce for col in schema.columns.values())


def test_report_is_json_serializable(batches, tmp_path):
    report, _, _ = validate_batch(batches["muitas_linhas_ruins"])
    path = tmp_path / "r.json"
    write_json(report, path)
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["status"] == "BLOCKED"
    assert data["contract_version"] == config.CONTRACT_VERSION


def test_html_report_escapes_content(batches):
    report, _, _ = validate_batch(batches["coluna_renomeada"])
    page = render_html([("<script>x</script>", "d", Status.BLOCKED, report)])
    assert "<script>x</script>" not in page
    assert "&lt;script&gt;" in page
    assert "BLOCKED" in page


def test_validate_does_not_mutate_input(clean_frame):
    before = clean_frame.copy()
    validate_batch(clean_frame, labeled=True)
    pd.testing.assert_frame_equal(clean_frame, before)
