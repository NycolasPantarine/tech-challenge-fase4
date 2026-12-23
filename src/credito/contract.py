"""Contrato de dados (Pandera) e politica de bloqueio em camadas.

Camadas:
1. ESTRUTURAL (colunas, nomes, tipos): qualquer falha bloqueia o lote inteiro.
2. LINHA (dominio, faixa, nulos, ID unico): linhas invalidas vao para quarentena; se a taxa
   passar de MAX_ROW_VIOLATION_RATE, o lote inteiro e bloqueado (sinal de problema a montante).
3. LOTE (proporcao de categorias não documentadas): acima do limite, bloqueia o lote.
4. ALERTAS (faixas amplas): registrados no relatorio, nunca bloqueiam.

O contrato valida estrutura e faixas. Ele NAO detecta drift: uma populacao que muda dentro
das faixas validas passa limpa (isso e papel do Bloco 3).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import StrEnum

import pandas as pd
import pandera.pandas as pa

from credito import config


class Status(StrEnum):
    PASSED = "PASSED"
    PASSED_WITH_QUARANTINE = "PASSED_WITH_QUARANTINE"
    BLOCKED = "BLOCKED"


def build_schema(labeled: bool) -> pa.DataFrameSchema:
    """Contrato de ingestao (sem alvo) ou da base rotulada (com `default`).

    Sem coercao de tipos: uma coluna que passa de inteiro para texto ou decimal deve FALHAR
    de forma ruidosa, e nao ser convertida em silencio.
    """
    lo, hi = config.LIMIT_BAL_RANGE
    age_lo, age_hi = config.AGE_RANGE
    columns: dict[str, pa.Column] = {
        config.ID_COL: pa.Column(int, pa.Check.ge(1), unique=True),
        "LIMIT_BAL": pa.Column(int, pa.Check.in_range(lo, hi)),
        "SEX": pa.Column(int, pa.Check.isin(config.DOMAIN_SEX)),
        "EDUCATION": pa.Column(int, pa.Check.isin(config.DOMAIN_EDUCATION)),
        "MARRIAGE": pa.Column(int, pa.Check.isin(config.DOMAIN_MARRIAGE)),
        "AGE": pa.Column(int, pa.Check.in_range(age_lo, age_hi)),
    }
    for col in config.PAY_STATUS_COLS:
        columns[col] = pa.Column(int, pa.Check.isin(config.DOMAIN_PAY_STATUS))
    for col in config.BILL_AMT_COLS:
        columns[col] = pa.Column(int)  # faixa so em alerta (faturas negativas sao creditos)
    for col in config.PAY_AMT_COLS:
        columns[col] = pa.Column(int, pa.Check.ge(0))
    if labeled:
        columns[config.TARGET_COL] = pa.Column(int, pa.Check.isin(config.DOMAIN_TARGET))
    return pa.DataFrameSchema(
        columns, strict=True, ordered=False, name=f"credito_v{config.CONTRACT_VERSION}"
    )


@dataclass
class Violation:
    layer: str  # estrutural | linha | lote
    column: str | None
    rule: str
    count: int
    examples: list[str] = field(default_factory=list)


@dataclass
class ValidationReport:
    contract_version: str
    mode: str  # ingestao | rotulado
    status: Status
    n_rows: int
    n_rows_passed: int
    n_rows_quarantined: int
    row_violation_rate: float
    block_reasons: list[str]
    violations: list[Violation]
    warnings: list[Violation]

    def to_dict(self) -> dict:
        d = asdict(self)
        d["status"] = self.status.value
        return d


_STRUCTURAL_RULES = {
    "column_in_schema": "coluna não prevista no contrato",
    "column_in_dataframe": "coluna obrigatória ausente",
}


def _examples(series: pd.Series, k: int = 3) -> list[str]:
    return [str(v) for v in series.head(k).tolist()]


def _collect_pandera(
    df: pd.DataFrame, schema: pa.DataFrameSchema
) -> tuple[list[Violation], set[int]]:
    """Roda o schema com lazy=True e separa violacoes estruturais das de linha."""
    try:
        schema.validate(df, lazy=True)
    except pa.errors.SchemaErrors as exc:
        cases = exc.failure_cases
    else:
        return [], set()

    violations: list[Violation] = []
    bad_rows: set[int] = set()
    for (context, column, check), grp in cases.groupby(
        ["schema_context", "column", "check"], dropna=False, sort=False
    ):
        has_index = grp["index"].notna().all()
        is_dtype = str(check).startswith("dtype(")  # tipo errado e sempre estrutural
        structural = context == "DataFrameSchema" or is_dtype or not has_index
        col = None if pd.isna(column) or context == "DataFrameSchema" else str(column)
        if structural:
            count = 1 if is_dtype else len(grp)
            examples = (
                [f"tipo recebido: {df[col].dtype}"]
                if is_dtype and col in df.columns
                else _examples(grp["failure_case"])
            )
            violations.append(
                Violation(
                    "estrutural",
                    col,
                    _STRUCTURAL_RULES.get(str(check), str(check)),
                    count,
                    examples,
                )
            )
        else:
            rows = {int(i) for i in grp["index"]}
            bad_rows |= rows
            violations.append(
                Violation("linha", col, str(check), len(rows), _examples(grp["failure_case"]))
            )
    return violations, bad_rows


def _batch_guardrails(df: pd.DataFrame) -> tuple[list[Violation], list[Violation]]:
    """Regras de lote (bloqueiam) e alertas (nao bloqueiam). Assume colunas presentes."""
    blocking: list[Violation] = []
    warns: list[Violation] = []

    share_edu = float(df["EDUCATION"].isin(config.UNDOCUMENTED_EDUCATION).mean())
    if share_edu > config.MAX_UNDOCUMENTED_EDUCATION_SHARE:
        blocking.append(
            Violation(
                "lote",
                "EDUCATION",
                f"categorias não documentadas {share_edu:.2%} > "
                f"{config.MAX_UNDOCUMENTED_EDUCATION_SHARE:.2%}",
                int(df["EDUCATION"].isin(config.UNDOCUMENTED_EDUCATION).sum()),
            )
        )
    share_mar = float(df["MARRIAGE"].isin(config.UNDOCUMENTED_MARRIAGE).mean())
    if share_mar > config.MAX_UNDOCUMENTED_MARRIAGE_SHARE:
        blocking.append(
            Violation(
                "lote",
                "MARRIAGE",
                f"categorias não documentadas {share_mar:.2%} > "
                f"{config.MAX_UNDOCUMENTED_MARRIAGE_SHARE:.2%}",
                int(df["MARRIAGE"].isin(config.UNDOCUMENTED_MARRIAGE).sum()),
            )
        )

    lo, hi = config.BILL_AMT_WARN_RANGE
    for col in config.BILL_AMT_COLS:
        out = df[(df[col] < lo) | (df[col] > hi)][col]
        if len(out):
            warns.append(
                Violation("alerta", col, f"fora de [{lo}, {hi}]", len(out), _examples(out))
            )
    off_grid = df[df["LIMIT_BAL"] % 1000 != 0]["LIMIT_BAL"]
    if len(off_grid):
        warns.append(
            Violation(
                "alerta", "LIMIT_BAL", "não múltiplo de 1.000", len(off_grid), _examples(off_grid)
            )
        )
    return blocking, warns


def validate_batch(
    df: pd.DataFrame, labeled: bool = False
) -> tuple[ValidationReport, pd.DataFrame, pd.DataFrame]:
    """Valida um lote. Devolve (relatorio, linhas aprovadas, linhas em quarentena).

    Se o lote for BLOQUEADO, nenhuma linha e aprovada: tudo vai para a quarentena.
    """
    df = df.reset_index(drop=True)
    schema = build_schema(labeled)
    violations, bad_rows = _collect_pandera(df, schema)
    structural = [v for v in violations if v.layer == "estrutural"]

    block_reasons: list[str] = []
    warns: list[Violation] = []
    n = len(df)

    if structural:
        block_reasons.append("violação estrutural (colunas, nomes ou tipos)")
    else:
        batch_block, warns = _batch_guardrails(df)
        violations.extend(batch_block)
        block_reasons.extend(f"lote: {v.column} {v.rule}" for v in batch_block)

    rate = len(bad_rows) / n if n else 0.0
    if not structural and rate > config.MAX_ROW_VIOLATION_RATE:
        block_reasons.append(
            f"taxa de linhas inválidas {rate:.2%} > {config.MAX_ROW_VIOLATION_RATE:.2%}"
        )

    if block_reasons:
        status = Status.BLOCKED
        passed = df.iloc[0:0]
        quarantined = df
    elif bad_rows:
        status = Status.PASSED_WITH_QUARANTINE
        mask = df.index.isin(sorted(bad_rows))
        passed, quarantined = df[~mask], df[mask]
    else:
        status = Status.PASSED
        passed, quarantined = df, df.iloc[0:0]

    report = ValidationReport(
        contract_version=config.CONTRACT_VERSION,
        mode="rotulado" if labeled else "ingestao",
        status=status,
        n_rows=n,
        n_rows_passed=len(passed),
        n_rows_quarantined=len(quarantined),
        row_violation_rate=round(rate, 6),
        block_reasons=block_reasons,
        violations=violations,
        warnings=warns,
    )
    return report, passed, quarantined


class ContractViolationError(RuntimeError):
    """Lote bloqueado pelo contrato de dados."""

    def __init__(self, report: ValidationReport):
        super().__init__("; ".join(report.block_reasons))
        self.report = report


def enforce(df: pd.DataFrame, labeled: bool = False) -> pd.DataFrame:
    """Valida e devolve so as linhas aprovadas; levanta ContractViolationError se bloqueado."""
    report, passed, _ = validate_batch(df, labeled)
    if report.status is Status.BLOCKED:
        raise ContractViolationError(report)
    return passed
