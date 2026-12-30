"""Logs JSON: formato, idempotencia e, principalmente, a recusa de dados pessoais."""

from __future__ import annotations

import io
import json
import logging

import numpy as np
import pandas as pd
import pytest

from credito.observability import (
    SensitiveLogFieldError,
    configure_logging,
    log_event,
    new_request_id,
)


@pytest.fixture
def stream() -> io.StringIO:
    buffer = io.StringIO()
    configure_logging("INFO", buffer)
    return buffer


def _lines(stream: io.StringIO) -> list[dict]:
    return [json.loads(line) for line in stream.getvalue().splitlines()]


def test_each_event_is_one_json_line_with_required_keys(stream):
    log_event(logging.INFO, "batch_scored", request_id="abc", n_rows=10, latency_ms=12.5)
    (record,) = _lines(stream)
    assert record["event"] == "batch_scored"
    assert record["level"] == "INFO"
    assert record["logger"] == "credito"
    assert record["n_rows"] == 10
    assert record["ts"].endswith("+00:00")  # sempre UTC


def test_configure_logging_is_idempotent(stream):
    configure_logging("INFO", stream)
    configure_logging("INFO", stream)
    log_event(logging.INFO, "once")
    assert len(_lines(stream)) == 1


def test_level_filters_events():
    buffer = io.StringIO()
    configure_logging("WARNING", buffer)
    log_event(logging.INFO, "ignored")
    log_event(logging.WARNING, "kept")
    assert [r["event"] for r in _lines(buffer)] == ["kept"]


@pytest.mark.parametrize("field", ["ID", "PAY_1", "LIMIT_BAL", "SEX", "default"])
def test_log_refuses_dataset_columns(stream, field):
    with pytest.raises(SensitiveLogFieldError):
        log_event(logging.INFO, "x", **{field: 1})
    assert stream.getvalue() == ""


@pytest.mark.parametrize("value", [pd.DataFrame({"a": [1]}), pd.Series([1, 2]), np.array([1, 2])])
def test_log_refuses_tables_and_vectors(stream, value):
    with pytest.raises(SensitiveLogFieldError):
        log_event(logging.INFO, "x", payload=value)


def test_log_refuses_overriding_reserved_keys(stream):
    with pytest.raises(SensitiveLogFieldError):
        log_event(logging.INFO, "x", ts="falso")


def test_exception_is_logged_without_traceback(stream):
    try:
        raise RuntimeError("falhou")
    except RuntimeError:
        logging.getLogger("credito").exception("erro")
    (record,) = _lines(stream)
    assert record["exception"] == "RuntimeError: falhou"
    assert "Traceback" not in stream.getvalue()


def test_request_ids_are_unique_hex():
    ids = {new_request_id() for _ in range(100)}
    assert len(ids) == 100
    assert all(len(i) == 32 and int(i, 16) >= 0 for i in ids)
