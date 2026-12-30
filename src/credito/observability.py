"""Logs estruturados em JSON, sem dados pessoais.

Uma linha por evento, legivel por maquina (Loki, jq, grep). Regra de seguranca: o log NUNCA
recebe valores de variaveis do cliente nem o `ID`; so agregados (contagens, taxas, status).
`log_event` recusa campos que violem isso, em vez de confiar na disciplina de quem chama.
"""

from __future__ import annotations

import json
import logging
import sys
import uuid
from datetime import UTC, datetime
from typing import IO, Any

import numpy as np
import pandas as pd

from credito import config

_FORBIDDEN_KEYS = frozenset(config.EXPECTED_COLUMNS)
_FORBIDDEN_TYPES = (pd.DataFrame, pd.Series, np.ndarray)
_RESERVED = ("ts", "level", "logger", "event")


class SensitiveLogFieldError(ValueError):
    """Tentativa de registrar em log um campo que pode conter dado pessoal."""


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "ts": datetime.fromtimestamp(record.created, UTC).isoformat(timespec="milliseconds"),
            "level": record.levelname,
            "logger": record.name,
            "event": record.getMessage(),
        }
        payload.update(getattr(record, "fields", {}))
        if record.exc_info:
            # So o tipo e a mensagem; o traceback completo pode carregar valores de variaveis.
            payload["exception"] = f"{record.exc_info[0].__name__}: {record.exc_info[1]}"
        return json.dumps(payload, ensure_ascii=False, default=str)


def configure_logging(level: str = "INFO", stream: IO[str] | None = None) -> logging.Logger:
    """Configura o logger do projeto. Idempotente: chamar de novo troca o destino, sem duplicar."""
    logger = logging.getLogger(config.LOGGER_NAME)
    logger.setLevel(level.upper())
    logger.propagate = False
    for handler in list(logger.handlers):
        logger.removeHandler(handler)
    handler = logging.StreamHandler(stream or sys.stdout)
    handler.setFormatter(JsonFormatter())
    logger.addHandler(handler)
    return logger


def _check_fields(fields: dict[str, Any]) -> None:
    for key, value in fields.items():
        if key in _FORBIDDEN_KEYS or key in _RESERVED:
            raise SensitiveLogFieldError(f"campo proibido no log: {key!r}")
        if isinstance(value, _FORBIDDEN_TYPES):
            raise SensitiveLogFieldError(f"campo {key!r}: nao registre tabelas/vetores no log")


def log_event(level: int, event: str, **fields: Any) -> None:
    _check_fields(fields)
    logging.getLogger(config.LOGGER_NAME).log(level, event, extra={"fields": fields})


def new_request_id() -> str:
    return uuid.uuid4().hex
