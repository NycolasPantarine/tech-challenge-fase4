"""Baixa o dataset UCI para data/raw/ e confere o SHA-256 (idempotente)."""

from __future__ import annotations

import hashlib
import sys
import urllib.request
from pathlib import Path

from credito import config


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    dest = config.RAW_ZIP_PATH
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.exists():
        if not config.UCI_ZIP_URL.startswith("https://"):
            raise ValueError("A URL de download deve ser https.")
        print(f"Baixando {config.UCI_ZIP_URL} ...")
        urllib.request.urlretrieve(config.UCI_ZIP_URL, dest)  # noqa: S310 (https conferido acima)
    actual = sha256_of(dest)
    if actual != config.UCI_ZIP_SHA256:
        print(f"ERRO: SHA-256 diferente.\n esperado: {config.UCI_ZIP_SHA256}\n obtido:   {actual}")
        return 1
    print(f"OK: {dest} ({dest.stat().st_size} bytes), SHA-256 confere.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
