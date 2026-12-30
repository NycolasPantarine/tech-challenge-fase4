# API de scoring (credito.api). Imagem so com dependencias de producao.
# Modelo e dados processados NAO entram na imagem: sao montados somente leitura pelo Compose.

FROM python:3.12-slim-bookworm AS builder
ENV PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
RUN python -m venv /opt/poetry && /opt/poetry/bin/pip install "poetry==2.5.3" \
    && python -m venv /opt/venv
WORKDIR /build
COPY pyproject.toml poetry.lock ./
# VIRTUAL_ENV faz o Poetry instalar em /opt/venv; --only main deixa de fora dev e reports.
RUN VIRTUAL_ENV=/opt/venv /opt/poetry/bin/poetry install --only main --no-root --no-interaction

FROM python:3.12-slim-bookworm
# libgomp1: o XGBoost precisa do OpenMP em tempo de execucao.
# apt por HTTPS: em algumas redes a porta 80 e recusada (o build falhou assim); a imagem base
# ja traz ca-certificates.
RUN sed -i 's|http://deb.debian.org|https://deb.debian.org|g' /etc/apt/sources.list.d/debian.sources \
    && apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --system --uid 10001 --no-create-home --shell /usr/sbin/nologin app
COPY --from=builder /opt/venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH" \
    PYTHONPATH=/app/src \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1
WORKDIR /app
# config.ROOT_DIR = /app (parents[2] de /app/src/credito/config.py)
COPY src ./src
USER app
EXPOSE 8000
CMD ["uvicorn", "credito.api:build_app", "--factory", "--host", "0.0.0.0", "--port", "8000"]
