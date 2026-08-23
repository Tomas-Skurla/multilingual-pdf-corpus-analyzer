# syntax=docker/dockerfile:1

ARG PYTHON_VERSION=3.12
FROM python:${PYTHON_VERSION}-slim-bookworm AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    MPLBACKEND=Agg \
    MPLCONFIGDIR=/tmp/matplotlib

RUN apt-get update \
    && apt-get install --no-install-recommends -y \
        ca-certificates \
        fonts-dejavu-core \
        fonts-liberation \
        libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /opt/corpus-analysis

COPY requirements.lock ./
RUN python -m pip install --no-cache-dir --requirement requirements.lock

COPY pyproject.toml README.md analyza_pdf.py treemap_graph.py ./
COPY corpus_analysis ./corpus_analysis
COPY Vystupy_DP ./Vystupy_DP

RUN python -m pip install --no-cache-dir --no-deps .

FROM base AS test

COPY scripts ./scripts
COPY tests ./tests
COPY examples ./examples

RUN python -m pip install --no-cache-dir "mypy>=1.17,<2" "ruff>=0.12,<1" \
    && python -m ruff check . \
    && python -m ruff format --check . \
    && python -m mypy \
        corpus_analysis tests scripts analyza_pdf.py treemap_graph.py \
    && python scripts/check_coverage.py \
    && python -m compileall -q \
        corpus_analysis scripts tests analyza_pdf.py treemap_graph.py

FROM base AS runtime

RUN groupadd --gid 1000 corpus \
    && useradd --create-home --uid 1000 --gid 1000 corpus \
    && install -d -o corpus -g corpus /work /input /output

USER corpus
WORKDIR /work

CMD ["corpus-analyze", "--help"]