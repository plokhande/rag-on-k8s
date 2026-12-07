# syntax=docker/dockerfile:1.7
# Multi-stage build: build tools stay in the builder stage. The runtime image has only the
# virtualenv and the code, and runs as a non-root user. It builds for amd64 and arm64 (Graviton).

FROM python:3.12-slim AS builder
ENV PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
WORKDIR /build
RUN python -m venv /venv
COPY pyproject.toml ./
COPY src ./src
RUN --mount=type=cache,target=/root/.cache/pip /venv/bin/pip install .

FROM python:3.12-slim
RUN useradd --uid 10001 --no-create-home app
COPY --from=builder /venv /venv
ENV PATH=/venv/bin:$PATH PYTHONUNBUFFERED=1
USER 10001
EXPOSE 8080
# opentelemetry-instrument reads the OTEL_* env vars set in the Helm values
CMD ["opentelemetry-instrument", "uvicorn", "rag_api.main:app", "--host", "0.0.0.0", "--port", "8080"]
