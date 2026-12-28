# syntax=docker/dockerfile:1

FROM python:3.12-slim AS build
COPY --from=ghcr.io/astral-sh/uv:0.13.9 /uv /bin/uv
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never
WORKDIR /srv
COPY pyproject.toml uv.lock ./
# Only what the API needs: no PyTorch, Ultralytics, MLflow or DVC
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-default-groups --group serve --no-install-project

FROM python:3.12-slim
ENV PATH=/srv/.venv/bin:$PATH PYTHONUNBUFFERED=1 MODELS_DIR=/models MONITORING_DIR=/tmp/monitoring \
    TESTS_DIR=/tmp/tests
WORKDIR /srv
RUN useradd --system --no-create-home api
COPY --from=build /srv/.venv .venv
COPY app app
RUN python -m compileall -q app
USER api
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s --start-period=10s --start-interval=1s \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=2)"]
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--no-access-log"]
