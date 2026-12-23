# One image for the whole project: tests (default), the forecast, the Man Utd
# scripts and a Jupyter server. Downloaded data is never baked into the image;
# it goes into volumes at run time (see the README's "Docker" section).
FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:0.11.11 /uv /uvx /bin/

ENV UV_PROJECT_ENVIRONMENT=/opt/venv \
    UV_PYTHON_DOWNLOADS=never \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    PATH=/opt/venv/bin:$PATH \
    PYTHONUNBUFFERED=1

WORKDIR /app

# Install the locked packages first, so code changes don't reinstall them.
# nvidia-nccl is a 200 MB multi-GPU library that xgboost lists on Linux; this
# project only trains on the CPU, so it is left out.
# CI builds the Apple Silicon image under emulation, where unpacking large wheels
# such as CatBoost can outlast uv's default 30-second timeout; allow 5 minutes.
COPY pyproject.toml uv.lock .python-version ./
RUN UV_HTTP_TIMEOUT=300 uv sync --frozen --no-install-project --no-install-package nvidia-nccl-cu13 \
    && rm -rf /root/.cache

RUN useradd --create-home --uid 1000 app
COPY --chown=app:app . .
# Folders the code writes to; volumes mounted here start out owned by app.
RUN mkdir -p man_utd/data/cache man_utd/data/enrichment man_utd/images output \
    && chown -R app:app /app
USER app

EXPOSE 8888
CMD ["pytest", "-q"]
