# Multi-stage Dockerfile for ClipForge (CPU by default; compatible with NVIDIA Container Toolkit)
FROM python:3.12-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_LINK_MODE=copy

RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    fonts-dejavu-core \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:0.6.6 /uv /uvx /bin/

WORKDIR /app

# Install locked dependencies first for layer caching
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --python 3.12 --locked --no-dev --no-install-project

COPY src ./src
COPY assets ./assets
RUN uv sync --python 3.12 --locked --no-dev

ENTRYPOINT ["uv", "run", "--python", "3.12", "--no-sync", "clipforge"]
CMD ["bot"]
