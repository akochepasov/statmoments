# Python 3.10 is the oldest supported version (scipy 1.15 supports 3.10-3.13)
FROM mcr.microsoft.com/devcontainers/python:3.10-bookworm

# Compiler toolchain to build the Cython extension
RUN apt-get update && \
    apt-get install -y --no-install-recommends gcc g++ libc6-dev git

# uv downloads and manages the extra Python versions 
COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /usr/local/bin/

ENV UV_LINK_MODE=copy \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1
