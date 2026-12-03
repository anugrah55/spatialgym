FROM python:3.11-slim
RUN apt-get update && apt-get install -y --no-install-recommends curl && rm -rf /var/lib/apt/lists/* \
    && pip install --no-cache-dir uv==0.11.3 \
    && useradd -m -u 1000 user && mkdir -p /app/env && chown user /app/env
USER user
WORKDIR /app/env
# exact versions from uv.lock (the same lock `openenv validate` checks); long timeouts for slow links
ENV UV_HTTP_TIMEOUT=120 UV_CONCURRENT_DOWNLOADS=4 UV_LINK_MODE=copy UV_COMPILE_BYTECODE=1
COPY --chown=user pyproject.toml uv.lock ./
RUN uv sync --frozen --no-install-project --no-dev
COPY --chown=user . /app/env
ENV PATH=/app/env/.venv/bin:$PATH PYTHONPATH=/app/env PYTHONUNBUFFERED=1
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s --start-period=20s --retries=3 CMD curl -f http://localhost:8000/health || exit 1
CMD ["uvicorn", "server.app:app", "--host", "0.0.0.0", "--port", "8000"]
