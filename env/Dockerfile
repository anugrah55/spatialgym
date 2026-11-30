FROM python:3.11-slim
RUN apt-get update && apt-get install -y --no-install-recommends curl && rm -rf /var/lib/apt/lists/*
WORKDIR /app/env
COPY pyproject.toml ./
RUN pip install --no-cache-dir "openenv-core[core]>=0.3.0" "numpy>=1.24" "pillow>=10.0" "gradio>=5.0"
COPY . /app/env
ENV PYTHONPATH=/app/env PYTHONUNBUFFERED=1
RUN useradd -m -u 1000 user && chown -R user /app
USER user
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s --start-period=20s --retries=3 CMD curl -f http://localhost:8000/health || exit 1
CMD ["uvicorn", "server.app:app", "--host", "0.0.0.0", "--port", "8000"]
