FROM python:3.12-slim AS base

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

RUN mkdir -p /app/logs && \
    groupadd -g 1000 worker && \
    useradd -u 1000 -g 1000 -d /app -s /bin/bash worker && \
    chown -R worker:worker /app

# Test stage - for running tests in CI (uses test stage explicitly)
FROM base AS test
COPY tests/ ./tests/
USER root
CMD ["pytest", "-v"]

# Final runtime image (default stage)
FROM base
USER worker
CMD ["python", "main.py"]