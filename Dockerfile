FROM python:3.12-slim AS base

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Test stage - for running tests in CI (uses test stage explicitly)
FROM base AS test
COPY tests/ ./tests/
CMD ["pytest", "-v"]

# Final runtime image (default stage)
FROM base
CMD ["python", "main.py"]
