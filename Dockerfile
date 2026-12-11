FROM python:3.11-slim AS base

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONDONTWRITEBYTECODE=1

WORKDIR /app

# CPU-only torch keeps the image small and free-tier-friendly.
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
 && apt-get update && apt-get install -y --no-install-recommends curl && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir -e .

RUN useradd -m app && chown -R app /app
USER app

EXPOSE 8000
HEALTHCHECK CMD curl -fsS http://localhost:8000/health || exit 1

# Compose overrides command per service (api vs producer vs worker).
CMD ["uvicorn", "fraudstream.api.app:app", "--host", "0.0.0.0", "--port", "8000"]
