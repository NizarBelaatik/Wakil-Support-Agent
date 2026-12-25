FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

# Install pinned dependencies first for better layer caching.
# Faker lets scripts/seed_db.py generate synthetic orders when orders.jsonl is absent.
COPY requirements.lock ./
RUN pip install -r requirements.lock Faker==39.1.0

COPY pyproject.toml README.md ./
COPY app ./app
COPY prompts ./prompts
COPY data/policies ./data/policies
COPY scripts ./scripts
RUN pip install --no-deps -e .

RUN useradd --create-home appuser
USER appuser

EXPOSE 8000
CMD ["uvicorn", "app.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
