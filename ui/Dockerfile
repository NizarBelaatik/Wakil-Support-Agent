FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

RUN pip install "streamlit>=1.39,<2.0" "httpx>=0.27,<1.0"
COPY ui ./ui

RUN useradd --create-home appuser
USER appuser

EXPOSE 8501
CMD ["streamlit", "run", "ui/dashboard.py", "--server.address=0.0.0.0", "--server.port=8501", "--server.headless=true"]
