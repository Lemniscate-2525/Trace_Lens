FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    STREAMLIT_SERVER_ADDRESS=0.0.0.0 \
    STREAMLIT_SERVER_PORT=8501 \
    STREAMLIT_SERVER_HEADLESS=true

RUN useradd --create-home --uid 10001 appuser
WORKDIR /app

COPY pyproject.toml README.md /app/
COPY common /app/common
COPY services /app/services
COPY instrumentation /app/instrumentation
COPY apps /app/apps

RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir ".[dashboard]"

USER appuser
EXPOSE 8501

HEALTHCHECK --interval=15s --timeout=5s --start-period=15s --retries=5 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8501/_stcore/health', timeout=3)"

CMD ["streamlit", "run", "apps/dashboard/app.py", "--server.address=0.0.0.0", "--server.port=8501"]
