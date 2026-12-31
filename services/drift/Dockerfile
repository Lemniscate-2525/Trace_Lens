FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

RUN useradd --create-home --uid 10001 appuser
WORKDIR /app

COPY pyproject.toml README.md /app/
COPY common /app/common
COPY services /app/services
COPY apps /app/apps
COPY instrumentation /app/instrumentation

# Lightweight core runtime; sentence-transformers CPU wheel installed via optional build arg
# so laptop RAM remains conservative unless full local semantic model inference is enabled.
ARG INSTALL_SENTENCE_TRANSFORMERS=false
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir ".[evaluator-offline]" && \
    if [ "$INSTALL_SENTENCE_TRANSFORMERS" = "true" ]; then \
      pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cpu \
        "torch>=2.2,<3" "sentence-transformers>=3.2,<4" "scipy>=1.14,<2"; \
    fi

USER appuser
EXPOSE 9102

HEALTHCHECK --interval=10s --timeout=3s --start-period=10s --retries=5 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:9102/health', timeout=2)"

CMD ["python", "-m", "services.drift.worker"]
