FROM python:3.12-slim

RUN useradd --create-home --uid 10001 appuser
WORKDIR /app
COPY server.py /app/server.py
USER appuser

EXPOSE 9094
HEALTHCHECK --interval=10s --timeout=3s --start-period=5s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:9094/health', timeout=2)"

CMD ["python", "/app/server.py"]
