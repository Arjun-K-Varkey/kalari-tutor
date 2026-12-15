FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONUTF8=1

WORKDIR /app

RUN useradd --create-home --uid 10001 aashan
COPY kalari_tutor/ ./kalari_tutor/
COPY data/ ./data/
COPY server.py ./

RUN mkdir -p /app/runs/sessions && chown -R aashan:aashan /app
USER aashan

EXPOSE 8787

HEALTHCHECK --interval=30s --timeout=5s --start-period=5s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8787/api/aashan/health', timeout=3)" || exit 1

CMD ["python", "server.py"]
