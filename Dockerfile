FROM python:3.11-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    libpq-dev gcc \
    && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml README.md ./
COPY tsj_jurisprudencia/ ./tsj_jurisprudencia/

RUN pip install --no-cache-dir -e .

EXPOSE 8000

CMD ["sh", "-c", "tsj init && tsj serve --host 0.0.0.0 --port 8000"]
