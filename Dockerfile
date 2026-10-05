FROM python:3.12-slim

# System deps occasionally needed by cognee's native wheels (kuzu, lancedb, etc.)
RUN apt-get update \
    && apt-get install -y --no-install-recommends build-essential curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install Python deps first for better layer caching.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY main.py .
COPY static/ ./static/

# cognee writes its local databases (SQLite/LanceDB/Kuzu) into these dirs.
# docker-compose mounts a named volume here for persistence.
ENV DATA_ROOT_DIRECTORY=/app/.cognee_data \
    SYSTEM_ROOT_DIRECTORY=/app/.cognee_system

EXPOSE 8000

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
