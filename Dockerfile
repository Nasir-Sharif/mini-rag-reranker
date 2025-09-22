# Use official Python slim image
FROM python:3.10-slim

# set workdir
WORKDIR /app

# avoid python buffering
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

# create a non-root user to run the app (optional but safer)
RUN useradd --create-home appuser
ENV HOME=/home/appuser

# install apt deps needed for pdfplumber/ffmpeg or fonts (if any)
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    libcairo2 \
    libpango-1.0-0 \
    libpangocairo-1.0-0 \
    poppler-utils \
    && rm -rf /var/lib/apt/lists/*

# copy requirements then install (leverages Docker cache)
COPY requirements.txt /app/requirements.txt
RUN pip install --upgrade pip
RUN pip install --no-cache-dir -r /app/requirements.txt

# copy project files
COPY . /app

# ensure directories for persisted data exist
RUN mkdir -p /app/db /app/models /app/data/pdfs
RUN chown -R appuser:appuser /app

USER appuser
WORKDIR /app

# Expose port (match the port you run uvicorn on, default 9000)
EXPOSE 9000

# Default command: build index if not present, then start uvicorn.
# You can override the command in docker-compose or when running container.
CMD ["sh", "-c", "python -m src.ingest --pdf_dir data/pdfs --sources sources.json --db db/chunks.sqlite || true && python -m src.embed_index --db db/chunks.sqlite --index db/faiss.index --batch 32 || true && python -m src.bm25_index || true && uvicorn src.api:app --host 0.0.0.0 --port 9000"]
