#!/usr/bin/env bash
set -euo pipefail

# Activate venv if exists
if [ -f "venv/bin/activate" ]; then
  source venv/bin/activate
fi

echo "[1/4] Ingesting PDFs..."
python -m src.ingest --pdf_dir data/pdfs --sources sources.json --db db/chunks.sqlite

echo "[2/4] Building embeddings + FAISS..."
python -m src.embed_index --db db/chunks.sqlite --index db/faiss.index --batch 32

echo "[3/4] Building BM25..."
python -m src.bm25_index

echo "[4/4] Starting API..."
uvicorn src.api:app --host 0.0.0.0 --port 9000
