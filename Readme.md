# Mini RAG + Reranker

Small Q&A service over a set of industrial & machine safety PDFs.
Implements: chunking → embeddings (all-MiniLM-L6-v2) → FAISS search → BM25 → hybrid/learned reranker → extractive answer API.

## Quick local (non-docker) setup

1. Create venv & install:

python -m venv venv
source venv/bin/activate   # Windows: .\venv\Scripts\activate
pip install -r requirements.txt
Put industrial-safety-pdfs.zip contents into data/pdfs/.

Run pipeline:

python -m src.ingest --pdf_dir data/pdfs --sources sources.json --db db/chunks.sqlite
python -m src.embed_index --db db/chunks.sqlite --index db/faiss.index --batch 32
python -m src.bm25_index
python -m src.train_reranker --questions questions.json --out models/reranker_logreg.pkl  # optional
uvicorn src.api:app --reload --host 0.0.0.0 --port 9000