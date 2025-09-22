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
<img width="884" height="455" alt="image" src="https://github.com/user-attachments/assets/f1da9f5c-fb4d-47f2-af51-dacf010d16e9" />
<img width="866" height="427" alt="image" src="https://github.com/user-attachments/assets/bab00f60-12da-4617-98f9-1ee0e8b75b71" />
<img width="846" height="446" alt="image" src="https://github.com/user-attachments/assets/f69d657f-7459-4e21-a28b-db39fabe0345" />

