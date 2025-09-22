# src/embed_index.py
import os
import sqlite3
import numpy as np
from sentence_transformers import SentenceTransformer
import faiss

MODEL_NAME = 'all-MiniLM-L6-v2'

def load_chunks(db_path='db/chunks.sqlite'):
    conn = sqlite3.connect(db_path)
    cur = conn.cursor()
    cur.execute("SELECT id, chunk_text FROM chunks ORDER BY id")
    rows = cur.fetchall()
    conn.close()
    return rows

def build_faiss(db_path='db/chunks.sqlite', index_path='db/faiss.index', batch=32, model_name=MODEL_NAME):
    os.makedirs(os.path.dirname(index_path), exist_ok=True)
    rows = load_chunks(db_path)
    if not rows:
        print("No chunks found in DB. Run ingest first.")
        return
    ids = [r[0] for r in rows]
    texts = [r[1] for r in rows]
    model = SentenceTransformer(model_name)
    dim = model.get_sentence_embedding_dimension()
    print("Embedding dim:", dim)
    embeddings = []
    for i in range(0, len(texts), batch):
        batch_texts = texts[i:i+batch]
        embs = model.encode(batch_texts, show_progress_bar=True, convert_to_numpy=True)
        embeddings.append(embs)
    embeddings = np.vstack(embeddings).astype('float32')
    # normalize to unit vectors for cosine via inner product
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    embeddings = embeddings / (norms + 1e-12)
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings)
    faiss.write_index(index, index_path)
    # save mapping faiss_id -> chunk_id in DB
    conn = sqlite3.connect(db_path)
    cur = conn.cursor()
    cur.execute('CREATE TABLE IF NOT EXISTS index_map (faiss_id INTEGER PRIMARY KEY, chunk_id INTEGER)')
    cur.execute('DELETE FROM index_map')
    for fid, cid in enumerate(ids):
        cur.execute('INSERT INTO index_map (faiss_id, chunk_id) VALUES (?,?)', (fid, cid))
    conn.commit()
    conn.close()
    np.save(index_path + '.embeddings.npy', embeddings)
    print("Saved FAISS index to", index_path)

if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument('--db', default='db/chunks.sqlite')
    p.add_argument('--index', default='db/faiss.index')
    p.add_argument('--batch', type=int, default=32)
    args = p.parse_args()
    build_faiss(args.db, args.index, args.batch)
