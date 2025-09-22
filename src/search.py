# src/search.py
import os
import faiss
import sqlite3
import numpy as np
from sentence_transformers import SentenceTransformer

MODEL_NAME = 'all-MiniLM-L6-v2'

class Retriever:
    def __init__(self, db='db/chunks.sqlite', index_path='db/faiss.index'):
        self.conn = sqlite3.connect(db, check_same_thread=False)
        self.cur = self.conn.cursor()
        if not os.path.exists(index_path):
            raise RuntimeError("FAISS index not found. Run embed_index.py first.")
        self.index = faiss.read_index(index_path)
        self.model = SentenceTransformer(MODEL_NAME)

    def embed_query(self, q):
        v = self.model.encode([q], convert_to_numpy=True)[0].astype('float32')
        v = v / (np.linalg.norm(v) + 1e-12)
        return v

    def faiss_topk(self, q, k=5):
        v = self.embed_query(q).reshape(1, -1)
        D, I = self.index.search(v, k)
        faiss_ids = I[0].tolist()
        scores = D[0].tolist()
        results = []
        for fid, sc in zip(faiss_ids, scores):
            r = self.cur.execute("SELECT chunk_id FROM index_map WHERE faiss_id=?", (fid,)).fetchone()
            if not r:
                continue
            chunk_id = r[0]
            meta = self.cur.execute("SELECT doc_title, source_url, page_start, page_end, chunk_text, is_first_para FROM chunks WHERE id=?", (chunk_id,)).fetchone()
            if meta:
                results.append({
                    'chunk_id': chunk_id,
                    'title': meta[0],
                    'url': meta[1],
                    'page_start': meta[2],
                    'page_end': meta[3],
                    'text': meta[4],
                    'is_first_para': meta[5],
                    'vec_score': float(sc)
                })
        return results
