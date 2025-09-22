# src/bm25_index.py
import sqlite3
import pickle
import os
from rank_bm25 import BM25Okapi
from src.utils import simple_tokenize

def build_bm25(db='db/chunks.sqlite', out='db/bm25.pkl'):
    conn = sqlite3.connect(db)
    cur = conn.cursor()
    rows = cur.execute("SELECT id, chunk_text FROM chunks ORDER BY id").fetchall()
    if not rows:
        print("No chunks found in DB. Run ingest first.")
        return
    ids = [r[0] for r in rows]
    docs = [r[1] for r in rows]
    tokenized = [simple_tokenize(d) for d in docs]
    bm25 = BM25Okapi(tokenized)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out,'wb') as f:
        pickle.dump({'ids': ids, 'bm25': bm25}, f)
    print("Saved BM25 model to", out)

def query_bm25(q, topk=30, db='db/chunks.sqlite', bm25_path='db/bm25.pkl'):
    import pickle
    with open(bm25_path,'rb') as f:
        data = pickle.load(f)
    ids = data['ids']
    bm25 = data['bm25']
    scores = bm25.get_scores(simple_tokenize(q))
    ranked = sorted(enumerate(scores), key=lambda x: x[1], reverse=True)[:topk]
    conn = sqlite3.connect(db)
    results = []
    for idx, sc in ranked:
        chunk_id = ids[idx]
        meta = conn.execute("SELECT doc_title, source_url, page_start, page_end, chunk_text FROM chunks WHERE id=?", (chunk_id,)).fetchone()
        results.append({'chunk_id': chunk_id, 'score': float(sc), 'title': meta[0], 'url': meta[1], 'page_start': meta[2], 'page_end': meta[3], 'text': meta[4]})
    conn.close()
    return results

if __name__ == "__main__":
    build_bm25()
