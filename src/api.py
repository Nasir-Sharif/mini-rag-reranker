# src/api.py
import sqlite3
import pickle
from fastapi import FastAPI
from pydantic import BaseModel
from src.rerank import HybridReranker
from src.search import Retriever
from src.bm25_index import query_bm25
from src.utils import select_snippet

ABSTAIN_THR = 0.25

app = FastAPI(title="Mini RAG + Reranker")
hybrid = HybridReranker(db='db/chunks.sqlite', index='db/faiss.index', alpha=0.6)
retriever = Retriever(db='db/chunks.sqlite', index_path='db/faiss.index')
try:
    with open('models/reranker_logreg.pkl','rb') as f:
        import pickle
        lr_model = pickle.load(f)
except Exception:
    lr_model = None

class AskReq(BaseModel):
    q: str
    k: int = 3
    mode: str = "hybrid"  # baseline | hybrid | learned

@app.post("/ask")
def ask(req: AskReq):
    q = req.q
    k = req.k
    mode = req.mode
    contexts = []
    reranker_used = mode

    if mode == "baseline":
        cands = retriever.faiss_topk(q, k=k)
        contexts = [{
            'chunk_id': c['chunk_id'],
            'title': c['title'],
            'url': c['url'],
            'page_start': c['page_start'],
            'page_end': c['page_end'],
            'text_preview': c['text'][:400],
            'vec_score': c['vec_score']
        } for c in cands]
        top = contexts[0] if contexts else None
        if top and top['vec_score'] >= ABSTAIN_THR:
            snippet = select_snippet(top['text_preview'], q)
            return {'answer': snippet, 'abstained': False, 'reranker_used': reranker_used, 'contexts': contexts}
        return {'answer': None, 'abstained': True, 'reranker_used': reranker_used, 'contexts': contexts}

    elif mode == "hybrid":
        top = hybrid.rerank(q, k=k, topn=50)
        contexts = top
        if not contexts:
            return {'answer': None, 'abstained': True, 'reranker_used': reranker_used, 'contexts': []}
        top0 = contexts[0]
        if top0['final_score'] < ABSTAIN_THR:
            return {'answer': None, 'abstained': True, 'reranker_used': reranker_used, 'contexts': contexts}
        snippet = select_snippet(top0['text'], q)
        return {'answer': snippet, 'abstained': False, 'reranker_used': reranker_used, 'contexts': contexts}

    elif mode == "learned":
        if lr_model is None:
            return {'answer': None, 'abstained': True, 'reranker_used': 'learned_not_trained', 'contexts': []}
        fa = retriever.faiss_topk(q,k=50)
        bm = query_bm25(q,topk=50)
        bm_map = {b['chunk_id']: b['score'] for b in bm}
        cands = {}
        for c in fa: cands[c['chunk_id']] = c
        for b in bm:
            if b['chunk_id'] not in cands:
                cands[b['chunk_id']] = b
        from src.train_reranker import featurize_example
        X = []
        ids = []
        for cid, chunk in cands.items():
            feats = featurize_example(q, chunk, bm_map.get(cid, 0.0))
            X.append(feats)
            ids.append(cid)
        import numpy as np
        X = np.array(X)
        probs = lr_model.predict_proba(X)[:,1]
        ranked = sorted(zip(ids, probs), key=lambda x: x[1], reverse=True)[:k]
        contexts = []
        conn = sqlite3.connect('db/chunks.sqlite')
        for cid, p in ranked:
            meta = conn.execute("SELECT doc_title, source_url, page_start, page_end, chunk_text FROM chunks WHERE id=?", (cid,)).fetchone()
            contexts.append({'chunk_id': cid, 'title': meta[0], 'url': meta[1], 'page_start': meta[2], 'page_end': meta[3], 'text': meta[4][:400], 'prob': float(p)})
        conn.close()
        top0 = contexts[0] if contexts else None
        if (not top0) or top0.get('prob',0.0) < ABSTAIN_THR:
            return {'answer': None, 'abstained': True, 'reranker_used': 'learned', 'contexts': contexts}
        snippet = select_snippet(contexts[0]['text'], q)
        return {'answer': snippet, 'abstained': False, 'reranker_used': 'learned', 'contexts': contexts}

    else:
        return {'error': 'unknown mode'}
