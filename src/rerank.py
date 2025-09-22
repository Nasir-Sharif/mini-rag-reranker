# src/rerank.py
import numpy as np
from src.search import Retriever
from src.bm25_index import query_bm25

def normalize_scores(arr):
    a = np.array(arr, dtype=float)
    mn = a.min()
    mx = a.max()
    if mx - mn < 1e-8:
        # if all equal, return zeros (so blend can fall back)
        return np.zeros_like(a)
    return (a - mn) / (mx - mn)

class HybridReranker:
    def __init__(self, db='db/chunks.sqlite', index='db/faiss.index', alpha=0.6):
        self.ret = Retriever(db,index)
        self.alpha = alpha

    def rerank(self, query, k=5, topn=50):
        vec_cands = self.ret.faiss_topk(query, k=topn)
        bm_cands = query_bm25(query, topk=topn)
        cdict = {}
        for c in vec_cands:
            cdict[c['chunk_id']] = {'chunk': c, 'vec_score': c['vec_score'], 'bm_score': 0.0}
        for b in bm_cands:
            if b['chunk_id'] in cdict:
                cdict[b['chunk_id']]['bm_score'] = b['score']
            else:
                cdict[b['chunk_id']] = {'chunk': b, 'vec_score': 0.0, 'bm_score': b['score']}
        items = list(cdict.values())
        vecs = [it['vec_score'] for it in items]
        bms = [it['bm_score'] for it in items]
        norm_vecs = normalize_scores(vecs)
        norm_bms = normalize_scores(bms)
        final = []
        for it, nv, nb in zip(items, norm_vecs, norm_bms):
            final_score = self.alpha * nv + (1-self.alpha) * nb
            entry = it['chunk'].copy()
            entry.update({'vec_score': float(it['vec_score']), 'bm_score': float(it['bm_score']), 'norm_vec': float(nv), 'norm_bm': float(nb), 'final_score': float(final_score)})
            final.append(entry)
        final_sorted = sorted(final, key=lambda x: x['final_score'], reverse=True)[:k]
        return final_sorted
