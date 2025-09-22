# src/train_reranker.py
import json
import sqlite3
import numpy as np
import pickle
from sklearn.linear_model import LogisticRegression
from src.search import Retriever
from src.bm25_index import query_bm25
from src.utils import simple_tokenize

def featurize_example(q, chunk, bm_score):
    text = (chunk.get('text') or '').lower()
    q_terms = simple_tokenize(q)
    title_hit = int(any(t in (chunk.get('title') or '').lower() for t in q_terms))
    vec_score = chunk.get('vec_score', 0.0)
    bm = bm_score
    qlen = len(q_terms)
    chunk_len = len(text.split())
    is_first = int(chunk.get('is_first_para', 0))
    return [vec_score, bm, title_hit, qlen, chunk_len, is_first]

def build_training(questions_file='questions.json', db='db/chunks.sqlite', index='db/faiss.index', out='models/reranker_logreg.pkl'):
    with open(questions_file,'r',encoding='utf-8') as f:
        questions = json.load(f)
    retr = Retriever(db,index)
    X=[]
    y=[]
    for q in questions:
        qtext = q['q']
        exp = [w.lower() for w in q.get('expected_keywords',[])]
        fa = retr.faiss_topk(qtext,k=20)
        bm = query_bm25(qtext,topk=20)
        bm_map = {b['chunk_id']: b['score'] for b in bm}
        cands = {}
        for c in fa: cands[c['chunk_id']] = c
        for b in bm:
            if b['chunk_id'] not in cands:
                cands[b['chunk_id']] = b
        for cid, chunk in cands.items():
            bm_score = bm_map.get(cid, 0.0)
            feats = featurize_example(qtext, chunk, bm_score)
            lab = 1 if any(kw in (chunk.get('text') or '').lower() for kw in exp) else 0
            X.append(feats)
            y.append(lab)
    X = np.array(X)
    y = np.array(y)
    print("Train shape", X.shape, "Positives", int(y.sum()))
    model = LogisticRegression(class_weight='balanced', max_iter=1000)
    model.fit(X, y)
    with open(out, 'wb') as f:
        pickle.dump(model, f)
    print("Saved learned reranker to", out)

if __name__ == '__main__':
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument('--questions', default='questions.json')
    p.add_argument('--out', default='models/reranker_logreg.pkl')
    args = p.parse_args()
    build_training(args.questions, out=args.out)
