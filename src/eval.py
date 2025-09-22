# src/eval.py
import json
from src.search import Retriever
from src.rerank import HybridReranker
from src.bm25_index import query_bm25

def contains_expected(chunk_text, expected_keywords):
    t = (chunk_text or '').lower()
    return any(kw.lower() in t for kw in expected_keywords)

def run_eval(questions_file='questions.json'):
    with open(questions_file, 'r', encoding='utf-8') as f:
        questions = json.load(f)
    retr = Retriever()
    hybrid = HybridReranker()
    rows = []
    for q in questions:
        qtext = q['q']
        expected = q.get('expected_keywords', [])
        base = retr.faiss_topk(qtext, k=1)
        base_hit = 0
        if base and contains_expected(base[0]['text'], expected):
            base_hit = 1
        hy = hybrid.rerank(qtext, k=1, topn=50)
        hy_hit = 0
        if hy and contains_expected(hy[0]['text'], expected):
            hy_hit = 1
        rows.append({'id': q['id'], 'q': qtext, 'baseline_top1': base_hit, 'hybrid_top1': hy_hit})
    print('| id | baseline_top1 | hybrid_top1 | question')
    print('|----|---------------|-------------|---------')
    for r in rows:
        print(f"| {r['id']} | {r['baseline_top1']} | {r['hybrid_top1']} | {r['q']}")

if __name__ == '__main__':
    run_eval()
