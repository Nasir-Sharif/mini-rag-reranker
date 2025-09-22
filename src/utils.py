# src/utils.py
import re
import random
import numpy as np

# seeds for repeatability
random.seed(42)
np.random.seed(42)

def normalize_whitespace(s: str) -> str:
    return re.sub(r'\s+', ' ', (s or "")).strip()

def simple_tokenize(s: str):
    return re.findall(r'\w+', (s or "").lower())

def sentence_tokenize(text: str):
    sents = re.split(r'(?<=[.!?])\s+', (text or ""))
    return [s.strip() for s in sents if s.strip()]

def select_snippet(chunk_text: str, query: str, top_n_sent: int = 2) -> str:
    q_terms = set(simple_tokenize(query))
    sents = sentence_tokenize(chunk_text)
    scored = []
    for s in sents:
        toks = simple_tokenize(s)
        if not toks:
            continue
        overlap = len(q_terms.intersection(toks))
        # heuristic: prefer more overlap and shorter sentences
        score = overlap / (len(toks) ** 0.5)
        scored.append((score, s))
    scored.sort(key=lambda x: x[0], reverse=True)
    if not scored or scored[0][0] == 0:
        # fallback: first 300 chars
        return chunk_text.strip()[:300] + ("..." if len(chunk_text) > 300 else "")
    best = " ".join([s for _, s in scored[:top_n_sent]])
    return best
