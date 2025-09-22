# src/ingest.py
import os
import json
import sqlite3
import re
from datetime import datetime
import pdfplumber
from src.utils import normalize_whitespace

def filename_to_tokens(fname):
    name = os.path.splitext(fname)[0]
    name = re.sub(r'[^a-z0-9]+', ' ', name.lower())
    return set([t for t in name.split() if t])

def text_to_tokens(text):
    text = re.sub(r'[^a-z0-9]+', ' ', (text or "").lower())
    return set([t for t in text.split() if t])

def url_basename_tokens(url):
    if not url:
        return set()
    base = os.path.basename(url.split('?')[0]).lower()
    base = re.sub(r'[^a-z0-9]+', ' ', base)
    return set([t for t in base.split() if t])

def find_best_source_for_file(fname, sources, assigned_sources):
    fname_tokens = filename_to_tokens(fname)
    best_score = -1
    best_idx = None
    for idx, s in enumerate(sources):
        title = s.get('title', '')
        url = s.get('url', '')
        score = 0
        sfname = s.get('filename')
        if sfname and sfname.lower() == fname.lower():
            score += 1000
        ub_tokens = url_basename_tokens(url)
        if ub_tokens and fname_tokens & ub_tokens:
            score += 5
        title_tokens = text_to_tokens(title)
        overlap = len(fname_tokens & title_tokens)
        score += overlap * 2
        if any(t.isdigit() for t in (fname_tokens & title_tokens)):
            score += 2
        if url and os.path.splitext(os.path.basename(url.split('?')[0]))[0].lower() in os.path.splitext(fname)[0].lower():
            score += 8
        if assigned_sources.get(idx) and assigned_sources[idx] != fname:
            prev_fname = assigned_sources[idx]
            prev_tokens = filename_to_tokens(prev_fname)
            prev_score = len(prev_tokens & title_tokens) * 2 + (5 if prev_tokens & ub_tokens else 0)
            if score <= prev_score + 3:
                continue
        if score > best_score:
            best_score = score
            best_idx = idx
    return best_idx, best_score

def chunk_text_by_size(text, words_min=100, words_max=350):
    paras = [p.strip() for p in text.split('\n\n') if p.strip()]
    chunks = []
    cur = ""
    cur_words = 0
    for p in paras:
        p_words = len(p.split())
        if cur_words + p_words <= words_max:
            cur += ("\n\n" + p) if cur else p
            cur_words += p_words
        else:
            if cur:
                chunks.append(cur)
            cur = p
            cur_words = p_words
            if cur_words > words_max:
                sents = re.split(r'(?<=[.!?])\s+', cur)
                cur = ""
                cur_words = 0
                for s in sents:
                    sw = len(s.split())
                    if cur_words + sw <= words_max:
                        cur += (" " + s) if cur else s
                        cur_words += sw
                    else:
                        if cur:
                            chunks.append(cur)
                        cur = s
                        cur_words = sw
    if cur:
        chunks.append(cur)
    final = [normalize_whitespace(c) for c in chunks if len(c.split()) >= words_min]
    return final

def ingest(pdf_dir='data/pdfs', sources_json='sources.json', db_path='db/chunks.sqlite'):
    with open(sources_json, 'r', encoding='utf-8') as f:
        sources = json.load(f)
    for s in sources:
        if 'title' not in s:
            s['title'] = s.get('filename', 'Unknown Title')
        if 'url' not in s:
            s['url'] = ''

    os.makedirs(os.path.dirname(db_path), exist_ok=True)
    conn = sqlite3.connect(db_path)
    cur = conn.cursor()
    cur.execute('''
    CREATE TABLE IF NOT EXISTS chunks (
      id INTEGER PRIMARY KEY,
      doc_id TEXT,
      doc_title TEXT,
      source_url TEXT,
      page_start INTEGER,
      page_end INTEGER,
      chunk_text TEXT,
      is_first_para INTEGER,
      created_at TEXT
    )''')
    conn.commit()

    assigned_sources = {}
    file_to_source = {}
    pdf_files = [f for f in sorted(os.listdir(pdf_dir)) if f.lower().endswith('.pdf')]

    filename_to_file = {f.lower(): f for f in pdf_files}
    for idx, s in enumerate(sources):
        if 'filename' in s and s['filename'].lower() in filename_to_file:
            fname = filename_to_file[s['filename'].lower()]
            assigned_sources[idx] = fname
            file_to_source[fname] = idx

    for fname in pdf_files:
        if fname in file_to_source:
            continue
        best_idx, best_score = find_best_source_for_file(fname, sources, assigned_sources)
        if best_idx is not None and best_score > 0:
            assigned_sources[best_idx] = fname
            file_to_source[fname] = best_idx
        else:
            file_to_source[fname] = None

    print("=== PDF -> source mapping (best-effort) ===")
    for fname in pdf_files:
        sidx = file_to_source.get(fname)
        if sidx is None:
            print(f"{fname} -> [NO MATCH] (will use filename as title)")
        else:
            s = sources[sidx]
            print(f"{fname} -> {s.get('title','(no title)')}  ({s.get('url','')})")
    print("==========================================")

    total_chunks = 0
    for fname in pdf_files:
        path = os.path.join(pdf_dir, fname)
        sidx = file_to_source.get(fname)
        if sidx is None:
            title = os.path.splitext(fname)[0]
            url = ""
            doc_id = fname
        else:
            src = sources[sidx]
            title = src.get('title', os.path.splitext(fname)[0])
            url = src.get('url', '')
            doc_id = src.get('title', fname)

        print("Reading:", fname, "-> title:", title)
        with pdfplumber.open(path) as pdf:
            page_texts = []
            for i, page in enumerate(pdf.pages):
                txt = page.extract_text() or ""
                page_texts.append((i + 1, txt))
            doc_text = "\n\n".join([t for _, t in page_texts if t])
            chunks = chunk_text_by_size(doc_text, words_min=100, words_max=350)
            for ci, ch in enumerate(chunks):
                snippet = ch[:200]
                page_start = None
                page_end = None
                for (pnum, ptxt) in page_texts:
                    if snippet.strip() and snippet.strip() in (ptxt or ""):
                        if page_start is None:
                            page_start = pnum
                        page_end = pnum
                if page_start is None:
                    page_start = 1
                    page_end = 1
                cur.execute('INSERT INTO chunks (doc_id, doc_title, source_url, page_start, page_end, chunk_text, is_first_para, created_at) VALUES (?,?,?,?,?,?,?,?)',
                            (doc_id, title, url, page_start, page_end, ch, 1 if ci == 0 else 0, datetime.utcnow().isoformat()))
                total_chunks += 1
        conn.commit()

    conn.close()
    print("Ingest complete. Inserted", total_chunks, "chunks into", db_path)

if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument('--pdf_dir', default='data/pdfs')
    p.add_argument('--sources', default='sources.json')
    p.add_argument('--db', default='db/chunks.sqlite')
    args = p.parse_args()
    ingest(args.pdf_dir, args.sources, args.db)
