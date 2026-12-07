"""Part 2: per-filing sparse (BM25) and dense (bge-base) indexes over enriched chunks.

Usage:
    python index.py                    # build both indexes for the 84 question filings
    python index.py --only bm25        # or --only dense
    python index.py --docs 3M_2018_10K
    python index.py --force            # rebuild even if cached

Other stages import:  load_bm25(doc), bm25_search(doc, query, k), dense_search(doc, query, k)

Design
  * Every chunk is indexed as ENRICHED text:  "<section> | <table title> | units: <units>\n<chunk text>".
    Company / year are left out: search is per filing, so they are identical on every chunk of a filing
    and cannot change the ranking.
  * One index per filing (a question only searches its own filing).
  * Dense embeddings are cached per filing, keyed by a hash of model name, max length, precision and every
    chunk id + enriched text: if chunks or model change, the cache is invalid and is rebuilt.
"""
import argparse
import hashlib
import json
import re
import time
from functools import lru_cache

import numpy as np

from common import INDEX_DIR, load_chunks, question_docs

# ---------------------------------------------------------------------------
# Enrichment (shared by sparse and dense)
# ---------------------------------------------------------------------------

def enriched_text(chunk):
    prefix = [p for p in (chunk.get("section"), chunk.get("title")) if p]
    if chunk.get("units"):
        prefix.append(f"units: {chunk['units']}")
    return (" | ".join(prefix) + "\n" + chunk["text"]) if prefix else chunk["text"]


# ---------------------------------------------------------------------------
# Sparse: BM25 (bm25s) with a finance-aware tokenizer
# ---------------------------------------------------------------------------
BM25_DIR = INDEX_DIR / "bm25"
TOKEN_RE = re.compile(r"[a-z0-9]+(?:[.,&'\-][a-z0-9]+)*")
# Standard stopwords that carry meaning in financial questions ("net income", "per share", "before tax").
KEEP_WORDS = {"net", "per", "before", "after", "over", "under", "not", "no", "above", "below", "up", "down",
              "off", "more", "most", "less", "against", "between", "during", "out", "own", "same", "other",
              "only", "further", "total", "each", "all", "few"}


@lru_cache(maxsize=1)
def _stemmer_and_stopwords():
    import bm25s
    import Stemmer
    return Stemmer.Stemmer("english"), frozenset(bm25s.stopwords.STOPWORDS_EN) - KEEP_WORDS


def tokenize(text):
    """'Purchases of PP&E (1,577) in FY2018 10-K' ->
       ['purchas', 'pp&e', 'pp', '1577', 'fy2018', 'fy', '2018', '10-k', '10']"""
    stemmer, stop = _stemmer_and_stopwords()
    out = []
    for tok in TOKEN_RE.findall(text.lower()):
        if re.fullmatch(r"[\d.,]+", tok):                  # pure number: drop thousands separators
            out.append(tok.replace(",", "").rstrip("."))
            continue
        parts = re.findall(r"[a-z]+|\d+(?:\.\d+)?", tok)
        if len(parts) > 1:                                 # fy2018, 10-k, year-on-year, pp&e
            out.append(tok)                                # keep the whole token ...
        for p in parts:                                    # ... and its pieces
            if p[0].isdigit():
                out.append(p)
            elif len(p) > 1 and p not in stop:             # drop stopwords and stray letters ("Flow s")
                out.append(stemmer.stemWord(p))
    return out


def build_bm25(doc, force=False):
    import bm25s
    path = BM25_DIR / doc
    if path.exists() and not force:
        return "cached"
    chunks = load_chunks(doc)
    retriever = bm25s.BM25(k1=1.5, b=0.75, method="lucene")
    retriever.index([tokenize(enriched_text(c)) for c in chunks], show_progress=False)
    path.mkdir(parents=True, exist_ok=True)
    retriever.save(str(path))
    (path / "chunk_ids.json").write_text(json.dumps([c["chunk_id"] for c in chunks]))
    return f"{len(chunks)} chunks, vocab {len(retriever.vocab_dict)}"


@lru_cache(maxsize=16)
def load_bm25(doc):
    import bm25s
    path = BM25_DIR / doc
    retriever = bm25s.BM25.load(str(path))
    ids = json.loads((path / "chunk_ids.json").read_text())
    return retriever, ids


def bm25_search(doc, query, k=100):
    """Top-k (chunk_id, score) for a query within one filing."""
    retriever, ids = load_bm25(doc)
    q = [t for t in tokenize(query) if t in retriever.vocab_dict]   # unknown terms cannot score
    if not q:
        return []
    docs, scores = retriever.retrieve([q], k=min(k, len(ids)), show_progress=False)
    return [(ids[i], float(s)) for i, s in zip(docs[0], scores[0]) if s > 0]


# ---------------------------------------------------------------------------
# Dense: bge-base-en-v1.5, cached embeddings
# ---------------------------------------------------------------------------
DENSE_MODEL = "BAAI/bge-base-en-v1.5"
MAX_SEQ_LEN = 512
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "   # bge: queries only
DENSE_DIR = INDEX_DIR / "dense" / DENSE_MODEL.split("/")[-1]


@lru_cache(maxsize=1)
def _model():
    import torch
    from sentence_transformers import SentenceTransformer
    device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
    model = SentenceTransformer(DENSE_MODEL, device=device)
    model.max_seq_length = MAX_SEQ_LEN
    if device != "cpu":
        model.half()        # fp16 on GPU: ~2.5x faster, cosine agreement with fp32 > 0.999
    return model


def _precision():
    import torch
    return "fp16" if (torch.backends.mps.is_available() or torch.cuda.is_available()) else "fp32"


def _cache_key(chunks, texts):
    h = hashlib.sha256(f"{DENSE_MODEL}|{MAX_SEQ_LEN}|{_precision()}".encode())
    for c, t in zip(chunks, texts):
        h.update(c["chunk_id"].encode()); h.update(b"\t"); h.update(t.encode()); h.update(b"\n")
    return h.hexdigest()


def build_dense(doc, force=False, batch_size=64):
    chunks = load_chunks(doc)
    texts = [enriched_text(c) for c in chunks]
    key = _cache_key(chunks, texts)
    meta_path, emb_path = DENSE_DIR / f"{doc}.json", DENSE_DIR / f"{doc}.npy"
    if not force and meta_path.exists() and emb_path.exists():
        if json.loads(meta_path.read_text()).get("key") == key:
            return "cached"
    emb = _model().encode(texts, batch_size=batch_size, normalize_embeddings=True,
                          convert_to_numpy=True, show_progress_bar=False).astype(np.float32)
    DENSE_DIR.mkdir(parents=True, exist_ok=True)
    np.save(emb_path, emb)
    meta_path.write_text(json.dumps({"key": key, "model": DENSE_MODEL, "max_seq_len": MAX_SEQ_LEN,
                                     "precision": _precision(),
                                     "chunk_ids": [c["chunk_id"] for c in chunks]}))
    return f"{len(chunks)} chunks embedded"


@lru_cache(maxsize=16)
def load_dense(doc):
    meta = json.loads((DENSE_DIR / f"{doc}.json").read_text())
    return np.load(DENSE_DIR / f"{doc}.npy"), meta["chunk_ids"]


def embed_query(query):
    return _model().encode([QUERY_PREFIX + query], normalize_embeddings=True, convert_to_numpy=True)[0]


def dense_search(doc, query, k=100):
    """Top-k (chunk_id, cosine) for a query within one filing (vectors are normalised: dot = cosine)."""
    emb, ids = load_dense(doc)
    scores = emb @ embed_query(query)
    top = np.argsort(-scores)[:k]
    return [(ids[i], float(scores[i])) for i in top]


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--docs", nargs="*")
    ap.add_argument("--only", choices=["bm25", "dense"])
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    docs = args.docs or question_docs()

    if args.only in (None, "bm25"):
        t0 = time.time()
        for d in docs:
            print(f"[bm25]  {d}: {build_bm25(d, args.force)}", flush=True)
        print(f"[bm25]  done in {time.time() - t0:.0f}s", flush=True)
    if args.only in (None, "dense"):
        t0 = time.time()
        for i, d in enumerate(docs, 1):
            print(f"[dense] {i}/{len(docs)} {d}: {build_dense(d, args.force)}  ({time.time() - t0:.0f}s)", flush=True)
        print(f"[dense] done in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
