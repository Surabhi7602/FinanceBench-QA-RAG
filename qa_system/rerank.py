"""Part 4: cross-encoder reranking of the fused (RRF) candidates.

Usage: python rerank.py [--n 50] [--input rrf] [--output rerank]

A cross-encoder reads (question, chunk) *together* and outputs one relevance score, which is far more
accurate than comparing two independently computed embeddings, but too slow to apply to a whole filing.
So it only rescores the top-N candidates of the saved RRF run. Chunks are scored on the same enriched
text that was indexed. Output: artifacts/runs/<output>.jsonl, same format as the other runs.

Final ranking = RRF(reranker, BM25, dense) -> runs/final.jsonl. The reranker alone improved the very top
(R@1, MRR) but demoted number-heavy table chunks (metrics questions R@5 0.84 -> 0.76); using it as a third
vote alongside BM25 and dense keeps both strengths (R@5 0.607 -> 0.653 vs. plain RRF).
"""
import argparse
import time
from functools import lru_cache

from common import RUN_DIR, load_chunks, read_jsonl, write_jsonl
from retrieve import fuse
from index import enriched_text

RERANK_MODEL = "BAAI/bge-reranker-v2-m3"
MAX_LEN = 512


@lru_cache(maxsize=1)
def _model():
    import torch
    from sentence_transformers import CrossEncoder
    device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
    model = CrossEncoder(RERANK_MODEL, max_length=MAX_LEN, device=device)
    if device != "cpu":
        model.model.half()
    return model


@lru_cache(maxsize=16)
def _chunk_text(doc):
    return {c["chunk_id"]: enriched_text(c) for c in load_chunks(doc)}


def rerank(question, doc, candidates, batch_size=16):
    """candidates: [chunk_id, ...] -> [(chunk_id, score), ...] sorted by cross-encoder score."""
    texts = _chunk_text(doc)
    scores = _model().predict([(question, texts[cid]) for cid in candidates],
                              batch_size=batch_size, show_progress_bar=False)
    return sorted(zip(candidates, map(float, scores)), key=lambda x: -x[1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=50, help="how many fused candidates to rescore")
    ap.add_argument("--input", default="rrf")
    ap.add_argument("--output", default="rerank")
    args = ap.parse_args()

    rows, t0 = [], time.time()
    runs = read_jsonl(RUN_DIR / f"{args.input}.jsonl")
    for i, r in enumerate(runs, 1):
        cands = [cid for cid, _ in r["results"][: args.n]]
        ranked = rerank(r["question"], r["doc_name"], cands)
        rows.append({**{k: r[k] for k in ("financebench_id", "doc_name", "question")},
                     "results": [[cid, round(s, 6)] for cid, s in ranked]})
        if i % 25 == 0:
            print(f"  {i}/{len(runs)} questions ({time.time() - t0:.0f}s)", flush=True)
    write_jsonl(RUN_DIR / f"{args.output}.jsonl", rows)
    print(f"[{args.output}] reranked top-{args.n} of {args.input} in {time.time() - t0:.0f}s "
          f"-> runs/{args.output}.jsonl")
    fuse((args.output, "bm25", "dense"), out="final")


if __name__ == "__main__":
    main()
