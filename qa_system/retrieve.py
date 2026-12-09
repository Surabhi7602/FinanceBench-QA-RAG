"""Part 3: first-stage retrieval (BM25, dense) and Reciprocal Rank Fusion.

Usage:
    python retrieve.py              # bm25 + dense top-100 for all 150 questions, then RRF
    python retrieve.py --only rrf   # re-fuse from the saved bm25/dense runs

Each run is saved as artifacts/runs/<method>.jsonl, one line per question:
    {"financebench_id", "doc_name", "question", "results": [[chunk_id, score], ...]}   (best first)
Fusion and reranking read these saved lists, so every later method sees identical candidates.
"""
import argparse
import time
from collections import defaultdict

from common import RUN_DIR, load_questions, read_jsonl, write_jsonl

TOP_K = 100
RRF_K = 60


def run_retriever(name, search_fn, questions):
    rows = []
    t0 = time.time()
    for q in questions:
        # Not search_query(q): dropping the company name lowered R@5 0.607 -> 0.513, because the primary
        # statements print the company name in their titles (58% of metrics gold-page chunks vs 20% overall).
        res = search_fn(q["doc_name"], q["question"], TOP_K)
        rows.append({"financebench_id": q["financebench_id"], "doc_name": q["doc_name"],
                     "question": q["question"], "results": [[cid, round(s, 6)] for cid, s in res]})
    write_jsonl(RUN_DIR / f"{name}.jsonl", rows)
    print(f"[{name}] {len(rows)} questions in {time.time() - t0:.0f}s -> runs/{name}.jsonl")
    return rows


def rrf(runs, k=RRF_K, top_k=TOP_K):
    """Reciprocal Rank Fusion: score(chunk) = sum over runs of 1 / (k + rank). Ranks start at 1."""
    scores = defaultdict(float)
    for results in runs:
        for rank, (cid, _) in enumerate(results, 1):
            scores[cid] += 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda x: -x[1])[:top_k]


def fuse(names=("bm25", "dense"), out="rrf"):
    runs = [{r["financebench_id"]: r for r in read_jsonl(RUN_DIR / f"{n}.jsonl")} for n in names]
    rows = []
    for qid, base in runs[0].items():
        fused = rrf([run[qid]["results"] for run in runs])
        rows.append({**{k: base[k] for k in ("financebench_id", "doc_name", "question")},
                     "results": [[cid, round(s, 6)] for cid, s in fused]})
    write_jsonl(RUN_DIR / f"{out}.jsonl", rows)
    print(f"[{out}] fused {' + '.join(names)} (k={RRF_K}) -> runs/{out}.jsonl")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=["bm25", "dense", "rrf"])
    args = ap.parse_args()
    questions = load_questions()
    if args.only in (None, "bm25"):
        from index import bm25_search
        run_retriever("bm25", bm25_search, questions)
    if args.only in (None, "dense"):
        from index import dense_search
        run_retriever("dense", dense_search, questions)
    if args.only in (None, "rrf"):
        fuse()


if __name__ == "__main__":
    main()
