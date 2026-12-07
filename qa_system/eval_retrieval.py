"""Page-level retrieval evaluation of saved runs.

Usage: python eval_retrieval.py [bm25 dense rrf rerank ...]   (default: every run in artifacts/runs/)

A ranked chunk list is turned into a ranked *page* list (first occurrence of each page), because the gold
evidence is given as pages. A question counts as a hit at k if any gold evidence page is in the top-k pages.
  Recall@k  share of questions with a hit at k
  MRR       mean of 1/rank of the first gold page (0 if absent from the run)
"""
import sys

from common import RUN_DIR, chunk_page, load_questions, read_jsonl

KS = (1, 3, 5, 10)


def ranked_pages(results):
    seen, pages = set(), []
    for cid, _ in results:
        p = chunk_page(cid)
        if p not in seen:
            seen.add(p); pages.append(p)
    return pages


def first_gold_rank(results, gold):
    return next((i for i, p in enumerate(ranked_pages(results), 1) if p in gold), None)


def score_run(name, gold, qtype):
    rows = read_jsonl(RUN_DIR / f"{name}.jsonl")
    per_q = {r["financebench_id"]: first_gold_rank(r["results"], gold[r["financebench_id"]]) for r in rows}

    def metrics(ids):
        ranks = [per_q[i] for i in ids]
        out = {f"R@{k}": sum(r is not None and r <= k for r in ranks) / len(ranks) for k in KS}
        out["MRR"] = sum(1 / r for r in ranks if r) / len(ranks)
        return out

    by_type = {t: metrics([i for i in per_q if qtype[i] == t]) for t in sorted(set(qtype.values()))}
    return metrics(list(per_q)), by_type


def main(names):
    qs = load_questions()
    gold = {q["financebench_id"]: {e["evidence_page_num"] for e in q["evidence"]} for q in qs}
    qtype = {q["financebench_id"]: q["question_type"] for q in qs}
    names = names or sorted(p.stem for p in RUN_DIR.glob("*.jsonl"))

    header = f"{'run':<12}" + "".join(f"{'R@' + str(k):>8}" for k in KS) + f"{'MRR':>8}"
    print(header); print("-" * len(header))
    detail = {}
    for n in names:
        overall, by_type = score_run(n, gold, qtype)
        detail[n] = by_type
        print(f"{n:<12}" + "".join(f"{overall['R@' + str(k)]:>8.3f}" for k in KS) + f"{overall['MRR']:>8.3f}")

    print("\nRecall@5 by question type")
    types = sorted(set(qtype.values()))
    print(f"{'run':<12}" + "".join(f"{t:>20}" for t in types))
    for n in names:
        print(f"{n:<12}" + "".join(f"{detail[n][t]['R@5']:>20.3f}" for t in types))


if __name__ == "__main__":
    main(sys.argv[1:])
