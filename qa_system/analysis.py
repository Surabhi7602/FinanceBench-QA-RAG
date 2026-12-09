"""Significance tests and error analysis for the report.

Usage:
    python analysis.py
Prints:
  1. paired bootstrap p-values (10,000 resamples of the 150 questions, seed 42) for each retrieval step
     (page-level R@5 and MRR) and for the first vs final answer run (accuracy, correct & grounded);
  2. complementarity: questions grouped by whether BM25 / dense have a gold page in their top 5, with the
     final system's hit rate in each group;
  3. answer accuracy with and without a gold page in the LLM's context.
Two-sided p = 2 * share of resamples in which the better system does not come out ahead (as in Koehn 2004).
"""
import random
from collections import Counter

from common import ARTIFACTS, read_jsonl
from eval_answers import load_system
from eval_retrieval import first_gold_rank

RUNS = ARTIFACTS / "runs"
ANS = ARTIFACTS / "answers"
B, SEED = 10_000, 42


def paired_bootstrap(a, b):
    """Mean difference b - a and its two-sided p-value over paired per-question scores."""
    n, diff = len(a), [y - x for x, y in zip(a, b)]
    obs = sum(diff) / n
    rng = random.Random(SEED)
    not_ahead = sum((sum(diff[rng.randrange(n)] for _ in range(n)) / n) * (1 if obs >= 0 else -1) <= 0
                    for _ in range(B))
    return obs, min(1.0, 2 * not_ahead / B)


def per_question(run, gold):
    """{id: (hit@5, reciprocal rank)} for a saved run."""
    out = {}
    for r in read_jsonl(RUNS / f"{run}.jsonl"):
        rank = first_gold_rank(r["results"], gold[r["financebench_id"]])
        out[r["financebench_id"]] = (float(rank is not None and rank <= 5), 1 / rank if rank else 0.0)
    return out


def main():
    first = load_system(ANS / "Qwen-Qwen3-32B__rw_final__v1.jsonl")[2]
    final = load_system(ANS / "Qwen-Qwen3-32B__hy_final__v2.jsonl")[2]
    gold = {r["id"]: r["gold"] for r in final}
    ids = sorted(gold)

    print("1. Paired bootstrap (B=10,000, seed 42), 150 questions")
    runs = {n: per_question(n, gold) for n in
            ("bm25", "dense", "rrf", "final", "rw_final", "hy_final", "v1_rw_final")}
    for a, b, what in [("bm25", "rrf", "RRF vs BM25"), ("dense", "rrf", "RRF vs dense"),
                       ("rrf", "final", "+ reranker vote"), ("final", "rw_final", "+ metric rewriting"),
                       ("v1_rw_final", "rw_final", "header fix (re-parse)"), ("rw_final", "hy_final", "+ HyDE"),
                       ("bm25", "hy_final", "final vs BM25")]:
        cells = []
        for m, name in ((0, "R@5"), (1, "MRR")):
            d, p = paired_bootstrap([runs[a][i][m] for i in ids], [runs[b][i][m] for i in ids])
            cells.append(f"{name} {d:+.3f} (p={p:.3f})")
        print(f"   {what:24} " + "   ".join(cells))
    f1, f2 = {r["id"]: r for r in first}, {r["id"]: r for r in final}
    for name, fn in [("accuracy", lambda r: r["label"] == "correct"),
                     ("correct & grounded", lambda r: r["label"] == "correct" and r["cites_gold"]),
                     ("refusal", lambda r: r["label"] == "refusal")]:
        d, p = paired_bootstrap([float(fn(f1[i])) for i in ids], [float(fn(f2[i])) for i in ids])
        print(f"   answers {name:18} {d:+.3f} (p={p:.3f})")

    print("\n2. Gold page in top 5: BM25 vs dense, and the final system's hit rate per group")
    groups = Counter()
    hits = Counter()
    for i in ids:
        g = {(1, 1): "both", (1, 0): "BM25 only", (0, 1): "dense only", (0, 0): "neither"}[
            (int(runs["bm25"][i][0]), int(runs["dense"][i][0]))]
        groups[g] += 1
        hits[g, "rrf"] += runs["rrf"][i][0]
        hits[g, "final"] += runs["hy_final"][i][0]
    for g in ("both", "BM25 only", "dense only", "neither"):
        n = groups[g]
        print(f"   {g:11} {n:3d} ({n / 150:.1%})   RRF {hits[g, 'rrf'] / n:.1%}   final {hits[g, 'final'] / n:.1%}")

    print("\n3. Answer accuracy by whether a gold page reached the LLM context")
    for run, rows in (("first", first), ("final", final)):
        for g in (True, False):
            sub = [r for r in rows if r["gold_in_ctx"] == g]
            c = Counter(r["label"] for r in sub)
            print(f"   {run:5} gold in context={g!s:5} n={len(sub):3d}  correct {c['correct'] / len(sub):.1%}"
                  f"  incorrect {c['incorrect'] / len(sub):.1%}  refusal {c['refusal'] / len(sub):.1%}")


if __name__ == "__main__":
    main()
