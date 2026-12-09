"""End-to-end evaluation of answer files: correctness (from judge.py), provenance vs gold evidence,
retrieval of the evidence into the LLM context, and where the failures come from.

Usage:
    python eval_answers.py artifacts/answers/Qwen-Qwen3-32B__rw_final__v1.jsonl \
                           artifacts/answers/Qwen-Qwen3-32B__hy_final__v2.jsonl
Each answer file needs its judged file (artifacts/judged/<stem>__judge-*.jsonl, from judge.py).
Writes the tables to artifacts/eval/answers_report.md and prints them.

Metrics (page level, as FinanceBench gives evidence as page numbers):
  accuracy            judge label == correct (also by question type)
  refusal rate        judge label == refusal
  gold in context     >=1 gold evidence page among the k passages given to the LLM (retrieval ceiling)
  cites gold          >=1 cited page is a gold page
  cites all gold      every gold page is cited (matters for the 35 multi-page questions)
  citation precision  share of cited pages that are gold pages (answers that cite something)
  correct & grounded  correct AND cites a gold page: the answer is right *and* its provenance checks out
  failure attribution incorrect / refusal split by whether the gold page reached the context
  calibration         accuracy by the model's self-reported confidence
"""
import argparse
import sys
from collections import Counter, defaultdict
from pathlib import Path

from common import ARTIFACTS, read_jsonl
from judge import JUDGE_DIR

EVAL_DIR = ARTIFACTS / "eval"
TYPES = ("domain-relevant", "metrics-generated", "novel-generated")


def load_system(path):
    path = Path(path)
    judged = sorted(JUDGE_DIR.glob(f"{path.stem}__judge-*.jsonl"))
    if not judged:
        sys.exit(f"no judged file for {path.name}: run judge.py on it first")
    labels = {r["financebench_id"]: r for r in read_jsonl(judged[-1])}
    rows = []
    for a in read_jsonl(path):
        j = labels[a["financebench_id"]]
        gold, cited = set(a["gold_pages"]), set(a["cited_pages"])
        ctx = {c["page"] for c in a["context"]}
        rows.append({"id": a["financebench_id"], "type": a["question_type"], "label": j["label"],
                     "confidence": a["confidence"], "gold_in_ctx": bool(gold & ctx),
                     "cites_gold": bool(gold & cited), "cites_all_gold": gold <= cited,
                     "multi_page": len(gold) > 1, "cited": cited, "gold": gold, "flags": a["flags"]})
    return path.stem, judged[-1].stem.split("__judge-")[-1], rows


def pct(n, d):
    return f"{n / d:.1%}" if d else "n/a"


def metrics(rows):
    n = len(rows)
    lab = Counter(r["label"] for r in rows)
    citing = [r for r in rows if r["cited"]]
    prec = sum(len(r["cited"] & r["gold"]) / len(r["cited"]) for r in citing) / len(citing) if citing else 0
    multi = [r for r in rows if r["multi_page"]]
    m = {"n": n,
         "accuracy": pct(lab["correct"], n),
         "incorrect": pct(lab["incorrect"], n),
         "refusal": pct(lab["refusal"], n),
         "gold in context": pct(sum(r["gold_in_ctx"] for r in rows), n),
         "cites gold": pct(sum(r["cites_gold"] for r in rows), n),
         "cites all gold (multi-page qs)": pct(sum(r["cites_all_gold"] for r in multi), len(multi)),
         "citation precision": f"{prec:.1%}",
         "correct & grounded": pct(sum(r["label"] == "correct" and r["cites_gold"] for r in rows), n)}
    for t in TYPES:
        sub = [r for r in rows if r["type"] == t]
        m[f"accuracy: {t}"] = pct(sum(r["label"] == "correct" for r in sub), len(sub))
    return m


def table(header, names, cols):
    out = [f"| {header} | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
    for k in cols[0]:
        out.append(f"| {k} | " + " | ".join(str(c[k]) for c in cols) + " |")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("answers", nargs="+")
    args = ap.parse_args()
    systems = [load_system(p) for p in args.answers]
    names = [s[0] for s in systems]
    lines = [f"# Answer evaluation (judge: {systems[0][1]})", ""]

    lines += ["## Summary", ""] + table("metric", names, [metrics(rows) for _, _, rows in systems]) + [""]

    for name, _, rows in systems:
        lines += [f"## {name}", "", "### Failure attribution (does the gold page reach the LLM context?)", "",
                  "| label | gold page in context | gold page not retrieved |", "|---|---|---|"]
        c = Counter((r["label"], r["gold_in_ctx"]) for r in rows)
        for lab in ("correct", "incorrect", "refusal"):
            lines.append(f"| {lab} | {c[(lab, True)]} | {c[(lab, False)]} |")
        wrong_in = c[("incorrect", True)] + c[("refusal", True)]
        wrong_out = c[("incorrect", False)] + c[("refusal", False)]
        lines += ["", f"Failures with the evidence in context (reasoning / extraction): {wrong_in}; "
                      f"failures where retrieval missed the gold page: {wrong_out}.", "",
                  "### Calibration (accuracy by self-reported confidence)", "", "| confidence | n | accuracy |", "|---|---|---|"]
        by = defaultdict(list)
        for r in rows:
            by[r["confidence"]].append(r["label"] == "correct")
        for conf in ("high", "medium", "low"):
            v = by.get(conf, [])
            lines.append(f"| {conf} | {len(v)} | {pct(sum(v), len(v))} |")
        flags = Counter(k for r in rows for k in {f.split(":")[0] for f in r["flags"]})
        flagged = [r["label"] == "correct" for r in rows if r["flags"]]
        clean = [r["label"] == "correct" for r in rows if not r["flags"]]
        lines += ["", "### Verification flags (answers carrying each)", "",
                  ", ".join(f"{k}: {v}" for k, v in flags.most_common()) or "none", "",
                  f"Accuracy of flagged answers: {pct(sum(flagged), len(flagged))} (n={len(flagged)}) vs "
                  f"unflagged: {pct(sum(clean), len(clean))} (n={len(clean)}).", ""]

    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    out = EVAL_DIR / "answers_report.md"
    out.write_text("\n".join(lines))
    print("\n".join(lines))
    print(f"\n-> {out}")


if __name__ == "__main__":
    main()
