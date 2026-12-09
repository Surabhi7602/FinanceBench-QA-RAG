"""LLM judge: grade each answer against the FinanceBench gold answer.

Usage:
    python judge.py artifacts/answers/Qwen-Qwen3-32B__hy_final__v2.jsonl [more answer files ...]
    python judge.py <file> --limit 5 --show 5        # quick check, print 5 judgements
    python judge.py <file> --review 20               # write 20 random judgements to a TSV for hand-checking

Labels follow the FinanceBench paper's human grading: correct / incorrect / refusal.
The judge sees only the question, the gold answer (+ FinanceBench's justification when there is one)
and our final answer: not our reasoning or retrieved passages, so it grades the answer, not the effort.

Use a different model family from the answerer (answers: Qwen3-32B; judge: e.g. gpt-oss-120b), so the
judge does not share the answerer's blind spots or favour its style.

Cross-check: for gold answers that are a single number we also record a deterministic numeric match
(any number in our answer within 1% / rounding of the gold, any unit scale), and report how often the
judge agrees with it.

Output: artifacts/judged/<answer file>__judge-<model>.jsonl and a summary table.
"""
import argparse
import random
import re
import time
from collections import Counter, defaultdict
from pathlib import Path

from answer import stated_numbers, answer_matches
from common import ARTIFACTS, load_questions, read_jsonl, write_jsonl
from llm import LLM

JUDGE_DIR = ARTIFACTS / "judged"
LABELS = ("correct", "incorrect", "refusal")

SYSTEM = """You grade answers to questions about company financial filings against a reference (gold) answer written by a financial analyst.

Labels:
- "correct": the answer gives the gold answer's key fact or conclusion.
- "incorrect": the answer gives a different value or conclusion, or misses or contradicts the gold's key point.
- "refusal": the answer does not commit to an answer (e.g. says the information is not available or cannot be determined).

Grading rules:
- Numbers: accept rounding and unit or format differences ($1,577 million = $1.58 billion = 1577; 0.153 = 15.3%). Accept a value within about 1% of the gold, or one that matches it at the precision the gold is given. A sign difference is fine when it is only a presentation convention (capital expenditure shown as (1,577) or 1,577).
- Equivalent information counts: if the answer states figures from which the gold's key fact follows directly (e.g. $81M of $93M where the gold says 87%), it is correct.
- Yes/No questions: the answer's verdict must match the gold's verdict; supporting figures, if given, must not contradict the gold.
- Explanatory questions: correct if the answer contains the gold's main points; extra correct detail is fine. Missing the main point, or contradicting the gold, is incorrect.
- Judge only against the gold answer. Do not use your own knowledge of the company, and do not reward or penalise style or length.
- Wrong but confident is "incorrect", not "refusal". A partial attempt that gives a wrong value is "incorrect"."""

USER = """Question: {question}

Gold answer: {gold}
{justification}
Answer to grade: {answer}

Grade the answer. Reply as JSON: {{"label": "correct" | "incorrect" | "refusal", "reason": "<one sentence>"}}"""

SCHEMA = {
    "type": "object", "additionalProperties": False, "required": ["label", "reason"],
    "properties": {"label": {"type": "string", "enum": list(LABELS)},
                   "reason": {"type": "string", "maxLength": 400}},
}

NUMERIC_GOLD_RE = re.compile(r"[-$(]*\d[\d,]*(\.\d+)?\)?\s*%?(\s*(million|billion|days|times))?", re.I)


def numeric_match(gold, answer):
    """True/False when the gold answer is a single number, else None."""
    g = gold.strip()
    if not NUMERIC_GOLD_RE.fullmatch(g):
        return None
    return answer_matches(answer, stated_numbers(g)[0][0])


def judge_one(llm, q, r):
    just = (q.get("justification") or "").strip()
    msg = USER.format(question=q["question"], gold=q["answer"].strip(),
                      justification=f"Gold answer justification: {just}\n" if just else "",
                      answer=r["final_answer"].strip() or "(no answer)")
    out = {"financebench_id": r["financebench_id"], "doc_name": r["doc_name"],
           "question_type": r["question_type"], "question": q["question"], "gold_answer": q["answer"],
           "answer": r["final_answer"], "numeric_match": numeric_match(q["answer"], r["final_answer"])}
    if not r["final_answer"].strip():
        return {**out, "label": "refusal", "reason": "empty answer", "judge": "rule"}
    try:
        j = llm.chat_json([{"role": "system", "content": SYSTEM}, {"role": "user", "content": msg}],
                          SCHEMA, name="grade")
        label = str(j.get("label", "")).strip().lower()
        if label not in LABELS:
            raise ValueError(f"bad label {label!r}")
        return {**out, "label": label, "reason": str(j.get("reason", ""))[:400], "judge": f"{llm.model}"}
    except Exception as e:
        return {**out, "label": "error", "reason": f"{e}"[:300], "judge": f"{llm.model}"}


def summarize(rows, name):
    n = len(rows)
    by_type = defaultdict(Counter)
    for r in rows:
        by_type[r["question_type"]][r["label"]] += 1
        by_type["ALL"][r["label"]] += 1
    print(f"\n{name}  ({n} answers)")
    print(f"{'type':22} {'correct':>8} {'incorrect':>10} {'refusal':>8} {'error':>6}   accuracy")
    for t in sorted(by_type, key=lambda t: (t == "ALL", t)):
        c = by_type[t]; tot = sum(c.values())
        print(f"{t:22} {c['correct']:8} {c['incorrect']:10} {c['refusal']:8} {c['error']:6}   "
              f"{c['correct'] / tot:.1%}")
    num = [r for r in rows if r["numeric_match"] is not None and r["label"] in LABELS]
    if num:
        agree = sum((r["label"] == "correct") == r["numeric_match"] for r in num)
        print(f"judge vs numeric match on {len(num)} single-number gold answers: agree {agree}/{len(num)} "
              f"({agree / len(num):.0%})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("answers", nargs="+", help="answer .jsonl files from answer.py")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--show", type=int, default=0, help="print N judgements")
    ap.add_argument("--review", type=int, default=0, help="write N random judgements to a TSV for hand-checking")
    args = ap.parse_args()

    llm = LLM(max_tokens=4096)
    qs = {q["financebench_id"]: q for q in load_questions()}
    model_tag = re.sub(r"[^A-Za-z0-9.-]+", "-", llm.model)
    print(llm, flush=True)

    for path in map(Path, args.answers):
        answers = read_jsonl(path)[: args.limit] if args.limit else read_jsonl(path)
        t0 = time.time()
        rows = llm.map(lambda r: judge_one(llm, qs[r["financebench_id"]], r), answers, workers=args.workers)
        out = JUDGE_DIR / f"{path.stem}__judge-{model_tag}.jsonl"
        write_jsonl(out, rows)
        summarize(rows, f"{path.stem}  [{time.time() - t0:.0f}s -> judged/{out.name}]")
        for r in rows[: args.show]:
            print(f"\n- [{r['label']}] Q: {r['question'][:110]}\n  gold: {r['gold_answer'][:110]!r}\n"
                  f"  ans:  {r['answer'][:160]!r}\n  why:  {r['reason']}")
        if args.review:
            sample = random.Random(0).sample(rows, min(args.review, len(rows)))
            tsv = out.with_suffix(".review.tsv")
            clean = lambda s: re.sub(r"\s+", " ", str(s))
            with open(tsv, "w") as f:
                f.write("financebench_id\tlabel\tmy_label\tquestion\tgold\tanswer\treason\n")
                for r in sample:
                    f.write("\t".join(clean(x) for x in (r["financebench_id"], r["label"], "", r["question"],
                                                         r["gold_answer"], r["answer"], r["reason"])) + "\n")
            print(f"review sheet: {tsv}  (fill in my_label, then compare)")


if __name__ == "__main__":
    main()
