"""HyDE query expansion: an LLM writes a hypothetical filing passage that would answer each question.

Usage:
    python hyde.py                     # all 150 questions -> artifacts/hyde.jsonl
    python hyde.py --limit 3           # quick check
    python rewrite.py --hyde           # retrieval with [question + hypothetical passage] as an extra query

Why: a question ("Was the company able to retain card members?") and the passage that answers it
("Card Member retention remained high") often share few words, and a question does not look like a
report sentence. The hypothetical passage is written in filing vocabulary, so it lands closer to the
real evidence, both lexically (BM25) and in embedding space (dense).

The model sees ONLY the question and the filing's metadata (company, filing type, period), never any
retrieved text or gold evidence. Its passage is used to search, never shown as an answer, so invented
facts are harmless; numbers are replaced by X because made-up figures only add noise.
"""
import argparse
import time

from common import ARTIFACTS, load_doc_info, load_questions, read_jsonl, write_jsonl
from llm import LLM

HYDE_FILE = ARTIFACTS / "hyde.jsonl"

SYSTEM = ("You are an expert in SEC filings. You write passages exactly as they would appear in a "
          "company's 10-K, 10-Q, 8-K or earnings release.")
PROMPT = """Write a short passage (3-5 sentences) that would appear in {company}'s {doc_type} for {period} and that answers the question below.
- Use the wording a filing would use: financial statement line items, note titles, MD&A phrasing.
- Do not invent specific figures: write X for every number, percentage or amount.
- Output only the passage.

Question: {question}"""


def load_hyde():
    """financebench_id -> hypothetical passage ({} if hyde.py has not been run)."""
    return {r["financebench_id"]: r["hyde"] for r in read_jsonl(HYDE_FILE)} if HYDE_FILE.exists() else {}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int)
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()

    # Thinking is not needed to imitate a filing; turning it off makes this ~10x faster on Qwen3.
    llm = LLM(max_tokens=512)
    if llm.provider == "vllm":
        llm.extra_body = {**llm.extra_body, "chat_template_kwargs": {"enable_thinking": False}}
    info = load_doc_info()
    questions = load_questions()[: args.limit] if args.limit else load_questions()
    print(f"{llm} | {len(questions)} questions", flush=True)

    def work(q):
        d = info[q["doc_name"]]
        msg = PROMPT.format(company=d["company"], doc_type=d["doc_type"].upper(), period=d["doc_period"],
                            question=q["question"])
        try:
            text = llm.chat([{"role": "system", "content": SYSTEM}, {"role": "user", "content": msg}])
        except Exception as e:                     # retrieval falls back to the question alone
            print(f"  {q['financebench_id']}: {e!r}"[:200], flush=True)
            text = ""
        return {"financebench_id": q["financebench_id"], "question": q["question"], "hyde": text}

    t0 = time.time()
    rows = llm.map(work, questions, workers=args.workers)
    write_jsonl(HYDE_FILE, rows)
    print(f"wrote {HYDE_FILE.name}: {sum(bool(r['hyde']) for r in rows)}/{len(rows)} passages "
          f"in {time.time() - t0:.0f}s")
    for r in rows[:3]:
        print(f"\nQ: {r['question'][:120]}\nHyDE: {r['hyde'][:400]}")


if __name__ == "__main__":
    main()
