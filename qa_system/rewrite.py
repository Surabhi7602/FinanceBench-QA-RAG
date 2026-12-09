"""Query rewriting with a financial-metric dictionary (no LLM).

Usage:
    python rewrite.py --show          # print the rewrites for every question (no retrieval)
    python rewrite.py                 # rewritten retrieval -> runs/rw_*.jsonl, ending in runs/rw_final.jsonl

Problem: questions name a *metric* ("quick ratio", "inventory turnover") but the evidence is a *financial
statement* whose text never uses that word (the balance sheet lists "Cash and cash equivalents",
"Accounts receivable", ...). The dictionary maps each metric to the statements and line items of its
standard textbook formula, and each needed statement becomes one extra sub-query.

The dictionary was written from standard formula definitions, not by tuning on the gold evidence.

Pipeline (same shape as runs/final.jsonl, so the comparison is like-for-like):
    rw_bm25   = RRF over BM25 results of [original question + sub-queries]
    rw_dense  = RRF over dense results of [original question + sub-queries]
    rw_rrf    = RRF(rw_bm25, rw_dense)               -> top-50 reranked against the ORIGINAL question
    rw_final  = RRF(rw_rerank, rw_bm25, rw_dense)
Questions that match no metric get no sub-queries, i.e. exactly the original pipeline.
"""
import argparse
import re
import time
from collections import Counter

from common import RUN_DIR, load_questions, write_jsonl
from retrieve import TOP_K, fuse, rrf

BS, IS, CF = "balance sheet", "income statement", "cash flow statement"
STATEMENT_QUERY = {   # how each statement is titled in filings
    BS: "consolidated balance sheets",
    IS: "consolidated statements of income operations",
    CF: "consolidated statements of cash flows",
}

# metric regex -> {statement: [line items]}, from standard formula definitions
METRICS = [
    # --- liquidity -------------------------------------------------------------------------
    ("quick ratio", r"\bquick ratio|acid[- ]test",
     {BS: ["cash and cash equivalents", "marketable securities", "accounts receivable", "total current liabilities"]}),
    ("current ratio", r"\bcurrent ratio",
     {BS: ["total current assets", "total current liabilities"]}),
    ("cash ratio", r"\bcash ratio",
     {BS: ["cash and cash equivalents", "marketable securities", "total current liabilities"]}),
    ("working capital", r"\bworking capital",
     {BS: ["total current assets", "total current liabilities"]}),
    ("liquidity", r"\bliquidity",
     {BS: ["cash and cash equivalents", "total current assets", "total current liabilities"]}),
    # --- efficiency / turnover -------------------------------------------------------------
    ("inventory turnover / DIO", r"inventory turnover|days inventory|\bdio\b|sold its inventory|inventory days",
     {IS: ["cost of sales", "cost of goods sold"], BS: ["inventories"]}),
    ("DPO", r"days payable|\bdpo\b|payables? turnover",
     {IS: ["cost of sales", "cost of goods sold"], BS: ["accounts payable"]}),
    ("DSO / receivables turnover", r"days sales outstanding|\bdso\b|receivables? turnover",
     {IS: ["net sales", "revenue"], BS: ["accounts receivable"]}),
    ("cash conversion cycle", r"cash conversion cycle",
     {IS: ["net sales", "cost of sales"], BS: ["inventories", "accounts receivable", "accounts payable"]}),
    ("fixed asset turnover", r"fixed asset turnover",
     {IS: ["net sales", "revenue"], BS: ["property, plant and equipment, net"]}),
    ("asset turnover", r"(?<!fixed )asset turnover",
     {IS: ["net sales", "revenue"], BS: ["total assets"]}),
    ("capital intensity", r"capital[- ]intensive|capital intensity",
     {CF: ["purchases of property, plant and equipment", "capital expenditures"],
      BS: ["property, plant and equipment, net", "total assets"], IS: ["net sales", "revenue"]}),
    # --- profitability ---------------------------------------------------------------------
    ("gross margin", r"gross (profit )?margin|gross profit",
     {IS: ["net sales", "cost of sales", "gross profit"]}),
    ("operating margin", r"operating (profit )?margin|operating income margin|operating income",
     {IS: ["operating income", "net sales", "revenue"]}),
    ("net margin", r"net (profit |income )?margin|profit margin",
     {IS: ["net income", "net sales", "revenue"]}),
    ("EBITDA", r"\bebitda\b",
     {IS: ["operating income", "net sales"], CF: ["depreciation and amortization"]}),
    ("ROA", r"return on (total )?assets|\broa\b",
     {IS: ["net income"], BS: ["total assets"]}),
    ("ROE", r"return on (shareholders'? |stockholders'? )?equity|\broe\b",
     {IS: ["net income"], BS: ["total shareholders' equity"]}),
    ("effective tax rate", r"effective tax rate",
     {IS: ["income before income taxes", "provision for income taxes"]}),
    ("EPS", r"earnings per share|\beps\b",
     {IS: ["earnings per share basic diluted", "net income"]}),
    ("COGS", r"cost of goods sold|\bcogs\b|cost of sales",
     {IS: ["cost of sales", "cost of goods sold"]}),
    ("revenue growth", r"(revenue|sales|top[- ]line) growth|growth in (revenue|sales)",
     {IS: ["net sales", "total revenue"]}),
    # --- leverage / coverage ---------------------------------------------------------------
    ("debt to equity", r"debt[- ]to[- ]equity|leverage|solvency",
     {BS: ["long-term debt", "short-term borrowings", "total shareholders' equity"]}),
    ("interest coverage", r"interest coverage|times interest earned",
     {IS: ["operating income", "interest expense"]}),
    # --- cash flow -------------------------------------------------------------------------
    ("capex", r"capital expenditures?|\bcapex\b",
     {CF: ["purchases of property, plant and equipment", "capital expenditures"]}),
    ("D&A", r"depreciation|amortization|\bd&a\b",
     {CF: ["depreciation and amortization"]}),
    ("free cash flow", r"free cash flow|\bfcf\b",
     {CF: ["net cash provided by operating activities", "purchases of property, plant and equipment"]}),
    ("operating cash flow", r"(operating cash flow|cash flows? from operations|cash from operations)",
     {CF: ["net cash provided by operating activities"]}),
    ("dividend payout", r"dividend payout|payout ratio|dividends paid",
     {CF: ["dividends paid"], IS: ["net income"]}),
]
_COMPILED = [(name, re.compile(rx, re.I), items) for name, rx, items in METRICS]
PERIOD_RE = re.compile(r"\b(?:FY\s?\d{2,4}|Q[1-4](?:\s+(?:of\s+)?FY\s?\d{2,4})?|(?:19|20)\d{2})\b", re.I)


def rewrite(question):
    """-> (matched metric names, [sub-query, ...]); one sub-query per needed statement."""
    matched, by_stmt = [], {}
    for name, rx, items in _COMPILED:
        if rx.search(question):
            matched.append(name)
            for stmt, lines in items.items():
                acc = by_stmt.setdefault(stmt, [])
                acc.extend(l for l in lines if l not in acc)
    periods = " ".join(dict.fromkeys(m.group(0) for m in PERIOD_RE.finditer(question)))
    subs = [f"{STATEMENT_QUERY[s]}: {', '.join(lines)} {periods}".strip() for s, lines in by_stmt.items()]
    return matched, subs


def multi_query(search_fn, doc, queries):
    return rrf([search_fn(doc, q, TOP_K) for q in queries])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--show", action="store_true", help="only print the rewrites")
    ap.add_argument("--hyde", action="store_true",
                    help="also search with [question + hypothetical passage] (hyde.py); runs are named hy_*")
    args = ap.parse_args()
    p = "hy" if args.hyde else "rw"
    hyde = {}
    if args.hyde:
        from hyde import load_hyde
        hyde = load_hyde()
        print(f"HyDE passages for {sum(bool(v) for v in hyde.values())}/{len(hyde)} questions")
    questions = load_questions()
    rewrites = {q["financebench_id"]: rewrite(q["question"]) for q in questions}

    hit = Counter(q["question_type"] for q in questions if rewrites[q["financebench_id"]][1])
    total = Counter(q["question_type"] for q in questions)
    print("questions with >=1 sub-query: " + ", ".join(f"{t} {hit[t]}/{total[t]}" for t in sorted(total)))
    if args.show:
        for q in questions:
            names, subs = rewrites[q["financebench_id"]]
            if subs:
                print(f"\n[{q['question_type']}] {q['question'][:140]}\n  metrics: {names}")
                for s in subs:
                    print(f"  -> {s}")
        return

    from index import bm25_search, dense_search
    from rerank import rerank

    t0 = time.time()
    rows = {f"{p}_bm25": [], f"{p}_dense": []}
    for q in questions:
        queries = [q["question"]] + rewrites[q["financebench_id"]][1]
        if hyde.get(q["financebench_id"]):           # the question plus the generated answer, one query
            queries.append(q["question"] + "\n" + hyde[q["financebench_id"]])
        base = {k: q[k] for k in ("financebench_id", "doc_name", "question")}
        base["sub_queries"] = queries[1:]
        for name, fn in ((f"{p}_bm25", bm25_search), (f"{p}_dense", dense_search)):
            rows[name].append({**base, "results": [[c, round(s, 6)] for c, s in multi_query(fn, q["doc_name"], queries)]})
    for name, rs in rows.items():
        write_jsonl(RUN_DIR / f"{name}.jsonl", rs)
    print(f"[{p}_bm25, {p}_dense] multi-query retrieval in {time.time() - t0:.0f}s")

    fuse((f"{p}_bm25", f"{p}_dense"), out=f"{p}_rrf")
    from common import read_jsonl
    t0, out = time.time(), []
    for r in read_jsonl(RUN_DIR / f"{p}_rrf.jsonl"):
        ranked = rerank(r["question"], r["doc_name"], [c for c, _ in r["results"][:50]])
        out.append({**{k: r[k] for k in ("financebench_id", "doc_name", "question")},
                    "results": [[c, round(s, 6)] for c, s in ranked]})
    write_jsonl(RUN_DIR / f"{p}_rerank.jsonl", out)
    print(f"[{p}_rerank] reranked top-50 in {time.time() - t0:.0f}s")
    fuse((f"{p}_rerank", f"{p}_bm25", f"{p}_dense"), out=f"{p}_final")


if __name__ == "__main__":
    main()
