"""Part 1 validation: did parsing + chunking preserve the gold evidence?

For every gold evidence item (doc_name, evidence_page_num, evidence_text) we measure, using only
chunks on the gold page:
  page_cov     share of evidence tokens found in the union of that page's chunks (parsing loss)
  best_cov     share of evidence tokens found in the single best chunk on the page (chunk fragmentation)
  num_recall   share of the evidence's numbers found on the page's chunks (numbers are what we must answer)
Also prints corpus statistics and the worst cases to inspect by hand.

Usage: python check_parse.py [--worst 15]
"""
import argparse
import collections
import re
import statistics as st

from common import ARTIFACTS, CHUNK_DIR, load_chunks, load_questions

TOKEN_RE = re.compile(r"[a-z]+|\d[\d,]*\.?\d*")


def tokens(text):
    out = []
    for t in TOKEN_RE.findall(text.lower()):
        out.append(t.replace(",", "").rstrip(".") if t[0].isdigit() else t)
    return out


def numbers(text):
    return {t for t in tokens(text) if t[0].isdigit() and len(t) >= 2}   # skip lone digits like footnote 1


def coverage(ev_tokens, chunk_token_set):
    return sum(t in chunk_token_set for t in ev_tokens) / len(ev_tokens) if ev_tokens else 1.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--worst", type=int, default=15)
    args = ap.parse_args()

    questions = load_questions()
    docs = sorted({q["doc_name"] for q in questions})
    missing = [d for d in docs if not (CHUNK_DIR / f"{d}.jsonl").exists()]
    if missing:
        print(f"WARNING: {len(missing)} docs not parsed yet: {missing[:5]}")
    chunks = {d: load_chunks(d) for d in docs if d not in missing}

    # ---- corpus statistics -------------------------------------------------------------
    allc = [c for cs in chunks.values() for c in cs]
    kinds = collections.Counter(c["kind"] for c in allc)
    words = [c["n_words"] for c in allc]
    print(f"docs parsed: {len(chunks)}  chunks: {len(allc)}  {dict(kinds)}")
    print(f"words/chunk: median {st.median(words):.0f}, p90 {sorted(words)[int(.9 * len(words))]}, max {max(words)}")
    print(f"chunks with section: {sum(bool(c['section']) for c in allc) / len(allc):.1%}  "
          f"with units: {sum(bool(c.get('units')) for c in allc) / len(allc):.1%}")
    tables = [c for c in allc if c["kind"] == "table"]
    if tables:
        print(f"table chunks with title: {sum(bool(c.get('title')) for c in tables) / len(tables):.1%}")
    empty_docs = [d for d, cs in chunks.items() if len(cs) < 20]
    if empty_docs:
        print(f"docs with <20 chunks (scanned/image PDFs?): {empty_docs}")

    # ---- gold evidence coverage ----------------------------------------------------------
    rows = []
    for q in questions:
        cs = chunks.get(q["doc_name"])
        if cs is None:
            continue
        for ev in q["evidence"]:
            page = ev["evidence_page_num"]
            on_page = [c for c in cs if c["page"] == page]
            ev_tok = tokens(ev["evidence_text"])
            page_set = set(t for c in on_page for t in tokens(c["text"]))
            best = max((coverage(ev_tok, set(tokens(c["text"]))) for c in on_page), default=0.0)
            nums = numbers(ev["evidence_text"])
            rows.append({"id": q["financebench_id"], "doc": q["doc_name"], "page": page,
                         "type": q["question_type"], "n_chunks": len(on_page),
                         "page_cov": coverage(ev_tok, page_set), "best_cov": best,
                         "num_recall": (sum(n in page_set for n in nums) / len(nums)) if nums else None})

    def summarize(rs, label):
        nr = [r["num_recall"] for r in rs if r["num_recall"] is not None]
        print(f"{label:<20} n={len(rs):<4} page_cov {st.mean(r['page_cov'] for r in rs):.3f}  "
              f"best_cov {st.mean(r['best_cov'] for r in rs):.3f}  "
              f"num_recall {st.mean(nr) if nr else float('nan'):.3f}  "
              f"page_cov>=0.9: {sum(r['page_cov'] >= .9 for r in rs) / len(rs):.1%}  "
              f"no chunks on page: {sum(r['n_chunks'] == 0 for r in rs)}")

    print("\nGold-evidence coverage")
    summarize(rows, "ALL")
    for t in sorted({r["type"] for r in rows}):
        summarize([r for r in rows if r["type"] == t], t)

    print(f"\nWorst {args.worst} by page coverage:")
    for r in sorted(rows, key=lambda r: r["page_cov"])[: args.worst]:
        print(f"  {r['id']:<24} {r['doc']:<32} p{r['page']:<4} chunks={r['n_chunks']:<3} "
              f"page_cov={r['page_cov']:.2f} best={r['best_cov']:.2f} num={r['num_recall']}")

    out = ARTIFACTS / "parse_report.tsv"
    with open(out, "w") as f:
        f.write("\t".join(rows[0].keys()) + "\n")
        for r in rows:
            f.write("\t".join(str(v) for v in r.values()) + "\n")
    print(f"\nper-evidence report -> {out}")


if __name__ == "__main__":
    main()
