"""Part 5: answer generation with provenance.

Usage:
    python answer.py                       # all 150 questions, top-8 chunks of runs/hy_final.jsonl (the final system)
    python answer.py --limit 5             # quick test
    python answer.py --ids financebench_id_03029 --k 10
    LLM_PROVIDER=vllm LLM_MODEL=Qwen/Qwen3-32B python answer.py      (see llm.py for providers)

For each question:
  1. Context: top-k retrieved chunks. Split tables are reassembled from all their parts (header rows
     de-duplicated). Each block is tagged [C1], [C2], ... with page, section, table title and units.
  2. The LLM answers ONLY from the context and returns JSON: answer, reasoning, the numeric inputs it used
     (each with its source block and a quote), a formula over those inputs, citations and confidence.
  3. Python evaluates the formula (safe AST evaluator) - the LLM never does the final arithmetic.
     If the model's stated number disagrees with the computed one, the computed value is reported.
  4. Citation check: every input value must appear in the block it cites, otherwise it is flagged.
  5. Provenance: every cited block -> doc, page (0-based = FinanceBench evidence_page_num), page_label
     (1-based, as printed), section, kind and text.

Output: artifacts/answers/<out>.jsonl (one line per question), default name from model + run.
"""
import argparse
import ast
import math
import copy
import json
import operator
import re
import time
from functools import lru_cache

from common import ARTIFACTS, RUN_DIR, load_chunks, load_questions, read_jsonl, write_jsonl
from llm import LLM

ANSWER_DIR = ARTIFACTS / "answers"
CONTEXT_CHAR_BUDGET = 28000      # ~8k tokens of context; Qwen3-32B is served with a 32k window

SYSTEM = """You are a meticulous financial analyst answering questions about one company filing (10-K, 10-Q, 8-K or earnings release).

Rules:
- Use ONLY the numbered context blocks [C1], [C2], ... Do not use outside knowledge of the company.
- Every number you use must be copied exactly from a block. For each input, "source" is the block id ONLY
  (e.g. "C3", nothing else), and "quote" is the short verbatim text from that block containing the number.
- "citations" lists the block ids ONLY (e.g. ["C1", "C4"]) of every block that supports the answer.
- Pay attention to units (thousands / millions / billions), fiscal years and column headers. Parentheses mean negative numbers.
- If a calculation is needed, list each input in "inputs" with a snake_case name, and write "formula" as a Python arithmetic expression over those names (e.g. "capex / revenue * 100"). Write "none" as the formula when no calculation is needed.
- Keep every field short: a quote is one table row or sentence (under 200 characters). Never repeat text.
- If the question asks for a judgement (e.g. "is the company capital-intensive?"), give the judgement and support it with the numbers.
- If the context does not contain the needed information, say so in "answer" and set confidence to "low".
- "answer" must be concise and directly answer the question, with units and the period it refers to."""

SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["answer", "reasoning", "inputs", "formula", "citations", "confidence"],
    "properties": {
        "answer": {"type": "string", "maxLength": 1500},
        "reasoning": {"type": "string", "maxLength": 3000},
        "inputs": {"type": "array", "items": {
            "type": "object", "additionalProperties": False,
            "required": ["name", "value", "unit", "source", "quote"],
            "properties": {"name": {"type": "string", "maxLength": 60}, "value": {"type": "number"},
                           "unit": {"type": "string", "maxLength": 30},
                           "source": {"type": "string"}, "quote": {"type": "string", "maxLength": 300}}}},
        "formula": {"type": "string", "maxLength": 400},
        "citations": {"type": "array", "items": {"type": "string"}},
        "confidence": {"type": "string", "enum": ["low", "medium", "high"]},
    },
}


EMPTY_OUT = {"answer": "", "reasoning": "", "inputs": [], "formula": "", "citations": [], "confidence": "low"}


def _json_field(raw, key):
    """The complete string value of "key" in a possibly truncated JSON reply, or ""."""
    m = re.search(r'"%s"\s*:\s*"((?:[^"\\]|\\.)*)"' % key, raw or "")
    if not m:
        return ""
    try:
        return json.loads(f'"{m.group(1)}"')
    except ValueError:
        return m.group(1)


def salvage(raw):
    """Recover answer / reasoning / cited block ids from a reply that is not valid JSON (e.g. it
    looped until max_tokens after the answer was already written). Inputs are dropped: unverifiable."""
    out = dict(EMPTY_OUT, inputs=[], citations=[])
    if not raw:
        return out
    out["answer"], out["reasoning"] = _json_field(raw, "answer"), _json_field(raw, "reasoning")
    out["confidence"] = _json_field(raw, "confidence") or "low"
    out["citations"] = sorted({f"C{n}" for n in TAG_RE.findall(out["answer"] + " " + out["reasoning"])},
                              key=lambda t: int(t[1:]))
    return out


PLAIN_PROMPT = ("Your structured reply failed. Answer the question again in plain text, at most 3 sentences, "
                "with units and period, and cite the block ids you used in brackets, e.g. [C3].")


def plain_answer(llm, messages):
    """Last resort: a short free-text answer; citations are the [Cn] tags it mentions."""
    out = dict(EMPTY_OUT, inputs=[], citations=[])
    try:
        text = llm.chat(messages + [{"role": "user", "content": PLAIN_PROMPT}], max_tokens=4096)
    except Exception:
        return out
    text = text.strip()[:1500]
    out["answer"], out["reasoning"] = text, "plain-text fallback"
    out["citations"] = sorted({f"C{n}" for n in TAG_RE.findall(text)}, key=lambda t: int(t[1:]))
    return out


def make_schema(tags):
    """SCHEMA with source / citations restricted to this question's block ids, so constrained
    decoding (vLLM json_schema) can only emit e.g. "C3", never a description."""
    s = copy.deepcopy(SCHEMA)
    s["properties"]["inputs"]["items"]["properties"]["source"] = {"type": "string", "enum": list(tags)}
    s["properties"]["citations"]["items"] = {"type": "string", "enum": list(tags)}
    return s


TAG_RE = re.compile(r"\bC(\d+)\b")


def normalize_tags(out, by_tag):
    """Force every source / citation to a bare block id ("C3"). Needed when the provider cannot
    enforce the schema (json_object / prompt-only fallback). Text around the id is moved to quote."""
    for inp in out.get("inputs", []):
        raw = str(inp.get("source", ""))
        tags = [f"C{n}" for n in TAG_RE.findall(raw) if f"C{n}" in by_tag]
        try:
            v = float(inp.get("value", 0))
            hit = [t for t in tags if value_in_text(v, by_tag[t]["text"])]
        except (TypeError, ValueError):
            hit = []
        inp["source"] = (hit or tags or [""])[0]
        if raw.strip() not in ("", inp["source"]) and not inp.get("quote"):
            inp["quote"] = raw
    out["citations"] = [t for t in dict.fromkeys(f"C{n}" for c in out.get("citations", [])
                                                 for n in TAG_RE.findall(str(c))) if t in by_tag]
    return out


# ---------------------------------------------------------------------------
# 1. Context building
# ---------------------------------------------------------------------------
@lru_cache(maxsize=16)
def _doc_chunks(doc):
    chunks = load_chunks(doc)
    by_id = {c["chunk_id"]: c for c in chunks}
    tables = {}
    for c in chunks:
        if c.get("table_id"):
            tables.setdefault(c["table_id"], []).append(c)
    for parts in tables.values():
        parts.sort(key=lambda c: c["part"])
    return by_id, tables


def reassemble_table(parts):
    """Join table parts; later parts repeat the header rows, so drop leading lines identical to part 0's."""
    first = parts[0]["text"].splitlines()
    out = list(first)
    for p in parts[1:]:
        lines = p["text"].splitlines()
        i = 0
        while i < len(lines) and i < len(first) and lines[i] == first[i]:
            i += 1
        out.extend(lines[i:])
    return "\n".join(out)


def build_context(doc, ranked_ids, k):
    """-> list of blocks {tag, chunk_ids, page, page_label, section, kind, title, units, text}."""
    by_id, tables = _doc_chunks(doc)
    blocks, used, size = [], set(), 0
    for cid in ranked_ids:
        if len(blocks) >= k:
            break
        c = by_id.get(cid)
        if c is None or cid in used:
            continue
        if c["kind"] == "table" and c.get("table_id"):
            parts = tables[c["table_id"]]
            ids, text = [p["chunk_id"] for p in parts], reassemble_table(parts)
        else:
            ids, text = [cid], c["text"]
        if size + len(text) > CONTEXT_CHAR_BUDGET and blocks:
            continue                                   # skip oversize blocks once we have some context
        used.update(ids)
        size += len(text)
        blocks.append({"tag": f"C{len(blocks) + 1}", "chunk_ids": ids, "doc_name": doc, "page": c["page"],
                       "page_label": c["page_label"], "section": c.get("section"), "kind": c["kind"],
                       "title": c.get("title"), "units": c.get("units"), "text": text})
    return blocks


def format_context(blocks):
    out = []
    for b in blocks:
        head = [f"[{b['tag']}] page {b['page_label']}"]
        if b["section"]:
            head.append(b["section"])
        if b["kind"] == "table":
            head.append(f"table: {b['title']}" if b["title"] else "table")
        if b["units"]:
            head.append(f"units: {b['units']}")
        out.append(" | ".join(head) + "\n" + b["text"])
    return "\n\n".join(out)


# ---------------------------------------------------------------------------
# 3. Safe formula evaluation
# ---------------------------------------------------------------------------
_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
        ast.Pow: operator.pow, ast.USub: operator.neg, ast.UAdd: operator.pos}
_FUNCS = {"abs": abs, "round": round, "min": min, "max": max, "sqrt": math.sqrt}


def safe_eval(formula, variables):
    """Evaluate +-*/** arithmetic over named inputs; anything else raises ValueError."""
    def ev(node):
        if isinstance(node, ast.Expression):
            return ev(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        if isinstance(node, ast.Name):
            if node.id not in variables:
                raise ValueError(f"unknown name {node.id!r}")
            return variables[node.id]
        if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
            return _OPS[type(node.op)](ev(node.left), ev(node.right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
            return _OPS[type(node.op)](ev(node.operand))
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _FUNCS:
            return _FUNCS[node.func.id](*[ev(a) for a in node.args])
        raise ValueError(f"unsupported expression: {ast.dump(node)[:60]}")
    return float(ev(ast.parse(formula, mode="eval")))


# ---------------------------------------------------------------------------
# 4. Citation / number verification
# ---------------------------------------------------------------------------
NUM_RE = re.compile(r"\d[\d,]*(?:\.\d+)?")


def numbers_in(text):
    return [float(n.replace(",", "")) for n in NUM_RE.findall(text)]


def value_in_text(value, text):
    """True if |value| appears in text (exact up to rounding of the printed precision)."""
    v = abs(value)
    for x in numbers_in(text):
        if math.isclose(v, x, rel_tol=1e-4, abs_tol=0.005):
            return True
    return False


STATED_RE = re.compile(r"\d[\d,]*(?:\.(\d+))?")
# the model may state the result in another unit than the formula computes in:
# 0.153 vs "15.3%", 8,738 (millions) vs "$8.74 billion", 1,577 vs "$1.58 billion"
SCALES = (1, 100, 0.01, 1e3, 1e-3, 1e6, 1e-6, 1e9, 1e-9)


def stated_numbers(text):
    """(value, decimals) for each number in text, skipping bare years such as 2022."""
    out = []
    for m in STATED_RE.finditer(text or ""):
        raw = m.group(0)
        if re.fullmatch(r"(19|20)\d\d", raw):
            continue
        out.append((float(raw.replace(",", "")), len(m.group(1) or "")))
    return out


def answer_matches(text, computed):
    """True if any number in the answer equals the computed value in some unit scale, allowing
    1% relative error or the rounding of the printed precision ("8.7" covers 8.65..8.75)."""
    c = abs(computed)
    if c == 0:
        return any(v == 0 for v, _ in stated_numbers(text))
    for v, dec in stated_numbers(text):
        for k in SCALES:
            target = c * k
            if abs(v - target) <= max(0.01 * target, 0.5 * 10 ** -dec) + 1e-12:
                return True
    return False


def is_numeric_answer(text):
    """Short answers that are essentially one figure ("$1,577 million", "15.3% in FY2022").
    Yes/no and explanatory answers are not: there the formula only computes supporting evidence."""
    words = (text or "").split()
    return bool(words) and len(words) <= 20 and not re.match(r"(?i)\W*(yes|no)\b", text)


def fmt_number(x):
    return f"{x:,.2f}".rstrip("0").rstrip(".") if abs(x) < 1e15 else str(x)


# ---------------------------------------------------------------------------
# Per-question pipeline
# ---------------------------------------------------------------------------
def answer_question(llm, q, run_row, k):
    blocks = build_context(q["doc_name"], [cid for cid, _ in run_row["results"]], k)
    by_tag = {b["tag"]: b for b in blocks}
    messages = [{"role": "system", "content": SYSTEM},
                {"role": "user", "content": f"Context from {q['doc_name']}:\n\n{format_context(blocks)}\n\n"
                                            f"Question: {q['question']}"}]
    t0 = time.time()
    flags = []
    try:
        out = llm.chat_json(messages, make_schema(by_tag), name="financial_answer")
    except Exception as e:
        flags.append(f"llm_error: {e}"[:200])
        out = salvage(getattr(e, "raw", None))          # 1) recover fields written before the reply broke
        if out.get("answer"):
            flags.append("answer_salvaged_from_broken_json")
        else:                                            # 2) ask again in plain text, short and bounded
            out = plain_answer(llm, messages)
            flags.append("answer_from_plain_text_fallback" if out["answer"] else "no_answer")

    out = normalize_tags(out, by_tag)

    # 3. compute
    computed = None
    if out.get("formula", "").strip().strip("\"'").lower() in ("", "none", "n/a", "null"):
        out["formula"] = ""
    if out["formula"]:
        variables = {i["name"]: float(i["value"]) for i in out.get("inputs", []) if i.get("name")}
        try:
            computed = safe_eval(out["formula"], variables)
        except Exception as e:
            flags.append(f"formula_error: {e}"[:200])

    # 4. verify inputs against their cited blocks
    n_input_flags = len(flags)
    for inp in out.get("inputs", []):
        b = by_tag.get(inp.get("source", ""))
        if b is None:
            flags.append(f"bad_source: {inp.get('name')}->{inp.get('source')}")
        elif not value_in_text(float(inp.get("value", 0)), b["text"]):
            flags.append(f"unverified_input: {inp.get('name')}={inp.get('value')} not in {b['tag']}")
    inputs_verified = len(flags) == n_input_flags

    # 5. arithmetic check: does the stated answer agree with the formula over the cited inputs?
    # Replace the model's answer only when (a) it is a single figure, so the formula IS the answer,
    # and (b) every input was found in its cited block, so the computed value is trustworthy.
    # Otherwise keep the answer and flag it for review.
    final = out.get("answer", "")
    if computed is not None and not answer_matches(final, computed):
        if inputs_verified and is_numeric_answer(final):
            flags.append("math_mismatch: answer replaced by computed value")
            final = f"{fmt_number(computed)} (computed: {out['formula']}; model stated: {final})"
        else:
            flags.append(f"math_mismatch: formula gives {fmt_number(computed)}, kept model answer")

    # 6. provenance
    cited = list(out.get("citations", [])) + [i.get("source", "") for i in out.get("inputs", [])]
    cited = [t for t in dict.fromkeys(cited) if t in by_tag]
    if not cited and blocks:
        flags.append("no_citation")
    provenance = [{"tag": t, "doc_name": by_tag[t]["doc_name"], "page": by_tag[t]["page"],
                   "page_label": by_tag[t]["page_label"], "section": by_tag[t]["section"],
                   "kind": by_tag[t]["kind"], "chunk_ids": by_tag[t]["chunk_ids"], "text": by_tag[t]["text"]}
                  for t in cited]

    return {"financebench_id": q["financebench_id"], "doc_name": q["doc_name"],
            "question_type": q["question_type"], "question": q["question"],
            "final_answer": final, "model_answer": out.get("answer", ""), "computed_value": computed,
            "formula": out.get("formula", ""), "inputs": out.get("inputs", []),
            "reasoning": out.get("reasoning", ""), "confidence": out.get("confidence", "low"),
            "flags": flags, "provenance": provenance,
            "cited_pages": sorted({p["page"] for p in provenance}),
            "context": [{"tag": b["tag"], "page": b["page"], "chunk_ids": b["chunk_ids"]} for b in blocks],
            "gold_answer": q["answer"], "gold_pages": sorted({e["evidence_page_num"] for e in q["evidence"]}),
            "model": f"{llm.provider}/{llm.model}", "latency_s": round(time.time() - t0, 2)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="hy_final", help="saved retrieval run to answer from")
    ap.add_argument("--k", type=int, default=8, help="context blocks per question")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--ids", nargs="*")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--out", help="output name (default: <model>__<run>)")
    args = ap.parse_args()

    llm = LLM(max_tokens=8192)
    runs = {r["financebench_id"]: r for r in read_jsonl(RUN_DIR / f"{args.run}.jsonl")}
    questions = [q for q in load_questions() if not args.ids or q["financebench_id"] in args.ids]
    questions = questions[: args.limit] if args.limit else questions
    print(f"{llm} | run={args.run} k={args.k} | {len(questions)} questions, {args.workers} workers", flush=True)

    t0, done = time.time(), []

    def work(q):
        r = answer_question(llm, q, runs[q["financebench_id"]], args.k)
        done.append(r)
        if len(done) % 10 == 0:
            print(f"  {len(done)}/{len(questions)} ({time.time() - t0:.0f}s)", flush=True)
        return r

    results = llm.map(work, questions, workers=args.workers)
    name = args.out or f"{re.sub(r'[^A-Za-z0-9.-]+', '-', llm.model)}__{args.run}"
    write_jsonl(ANSWER_DIR / f"{name}.jsonl", results)

    n = len(results)
    hit = sum(bool(set(r["cited_pages"]) & set(r["gold_pages"])) for r in results)
    flagged = sum(bool(r["flags"]) for r in results)
    print(f"\nwrote answers/{name}.jsonl in {time.time() - t0:.0f}s")
    print(f"cited a gold page: {hit}/{n} ({hit / n:.1%})   flagged: {flagged}/{n}   "
          f"confidence: { {c: sum(r['confidence'] == c for r in results) for c in ('high', 'medium', 'low')} }")


if __name__ == "__main__":
    main()
