"""Shared paths and small loaders used by every stage of the pipeline."""
import re
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parent / "financebench-main"          # the cloned FinanceBench repo (read-only)
PDF_DIR = REPO / "pdfs"
QUESTIONS = REPO / "data" / "financebench_open_source.jsonl"
DOC_INFO = REPO / "data" / "financebench_document_information.jsonl"

ARTIFACTS = ROOT / "artifacts"
CHUNK_DIR = ARTIFACTS / "chunks"   # one <doc_name>.jsonl of chunks per filing
PAGE_DIR = ARTIFACTS / "pages"     # one <doc_name>.jsonl of full page texts per filing


def read_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    tmp.replace(path)  # atomic: a crash never leaves a half-written file


def load_questions():
    return read_jsonl(QUESTIONS)


def load_doc_info():
    return {d["doc_name"]: d for d in read_jsonl(DOC_INFO)}


def question_docs():
    """The filings actually referenced by the 150 questions (84 of the 368 PDFs)."""
    return sorted({q["doc_name"] for q in load_questions()})


def load_chunks(doc_name):
    return read_jsonl(CHUNK_DIR / f"{doc_name}.jsonl")

INDEX_DIR = ARTIFACTS / "index"    # bm25/<doc>/ and dense/<model>/<doc>.npy
RUN_DIR = ARTIFACTS / "runs"       # saved rankings: one <method>.jsonl per retrieval method


def chunk_page(chunk_id):
    """'3M_2018_10K::p059::t00' -> 59"""
    return int(chunk_id.rsplit("::p", 1)[1][:3])


# ---------------------------------------------------------------------------
# Search queries: drop the company name
# ---------------------------------------------------------------------------
# Every chunk of a filing is about the same company, so its name carries no signal for finding the
# right passage (we leave it out of the indexed chunk text for the same reason). Worse, it pulls dense
# retrieval toward company-overview pages. Questions name the company in many ways, hence the aliases.
COMPANY_ALIASES = {
    "AES Corporation": ["AES"],
    "Activision Blizzard": ["Activision"],
    "American Express": ["AMEX"],
    "American Water Works": ["American Water"],
    "Block": ["Square"],
    "CVS Health": ["CVS"],
    "Coca-Cola": ["Coca Cola", "The Coca-Cola Company"],
    "Foot Locker": ["Footlocker"],
    "JPMorgan": ["JPMorgan Chase", "JP Morgan", "JPM"],
    "Johnson & Johnson": ["JnJ", "J&J"],
    "Lockheed Martin": ["Lockheed"],
    "MGM Resorts": ["MGM"],
    "Ulta Beauty": ["Ulta"],
}
_FORMERLY_RE = re.compile(r"\s*\((?:formerly|previously)\s+(?:known\s+as\s+)?[^)]*\)", re.I)


def strip_company(question, company):
    """'Was American Express able to retain card members?' -> 'Was the company able to retain ...'"""
    q = _FORMERLY_RE.sub("", question)
    names = sorted({company, *COMPANY_ALIASES.get(company, [])}, key=len, reverse=True)
    pat = re.compile(r"(?<![\w&])(?:%s)(['’]s)?(?![\w&])" % "|".join(map(re.escape, names)), re.I)
    return pat.sub(lambda m: "the company's" if m.group(1) else "the company", q)


def search_query(q):
    """The text we retrieve with for question record q."""
    return strip_company(q["question"], _doc_info()[q["doc_name"]]["company"])


_DOC_INFO = None


def _doc_info():
    global _DOC_INFO
    if _DOC_INFO is None:
        _DOC_INFO = load_doc_info()
    return _DOC_INFO
