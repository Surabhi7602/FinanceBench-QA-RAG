"""Shared paths and small loaders used by every stage of the pipeline."""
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
