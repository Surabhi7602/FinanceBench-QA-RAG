# FinanceBench QA system

Retrieval-augmented question answering over the FinanceBench open-source set (150 questions, 84 filings).
Each answer comes with provenance: filing, page number, and the retrieved passage/table.

```
python -m venv ../.venv && ../.venv/bin/pip install -r requirements.txt
../.venv/bin/python parse.py          # Part 1: PDFs -> chunks   (~15-25 min, cached afterwards)
../.venv/bin/python check_parse.py    # Part 1: validate chunks against gold evidence
```

Expects the FinanceBench repo cloned next to this folder as `../financebench-main`.

## Part 1 - Parsing and chunking (`parse.py`)

**Retrieval scope.** Each question names its filing (`doc_name`), and all 150 questions' gold evidence lies
in that one filing (verified: 0 exceptions). Each question therefore searches only its own filing.

**Page numbering.** `evidence_page_num` is 0-based and equals the PyMuPDF page index (verified on all
evidence). Chunks store `page` (0-based, for scoring) and `page_label` (1-based, for humans).

**Sub-steps, per page:**

1. **Blocks with font info.** `page.get_text("dict")` gives text blocks in reading order with per-line
   text, bounding box and bold flag.
2. **Tables to Markdown.** `page.find_tables()` detects tables. The raw grid is cleaned: stray `$` / `%` /
   `)` cells are merged into their numbers, empty rows/columns dropped, and neighbouring value columns that
   never both hold text are merged (the label column is never merged, so year headers stay aligned).
   Tables need at least 2x2 cells with a digit. Each table gets a **title** (heading lines just above it,
   e.g. "Consolidated Statement of Cash Flows") and **units** ("millions"/"thousands").
   **Lossless check:** numbers printed inside the table area are compared with the cleaned rows; if any
   are missing, the table is flagged `lossy` and its raw text is also kept, so no number is silently lost.
3. **No double indexing.** Text lines lying inside a (non-lossy) table are removed from the text stream.
4. **Section tracking.** A two-level path, `Item 8. Financial Statements ::: Consolidated Statement of
   Cash Flows`: level 1 = 10-K/10-Q Item headings (table-of-contents pages ignored), level 2 = statement
   titles, `Note N` headings, or short bold headings.
5. **Text chunks.** Blocks are merged into paragraphs of 40-300 words (split at sentence ends, hard split
   for run-on text). A new heading starts a new chunk. **A chunk never crosses a page**, so every chunk has
   exactly one page for provenance. Tables longer than ~1,800 characters are split into row groups that
   repeat the header rows (including the year row); parts share a `table_id` so the full table can be
   reassembled at generation time.
6. **Outputs.** `artifacts/chunks/<doc>.jsonl` and `artifacts/pages/<doc>.jsonl` (full page text, for
   neighbour-page expansion and the long-context fallback).

Chunks hold only source text. Enrichment (company / year / section / units prefixes) happens at indexing
time, so chunk boundaries are identical across all retrieval ablations.

**Chunk record**

```json
{"chunk_id": "3M_2018_10K::p059::t00", "doc_name": "3M_2018_10K", "company": "3M",
 "doc_type": "10k", "doc_period": 2018, "page": 59, "page_label": 60, "kind": "table",
 "section": "Item 8. Financial Statements and Supplementary Data ::: Consolidated Statement of Cash Flow s",
 "title": "3M Company and Subsidiaries | Consolidated Statement of Cash Flow s | Years ended December 31",
 "units": "millions", "table_id": "3M_2018_10K::p059::T0", "part": 0, "n_parts": 2, "lossy": false,
 "text": "| (Millions) | 2018 | 2017 | 2016 |\n|---|---|---|---|\n| ... |", "n_words": 180}
```

## Part 1 validation (`check_parse.py`)

For each of the 189 gold evidence items, using only chunks on the gold page:
`page_cov` (share of evidence words/numbers present on the page's chunks, measuring parsing loss),
`best_cov` (the same against the single best chunk, measuring chunk fragmentation) and `num_recall`
(share of evidence numbers present). Per-item results are in `artifacts/parse_report.tsv`.

Known limits: the gold `evidence_text` often runs words together (`netcashprovidedby`, `312016`), so
`page_cov` understates quality; the remaining "missing" numbers are almost all printed page-footer numbers,
which are removed on purpose. Some PDFs have letter-spacing artifacts (`Cash Flow s`) that are present in
the PDF text layer itself.

**Results (84 filings, final run, ~17 min on 8 workers):** 71,828 chunks (63,664 text, 8,164 table), median
69 words per chunk; 100% of chunks have a section path and 98.5% of tables a title; 0.5% of tables flagged
lossy (raw text kept). Gold evidence: every gold page has chunks; `page_cov` 0.979, `best_cov` 0.848,
`num_recall` 0.995 (metrics-generated 0.987, the others 1.000).
