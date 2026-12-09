"""Part 1: parse FinanceBench PDFs into page-anchored text and table chunks.

Usage:
    python parse.py                 # the 84 filings referenced by questions
    python parse.py --docs 3M_2018_10K PEPSICO_2022_10K
    python parse.py --all           # all 368 PDFs
    python parse.py --force         # re-parse even if output exists

Outputs (in artifacts/):
    chunks/<doc>.jsonl   one record per chunk (the unit we index and cite)
    pages/<doc>.jsonl    full cleaned text of every page (neighbor expansion / long-context fallback)

Design rules
  * A chunk never crosses a page boundary, so every chunk has exactly one page -> provenance is exact.
  * `page` is 0-based and equals FinanceBench's `evidence_page_num`; `page_label` = page + 1 for humans.
  * Chunks hold only cleaned *source* text. Enrichment (company/year/section prefixes) happens at
    indexing time, so chunk boundaries stay identical across all ablations.
"""
import argparse
import re
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import pymupdf

from common import CHUNK_DIR, PAGE_DIR, PDF_DIR, load_doc_info, question_docs, write_jsonl

MIN_WORDS = 40          # text blocks shorter than this get merged with the next block
MAX_WORDS = 300         # longer text gets split on sentence boundaries (~400 tokens, fits a 512-token encoder)
TABLE_MAX_CHARS = 1800  # long tables are split into row groups of roughly this size, header repeated
TITLE_LOOKBACK = 90     # points above a table in which we look for its title / units line
HEADER_LOOKUP = 60      # points above a ruled table in which unruled column headers may sit
HEADER_GAP = 14         # a vertical gap larger than this ends the column-header band

# ---------------------------------------------------------------------------
# Small text helpers
# ---------------------------------------------------------------------------
ITEM_RE = re.compile(r"^item\s+(\d{1,2}[a-c]?)\b[\.:]?\s*(.*)$", re.I)
STATEMENT_RE = re.compile(
    r"^(condensed\s+)?(consolidated\s+)?(statements?\s+of\s+[a-z ,()'’-]+|balance\s+sheets?)", re.I)
NOTE_RE = re.compile(r"^note\s+\d+[a-z]?\b", re.I)
UNITS_RE = re.compile(
    r"\(\s*(?:in\s+|dollars\s+in\s+|amounts\s+in\s+|\$\s*in\s+|usd\s+in\s+)?"
    r"(millions|thousands|billions)[^)]{0,60}\)", re.I)
JUNK_LINE_RE = re.compile(r"^(table of contents|index to financial statements|page \d+|\d{1,3}|[ivx]{1,5})$", re.I)
WS_RE = re.compile(r"[ \t   ]+")


NUM_SPLIT_RE = re.compile(r"(\d) ,(?=\d{3}\b)")   # "$4 ,814" -> "$4,814"
NUMBER_RE = re.compile(r"\d[\d,]*\.?\d*")


def clean_line(s):
    return NUM_SPLIT_RE.sub(r"\1,", WS_RE.sub(" ", s)).strip()


def number_set(text):
    """Multi-digit numbers in a text, normalised (no commas) - used to verify tables lost nothing."""
    return {n.replace(",", "").rstrip(".") for n in NUMBER_RE.findall(NUM_SPLIT_RE.sub(r"\1,", text))
            if len(n.replace(",", "").rstrip(".")) >= 2}


def join_lines(lines):
    """Join PDF lines into flowing text: drop blank/junk lines, undo end-of-line hyphenation, tidy '$ 5,363'."""
    out = ""
    for ln in (clean_line(l) for l in lines):
        if not ln or JUNK_LINE_RE.match(ln):
            continue
        if out.endswith("-") and ln[:1].islower():
            out = out[:-1] + ln
        else:
            out = f"{out} {ln}" if out else ln
    out = re.sub(r"([$€£])\s+(?=[\d(])", r"\1", out)   # "$ 5,363" -> "$5,363"
    out = re.sub(r"\(\s+(?=\d)", "(", out)             # "( 370)"  -> "(370)"
    return out.strip()


def find_units(text):
    m = UNITS_RE.search(text or "")
    return m.group(1).lower() if m else None


def n_words(s):
    return len(s.split())


def is_bold(span):
    return bool(span["flags"] & 16) or "bold" in span["font"].lower()


def overlap_frac(inner, outer):
    """Fraction of rectangle `inner`'s area covered by `outer`."""
    x0, y0 = max(inner[0], outer[0]), max(inner[1], outer[1])
    x1, y1 = min(inner[2], outer[2]), min(inner[3], outer[3])
    if x1 <= x0 or y1 <= y0:
        return 0.0
    area = max((inner[2] - inner[0]) * (inner[3] - inner[1]), 1e-6)
    return (x1 - x0) * (y1 - y0) / area


def split_sentences(text, max_words):
    """Split long text into <= max_words pieces at sentence ends; hard-split run-on blobs (linearized tables)."""
    sents = re.split(r"(?<=[.!?;])\s+(?=[A-Z(\"“$])", text)
    pieces, cur = [], []
    for s in sents:
        words = s.split()
        while len(words) > max_words:                       # a single giant "sentence"
            if cur:
                pieces.append(" ".join(cur)); cur = []
            pieces.append(" ".join(words[:max_words])); words = words[max_words:]
        if len(cur) + len(words) > max_words and cur:
            pieces.append(" ".join(cur)); cur = []
        cur.extend(words)
    if cur:
        pieces.append(" ".join(cur))
    return pieces


# ---------------------------------------------------------------------------
# Sub-step 1: page -> blocks with font info
# ---------------------------------------------------------------------------
def page_blocks(page):
    """Text blocks in reading order: bbox, lines, and whether the first line is a bold heading-like line."""
    blocks = []
    for b in page.get_text("dict", sort=True)["blocks"]:
        if b.get("type") != 0:          # 1 = image block
            continue
        lines = []
        for ln in b["lines"]:
            spans = [s for s in ln["spans"] if s["text"].strip()]
            if spans:
                lines.append({"text": "".join(s["text"] for s in ln["spans"]), "bbox": tuple(ln["bbox"]),
                              "bold": all(is_bold(s) for s in spans)})
        if lines:
            blocks.append(make_block(lines))
    return blocks


def make_block(lines):
    xs0, ys0, xs1, ys1 = zip(*(l["bbox"] for l in lines))
    return {"bbox": (min(xs0), min(ys0), max(xs1), max(ys1)), "lines": lines}


def remove_table_lines(blocks, tables):
    """Sub-step 3: drop every *line* whose centre lies inside a detected table, so table numbers are not
    indexed twice as broken text. Blocks that straddle a table keep only their non-table lines."""
    out = []
    for b in blocks:
        keep = [l for l in b["lines"]
                if not any(t["bbox"][0] - 2 <= (l["bbox"][0] + l["bbox"][2]) / 2 <= t["bbox"][2] + 2 and
                           t["bbox"][1] - 2 <= (l["bbox"][1] + l["bbox"][3]) / 2 <= t["bbox"][3] + 2
                           for t in tables if not t["lossy"])]
        if keep:
            out.append(make_block(keep))
    return out


# ---------------------------------------------------------------------------
# Sub-step 2: tables -> cleaned Markdown
# ---------------------------------------------------------------------------
CURRENCY = {"$", "€", "£", "US$", "($", "$("}
TRAILERS = {"%", ")", "%)", ")%", "x", "pts", "bps"}


def clean_table_rows(rows):
    """Fix PyMuPDF's raw grid: merge '$' / '%' / ')' fragments into their numbers, drop empty rows & columns."""
    rows = [[clean_line(c.replace("\n", " ")) if c else "" for c in r] for r in rows]
    for r in rows:
        for i, c in enumerate(r):
            if c in CURRENCY:                       # '$' sits in its own column -> glue onto next value
                j = next((k for k in range(i + 1, len(r)) if r[k]), None)
                if j is not None:
                    r[j] = ("(" if "(" in c else "") + "$" + r[j]
                    r[i] = ""
            elif c in TRAILERS:                     # '%' or ')' in its own column -> glue onto previous
                j = next((k for k in range(i - 1, -1, -1) if r[k]), None)
                if j is not None:
                    r[j] = r[j] + c
                    r[i] = ""
    rows = [r for r in rows if any(r)]
    if not rows:
        return []
    keep = [j for j in range(max(map(len, rows))) if any(j < len(r) and r[j] for r in rows)]
    rows = [[r[j] if j < len(r) else "" for j in keep] for r in rows]
    # Merge neighbouring columns that never both hold *different* text in the same row (header in one
    # column, numbers in the next) -> removes the alternating empty columns without losing any cell.
    # Column 0 holds the row labels and is never merged, so year headers stay above their values.
    j = 2
    while j < len(rows[0]):
        if not any(r[j - 1] and r[j] and r[j - 1] != r[j] for r in rows):
            rows = [r[:j - 1] + [r[j - 1] or r[j]] + r[j + 1:] for r in rows]
        else:
            j += 1
    return rows


def to_markdown(rows):
    esc = lambda c: c.replace("|", "\\|")
    ncol = len(rows[0])
    lines = ["| " + " | ".join(esc(c) for c in rows[0]) + " |", "|" + "---|" * ncol]
    lines += ["| " + " | ".join(esc(c) for c in r) + " |" for r in rows[1:]]
    return lines


def table_title(blocks, tbbox):
    """Text lines just above the table (e.g. 'Consolidated Statement of Cash Flows', '(Millions)')."""
    lines = [clean_line(l["text"]) for b in blocks for l in b["lines"]
             if tbbox[1] - TITLE_LOOKBACK <= l["bbox"][3] <= tbbox[1] + 3]
    lines = [l for l in lines if l and not JUNK_LINE_RE.match(l) and (n_words(l) <= 12 or l.endswith(":"))]
    # short heading-like lines, or a caption ending in ':' ("... was defeated:"), never body prose
    return " | ".join(lines[-3:])


LABEL_RE = re.compile(r"[A-Za-z]{2,}|(19|20)\d\d")


def has_column_labels(raw):
    """True if the first two rows label any value column (a word or a year outside column 0)."""
    return any(c and LABEL_RE.search(c) for r in raw[:2] for c in r[1:])


def recover_header(lines, t, raw):
    """PyMuPDF finds tables by their ruling lines, so column headers printed *above* the ruled area
    ("Employee Costs", "August 29, 2021", "2022") are left out of the table. Collect the short lines
    just above the table, stop at a gap, a sentence/caption or a centred title, and assign each line
    to the value column it sits over (lines spanning several columns go to all of them).
    Returns (raw rows with a header row prepended, top y of the header band) or (raw, None)."""
    ncol = len(raw[0])
    rng = [[1e9, -1e9] for _ in range(ncol)]           # x-extent of each raw grid column
    for row in t.rows:
        for j, cell in enumerate(row.cells[:ncol]):
            if cell:
                rng[j] = [min(rng[j][0], cell[0]), max(rng[j][1], cell[2])]
    # columns holding values (not just '$' fragments), so a header never lands in a '$' column
    data = [j for j in range(ncol) if rng[j][0] < rng[j][1] and
            (j == 0 or any(r[j] and clean_line(r[j]) not in CURRENCY for r in raw))]
    if len(data) < 2 or data[0] != 0:
        return raw, None
    centre = lambda j: (rng[j][0] + rng[j][1]) / 2
    first_val = min(rng[j][0] for j in data[1:])
    top, x0, x1 = t.bbox[1], t.bbox[0], t.bbox[2]
    cand = [(l["bbox"], clean_line(l["text"])) for l in lines
            if top - HEADER_LOOKUP <= l["bbox"][1] and l["bbox"][3] <= top + 2
            and l["bbox"][2] > x0 and l["bbox"][0] < x1]
    band, edge = [], top
    for (lx0, ly0, lx1, ly1), text in sorted(cand, key=lambda c: -c[0][3]):    # walk upward
        centred_title = (lx0 + lx1) / 2 < first_val and lx0 > rng[0][0] + 20
        if (not text or edge - ly1 > HEADER_GAP or lx1 - lx0 > 0.5 * (x1 - x0)
                or text.endswith(":") or centred_title or JUNK_LINE_RE.match(text)):
            break
        band.append(((lx0, ly0, lx1, ly1), text))
        edge = min(edge, ly0)
    head = [[] for _ in range(ncol)]
    for (lx0, ly0, lx1, ly1), text in sorted(band, key=lambda c: (c[0][1], c[0][0])):
        hits = [j for j in data[1:] if lx0 - 3 <= centre(j) <= lx1 + 3]
        hits = hits or [min(data, key=lambda j: abs(centre(j) - (lx0 + lx1) / 2))]
        for j in hits:
            head[j].append(text)
    header = [" ".join(h) for h in head]
    if sum(bool(header[j]) for j in data[1:]) < min(2, len(data) - 1):
        return raw, None
    return [header] + raw, edge


def extract_tables(page):
    """Detect tables, keep only real ones (>=2x2 with numbers), return cleaned tables with title & units."""
    try:
        found = page.find_tables().tables
    except Exception:
        return []
    tables = []
    lines = [l for b in page_blocks(page) for l in b["lines"]]
    for t in found:
        raw = t.extract()
        if t.header and t.header.external:          # header row sits outside the table bbox
            raw = [[None if re.fullmatch(r"Col\d+", n or "") else n for n in t.header.names]] + raw
        header_top = None
        if raw and not has_column_labels(raw):
            raw, header_top = recover_header(lines, t, raw)
        rows = clean_table_rows(raw)
        if len(rows) < 2 or len(rows[0]) < 2:
            continue
        if not any(re.search(r"\d", c) for r in rows for c in r):
            continue
        # Lossless check: every number printed inside the table area must survive in our cleaned rows.
        # If the grid detector dropped a cell, the table is flagged `lossy` and its raw text lines are
        # kept as an extra text chunk, so no number is ever silently lost.
        in_area = number_set(page.get_text("text", clip=t.bbox))
        in_rows = number_set(" ".join(c for r in rows for c in r))
        lossy = bool(in_area - in_rows)
        bbox = tuple(t.bbox) if header_top is None else (t.bbox[0], header_top, t.bbox[2], t.bbox[3])
        # the bbox grows to cover the recovered header, so those lines are removed from the text
        # and the title is looked for above the header band
        tables.append({"bbox": bbox, "rows": rows, "lossy": lossy, "header_recovered": header_top is not None,
                       "units": find_units(" ".join(rows[0])) or find_units(" ".join(rows[1]))})
    return tables


def table_chunks(table):
    """Split a table into row groups of ~TABLE_MAX_CHARS, repeating the header row in each part."""
    md = to_markdown(table["rows"])
    # Header = first row plus any following rows (within the first 3) that carry period labels such as
    # "2020 | 2019 | 2018", so every part still says which column is which year.
    n_head = 1
    for i, row in enumerate(table["rows"][:3]):
        if any(re.search(r"\b(19|20)\d{2}\b", c) for c in row[1:]):
            n_head = i + 1
    header, body = md[:2] + md[2:1 + n_head], md[1 + n_head:]
    parts, cur, size = [], [], 0
    for line in body:
        if cur and size + len(line) > TABLE_MAX_CHARS:
            parts.append(cur); cur, size = [], 0
        cur.append(line); size += len(line)
    parts.append(cur)
    return ["\n".join(header + p) for p in parts]


# ---------------------------------------------------------------------------
# Sub-step 4: section tracking
# ---------------------------------------------------------------------------
UNITS_LINE_RE = re.compile(r"^\(?\s*(\$|u\.s\.|dollars|amounts|in)\b.*\b(millions|thousands|billions)\b", re.I)


def heading_like(t):
    """A subheading starts with a capital or digit and is not a units line such as '(In millions)'
    or a sentence fragment ('balance sheets under other current liabilities.')."""
    return bool(t) and (t[0].isupper() or t[0].isdigit()) and not UNITS_LINE_RE.match(t)


class SectionTracker:
    """Keeps a two-level path: 10-K Item (level 1) ::: latest subheading (level 2)."""

    def __init__(self):
        self.item, self.sub = None, None

    def update(self, block, toc_page):
        lines = [(clean_line(l["text"]), l["bold"]) for l in block["lines"]]
        first = lines[0][0]
        hit = False
        if not toc_page:      # Item heading: a short line that is the block's first line or bold
            for i, (t, bold) in enumerate(lines):
                m = ITEM_RE.match(t)
                if m and n_words(t) <= 15 and (i == 0 or bold):
                    self.item = f"Item {m.group(1).upper()}. {m.group(2).rstrip('.')}".strip().rstrip(". ")
                    self.sub, hit = None, True
        for t, _ in lines[:3]:   # statement titles / notes are often line 2 under the company name
            if ((STATEMENT_RE.match(t) or NOTE_RE.match(t)) and n_words(t) <= 15
                    and heading_like(t) and not t.endswith(".")):
                self.sub = t[:100]
                return True
        if hit:
            return True
        if (lines[0][1] and 1 <= n_words(first) <= 12 and not first.endswith((".", ",", ";"))
                and not re.fullmatch(r"[\d\W]+", first) and heading_like(first)):
            self.sub = first[:100]
            return True
        return False

    @property
    def path(self):
        return " ::: ".join(p for p in (self.item, self.sub) if p) or None


def is_toc_page(page_text):
    item_lines = sum(1 for l in page_text.splitlines() if ITEM_RE.match(clean_line(l)))
    return item_lines >= 4


# ---------------------------------------------------------------------------
# Per-document driver (sub-steps 3, 5, 6)
# ---------------------------------------------------------------------------
def parse_doc(doc_name, info):
    doc = pymupdf.open(PDF_DIR / f"{doc_name}.pdf")
    meta = {"doc_name": doc_name, "company": info.get("company"),
            "doc_type": info.get("doc_type"), "doc_period": info.get("doc_period")}
    sections = SectionTracker()
    chunks, pages = [], []

    for pno, page in enumerate(doc):
        raw_text = page.get_text()
        pages.append({**meta, "page": pno, "page_label": pno + 1,
                      "text": "\n".join(l for l in (clean_line(x) for x in raw_text.splitlines()) if l)})
        blocks = page_blocks(page)
        if not blocks:
            continue                      # blank or image-only page (would need OCR)
        toc = is_toc_page(raw_text)
        page_units = find_units(raw_text[:1500])
        tables = extract_tables(page)
        blocks = remove_table_lines(blocks, tables)
        for t in tables:
            t["title"] = table_title(blocks, t["bbox"])
            t["units"] = t["units"] or find_units(t["title"])
        items = [("text", b["bbox"][1], b) for b in blocks]
        items += [("table", t["bbox"][1], t) for t in tables]
        items.sort(key=lambda x: x[1])    # top-to-bottom reading order

        buf, buf_section, counter = [], None, {"text": 0, "table": 0}

        def emit(kind, text, section, **extra):
            idx = counter[kind]; counter[kind] += 1
            cid = f"{doc_name}::p{pno:03d}::{'x' if kind == 'text' else 't'}{idx:02d}"
            chunks.append({"chunk_id": cid, **meta, "page": pno, "page_label": pno + 1,
                           "kind": kind, "section": section, "text": text,
                           "n_words": n_words(text), **extra})

        def flush():
            nonlocal buf
            text = " ".join(buf).strip()
            buf = []
            if not text:
                return
            for piece in split_sentences(text, MAX_WORDS):
                emit("text", piece, buf_section, units=find_units(piece) or page_units)

        # Sub-step 5: walk the page top-to-bottom, merging small blocks into paragraphs
        for kind, _, obj in items:
            if kind == "table":
                flush()
                if not obj["title"] and sections.sub:
                    obj["title"] = sections.sub
                parts = table_chunks(obj)
                tid = counter["table"]
                for k, md in enumerate(parts):
                    emit("table", md, sections.path, table_id=f"{doc_name}::p{pno:03d}::T{tid}",
                         part=k, n_parts=len(parts), title=obj["title"] or None,
                         units=obj["units"] or page_units, lossy=obj["lossy"])
                continue
            is_heading = sections.update(obj, toc)
            text = join_lines([l["text"] for l in obj["lines"]])
            if not text:
                continue
            if is_heading and buf and n_words(" ".join(buf)) >= MIN_WORDS // 2:
                flush()                   # a new heading starts a new chunk
            if not buf:
                buf_section = sections.path
            buf.append(text)
            if n_words(" ".join(buf)) >= MIN_WORDS and not is_heading:
                flush()
        flush()                           # never carry text across a page boundary

    doc.close()
    # Sub-step 6: write outputs
    write_jsonl(CHUNK_DIR / f"{doc_name}.jsonl", chunks)
    write_jsonl(PAGE_DIR / f"{doc_name}.jsonl", pages)
    return doc_name, len(pages), len(chunks), sum(c["kind"] == "table" for c in chunks)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--docs", nargs="*", help="specific doc_names to parse")
    ap.add_argument("--all", action="store_true", help="parse all PDFs, not only question docs")
    ap.add_argument("--force", action="store_true", help="re-parse even if output exists")
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()

    info = load_doc_info()
    docs = args.docs or (sorted(p.stem for p in PDF_DIR.glob("*.pdf")) if args.all else question_docs())
    todo = [d for d in docs if args.force or not (CHUNK_DIR / f"{d}.jsonl").exists()]
    print(f"{len(docs)} docs requested, {len(todo)} to parse ({len(docs) - len(todo)} cached)")

    t0 = time.time()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futs = {pool.submit(parse_doc, d, info.get(d, {})): d for d in todo}
        for i, f in enumerate(as_completed(futs), 1):
            try:
                name, n_pages, n_chunks, n_tables = f.result()
                print(f"[{i}/{len(todo)}] {name}: {n_pages} pages, {n_chunks} chunks ({n_tables} table)")
            except Exception as e:
                print(f"[{i}/{len(todo)}] FAILED {futs[f]}: {e!r}")
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
