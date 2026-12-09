"""Build report/answers_with_provenance.xlsx: every answer with its provenance, linked from the report.

Usage:
    python make_appendix.py      # first: writes report/answers_with_provenance.csv
    python make_spreadsheet.py
Sheets:
  Answers  one row per question: answer, cited PDF pages (each linking to the public filing at that page),
           section, supporting passage, gold answer and pages, judge label, verification flags
  Summary  counts and rates computed with formulas over the Answers sheet
  Read me  what each column means
"""
import csv
import json

from openpyxl import Workbook
from openpyxl.formatting.rule import CellIsRule
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

from common import ROOT

REPORT = ROOT.parent / "report"
DOC_INFO = ROOT.parent / "financebench-main" / "data" / "financebench_document_information.jsonl"
FONT = "Arial"
HEAD_FILL = PatternFill("solid", fgColor="1F3864")
THIN = Side(style="thin", color="D9D9D9")

COLUMNS = [  # (header, csv field or None, width)
    ("ID", "financebench_id", 7), ("Filing", "doc_name", 22), ("Type", "question_type", 12),
    ("Question", "question", 45), ("Our answer", "answer", 60), ("Confidence", "confidence", 10),
    ("Cited PDF pages", "cited_pdf_pages", 11), ("Open cited page", None, 14),
    ("Section(s)", "provenance_sections", 28), ("Supporting passage(s)", "provenance_passages", 70),
    ("Gold answer", "gold_answer", 45), ("Gold PDF pages", "gold_pdf_pages", 10),
    ("Judge", "judge_label", 10), ("Flags", "flags", 30),
]


def main():
    links = {d["doc_name"]: d["doc_link"] for d in map(json.loads, open(DOC_INFO))}
    rows = list(csv.DictReader(open(REPORT / "answers_with_provenance.csv")))

    wb = Workbook()
    ws = wb.active
    ws.title = "Answers"
    for c, (h, _, w) in enumerate(COLUMNS, 1):
        cell = ws.cell(1, c, h)
        cell.font = Font(name=FONT, bold=True, color="FFFFFF")
        cell.fill = HEAD_FILL
        cell.alignment = Alignment(vertical="center", wrap_text=True)
        ws.column_dimensions[get_column_letter(c)].width = w
    for r, row in enumerate(rows, 2):
        for c, (_, field, _) in enumerate(COLUMNS, 1):
            if field == "financebench_id":
                v = int(row[field].rsplit("_", 1)[1])
            elif field:
                v = row[field].replace(" || ", "\n\n") if field.startswith("provenance") else row[field]
            else:
                v = None
            cell = ws.cell(r, c, v)
            cell.font = Font(name=FONT, size=9)
            cell.alignment = Alignment(vertical="top", wrap_text=True)
            cell.border = Border(bottom=THIN)
        first = row["cited_pdf_pages"].split()[0] if row["cited_pdf_pages"] else None
        if first and row["doc_name"] in links:          # 1-based page = PDF viewer page number
            cell = ws.cell(r, 8, f"p.{first}")
            cell.hyperlink = f"{links[row['doc_name']]}#page={first}"
            cell.font = Font(name=FONT, size=9, color="0563C1", underline="single")
    last = len(rows) + 1
    ws.freeze_panes = "E2"
    ws.auto_filter.ref = f"A1:{get_column_letter(len(COLUMNS))}{last}"
    for label, color in (("correct", "C6EFCE"), ("incorrect", "FFC7CE"), ("refusal", "FFEB9C")):
        ws.conditional_formatting.add(f"M2:M{last}", CellIsRule(operator="equal", formula=[f'"{label}"'],
                                                                fill=PatternFill("solid", fgColor=color)))

    sm = wb.create_sheet("Summary")
    sm.column_dimensions["A"].width = 34
    for col in "BCDE":
        sm.column_dimensions[col].width = 14
    J, T = f"Answers!$M$2:$M${last}", f"Answers!$C$2:$C${last}"
    sm["A1"] = "Final system (Qwen3-32B, judged by gpt-oss-120b)"
    sm["A1"].font = Font(name=FONT, bold=True, size=12)
    hdr = ["", "All", "domain-relevant", "metrics-generated", "novel-generated"]
    for c, h in enumerate(hdr, 1):
        sm.cell(3, c, h).font = Font(name=FONT, bold=True)
    sm["A4"] = "Questions"
    sm["B4"] = f"=COUNTA({J})"
    for c, t in zip("CDE", hdr[2:]):
        sm[f"{c}4"] = f'=COUNTIF({T},"{t}")'
    for r, label in ((5, "correct"), (6, "incorrect"), (7, "refusal")):
        sm[f"A{r}"] = f"Share {label}"
        sm[f"B{r}"] = f'=IFERROR(COUNTIF({J},"{label}")/B$4,0)'
        for c, t in zip("CDE", hdr[2:]):
            sm[f"{c}{r}"] = f'=IFERROR(COUNTIFS({J},"{label}",{T},"{t}")/{c}$4,0)'
    sm["A8"] = "Answers that cite no page"
    sm["B8"] = f'=COUNTIF(Answers!$G$2:$G${last},"")'
    for row in sm.iter_rows(min_row=3, max_row=8):
        for cell in row:
            cell.font = Font(name=FONT, bold=cell.row == 3)
    for r in (5, 6, 7):
        for c in "BCDE":
            sm[f"{c}{r}"].number_format = "0.0%"
    sm["A10"] = "Computed with formulas from the Judge and Type columns of the Answers sheet."
    sm["A10"].font = Font(name=FONT, italic=True, size=9)

    rm = wb.create_sheet("Read me")
    rm.column_dimensions["A"].width = 22
    rm.column_dimensions["B"].width = 100
    notes = [
        ("Source", "FinanceBench open-source set: 150 questions over 84 filings (github.com/patronus-ai/financebench)."),
        ("Pages", "All page numbers are 1-based PDF pages (FinanceBench evidence_page_num + 1), as shown in a PDF viewer."),
        ("Open cited page", "Opens the public filing at the first cited page (from FinanceBench's doc_link; the browser's PDF "
                            "viewer must support #page=)."),
        ("Section(s)", "Section path of each cited passage (10-K item / statement or note title), best-supporting first."),
        ("Supporting passage(s)", "Full text of each cited passage or table (Markdown table rows use |), in the same order."),
        ("Judge", "gpt-oss-120b's label against the gold answer: correct / incorrect / refusal."),
        ("Flags", "Automatic checks: e.g. an input value not found in its cited block, or the stated answer disagreeing with "
                  "the computed formula."),
        ("Confidence", "The answering model's own confidence (high / medium / low)."),
    ]
    for r, (k, v) in enumerate(notes, 1):
        rm.cell(r, 1, k).font = Font(name=FONT, bold=True)
        rm.cell(r, 2, v).font = Font(name=FONT)
        rm.cell(r, 2).alignment = Alignment(wrap_text=True, vertical="top")
        rm.cell(r, 1).alignment = Alignment(vertical="top")

    wb.calculation.fullCalcOnLoad = True                    # formulas compute when the file is opened
    out = REPORT / "answers_with_provenance.xlsx"
    wb.save(out)
    print(f"{len(rows)} answers -> {out}")


if __name__ == "__main__":
    main()
