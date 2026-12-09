"""Build the report appendix: every question with our answer and its provenance.

Usage:
    python make_appendix.py [answers.jsonl]      # default: the v2 run
Writes ../report/appendix_answers.tex (LaTeX longtable) and ../report/answers_with_provenance.csv
(full, untruncated text).

Provenance shown per answer: the cited PDF page(s) (1-based, i.e. FinanceBench evidence_page_num + 1)
and the single most relevant line of the cited passage/table: the row or sentence that contains the
numbers stated in the answer, or, for text answers, the sentence sharing most words with it.
"""
import csv
import re
import sys
import unicodedata
from pathlib import Path

from common import ARTIFACTS, ROOT, read_jsonl
from judge import JUDGE_DIR

REPORT_DIR = ROOT.parent / "report"
DEFAULT = ARTIFACTS / "answers" / "Qwen-Qwen3-32B__hy_final__v2.jsonl"
NUM_RE = re.compile(r"\d[\d,]*(?:\.\d+)?")
WORD_RE = re.compile(r"[a-z]{4,}")
YEAR_RE = re.compile(r"(19|20)\d\d")


def figures(text):
    """Numbers in text split into (figures, years): '$1,577 million in FY2018' -> ({'1577'}, {'2018'})."""
    ns = {n.replace(",", "") for n in NUM_RE.findall(text) if len(n.replace(",", "")) >= 2}
    years = {n for n in ns if YEAR_RE.fullmatch(n)}
    return ns - years, years


def ascii_text(s):
    """pdflatex-safe: map common typography to ASCII, drop anything else non-ASCII."""
    s = (s or "").replace("—", "--").replace("–", "-").replace("−", "-")
    s = s.replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')
    s = s.replace("…", "...").replace(" ", " ").replace("•", "-")
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode()
    s = re.sub(r"([_=.\-*])\1{3,}", " ", s)               # rules drawn with ____ / ---- / .....
    return re.sub(r"\s+", " ", s).strip()


def tex(s, limit=None):
    s = ascii_text(s)
    if limit and len(s) > limit:
        s = s[: limit - 3].rsplit(" ", 1)[0] + "..."
    rep = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#", "_": r"\_",
           "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}",
           "<": r"\textless{}", ">": r"\textgreater{}", "|": r"\textbar{}"}
    return "".join(rep.get(c, c) for c in s)


def best_line(block_text, answer):
    """The line of a cited block that best supports the answer."""
    lines = [l for l in block_text.split("\n") if l.strip() and not l.startswith("|---")]
    if len(lines) <= 1:                                     # prose: split into sentences
        lines = re.split(r"(?<=[.;])\s+", block_text)
    figs, years = figures(answer)
    words = set(WORD_RE.findall(answer.lower()))

    def score(l):                       # the answer's figures matter most, then years, then words
        lf, ly = figures(l)
        return (len(figs & lf), len(years & ly), len(words & set(WORD_RE.findall(l.lower()))))
    best = max(lines, key=score)
    if best.startswith("|"):                                # table row: make it readable
        best = " | ".join(c.strip() for c in best.strip("|").split("|") if c.strip())
    return best


TAG_REF_RE = re.compile(r"\[(C\d{1,2})\]|\((C\d{1,2})\)|\b(C\d{1,2})\b")


def readable_answer(r):
    """Replace block ids the model mentions in its text ("(C2)", "[C1]") by their PDF pages."""
    pages = {c["tag"]: c["page"] + 1 for c in r["context"]}
    def sub(m):
        tag = m.group(1) or m.group(2) or m.group(3)
        if tag not in pages:
            return m.group(0)
        return f"p.{pages[tag]}" if m.group(3) else f"(p.{pages[tag]})"   # keep the model's own brackets
    return TAG_REF_RE.sub(sub, r["final_answer"]).strip()


def provenance(r):
    """[(page_label, section, supporting line)] for the cited blocks, best first."""
    used = {i.get("source") for i in r["inputs"]}          # blocks the model took its numbers from
    figs = figures(r["final_answer"])[0]
    out = []
    for p in r["provenance"]:
        line = best_line(p["text"], r["final_answer"])
        key = (p["tag"] in used, len(figs & figures(line)[0]))
        out.append((key, (p["page_label"], (p["section"] or "").split(" ::: ")[-1].rstrip(": "), line)))
    out.sort(key=lambda x: x[0], reverse=True)              # stable: ties keep the model's citation order
    return [x[1] for x in out]


def main():
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT
    judged = sorted(JUDGE_DIR.glob(f"{path.stem}__judge-*.jsonl"))
    labels = {r["financebench_id"]: r["label"] for r in read_jsonl(judged[-1])} if judged else {}
    rows = sorted(read_jsonl(path), key=lambda r: int(r["financebench_id"].rsplit("_", 1)[1]))
    REPORT_DIR.mkdir(exist_ok=True)

    with open(REPORT_DIR / "answers_with_provenance.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["financebench_id", "doc_name", "question_type", "question", "answer", "confidence",
                    "cited_pdf_pages", "provenance_sections", "provenance_passages", "gold_answer",
                    "gold_pdf_pages", "judge_label", "flags"])
        for r in rows:
            prov = provenance(r)
            w.writerow([r["financebench_id"], r["doc_name"], r["question_type"], r["question"],
                        readable_answer(r), r["confidence"], " ".join(str(p[0]) for p in prov),
                        " || ".join(p[1] for p in prov), " || ".join(p[2] for p in prov),
                        r["gold_answer"], " ".join(str(p + 1) for p in r["gold_pages"]),
                        labels.get(r["financebench_id"], ""), " ; ".join(r["flags"])])

    mark = {"correct": r"\textcolor{ok}{correct}", "incorrect": r"\textcolor{bad}{incorrect}",
            "refusal": r"\textcolor{ref}{refusal}"}
    L = [r"% generated by qa_system/make_appendix.py -- do not edit by hand",
         r"{\scriptsize\setlength{\tabcolsep}{3pt}\renewcommand{\arraystretch}{1.15}",
         r"\begin{longtable}{@{}p{0.8cm}p{3.6cm}p{3.9cm}p{5.5cm}p{0.75cm}p{1.15cm}@{}}",
         r"\toprule \textbf{ID} & \textbf{Question (filing)} & \textbf{Our answer} & "
         r"\textbf{Provenance: PDF page, section, supporting passage} & \textbf{Gold p.} & \textbf{Judge}\\ \midrule \endfirsthead",
         r"\toprule \textbf{ID} & \textbf{Question (filing)} & \textbf{Our answer} & "
         r"\textbf{Provenance} & \textbf{Gold p.} & \textbf{Judge}\\ \midrule \endhead",
         r"\bottomrule \endfoot"]
    for r in rows:
        prov = provenance(r)
        if prov:
            pg, sec, line = prov[0]
            more = sorted({p[0] for p in prov[1:]} - {pg})
            ptxt = (rf"\textbf{{p.{pg}}}" + (f" (+p.{', '.join(map(str, more))})" if more else "")
                    + (rf" \emph{{{tex(sec, 45)}}}" if sec else "") + r": ``" + tex(line, 170) + "''")
        else:
            ptxt = r"\emph{no citation}"
        L.append(" & ".join([
            tex(r["financebench_id"].rsplit("_", 1)[1]),
            tex(r["question"], 150) + rf" \emph{{({tex(r['doc_name'])})}}".replace(r"\_", r"\_\allowbreak{}"),
            tex(readable_answer(r), 230),
            ptxt,
            tex(", ".join(str(p + 1) for p in r["gold_pages"])),
            mark.get(labels.get(r["financebench_id"], ""), ""),
        ]) + r" \\")
    L += [r"\end{longtable}}"]
    (REPORT_DIR / "appendix_answers.tex").write_text("\n".join(L) + "\n")
    print(f"{len(rows)} answers -> {REPORT_DIR / 'appendix_answers.tex'} and answers_with_provenance.csv")


if __name__ == "__main__":
    main()
