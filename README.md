# FinanceBench QA with Provenance

Retrieval-augmented question answering over the [FinanceBench](https://github.com/patronus-ai/financebench)
open-source set: 150 questions over 84 SEC filings (10-Ks, 10-Qs, 8-Ks, earnings releases). Every answer comes
with **provenance**: the PDF page it came from, the section, and the retrieved passage or table.

**Built only with free, open models:** Qwen3-32B answers, served with vLLM on one H100/H200 (Georgia Tech PACE ICE),
and gpt-oss-120b grades the answers. Retrieval runs on a laptop.

| | |
|---|---|
| **Report (2 pages)** | [`report/report.pdf`](report/report.pdf) (source: [`report/report.tex`](report/report.tex)) |
| **All 150 answers with provenance** | [Google Sheet](https://docs.google.com/spreadsheets/d/1Jfd6Go-rDjJSjJdBBBsv9IoRQUYuXXAzMINHnVC_ukI) · [`report/answers_with_provenance.xlsx`](report/answers_with_provenance.xlsx) · [`.csv`](report/answers_with_provenance.csv) |
| **Task statement** | [`docs/task.txt`](docs/task.txt) |

## Results

| | First version | Final |
|---|---|---|
| Answers judged correct | 55.3% | **68.7%** (103/150) |
| Refusals | 16.0% | 4.7% |
| Gold evidence page among the 8 passages the LLM reads | 74.7% | 82.0% |
| Answer cites a gold page | 51.3% | 70.0% |
| Correct **and** cites a gold page | 40.7% | **56.7%** |

Accuracy by question type (final): domain-relevant 58%, metrics-generated 82%, novel-generated 66%.
The accuracy gain over the first version is significant (paired bootstrap, p < .001).

Retrieval (page level: is a gold evidence page in the top *k*?):

| Run | R@1 | R@5 | R@10 | MRR | p (R@5 vs row above) |
|---|---|---|---|---|---|
| BM25 | .200 | .500 | .620 | .345 | |
| Dense (bge-base-en-v1.5) | .247 | .587 | .727 | .395 | |
| RRF(BM25, dense) | .300 | .627 | .727 | .440 | .003 (vs BM25) |
| + cross-encoder rerank as one vote | .340 | .660 | .753 | .479 | .196 |
| + metric-dictionary query rewriting | .400 | .747 | .853 | .553 | < .001 |
| + HyDE query expansion (**final**) | .393 | **.787** | **.860** | **.568** | .109 |

## System design

```mermaid
flowchart LR
    subgraph P["1 · Parsing (parse.py)"]
        A[84 filing PDFs] --> B["PyMuPDF: text blocks + tables<br/>table cleaning, column-header recovery"]
        B --> C["Page-anchored chunks<br/>text 40–300 words · tables as Markdown<br/>+ section path, title, units"]
    end
    subgraph R["2 · Retrieval (index.py, retrieve.py, rewrite.py, hyde.py, rerank.py)"]
        Q["Question"] --> Q1["Query expansion<br/>metric dictionary · HyDE passage"]
        Q1 --> S["BM25 (bm25s)"]
        Q1 --> D["Dense (bge-base-en-v1.5)"]
        S --> F["RRF k=60"]
        D --> F
        F --> X["Cross-encoder rerank top 50<br/>(bge-reranker-v2-m3)"]
        X --> FF["Final RRF<br/>(rerank, BM25, dense)"]
        S --> FF
        D --> FF
    end
    subgraph G["3 · Generation (answer.py, llm.py)"]
        K["Top 8 chunks as [C1]..[C8]<br/>split tables reassembled"] --> L["Qwen3-32B on vLLM<br/>JSON schema: answer, inputs,<br/>formula, citations, confidence"]
        L --> V["Checks in code: formula evaluated,<br/>inputs found in cited block,<br/>units / rounding, source ids"]
        V --> O["Answer + provenance<br/>PDF page, section, passage"]
    end
    subgraph E["4 · Evaluation"]
        E1["eval_retrieval.py<br/>page-level R@k, MRR"]
        E2["judge.py (gpt-oss-120b)<br/>correct / incorrect / refusal"]
        E3["eval_answers.py, analysis.py<br/>provenance metrics, bootstrap"]
    end
    C --> S
    C --> D
    FF --> K
    FF -.-> E1
    O -.-> E2 -.-> E3
```

**Parsing.** PyMuPDF reads each page with positions and fonts. Tables are detected, cleaned (`$`/`%` fragments
merged into their numbers, split columns merged, the label column never merged so years stay above their values) and
stored as Markdown with their title and units; long tables are split with the header row repeated. Column headers
printed *above* a table's ruled area are recovered and assigned to the value columns they sit over (unlabeled multi-column tables
fell from 1,415 to 71). A chunk never crosses a page, so every chunk has exactly one page for provenance, and each
carries a section path (10-K item ::: statement or note title). Details: [`docs/parsing.md`](docs/parsing.md).

**Retrieval.** Each question names its filing and searches only that filing's index. Chunks are indexed with a
`section | table title | units` prefix. BM25 (finance-aware tokenizer: `1,577` → `1577`, `FY2018` kept whole) and
dense retrieval run for the question plus two expansions:
- a **metric dictionary** that maps a metric to the statements and line items of its formula ("quick ratio" →
  current assets, inventories, current liabilities);
- **HyDE**: Qwen3 writes a short filing-style passage for the question (numbers masked, no document text).

All rankings are fused with reciprocal rank fusion. The top 50 are rescored by a cross-encoder against the original
question, and the reranker counts as one vote in a final fusion with BM25 and dense. On its own the reranker pushed
number-heavy tables down.

**Generation.** The top 8 chunks go to Qwen3-32B as blocks `[C1]`–`[C8]`. vLLM enforces a JSON schema: answer,
reasoning, the numeric inputs (value, unit, source block, verbatim quote), a formula over the inputs, citations and
confidence. The `source` fields can only name the shown blocks. Code, not the model, then:
- evaluates the formula with a safe AST evaluator;
- checks that every input appears in its cited block;
- checks that the stated answer matches the formula, allowing for units and rounding.

The answer is replaced only when it is a single figure and every input is verified; otherwise the disagreement is
flagged. Field-length limits and whitespace-free JSON prevent repetition loops, and a malformed reply is salvaged or
re-asked in plain text.

**Provenance.** Each answer record stores the cited blocks' PDF page (`page_label`, 1-based as in a PDF viewer;
FinanceBench's `evidence_page_num` is 0-based), section, chunk id and full text, plus every block the model was given.

**Evaluation.**
- **Retrieval:** page-level Recall@k and MRR against the gold evidence pages.
- **Answers:** gpt-oss-120b (a different model family from the answerer) labels each answer
  correct / incorrect / refusal against the gold answer. It agrees with an exact numeric match on 51 of 52
  single-number questions.
- **Provenance:** whether the answer cites a gold page, and correct-and-grounded.
- **Significance:** paired bootstrap over the 150 questions (10,000 resamples).

## Repository layout

```
qa_system/
  common.py           paths, question/document loading, shared helpers
  parse.py            PDFs -> page-anchored chunks (text + Markdown tables)
  check_parse.py      parsing check against the gold evidence (coverage, number recall)
  index.py            per-filing BM25 and dense indexes over enriched chunks
  retrieve.py         BM25 + dense top-100, reciprocal rank fusion
  rewrite.py          metric-dictionary query rewriting (+ --hyde for HyDE queries)
  hyde.py             LLM-written hypothetical passages for HyDE
  rerank.py           cross-encoder reranking, final fusion
  answer.py           generation with JSON schema, code-side checks, provenance
  llm.py              provider-agnostic OpenAI-compatible client (vLLM, Ollama, hosted APIs), cached
  judge.py            LLM judge (correct / incorrect / refusal)
  eval_retrieval.py   page-level Recall@k, MRR
  eval_answers.py     accuracy, provenance metrics, failure attribution, calibration
  analysis.py         paired bootstrap significance, BM25/dense complementarity
  make_appendix.py    answers + provenance -> report/answers_with_provenance.csv
  make_spreadsheet.py CSV -> report/answers_with_provenance.xlsx
  pace/run_vllm.sbatch  Slurm job: start vLLM on one PACE GPU, then run a command against it
  artifacts/
    runs/             saved rankings for every retrieval system (top 100 per question)
    hyde.jsonl        HyDE passages
    answers/          answer files (v1: first version, v2: final), with full context and provenance
    judged/           judge labels (+ a 20-answer sheet for hand-checking the judge)
    eval/             evaluation report
    parse_report.tsv  per-evidence parsing check
report/               2-page report, answers spreadsheet / CSV
docs/                 parsing details, task statement
```

Not in git (regenerated by the pipeline): `artifacts/chunks`, `pages`, `index` and `llm_cache`.

## Reproducing

**Setup** (developed on Python 3.14):

```bash
git clone https://github.com/Surabhi7602/FinanceBench-QA-RAG.git && cd FinanceBench-QA-RAG
git clone https://github.com/patronus-ai/financebench.git financebench-main   # questions + PDFs
python -m venv .venv && .venv/bin/pip install -r qa_system/requirements.txt
cd qa_system
```

**Parsing, indexing and retrieval** run on a laptop. Times are from an Apple M-series machine.

```bash
python parse.py && python check_parse.py   # ~14 min: PDFs -> chunks, then check against gold evidence
python index.py                            # ~5 min: BM25 + dense indexes for the 84 filings
python retrieve.py                         # BM25, dense, RRF
python rerank.py                           # cross-encoder + final fusion        -> runs/final.jsonl
python rewrite.py                          # + metric dictionary                 -> runs/rw_final.jsonl
python eval_retrieval.py                   # Recall@k / MRR table for every saved run
```

**LLM steps.** These need an OpenAI-compatible server; see `llm.py` for providers (vLLM, Ollama, free hosted APIs).
On PACE ICE, `pace/run_vllm.sbatch` starts vLLM on one GPU and runs the given command against it:

```bash
# HyDE passages, then retrieval with them                                  -> runs/hy_final.jsonl
sbatch pace/run_vllm.sbatch python hyde.py
python rewrite.py --hyde
# answers from the final retrieval run (~12 min on one H100 once the model is loaded)
sbatch pace/run_vllm.sbatch python answer.py --run hy_final --out Qwen-Qwen3-32B__hy_final__v2
# judge with a different model family
MODEL=openai/gpt-oss-120b REASONING_PARSER=openai_gptoss sbatch --gres=gpu:h200:1 \
    pace/run_vllm.sbatch python judge.py artifacts/answers/Qwen-Qwen3-32B__hy_final__v2.jsonl
```

**Evaluation and report files:**

```bash
python eval_answers.py artifacts/answers/Qwen-Qwen3-32B__rw_final__v1.jsonl \
                       artifacts/answers/Qwen-Qwen3-32B__hy_final__v2.jsonl
python analysis.py                         # significance tests, error analysis
python make_appendix.py && python make_spreadsheet.py
cd ../report && latexmk -pdf report.tex
```

The saved runs, answers and judgements are committed, so you can rerun the evaluation steps without a GPU.

## What worked, what didn't

**Worked:**
- **Table-aware parsing with header recovery:** R@5 rose from .707 to .747 (p = .03).
- **The metric dictionary:** the largest single gain, +9 points R@5 (p < .001).
- **Using the reranker as one fusion vote** rather than as the final ranking.
- **Doing arithmetic and input checks in code:** flagged answers are 52% correct, against 73% for unflagged ones.

**Didn't work:**
- **Removing the company name from queries** cut RRF R@5 from .607 to .513 (measured on the earlier parse), because statement titles contain it.
- **The reranker on its own** demoted number-heavy tables.
- **HyDE's** +4 points R@5 is not significant on 150 questions.

**Remaining errors:** of 47 failures, 30 had a gold page in the context and are reasoning or extraction errors
(wrong year column, an invented input), and 17 were retrieval misses.

**Caveat:** the dictionary and parser fixes were developed on these same 150 questions, so the numbers are
optimistic. Next steps: held-out evaluation, iterative retrieval after refusals, and cell-level table grounding.
More in the [report](report/report.pdf).
