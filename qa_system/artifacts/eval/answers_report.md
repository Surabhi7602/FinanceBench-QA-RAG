# Answer evaluation (judge: openai-gpt-oss-120b)

## Summary

| metric | Qwen-Qwen3-32B__rw_final__v1 | Qwen-Qwen3-32B__hy_final__v2 |
|---|---|---|
| n | 150 | 150 |
| accuracy | 55.3% | 68.7% |
| incorrect | 28.7% | 26.7% |
| refusal | 16.0% | 4.7% |
| gold in context | 74.7% | 82.0% |
| cites gold | 51.3% | 70.0% |
| cites all gold (multi-page qs) | 28.6% | 48.6% |
| citation precision | 56.1% | 57.7% |
| correct & grounded | 40.7% | 56.7% |
| accuracy: domain-relevant | 48.0% | 58.0% |
| accuracy: metrics-generated | 64.0% | 82.0% |
| accuracy: novel-generated | 54.0% | 66.0% |

## Qwen-Qwen3-32B__rw_final__v1

### Failure attribution (does the gold page reach the LLM context?)

| label | gold page in context | gold page not retrieved |
|---|---|---|
| correct | 70 | 13 |
| incorrect | 27 | 16 |
| refusal | 15 | 9 |

Failures with the evidence in context (reasoning / extraction): 42; failures where retrieval missed the gold page: 25.

### Calibration (accuracy by self-reported confidence)

| confidence | n | accuracy |
|---|---|---|
| high | 111 | 73.9% |
| medium | 9 | 11.1% |
| low | 30 | 0.0% |

### Verification flags (answers carrying each)

bad_source: 63, math_mismatch: 45, no_citation: 38, formula_error: 17, unverified_input: 8, llm_error: 7

Accuracy of flagged answers: 52.6% (n=116) vs unflagged: 64.7% (n=34).

## Qwen-Qwen3-32B__hy_final__v2

### Failure attribution (does the gold page reach the LLM context?)

| label | gold page in context | gold page not retrieved |
|---|---|---|
| correct | 93 | 10 |
| incorrect | 26 | 14 |
| refusal | 4 | 3 |

Failures with the evidence in context (reasoning / extraction): 30; failures where retrieval missed the gold page: 17.

### Calibration (accuracy by self-reported confidence)

| confidence | n | accuracy |
|---|---|---|
| high | 133 | 75.2% |
| medium | 3 | 33.3% |
| low | 14 | 14.3% |

### Verification flags (answers carrying each)

unverified_input: 11, math_mismatch: 8, formula_error: 7, no_citation: 7

Accuracy of flagged answers: 51.6% (n=31) vs unflagged: 73.1% (n=119).
