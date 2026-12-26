# NCERT Biology Lexical Librarian (TF-IDF & BM25)

Production-grade pure-lexical retrieval and post-hoc evaluation toolkit built for **RAG Under Pressure — Task 04 & Task 05** (`opencodeiiita/RAGUnderPressure`).

## Features

- **Dual pure-lexical rankers** (zero embedding models, zero LLMs, zero gold-label leakage):
  - **TF-IDF (`--method tfidf`, default):** `scikit-learn` `TfidfVectorizer` with lowercase normalization, English stop-word removal, sublinear TF (`1 + log(tf)`), and L2-normalized cosine similarity.
  - **Okapi BM25 (`--method bm25`):** Pure Python/NumPy implementation with Lucene-style strictly positive smoothed IDF and configurable `k1`/`b` length normalization.
- **Deterministic & safe:** Filters strictly positive scores (`> 0.0`), breaks ties deterministically by `(-score, passage_id)`, and returns `[]` on blank, stop-word-only, or out-of-vocabulary queries.
- **Strict contract validation:** Rejects blank JSONL lines, duplicate `passage_id`/`question_id`, empty text, non-integer `physical_page_number`, and invalid `source_page_ids` counts (must be 1 or 2 distinct IDs). Ignores extra fields on queries so labels can never leak.
- **Post-hoc error analysis (`analyze_errors.py`):** Computes per-class and per-difficulty Page Recall@K, identifies missed/late/partial questions, and compares two evaluation runs (e.g., TF-IDF vs BM25) strictly after ranking.
- **Automated test suite & CI:** 18 parametrized unit, edge-case, CLI, and analyzer tests running in GitHub Actions on Python 3.12.

## Setup

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

## Run Unit Tests

```powershell
pytest -v
```

*(If running on Windows with a global `hypothesis` plugin blocked by Application Control, run `python -m pytest -p no:hypothesispytest -v`.)*

## Reproduce Task 05 Evaluation (`text-v1`, 60 Questions)

From your `RAGUnderPressure/` root (with `NCERT_RAG_DATA/` downloaded locally):

```powershell
# 1. Extract all 32 NCERT Biology PDFs (480 passages)
python scripts/extract_pages.py --output generated/task05-passages.jsonl
python scripts/validate_retrieval.py --passages generated/task05-passages.jsonl

# 2. Primary run: TF-IDF (K=10)
python ..\ncert-bio-tfidf-librarian\retrieve.py `
  --passages generated/task05-passages.jsonl `
  --questions benchmarks/text/v1/questions.jsonl `
  --output generated/task05-results.jsonl `
  --method tfidf `
  --k 10 `
  --quiet

python scripts/validate_retrieval.py --passages generated/task05-passages.jsonl --results generated/task05-results.jsonl
python scripts/evaluate_retrieval.py `
  --questions benchmarks/text/v1/questions.jsonl `
  --qrels benchmarks/text/v1/qrels.jsonl `
  --passages generated/task05-passages.jsonl `
  --results generated/task05-results.jsonl `
  --benchmark-version text-v1 `
  --json-output generated/task05-report.json

# 3. Comparison run: Okapi BM25 (k1=1.5, b=0.75, K=10)
python ..\ncert-bio-tfidf-librarian\retrieve.py `
  --passages generated/task05-passages.jsonl `
  --questions benchmarks/text/v1/questions.jsonl `
  --output generated/task05-bm25-results.jsonl `
  --method bm25 `
  --k 10 `
  --quiet

python scripts/validate_retrieval.py --passages generated/task05-passages.jsonl --results generated/task05-bm25-results.jsonl
python scripts/evaluate_retrieval.py `
  --questions benchmarks/text/v1/questions.jsonl `
  --qrels benchmarks/text/v1/qrels.jsonl `
  --passages generated/task05-passages.jsonl `
  --results generated/task05-bm25-results.jsonl `
  --benchmark-version text-v1 `
  --json-output generated/task05-bm25-report.json

# 4. Post-hoc diagnostic analysis & run comparison
python ..\ncert-bio-tfidf-librarian\analyze_errors.py `
  --report generated/task05-report.json `
  --passages generated/task05-passages.jsonl `
  --results generated/task05-results.jsonl `
  --questions benchmarks/text/v1/questions.jsonl `
  --qrels benchmarks/text/v1/qrels.jsonl `
  --metadata benchmarks/text/v1/metadata.jsonl `
  --compare-report generated/task05-bm25-report.json `
  --compare-label "BM25(k1=1.5,b=0.75)"
```

## Normal Search & Edge Case Examples

```powershell
# Normal single-query search
python retrieve.py --passages path\to\task05-passages.jsonl --query "What is the function of mitochondria?" --k 3

# Out-of-vocabulary edge case (cleanly returns [])
python retrieve.py --passages path\to\task05-passages.jsonl --query "zqxjvblargify" --query-id no-match-001 --method tfidf --k 10
python retrieve.py --passages path\to\task05-passages.jsonl --query "zqxjvblargify" --query-id no-match-001 --method bm25 --k 10
```

## Verified Results Summary (`text-v1`, 50 Answerable / 10 Excluded / 0 Missing)

| Method | Page Recall@1 | Page Recall@3 | Page Recall@5 | Page Recall@10 |
| --- | ---: | ---: | ---: | ---: |
| TF-IDF (primary) | 0.6817 | 0.8550 | 0.9233 | 0.9550 |
| BM25 (`k1=1.5, b=0.75`) | 0.6850 | 0.8667 | 0.9400 | 0.9400 |

## Data Hygiene

This repository intentionally excludes PDFs, extracted textbook passages, indexes, and generated retrieval/evaluation outputs. Keep `NCERT_RAG_DATA/` and `generated/` local.
