# NCERT Biology TF-IDF Librarian

Production-grade TF-IDF & cosine similarity retrieval engine built for **RAG Under Pressure — Task 04** (`opencodeiiita/RAGUnderPressure#136`).

## Features

- Learns vocabulary and TF-IDF weights once from passage text (`scikit-learn` `TfidfVectorizer` with L2 normalization, English stop-word filtering, and sublinear TF scaling by default).
- Computes exact cosine similarity via sparse dot product (`doc_matrix @ query_vec.T`).
- Deterministic tie-breaking by `(-score, passage_id)`.
- Strictly returns `[]` when a query has zero overlap with the indexed vocabulary (prevents misleading arbitrary rankings).
- Full provenance preservation: displays rank, `passage_id`, cosine similarity score, `document_id`, official `source_page_ids`, and a concise local text preview.
- Validates JSONL input contracts (rejects blank lines, duplicate `passage_id`s, empty text, and invalid `source_page_ids` counts).
- Ranks strictly from question and passage text — never touches gold labels, `qrels.jsonl`, or `question_id` metadata.

## Setup (Python 3.12)

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

## Usage

### Run unit tests

```powershell
pytest -v
```

### Run on a questions JSONL file

```powershell
python retrieve.py `
  --passages path\to\task04-passages.jsonl `
  --questions path\to\questions.jsonl `
  --output path\to\task04-results.jsonl `
  --k 3
```

### Run a single ad-hoc question

```powershell
python retrieve.py `
  --passages path\to\task04-passages.jsonl `
  --query "What is the function of mitochondria?" `
  --k 3
```

### Useful flags

| Flag | Default | Description |
| --- | --- | --- |
| `--k` | `3` | Maximum ranked passages per question |
| `--no-stop-words` | off | Keep English stop words |
| `--no-sublinear-tf` | off | Use raw TF instead of `1 + log(tf)` |
| `--ngram-max` | `1` | `1` (unigrams) or `2` (unigrams + bigrams) |
| `--preview-chars` | `180` | Max characters for local terminal preview |
| `--quiet` | off | Suppress per-hit terminal output |

## Data Hygiene

This repository intentionally excludes PDFs, extracted textbook passages, indexes, and generated retrieval outputs. Keep `NCERT_RAG_DATA/` and `generated/` local.
