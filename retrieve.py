"""Lexical retrieval engine (TF-IDF and BM25) for NCERT Biology RAG.

Supports two pure-lexical ranking methods with zero external models or gold
label leakage:
  - ``tfidf``: scikit-learn TfidfVectorizer with L2-normalized cosine similarity.
  - ``bm25``: Okapi BM25 with configurable k1 and b length normalization.

Both methods learn vocabulary and IDF statistics solely from passage texts,
filter strictly positive scores (> 0.0), break ties deterministically by
ascending ``passage_id``, and return ``[]`` when a query shares no indexed terms.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
from scipy.sparse import spmatrix
from sklearn.feature_extraction import text as sk_text
from sklearn.feature_extraction.text import TfidfVectorizer

_WHITESPACE_RE = re.compile(r"\s+")
_TOKEN_RE = re.compile(r"(?u)\b\w\w+\b")
_ENGLISH_STOP_WORDS: frozenset[str] = frozenset(sk_text.ENGLISH_STOP_WORDS)


@dataclass(frozen=True)
class Passage:
    """A single searchable passage with verified source page provenance."""

    passage_id: str
    document_id: str
    text: str
    source_page_ids: tuple[str, ...]
    physical_page_number: int | None = None


@dataclass(frozen=True)
class Query:
    """A retrieval question paired only with its identifier."""

    question_id: str
    question: str


@dataclass(frozen=True)
class SearchHit:
    """One ranked retrieval match with score and provenance."""

    rank: int
    passage_id: str
    score: float
    document_id: str
    source_page_ids: tuple[str, ...]
    preview: str


def normalize_whitespace(text: str) -> str:
    """Collapse runs of whitespace/newlines for clean previews and display."""
    return _WHITESPACE_RE.sub(" ", text).strip()


def make_preview(text: str, max_chars: int = 180) -> str:
    """Return a concise single-line preview of a passage for local inspection."""
    clean = normalize_whitespace(text)
    if max_chars <= 0 or len(clean) <= max_chars:
        return clean
    return clean[: max_chars - 1].rstrip() + "…"


def tokenize(text: str, *, remove_stop_words: bool = True) -> list[str]:
    """Lowercase alphanumeric tokenizer aligned with TfidfVectorizer defaults."""
    tokens = _TOKEN_RE.findall(text.lower())
    if remove_stop_words:
        return [tok for tok in tokens if tok not in _ENGLISH_STOP_WORDS]
    return tokens


def load_passages(path: Path) -> list[Passage]:
    """Load and validate passages from a UTF-8 JSONL file."""
    passages: list[Passage] = []
    seen_ids: set[str] = set()

    with path.open("r", encoding="utf-8") as handle:
        for line_no, raw_line in enumerate(handle, start=1):
            line = raw_line.strip()
            if not line:
                raise ValueError(f"{path}:{line_no}: blank line is not allowed in JSONL.")
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_no}: invalid JSON ({exc}).") from exc

            if not isinstance(row, dict):
                raise ValueError(f"{path}:{line_no}: expected JSON object.")

            passage_id = row.get("passage_id")
            document_id = row.get("document_id")
            text = row.get("text")
            source_page_ids = row.get("source_page_ids")
            physical_page = row.get("physical_page_number")

            if not isinstance(passage_id, str) or not passage_id.strip():
                raise ValueError(f"{path}:{line_no}: missing or blank passage_id.")
            if passage_id in seen_ids:
                raise ValueError(f"{path}:{line_no}: duplicate passage_id {passage_id!r}.")
            if not isinstance(document_id, str) or not document_id.strip():
                raise ValueError(f"{path}:{line_no}: missing or blank document_id.")
            if not isinstance(text, str) or not text.strip():
                raise ValueError(f"{path}:{line_no}: missing or blank text.")
            if (
                not isinstance(source_page_ids, list)
                or not (1 <= len(source_page_ids) <= 2)
                or not all(isinstance(p, str) and p.strip() for p in source_page_ids)
                or len(set(source_page_ids)) != len(source_page_ids)
            ):
                raise ValueError(
                    f"{path}:{line_no}: source_page_ids must contain 1 or 2 distinct non-blank IDs."
                )
            if physical_page is not None and (
                isinstance(physical_page, bool) or not isinstance(physical_page, int)
            ):
                raise ValueError(
                    f"{path}:{line_no}: physical_page_number must be an integer if provided."
                )

            seen_ids.add(passage_id)
            passages.append(
                Passage(
                    passage_id=passage_id,
                    document_id=document_id,
                    text=text,
                    source_page_ids=tuple(source_page_ids),
                    physical_page_number=physical_page,
                )
            )

    if not passages:
        raise ValueError(f"{path}: passage collection is empty.")
    return passages


def load_queries(path: Path) -> list[Query]:
    """Load questions from a UTF-8 JSONL file using only question_id and question."""
    queries: list[Query] = []
    seen_ids: set[str] = set()

    with path.open("r", encoding="utf-8") as handle:
        for line_no, raw_line in enumerate(handle, start=1):
            line = raw_line.strip()
            if not line:
                raise ValueError(f"{path}:{line_no}: blank line is not allowed in JSONL.")
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_no}: invalid JSON ({exc}).") from exc

            if not isinstance(row, dict):
                raise ValueError(f"{path}:{line_no}: expected JSON object.")

            question_id = row.get("question_id")
            question = row.get("question")
            if not isinstance(question_id, str) or not question_id.strip():
                raise ValueError(f"{path}:{line_no}: missing or blank question_id.")
            if question_id in seen_ids:
                raise ValueError(f"{path}:{line_no}: duplicate question_id {question_id!r}.")
            if not isinstance(question, str):
                raise ValueError(f"{path}:{line_no}: question must be a string.")

            seen_ids.add(question_id)
            queries.append(Query(question_id=question_id, question=question))

    return queries


def _rank_positive_scores(
    passages: Sequence[Passage],
    scores: np.ndarray,
    *,
    top_k: int,
    preview_chars: int,
) -> list[SearchHit]:
    """Return top_k strictly positive hits sorted by (-score, passage_id)."""
    positive_indices = np.flatnonzero(scores > 0.0)
    if positive_indices.size == 0:
        return []

    ranked_indices = sorted(
        positive_indices.tolist(),
        key=lambda idx: (-float(scores[idx]), passages[idx].passage_id),
    )[:top_k]

    hits: list[SearchHit] = []
    for rank, idx in enumerate(ranked_indices, start=1):
        passage = passages[idx]
        hits.append(
            SearchHit(
                rank=rank,
                passage_id=passage.passage_id,
                score=float(scores[idx]),
                document_id=passage.document_id,
                source_page_ids=passage.source_page_ids,
                preview=make_preview(passage.text, max_chars=preview_chars),
            )
        )
    return hits


class TfidfLibrarian:
    """In-memory TF-IDF cosine-similarity index over a passage collection."""

    def __init__(
        self,
        passages: Sequence[Passage],
        *,
        stop_words: str | None = "english",
        sublinear_tf: bool = True,
        ngram_range: tuple[int, int] = (1, 1),
        token_pattern: str = r"(?u)\b\w\w+\b",
    ) -> None:
        if not passages:
            raise ValueError("Cannot build a TF-IDF index with zero passages.")
        self.passages = list(passages)
        self.vectorizer = TfidfVectorizer(
            lowercase=True,
            stop_words=stop_words,
            sublinear_tf=sublinear_tf,
            ngram_range=ngram_range,
            token_pattern=token_pattern,
            norm="l2",
            dtype=np.float64,
        )
        corpus = [p.text for p in self.passages]
        self.matrix: spmatrix = self.vectorizer.fit_transform(corpus)

    @property
    def vocabulary_size(self) -> int:
        return len(self.vectorizer.vocabulary_)

    def search(
        self,
        question: str,
        *,
        top_k: int = 3,
        preview_chars: int = 180,
    ) -> list[SearchHit]:
        """Return up to top_k strictly positive matches, sorted by (-score, passage_id)."""
        if top_k < 1:
            raise ValueError("top_k must be >= 1.")
        if not question or not question.strip():
            return []

        q_vec = self.vectorizer.transform([question])
        if q_vec.nnz == 0:
            return []

        # Both passage and query vectors are L2-normalized, so dot product = cosine similarity.
        scores = np.asarray((self.matrix @ q_vec.T).toarray()).ravel()
        return _rank_positive_scores(self.passages, scores, top_k=top_k, preview_chars=preview_chars)


class Bm25Librarian:
    """In-memory Okapi BM25 lexical index over a passage collection."""

    def __init__(
        self,
        passages: Sequence[Passage],
        *,
        k1: float = 1.5,
        b: float = 0.75,
        remove_stop_words: bool = True,
    ) -> None:
        if not passages:
            raise ValueError("Cannot build a BM25 index with zero passages.")
        if k1 < 0:
            raise ValueError("k1 must be >= 0.")
        if not (0.0 <= b <= 1.0):
            raise ValueError("b must be in [0.0, 1.0].")

        self.passages = list(passages)
        self.k1 = k1
        self.b = b
        self.remove_stop_words = remove_stop_words

        self.doc_freqs: list[Counter[str]] = []
        self.doc_lengths: list[int] = []
        df: Counter[str] = Counter()

        for passage in self.passages:
            tokens = tokenize(passage.text, remove_stop_words=remove_stop_words)
            counts = Counter(tokens)
            self.doc_freqs.append(counts)
            self.doc_lengths.append(len(tokens))
            for term in counts:
                df[term] += 1

        n_docs = len(self.passages)
        self.avg_doc_len = sum(self.doc_lengths) / n_docs if n_docs else 0.0
        # Lucene-style strictly positive smoothed IDF: log(1 + (N - df + 0.5) / (df + 0.5))
        self.idf: dict[str, float] = {
            term: math.log(1.0 + (n_docs - freq + 0.5) / (freq + 0.5))
            for term, freq in df.items()
        }

    @property
    def vocabulary_size(self) -> int:
        return len(self.idf)

    def search(
        self,
        question: str,
        *,
        top_k: int = 3,
        preview_chars: int = 180,
    ) -> list[SearchHit]:
        """Return up to top_k strictly positive BM25 matches sorted by (-score, passage_id)."""
        if top_k < 1:
            raise ValueError("top_k must be >= 1.")
        if not question or not question.strip():
            return []

        q_tokens = tokenize(question, remove_stop_words=self.remove_stop_words)
        q_terms = [t for t in q_tokens if t in self.idf]
        if not q_terms:
            return []

        scores = np.zeros(len(self.passages), dtype=np.float64)
        denom_const = self.k1 * (1.0 - self.b)
        length_factor = (self.k1 * self.b / self.avg_doc_len) if self.avg_doc_len > 0 else 0.0

        for term in set(q_terms):
            idf = self.idf[term]
            for idx, counts in enumerate(self.doc_freqs):
                tf = counts.get(term, 0)
                if tf == 0:
                    continue
                norm = tf + denom_const + length_factor * self.doc_lengths[idx]
                scores[idx] += idf * (tf * (self.k1 + 1.0)) / norm

        return _rank_positive_scores(self.passages, scores, top_k=top_k, preview_chars=preview_chars)


def write_results_jsonl(
    path: Path,
    results: Iterable[tuple[str, Sequence[SearchHit]]],
) -> None:
    """Write rankings in the official retrieval contract JSONL format."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for question_id, hits in results:
            record = {
                "question_id": question_id,
                "passage_ids": [hit.passage_id for hit in hits],
            }
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def format_hits(query: Query, hits: Sequence[SearchHit]) -> str:
    """Format search results cleanly for terminal inspection."""
    lines = [f"[{query.question_id}] {query.question}"]
    if not hits:
        lines.append("  -> No matching passages (returned []).")
        return "\n".join(lines)

    for hit in hits:
        pages = ", ".join(hit.source_page_ids)
        lines.append(
            f"  #{hit.rank} score={hit.score:.6f} | passage_id={hit.passage_id} "
            f"| doc={hit.document_id} | pages=[{pages}]"
        )
        lines.append(f"     {hit.preview}")
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Search passages with TF-IDF or BM25 lexical retrieval (NCERT Biology Librarian)."
    )
    parser.add_argument(
        "--passages",
        type=Path,
        required=True,
        help="Path to passages JSONL file.",
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--questions",
        type=Path,
        help="Path to questions JSONL file (uses only question_id and question).",
    )
    source.add_argument(
        "--query",
        type=str,
        help="Run a single ad-hoc question string.",
    )
    parser.add_argument(
        "--query-id",
        type=str,
        default="adhoc-001",
        help="Question ID used with --query (default: adhoc-001).",
    )
    parser.add_argument(
        "--method",
        choices=["tfidf", "bm25"],
        default="tfidf",
        help="Lexical ranking algorithm to use (default: tfidf).",
    )
    parser.add_argument(
        "--k",
        type=int,
        default=3,
        help="Maximum number of passages to return per question (default: 3).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional output path for ranked results JSONL.",
    )
    parser.add_argument(
        "--no-stop-words",
        action="store_true",
        help="Disable English stop-word filtering.",
    )
    parser.add_argument(
        "--no-sublinear-tf",
        action="store_true",
        help="(tfidf) Use raw term frequency instead of sublinear (1 + log(tf)).",
    )
    parser.add_argument(
        "--ngram-max",
        type=int,
        default=1,
        choices=[1, 2],
        help="(tfidf) Maximum n-gram length (default: 1 for unigrams).",
    )
    parser.add_argument(
        "--bm25-k1",
        type=float,
        default=1.5,
        help="(bm25) Term frequency saturation parameter k1 (default: 1.5).",
    )
    parser.add_argument(
        "--bm25-b",
        type=float,
        default=0.75,
        help="(bm25) Document length normalization parameter b (default: 0.75).",
    )
    parser.add_argument(
        "--preview-chars",
        type=int,
        default=180,
        help="Max characters shown in each terminal preview snippet (default: 180).",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress per-hit terminal display (still writes --output).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.k < 1:
        parser.error("--k must be >= 1")

    passages = load_passages(args.passages)
    queries = (
        load_queries(args.questions)
        if args.questions is not None
        else [Query(question_id=args.query_id, question=args.query)]
    )

    remove_stop_words = not args.no_stop_words
    if args.method == "tfidf":
        librarian: TfidfLibrarian | Bm25Librarian = TfidfLibrarian(
            passages,
            stop_words="english" if remove_stop_words else None,
            sublinear_tf=not args.no_sublinear_tf,
            ngram_range=(1, args.ngram_max),
        )
    else:
        librarian = Bm25Librarian(
            passages,
            k1=args.bm25_k1,
            b=args.bm25_b,
            remove_stop_words=remove_stop_words,
        )

    results: list[tuple[str, list[SearchHit]]] = []
    for query in queries:
        hits = librarian.search(
            query.question,
            top_k=args.k,
            preview_chars=args.preview_chars,
        )
        results.append((query.question_id, hits))
        if not args.quiet:
            print(format_hits(query, hits))

    if args.output is not None:
        write_results_jsonl(args.output, results)

    print(
        f"[{args.method}] Indexed {len(passages)} passages ({librarian.vocabulary_size} terms); "
        f"ranked {len(queries)} question(s) with K={args.k}.",
        file=sys.stderr,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
