"""TF-IDF & Cosine Similarity Librarian for NCERT Biology retrieval.

Ranks passages solely from question and passage text using scikit-learn's
TfidfVectorizer with L2-normalized vectors. Ties are broken deterministically
by ascending passage_id. Queries with no vocabulary overlap return [].
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
from scipy.sparse import spmatrix
from sklearn.feature_extraction.text import TfidfVectorizer

_WHITESPACE_RE = re.compile(r"\s+")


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

        # Since both passage vectors and query vector are L2-normalized,
        # the dot product equals exact cosine similarity.
        scores = np.asarray((self.matrix @ q_vec.T).toarray()).ravel()

        positive_indices = np.flatnonzero(scores > 0.0)
        if positive_indices.size == 0:
            return []

        ranked_indices = sorted(
            positive_indices.tolist(),
            key=lambda idx: (-float(scores[idx]), self.passages[idx].passage_id),
        )[:top_k]

        hits: list[SearchHit] = []
        for rank, idx in enumerate(ranked_indices, start=1):
            passage = self.passages[idx]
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
        description="Search passages with TF-IDF and cosine similarity (NCERT Biology Librarian)."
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
        help="Use raw term frequency instead of sublinear (1 + log(tf)).",
    )
    parser.add_argument(
        "--ngram-max",
        type=int,
        default=1,
        choices=[1, 2],
        help="Maximum n-gram length (default: 1 for unigrams).",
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

    stop_words = None if args.no_stop_words else "english"
    librarian = TfidfLibrarian(
        passages,
        stop_words=stop_words,
        sublinear_tf=not args.no_sublinear_tf,
        ngram_range=(1, args.ngram_max),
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
        f"Indexed {len(passages)} passages ({librarian.vocabulary_size} terms); "
        f"ranked {len(queries)} question(s) with K={args.k}.",
        file=sys.stderr,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
