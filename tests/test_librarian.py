"""Unit, edge-case, and CLI tests for TF-IDF, BM25, and error analysis."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from analyze_errors import first_hit_ranks, summarize_by_group
from retrieve import (
    Bm25Librarian,
    Passage,
    TfidfLibrarian,
    load_passages,
    load_queries,
    main,
    tokenize,
)


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text(
        "\n".join(json.dumps(r) for r in rows) + "\n",
        encoding="utf-8",
    )


@pytest.mark.parametrize("cls", [TfidfLibrarian, Bm25Librarian])
def test_practice_leaf_cells_ranks_sample_001_first(cls) -> None:
    passages = [
        Passage("sample-001", "kebo101", "Leaf cells contain chloroplasts for photosynthesis.", ("p1",)),
        Passage("sample-002", "kebo101", "Synthetic bridge spanning two adjacent source pages.", ("p1", "p2")),
        Passage("sample-003", "kebo101", "Root hairs absorb water and dissolved minerals.", ("p3",)),
    ]
    librarian = cls(passages)
    hits = librarian.search("Which synthetic passage mentions leaf cells?", top_k=1)
    assert [h.passage_id for h in hits] == ["sample-001"]
    assert hits[0].score > 0.0
    assert hits[0].rank == 1
    assert hits[0].source_page_ids == ("p1",)


@pytest.mark.parametrize("cls", [TfidfLibrarian, Bm25Librarian])
def test_unfamiliar_term_returns_empty_list(cls) -> None:
    passages = [
        Passage("p-001", "kebo108", "Mitochondria are the powerhouses of the cell.", ("page-1",)),
        Passage("p-002", "kebo108", "Ribosomes synthesize proteins inside the cytoplasm.", ("page-2",)),
    ]
    librarian = cls(passages)
    assert librarian.search("zqxjvblargify", top_k=3) == []


@pytest.mark.parametrize("cls", [TfidfLibrarian, Bm25Librarian])
def test_deterministic_tie_breaking_by_passage_id(cls) -> None:
    passages = [
        Passage("z-passage", "kebo108", "mitochondria energy atp", ("page-1",)),
        Passage("a-passage", "kebo108", "mitochondria energy atp", ("page-1",)),
        Passage("m-passage", "kebo108", "mitochondria energy atp", ("page-1",)),
    ]
    librarian = cls(passages)
    hits = librarian.search("mitochondria", top_k=3)
    assert [h.passage_id for h in hits] == ["a-passage", "m-passage", "z-passage"]
    assert hits[0].score == pytest.approx(hits[1].score) == pytest.approx(hits[2].score)


@pytest.mark.parametrize("cls", [TfidfLibrarian, Bm25Librarian])
def test_distinct_passages_sharing_same_page_both_rank(cls) -> None:
    passages = [
        Passage("chunk-1", "kebo108", "ATP synthesis occurs in mitochondria.", ("page-10",)),
        Passage("chunk-2", "kebo108", "ATP is produced during cellular respiration in mitochondria.", ("page-10",)),
    ]
    librarian = cls(passages)
    hits = librarian.search("mitochondria ATP", top_k=2)
    assert len(hits) == 2
    assert {h.passage_id for h in hits} == {"chunk-1", "chunk-2"}
    assert all(h.source_page_ids == ("page-10",) for h in hits)


@pytest.mark.parametrize("cls", [TfidfLibrarian, Bm25Librarian])
def test_blank_or_whitespace_question_returns_empty(cls) -> None:
    passages = [Passage("p-1", "kebo101", "Cell wall provides rigidity.", ("page-1",))]
    librarian = cls(passages)
    assert librarian.search("   ", top_k=3) == []


def test_stopword_only_query_returns_empty() -> None:
    passages = [Passage("p-1", "kebo101", "Cell wall provides rigidity.", ("page-1",))]
    assert TfidfLibrarian(passages).search("what is the and of", top_k=3) == []
    assert Bm25Librarian(passages).search("what is the and of", top_k=3) == []


def test_tokenize_stop_word_toggle() -> None:
    assert tokenize("The leaf cells of plants", remove_stop_words=True) == ["leaf", "cells", "plants"]
    assert "the" in tokenize("The leaf cells of plants", remove_stop_words=False)


def test_bm25_parameter_validation() -> None:
    passages = [Passage("p-1", "kebo101", "mitochondria", ("p1",))]
    with pytest.raises(ValueError, match="k1"):
        Bm25Librarian(passages, k1=-0.1)
    with pytest.raises(ValueError, match="b must be"):
        Bm25Librarian(passages, b=1.5)


def test_load_passages_rejects_invalid_records(tmp_path: Path) -> None:
    dup_file = tmp_path / "dup.jsonl"
    _write_jsonl(
        dup_file,
        [
            {"passage_id": "x", "document_id": "kebo101", "text": "one", "source_page_ids": ["p1"]},
            {"passage_id": "x", "document_id": "kebo101", "text": "two", "source_page_ids": ["p2"]},
        ],
    )
    with pytest.raises(ValueError, match="duplicate passage_id"):
        load_passages(dup_file)

    three_pages = tmp_path / "three.jsonl"
    _write_jsonl(
        three_pages,
        [
            {
                "passage_id": "y",
                "document_id": "kebo101",
                "text": "three pages",
                "source_page_ids": ["p1", "p2", "p3"],
            }
        ],
    )
    with pytest.raises(ValueError, match="1 or 2 distinct"):
        load_passages(three_pages)

    dup_pages = tmp_path / "dup_pages.jsonl"
    _write_jsonl(
        dup_pages,
        [
            {
                "passage_id": "z",
                "document_id": "kebo101",
                "text": "same page twice",
                "source_page_ids": ["p1", "p1"],
            }
        ],
    )
    with pytest.raises(ValueError, match="1 or 2 distinct"):
        load_passages(dup_pages)

    bad_phys = tmp_path / "bad_phys.jsonl"
    _write_jsonl(
        bad_phys,
        [
            {
                "passage_id": "b",
                "document_id": "kebo101",
                "text": "bool page",
                "source_page_ids": ["p1"],
                "physical_page_number": True,
            }
        ],
    )
    with pytest.raises(ValueError, match="physical_page_number"):
        load_passages(bad_phys)


def test_load_queries_ignores_extra_fields_and_rejects_duplicates(tmp_path: Path) -> None:
    q_file = tmp_path / "q.jsonl"
    _write_jsonl(
        q_file,
        [{"question_id": "q1", "question": "Leaf cells?", "secret_gold_page": "p999"}],
    )
    queries = load_queries(q_file)
    assert len(queries) == 1
    assert queries[0].question_id == "q1"
    assert queries[0].question == "Leaf cells?"
    assert not hasattr(queries[0], "secret_gold_page")

    dup_q = tmp_path / "dup_q.jsonl"
    _write_jsonl(
        dup_q,
        [
            {"question_id": "q1", "question": "First"},
            {"question_id": "q1", "question": "Second"},
        ],
    )
    with pytest.raises(ValueError, match="duplicate question_id"):
        load_queries(dup_q)


@pytest.mark.parametrize("method", ["tfidf", "bm25"])
def test_cli_writes_valid_results_jsonl_and_handles_no_match(tmp_path: Path, method: str) -> None:
    passages_path = tmp_path / "passages.jsonl"
    questions_path = tmp_path / "questions.jsonl"
    output_path = tmp_path / f"results-{method}.jsonl"

    _write_jsonl(
        passages_path,
        [
            {"passage_id": "p1", "document_id": "kebo108", "text": "Mitochondria produce ATP energy.", "source_page_ids": ["ncert-1"]},
            {"passage_id": "p2", "document_id": "kebo108", "text": "Chloroplasts carry out photosynthesis.", "source_page_ids": ["ncert-2"]},
        ],
    )
    _write_jsonl(
        questions_path,
        [
            {"question_id": "q1", "question": "What produces ATP?"},
            {"question_id": "q2", "question": "nonexistentbiologytermxyz"},
        ],
    )

    rc = main(
        [
            "--passages",
            str(passages_path),
            "--questions",
            str(questions_path),
            "--output",
            str(output_path),
            "--method",
            method,
            "--k",
            "10",
            "--quiet",
        ]
    )
    assert rc == 0

    lines = [json.loads(line) for line in output_path.read_text(encoding="utf-8").splitlines()]
    assert lines == [
        {"question_id": "q1", "passage_ids": ["p1"]},
        {"question_id": "q2", "passage_ids": []},
    ]


def test_analyze_errors_helpers() -> None:
    passages = {
        "p1": {"source_page_ids": ["pg-1"]},
        "p2": {"source_page_ids": ["pg-2", "pg-3"]},
    }
    ranks = first_hit_ranks(["p1", "p2"], passages, {"pg-3", "pg-9"})
    assert ranks == {"pg-3": 2}

    per_q = [
        {"question_id": "q1", "answerable": True, "page_recall": {"1": 1.0, "3": 1.0, "5": 1.0, "10": 1.0}},
        {"question_id": "q2", "answerable": True, "page_recall": {"1": 0.0, "3": 0.5, "5": 0.5, "10": 0.5}},
        {"question_id": "q3", "answerable": False, "page_recall": None},
    ]
    meta = {"q1": {"difficulty": "easy"}, "q2": {"difficulty": "easy"}, "q3": {"difficulty": "hard"}}
    summary = summarize_by_group(per_q, meta, "difficulty")
    assert summary["easy"]["count"] == 2
    assert summary["easy"]["r1"] == pytest.approx(0.5)
    assert summary["easy"]["r10"] == pytest.approx(0.75)
    assert "hard" not in summary
