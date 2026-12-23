"""Unit and CLI tests for the TF-IDF Librarian."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from retrieve import (
    Passage,
    TfidfLibrarian,
    load_passages,
    load_queries,
    main,
    write_results_jsonl,
)


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text(
        "\n".join(json.dumps(r) for r in rows) + "\n",
        encoding="utf-8",
    )


def test_practice_leaf_cells_ranks_sample_001_first() -> None:
    passages = [
        Passage("sample-001", "kebo101", "Leaf cells contain chloroplasts for photosynthesis.", ("p1",)),
        Passage("sample-002", "kebo101", "Synthetic bridge spanning two adjacent source pages.", ("p1", "p2")),
        Passage("sample-003", "kebo101", "Root hairs absorb water and dissolved minerals.", ("p3",)),
    ]
    librarian = TfidfLibrarian(passages)
    hits = librarian.search("Which synthetic passage mentions leaf cells?", top_k=1)
    assert [h.passage_id for h in hits] == ["sample-001"]
    assert hits[0].score > 0.0
    assert hits[0].rank == 1
    assert hits[0].source_page_ids == ("p1",)


def test_unfamiliar_term_returns_empty_list() -> None:
    passages = [
        Passage("p-001", "kebo108", "Mitochondria are the powerhouses of the cell.", ("page-1",)),
        Passage("p-002", "kebo108", "Ribosomes synthesize proteins inside the cytoplasm.", ("page-2",)),
    ]
    librarian = TfidfLibrarian(passages)
    assert librarian.search("zqxjvblargify", top_k=3) == []


def test_deterministic_tie_breaking_by_passage_id() -> None:
    passages = [
        Passage("z-passage", "kebo108", "mitochondria energy atp", ("page-1",)),
        Passage("a-passage", "kebo108", "mitochondria energy atp", ("page-1",)),
        Passage("m-passage", "kebo108", "mitochondria energy atp", ("page-1",)),
    ]
    librarian = TfidfLibrarian(passages)
    hits = librarian.search("mitochondria", top_k=3)
    assert [h.passage_id for h in hits] == ["a-passage", "m-passage", "z-passage"]
    assert hits[0].score == pytest.approx(hits[1].score) == pytest.approx(hits[2].score)


def test_distinct_passages_sharing_same_page_both_rank() -> None:
    passages = [
        Passage("chunk-1", "kebo108", "ATP synthesis occurs in mitochondria.", ("page-10",)),
        Passage("chunk-2", "kebo108", "ATP is produced during cellular respiration in mitochondria.", ("page-10",)),
    ]
    librarian = TfidfLibrarian(passages)
    hits = librarian.search("mitochondria ATP", top_k=2)
    assert len(hits) == 2
    assert {h.passage_id for h in hits} == {"chunk-1", "chunk-2"}
    assert all(h.source_page_ids == ("page-10",) for h in hits)


def test_blank_or_whitespace_question_returns_empty() -> None:
    passages = [Passage("p-1", "kebo101", "Cell wall provides rigidity.", ("page-1",))]
    librarian = TfidfLibrarian(passages)
    assert librarian.search("   ", top_k=3) == []


def test_load_passages_rejects_duplicates_and_invalid_page_counts(tmp_path: Path) -> None:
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


def test_cli_writes_valid_results_jsonl(tmp_path: Path) -> None:
    passages_path = tmp_path / "passages.jsonl"
    questions_path = tmp_path / "questions.jsonl"
    output_path = tmp_path / "results.jsonl"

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
            "--k",
            "2",
            "--quiet",
        ]
    )
    assert rc == 0

    lines = [json.loads(line) for line in output_path.read_text(encoding="utf-8").splitlines()]
    assert lines == [
        {"question_id": "q1", "passage_ids": ["p1"]},
        {"question_id": "q2", "passage_ids": []},
    ]
