"""Tests that need no database or model."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from rag_assistant.config import Settings
from rag_assistant.documents import chunk_document, discover, load_document
from rag_assistant.evaluation import GoldenItem, QuestionResult, load_golden, suggest_threshold
from rag_assistant.pipeline import build_context, parse_citations
from rag_assistant.providers import HashingEmbedder
from rag_assistant.retrieval import RankedHit, has_evidence, reciprocal_rank_fusion
from rag_assistant.store import Hit

from .conftest import CORPUS, GOLDEN


def _hit(chunk_id: int, score: float = 0.5, source: str = "a.md") -> Hit:
    return Hit(chunk_id, source, None, chunk_id, f"chunk {chunk_id}", score)


def _ranked(chunk_id: int, similarity: float | None = None, keyword_rank: int | None = None) -> RankedHit:
    return RankedHit(chunk_id, "a.md", None, 0, "text", 0.0, similarity=similarity, keyword_rank=keyword_rank)


# --- embeddings -------------------------------------------------------------------------------


def test_hashing_embedder_is_deterministic_and_normalised() -> None:
    emb = HashingEmbedder(64)
    first, second = emb.embed_query("annual leave days"), emb.embed_query("annual leave days")
    assert first == second
    assert len(first) == 64
    assert math.isclose(sum(v * v for v in first), 1.0, rel_tol=1e-9)


def test_hashing_embedder_similarity_tracks_shared_words() -> None:
    emb = HashingEmbedder(512)
    q, near, far = emb.embed_documents(["paid annual leave", "annual leave is paid", "laptop refresh cycle"])

    def cos(a: list[float], b: list[float]) -> float:
        return sum(x * y for x, y in zip(a, b, strict=True))

    assert cos(q, near) > cos(q, far)


def test_hashing_embedder_handles_text_without_words() -> None:
    assert HashingEmbedder(16).embed_query("?? !!") == [0.0] * 16


# --- fusion and evidence gate ---------------------------------------------------------------------


def test_rrf_rewards_chunks_found_by_both_retrievers() -> None:
    fused = reciprocal_rank_fusion([_hit(1), _hit(2), _hit(3)], [_hit(3), _hit(4)], k=4, rrf_k=60)
    assert [h.chunk_id for h in fused] == [3, 1, 2, 4]
    top = fused[0]
    assert top.retrievers == ["vector", "keyword"]
    assert top.vector_rank == 3 and top.keyword_rank == 1
    assert math.isclose(top.score, 1 / 63 + 1 / 61)


def test_rrf_truncates_to_k_and_breaks_ties_by_chunk_id() -> None:
    fused = reciprocal_rank_fusion([_hit(9)], [_hit(4)], k=1)
    assert [h.chunk_id for h in fused] == [4]


def test_evidence_gate_uses_similarity_when_available() -> None:
    assert has_evidence([_ranked(1, similarity=0.6)], 0.5)
    assert not has_evidence([_ranked(1, similarity=0.4), _ranked(2, keyword_rank=1)], 0.5)
    assert has_evidence([_ranked(1, keyword_rank=1)], 0.5)  # keyword-only mode
    assert not has_evidence([], 0.0)


# --- prompt building and citations -------------------------------------------------------------


def test_context_numbers_passages_and_shows_pages() -> None:
    hits = [_ranked(1), RankedHit(2, "guide.pdf", 3, 0, "page text", 0.0)]
    context = build_context(hits)
    assert context.startswith("[1] (a.md)\ntext")
    assert "[2] (guide.pdf, page 3)\npage text" in context


def test_citations_are_deduplicated_and_out_of_range_numbers_ignored() -> None:
    hits = [_ranked(10), _ranked(11)]
    citations = parse_citations("A [2]. B [1][2]. C [7].", hits)
    assert [c.number for c in citations] == [2, 1]


# --- documents ----------------------------------------------------------------------------------


def test_discover_finds_supported_files_only(tmp_path: Path) -> None:
    (tmp_path / "sub").mkdir()
    for name in ("a.md", "b.txt", "sub/c.MD", "d.docx", "e.json"):
        (tmp_path / name).write_text("x", encoding="utf-8")
    assert [p.relative_to(tmp_path).as_posix() for p in discover(tmp_path)] == ["a.md", "b.txt", "sub/c.MD"]


def test_discover_rejects_missing_folder(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        discover(tmp_path / "missing")


def test_markdown_chunks_follow_headings() -> None:
    doc = load_document(CORPUS / "leave_policy.md", CORPUS)
    chunks = chunk_document(doc, chunk_size=500, chunk_overlap=50)
    assert len(chunks) > 1
    assert [c.chunk_index for c in chunks] == list(range(len(chunks)))
    assert all(len(c.content) <= 500 for c in chunks)
    assert any(c.content.startswith("## Sick leave") for c in chunks)


def test_overlap_must_be_smaller_than_chunk_size() -> None:
    doc = load_document(CORPUS / "leave_policy.md", CORPUS)
    with pytest.raises(ValueError):
        chunk_document(doc, chunk_size=100, chunk_overlap=100)


def _minimal_pdf(pages: list[str]) -> bytes:
    """A valid PDF with one line of text per page (Helvetica), written by hand to avoid a dependency."""
    objects = ["<< /Type /Catalog /Pages 2 0 R >>", ""]
    kids = []
    for text in pages:
        stream = f"BT /F1 12 Tf 72 720 Td ({text}) Tj ET".encode()
        content_id, page_id = len(objects) + 1, len(objects) + 2
        objects.append(f"<< /Length {len(stream)} >>\nstream\n{stream.decode()}\nendstream")
        objects.append(
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents {content_id} 0 R "
            "/Resources << /Font << /F1 << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> >> >> >>"
        )
        kids.append(f"{page_id} 0 R")
    objects[1] = f"<< /Type /Pages /Kids [{' '.join(kids)}] /Count {len(kids)} >>"
    out, offsets = bytearray(b"%PDF-1.4\n"), []
    for number, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out += f"{number} 0 obj\n{body}\nendobj\n".encode()
    xref = len(out)
    out += f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode()
    out += b"".join(f"{o:010d} 00000 n \n".encode() for o in offsets)
    out += f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode()
    return bytes(out)


def test_pdf_pages_keep_their_page_numbers(tmp_path: Path) -> None:
    pdf = tmp_path / "handbook.pdf"
    pdf.write_bytes(_minimal_pdf(["Page one says hello", "Page two says goodbye"]))
    doc = load_document(pdf, tmp_path)
    assert [page for page, _ in doc.pages] == [1, 2]
    chunks = chunk_document(doc, 200, 20)
    assert [(c.page, c.content) for c in chunks] == [(1, "Page one says hello"), (2, "Page two says goodbye")]


# --- evaluation helpers ---------------------------------------------------------------------------


def test_golden_set_is_valid_and_points_at_real_files() -> None:
    items = load_golden(GOLDEN)
    assert len({i.id for i in items}) == len(items)
    sources = {p.name for p in CORPUS.glob("*.md")}
    for item in items:
        assert set(item.expected_sources) <= sources
        if item.answerable:
            assert item.must_include, item.id
    assert sum(not i.answerable for i in items) >= 5


def test_load_golden_reports_line_numbers(tmp_path: Path) -> None:
    path = tmp_path / "g.jsonl"
    path.write_text(json.dumps({"id": "x", "question": "q", "expected_sources": []}) + "\n{bad\n", encoding="utf-8")
    with pytest.raises(ValueError, match=r"g.jsonl:2"):
        load_golden(path)
    assert GoldenItem("a", "q", ["x.md"]).answerable


def test_threshold_calibration_separates_groups() -> None:
    def result(similarity: float, answerable: bool) -> QuestionResult:
        return QuestionResult("id", "q", answerable, [], None, None, similarity, True)

    results = [result(0.8, True), result(0.7, True), result(0.3, False), result(0.2, False)]
    assert suggest_threshold(results) == (0.5, 1.0)
    assert suggest_threshold([result(0.8, True)]) is None


# --- settings -----------------------------------------------------------------------------------


def test_settings_read_prefixed_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RAG_TOP_K", "7")
    monkeypatch.setenv("RAG_EMBEDDING_BACKEND", "hashing")
    settings = Settings(_env_file=None)
    assert settings.top_k == 7
    assert settings.embedding_backend == "hashing"
