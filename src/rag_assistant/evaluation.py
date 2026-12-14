"""Retrieval and answer evaluation against a golden question set.

Golden set: JSON Lines, one object per question:
  {"id": "q01", "question": "...", "expected_sources": ["leave_policy.md"], "must_include": ["25"]}
An empty expected_sources list marks a question the corpus cannot answer: the right outcome is a refusal.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from .pipeline import Answerer
from .retrieval import Mode, Retriever, has_evidence


@dataclass(frozen=True)
class GoldenItem:
    id: str
    question: str
    expected_sources: list[str]
    must_include: list[str] = field(default_factory=list)

    @property
    def answerable(self) -> bool:
        return bool(self.expected_sources)


@dataclass
class QuestionResult:
    id: str
    question: str
    answerable: bool
    retrieved: list[str]
    first_relevant_rank: int | None  # first retrieved chunk from an expected source
    answer_chunk_rank: int | None  # first retrieved chunk from an expected source containing every must_include term
    top_similarity: float | None  # best cosine similarity among retrieved chunks (None in keyword mode)
    evidence: bool  # would the pipeline call the LLM (True) or refuse before it (False)
    answer: str | None = None
    refused: bool | None = None
    includes_ok: bool | None = None


@dataclass
class EvalSummary:
    mode: Mode
    k: int
    questions: int
    answerable: int
    unanswerable: int
    hit_at_1: float
    hit_at_k: float
    mrr: float
    answer_chunk_hit_at_k: float  # stricter: a retrieved passage actually contains the answer
    gate_refusal_accuracy: float  # unanswerable questions stopped by the evidence gate
    gate_false_refusals: int  # answerable questions wrongly stopped by the gate
    min_similarity: float
    suggested_min_similarity: float | None = None  # threshold that best separates the two groups
    suggested_gate_accuracy: float | None = None  # balanced accuracy at that threshold
    answer_accuracy: float | None = None  # with an LLM: correct answer or correct refusal
    results: list[QuestionResult] = field(default_factory=list)


def load_golden(path: Path) -> list[GoldenItem]:
    items = []
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            raw = json.loads(line)
            items.append(
                GoldenItem(raw["id"], raw["question"], list(raw["expected_sources"]), list(raw.get("must_include", [])))
            )
        except (KeyError, json.JSONDecodeError) as exc:
            raise ValueError(f"{path}:{line_no}: invalid golden item ({exc})") from exc
    return items


def evaluate(
    items: list[GoldenItem],
    retriever: Retriever,
    k: int,
    min_similarity: float,
    mode: Mode = "hybrid",
    answerer: Answerer | None = None,
) -> EvalSummary:
    results: list[QuestionResult] = []
    for item in items:
        hits = retriever.search(item.question, k, mode)
        retrieved = [h.source for h in hits]
        rank = next((i for i, s in enumerate(retrieved, start=1) if s in item.expected_sources), None)
        answer_rank = next(
            (
                i
                for i, h in enumerate(hits, start=1)
                if h.source in item.expected_sources and all(t.lower() in h.content.lower() for t in item.must_include)
            ),
            None,
        )
        similarities = [h.similarity for h in hits if h.similarity is not None]
        result = QuestionResult(
            id=item.id,
            question=item.question,
            answerable=item.answerable,
            retrieved=retrieved,
            first_relevant_rank=rank,
            answer_chunk_rank=answer_rank,
            top_similarity=max(similarities) if similarities else None,
            evidence=has_evidence(hits, min_similarity),
        )
        if answerer is not None:
            answer = answerer.ask(item.question, k, mode)
            result.answer, result.refused = answer.answer, answer.refused
            text = answer.answer.lower()
            result.includes_ok = all(term.lower() in text for term in item.must_include)
        results.append(result)

    answerable = [r for r in results if r.answerable]
    unanswerable = [r for r in results if not r.answerable]
    summary = EvalSummary(
        mode=mode,
        k=k,
        questions=len(results),
        answerable=len(answerable),
        unanswerable=len(unanswerable),
        hit_at_1=_mean([r.first_relevant_rank == 1 for r in answerable]),
        hit_at_k=_mean([r.first_relevant_rank is not None for r in answerable]),
        mrr=_mean([1 / r.first_relevant_rank if r.first_relevant_rank else 0.0 for r in answerable]),
        answer_chunk_hit_at_k=_mean([r.answer_chunk_rank is not None for r in answerable]),
        gate_refusal_accuracy=_mean([not r.evidence for r in unanswerable]),
        gate_false_refusals=sum(not r.evidence for r in answerable),
        min_similarity=min_similarity,
        results=results,
    )
    calibration = suggest_threshold(results)
    if calibration is not None:
        summary.suggested_min_similarity, summary.suggested_gate_accuracy = calibration
    if answerer is not None:
        summary.answer_accuracy = _mean(
            [(not r.refused and bool(r.includes_ok)) if r.answerable else bool(r.refused) for r in results]
        )
    return summary


def suggest_threshold(results: list[QuestionResult]) -> tuple[float, float] | None:
    """Pick the min_similarity that best separates answerable from unanswerable questions.

    Maximises balanced accuracy: the mean of (answerable questions let through) and
    (unanswerable questions refused). Returns (threshold, balanced accuracy), or None when
    there is no similarity score or one of the two groups is empty.
    """
    scored = [(r.top_similarity, r.answerable) for r in results if r.top_similarity is not None]
    positives = sum(1 for _, a in scored if a)
    negatives = len(scored) - positives
    if not positives or not negatives:
        return None
    values = sorted({s for s, _ in scored})
    candidates = [values[0] - 1e-6] + [(a + b) / 2 for a, b in zip(values, values[1:], strict=False)]
    best: tuple[float, float] | None = None
    for threshold in candidates:
        passed = sum(1 for s, a in scored if a and s >= threshold) / positives
        refused = sum(1 for s, a in scored if not a and s < threshold) / negatives
        accuracy = (passed + refused) / 2
        if best is None or accuracy > best[1]:
            best = (round(threshold, 3), accuracy)
    return best


def to_markdown(summary: EvalSummary, label: str) -> str:
    lines = [
        f"## {label}",
        "",
        f"Mode `{summary.mode}`, k = {summary.k}, {summary.answerable} answerable "
        f"+ {summary.unanswerable} unanswerable questions.",
        "",
        "| Metric | Value |",
        "| --- | --- |",
        f"| Hit@1 | {summary.hit_at_1:.2f} |",
        f"| Hit@{summary.k} | {summary.hit_at_k:.2f} |",
        f"| MRR | {summary.mrr:.2f} |",
        f"| Answer-bearing passage in top {summary.k} | {summary.answer_chunk_hit_at_k:.2f} |",
        f"| Evidence gate (min_similarity {summary.min_similarity}): unanswerable refused "
        f"| {summary.gate_refusal_accuracy:.2f} |",
        f"| Evidence gate: answerable questions wrongly refused | {summary.gate_false_refusals} |",
    ]
    if summary.suggested_min_similarity is not None and summary.suggested_gate_accuracy is not None:
        lines.append(
            f"| Suggested min_similarity (balanced accuracy) | {summary.suggested_min_similarity} "
            f"({summary.suggested_gate_accuracy:.2f}) |"
        )
    if summary.answer_accuracy is not None:
        lines.append(f"| End-to-end answer accuracy | {summary.answer_accuracy:.2f} |")
    misses = [r for r in summary.results if r.answerable and r.first_relevant_rank is None]
    if misses:
        lines += ["", "Retrieval misses: " + ", ".join(f"`{r.id}`" for r in misses)]
    return "\n".join(lines) + "\n"


def _mean(values: list[bool] | list[float]) -> float:
    return sum(float(v) for v in values) / len(values) if values else 0.0
