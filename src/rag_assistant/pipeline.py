"""Question answering as a LangGraph state machine: retrieve -> (enough evidence?) -> generate | refuse."""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph

from .providers import ChatModel
from .retrieval import Mode, RankedHit, Retriever, has_evidence

REFUSAL = "I cannot find this in the indexed documents."

SYSTEM_PROMPT = f"""You answer questions using only the numbered context passages you are given.
Rules:
- Use only facts stated in the context. Do not use outside knowledge.
- After each sentence, cite the passage numbers that support it, like [1] or [2][3].
- If the context does not contain the answer, reply with exactly: {REFUSAL}
- Be concise: at most four sentences."""

_CITATION = re.compile(r"\[(\d+)\]")


@dataclass(frozen=True)
class Citation:
    number: int
    source: str
    page: int | None
    chunk_index: int


@dataclass
class AnswerResult:
    question: str
    answer: str
    refused: bool
    citations: list[Citation]
    hits: list[RankedHit]
    timings_ms: dict[str, float] = field(default_factory=dict)


class AnswerState(TypedDict, total=False):
    question: str
    k: int
    mode: Mode
    hits: list[RankedHit]
    answer: str
    refused: bool
    citations: list[Citation]
    timings_ms: dict[str, float]


def build_context(hits: list[RankedHit]) -> str:
    blocks = []
    for number, hit in enumerate(hits, start=1):
        where = f"{hit.source}, page {hit.page}" if hit.page else hit.source
        blocks.append(f"[{number}] ({where})\n{hit.content}")
    return "\n\n".join(blocks)


def parse_citations(answer: str, hits: list[RankedHit]) -> list[Citation]:
    """Map [n] markers in the answer to passages; numbers outside the context are ignored."""
    citations: list[Citation] = []
    for number in dict.fromkeys(int(n) for n in _CITATION.findall(answer)):
        if 1 <= number <= len(hits):
            hit = hits[number - 1]
            citations.append(Citation(number, hit.source, hit.page, hit.chunk_index))
    return citations


def build_graph(retriever: Retriever, chat: ChatModel, min_similarity: float) -> Any:
    def retrieve(state: AnswerState) -> AnswerState:
        started = time.perf_counter()
        hits = retriever.search(state["question"], state["k"], state.get("mode", "hybrid"))
        return {"hits": hits, "timings_ms": {"retrieve": (time.perf_counter() - started) * 1000}}

    def route(state: AnswerState) -> str:
        return "generate" if has_evidence(state["hits"], min_similarity) else "refuse"

    def generate(state: AnswerState) -> AnswerState:
        started = time.perf_counter()
        prompt = f"Context:\n{build_context(state['hits'])}\n\nQuestion: {state['question']}"
        answer = chat.complete(SYSTEM_PROMPT, prompt)
        refused = REFUSAL.lower().rstrip(".") in answer.lower()
        timings = {**state.get("timings_ms", {}), "generate": (time.perf_counter() - started) * 1000}
        citations = [] if refused else parse_citations(answer, state["hits"])
        return {"answer": answer, "refused": refused, "citations": citations, "timings_ms": timings}

    def refuse(state: AnswerState) -> AnswerState:
        return {"answer": REFUSAL, "refused": True, "citations": []}

    graph = StateGraph(AnswerState)
    graph.add_node("retrieve", retrieve)
    graph.add_node("generate", generate)
    graph.add_node("refuse", refuse)
    graph.add_edge(START, "retrieve")
    graph.add_conditional_edges("retrieve", route, {"generate": "generate", "refuse": "refuse"})
    graph.add_edge("generate", END)
    graph.add_edge("refuse", END)
    return graph.compile()


class Answerer:
    def __init__(self, retriever: Retriever, chat: ChatModel, min_similarity: float) -> None:
        self.graph = build_graph(retriever, chat, min_similarity)

    def ask(self, question: str, k: int = 4, mode: Mode = "hybrid") -> AnswerResult:
        state = self.graph.invoke({"question": question, "k": k, "mode": mode})
        return AnswerResult(
            question=question,
            answer=state["answer"],
            refused=state["refused"],
            citations=state.get("citations", []),
            hits=state.get("hits", []),
            timings_ms=state.get("timings_ms", {}),
        )
