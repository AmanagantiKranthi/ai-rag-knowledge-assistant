"""MCP server over stdio: lets MCP clients (Claude Desktop, IDEs) search and query the knowledge base."""

from __future__ import annotations

from typing import Any

from mcp.server.mcpserver import MCPServer

from .services import Services


def build_mcp_server(services: Services) -> MCPServer:
    server = MCPServer(name="rag-knowledge-assistant")

    @server.tool()
    def search_knowledge(query: str, k: int = 4) -> list[dict[str, Any]]:
        """Hybrid (vector + full-text) search over the indexed documents. Returns passages with sources."""
        k = max(1, min(k, 20))
        return [
            {"source": h.source, "page": h.page, "chunk_index": h.chunk_index, "score": h.score, "content": h.content}
            for h in services.retriever.search(query, k)
        ]

    @server.tool()
    def ask(question: str, k: int = 4) -> dict[str, Any]:
        """Answer a question from the indexed documents only, with numbered citations, or refuse."""
        result = services.answerer.ask(question, max(1, min(k, 20)))
        return {
            "answer": result.answer,
            "refused": result.refused,
            "citations": [c.__dict__ for c in result.citations],
        }

    @server.tool()
    def list_sources() -> list[dict[str, Any]]:
        """List indexed documents with their chunk counts."""
        return [{"source": r["source"], "chunks": r["chunks"]} for r in services.store.list_sources()]

    return server
