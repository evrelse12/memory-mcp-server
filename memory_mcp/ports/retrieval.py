# memory_mcp/ports/retrieval.py
"""Retrieval port: the backend-specific half of hybrid search.

Query tokenization, RRF fusion and confidence weighting stay in SearchService;
only channel queries and raw vector access live behind this port. Query SYNTAX
is backend-specific, so channels receive tokens, not a rendered query string.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True)
class NodeFilter:
    """Structured node selection. Each backend renders its own WHERE clause."""

    types: tuple[str, ...] = ("semantic", "procedural", "opinion")
    time_from: int | None = None
    time_to: int | None = None
    exclude_id: str | None = None


class RetrievalPort(Protocol):
    """Channel queries return (node_id, score) pairs, higher score is better."""

    async def fts_search(
        self, tokens: Sequence[str], flt: NodeFilter, *, limit: int = 40
    ) -> list[tuple[str, float]]:
        """Lexical channel. Tokens are already stemmed by the service; the
        backend renders its own query syntax (FTS5 MATCH / to_tsquery)."""
        ...

    async def knn_nodes(
        self, emb: Sequence[float], flt: NodeFilter, *, k: int, limit: int = 40
    ) -> list[tuple[str, float]]:
        """Dense channel. Score is cosine similarity (vectors are L2-normalized)."""
        ...

    async def graph_neighbors(
        self, seeds: Sequence[str], *, limit: int = 20
    ) -> list[tuple[str, float]]:
        """One-hop expansion over live edges; score = max edge weight."""
        ...

    async def get_node_vector(self, node_id: str) -> list[float] | None:
        """Stored embedding, or None when the node has no vector yet."""
        ...

    async def fetch_recent_facts(
        self, types: Sequence[str], *, limit: int
    ) -> list[dict]:
        """Newest live facts of the given types (retro-dedup sweep)."""
        ...
