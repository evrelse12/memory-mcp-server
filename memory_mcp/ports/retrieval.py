# memory_mcp/ports/retrieval.py
"""Retrieval port: the backend-specific half of hybrid search.

Fusion (RRF), query tokenization and confidence weighting stay in the service;
only channel queries and vector access live behind this port.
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
    include_deleted: bool = False


class RetrievalPort(Protocol):
    """Channel queries return (node_id, raw_score) pairs, best first."""

    async def fts_search(
        self, fts_query: str, flt: NodeFilter, *, limit: int = 40
    ) -> list[tuple[str, float]]:
        """Lexical channel. Score is higher-is-better (already sign-normalized)."""
        ...

    async def knn_nodes(
        self, emb: Sequence[float], flt: NodeFilter, *, k: int, limit: int = 40
    ) -> list[tuple[str, float]]:
        """Dense channel. Returns cosine similarity in [-1, 1], higher is better."""
        ...

    async def graph_neighbors(
        self, seeds: Sequence[str], *, limit: int = 20
    ) -> list[tuple[str, float]]:
        """One-hop expansion over live edges; score = max edge weight."""
        ...

    async def get_node_vector(self, node_id: str) -> list[float] | None:
        """Stored embedding, or None if the node has no vector yet."""
        ...

    async def fetch_recent_facts(
        self, types: Sequence[str], *, limit: int
    ) -> list[dict]:
        """Newest live facts of the given types (for retro-dedup sweeps)."""
        ...
