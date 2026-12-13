# memory_mcp/ports/embedder.py
"""Embedding port. Optional: a store may run FTS-only without any embedder."""
from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol, runtime_checkable


@runtime_checkable
class Embedder(Protocol):
    """Minimal surface the core needs from any embedding backend."""

    @property
    def dim(self) -> int: ...

    async def embed_query(self, text: str) -> list[float]: ...

    async def embed_document(self, text: str) -> list[float]: ...

    async def embed_documents(self, texts: Sequence[str]) -> list[list[float]]: ...

    async def close(self) -> None: ...
