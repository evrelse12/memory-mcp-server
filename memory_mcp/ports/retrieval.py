"""SearchPort abstraction: backend-specific SQL stays here.

The core (SearchService) works with this Protocol; SQLite implementation lives
in adapters/search_sqlite.py, Postgres will come later.
"""

from dataclasses import dataclass
from typing import Protocol, runtime_checkable


@dataclass(frozen=True)
class SearchFilters:
    """Structured filters for search queries (backend-agnostic)."""
    node_types: tuple[str, ...] | None = None
    time_from: int | None = None
    time_to: int | None = None
    include_episodes: bool = False
    exclude_ids: tuple[str, ...] = ()


@runtime_checkable
class SearchPort(Protocol):
    """Backend-agnostic search interface.
    
    Implementations: SQLite (current), Postgres (M2).
    All methods return plain dicts, not sqlite.Row or asyncpg.Record.
    """

    async def fts_search(
        self,
        query: str,
        filters: SearchFilters,
        limit: int = 40,
    ) -> list[dict[str, str | float]]:
        """Full-text search using backend-specific FTS engine.
        
        Returns list of {id, score} dicts sorted by score desc.
        """
        ...

    async def knn_search(
        self,
        embedding: list[float],
        k: int,
        filters: SearchFilters,
        overfetch: int = 10,
    ) -> list[dict[str, str | float]]:
        """Vector similarity search using backend-specific KNN.
        
        Returns list of {id, score} dicts sorted by score desc.
        Score is cosine similarity in [0, 1].
        """
        ...

    async def graph_expansion(
        self,
        seed_ids: list[str],
        limit: int = 20,
    ) -> list[dict[str, str | float]]:
        """One-hop graph expansion: fetch neighbors of seed nodes.
        
        Returns list of {id, score} dicts sorted by score desc.
        Score is max edge weight to any seed.
        """
        ...

    async def fetch_nodes(self, ids: list[str]) -> list[dict]:
        """Batch fetch nodes by ID."""
        ...

    async def fetch_entities(self, ids: list[str]) -> list[dict]:
        """Batch fetch entities by ID."""
        ...

    async def fetch_entity_embeddings(self, entity_id: str) -> list[list[float]]:
        """Fetch all embeddings for an entity (may be multiple if re-embedded)."""
        ...

    async def fetch_nodes_by_session(
        self,
        session_id: str,
        since_ts: int | None = None,
    ) -> list[dict]:
        """Fetch episodes from a session, optionally filtered by timestamp."""
        ...
