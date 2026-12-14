"""SQLite implementation of SearchPort.

Extracted from services/search.py to allow Postgres backend in M2.
"""

import struct

import sqlite_vec

from memory_mcp.core.storage import Storage
from memory_mcp.ports.retrieval import SearchFilters


class SQLiteSearchPort:
    """SQLite-specific search implementation."""

    def __init__(self, storage: Storage):
        self._storage = storage

    async def fts_search(
        self,
        query: str,
        filters: SearchFilters,
        limit: int = 40,
    ) -> list[dict[str, str | float]]:
        """FTS5 search with bm25 ranking."""
        where, params = self._build_where(filters)
        sql = f"""
            SELECT n.id, bm25(nodes_fts) AS score
            FROM nodes_fts
            JOIN nodes n ON nodes_fts.rowid = n.rid
            WHERE nodes_fts MATCH ? AND {where}
            ORDER BY score
            LIMIT ?
        """
        params = [query, *params, limit]
        rows = await self._storage.execute(sql, params, fetch=True)
        # bm25 returns negative scores (lower = better), negate to get positive
        return [{"id": row["id"], "score": -row["score"]} for row in rows]

    async def knn_search(
        self,
        embedding: list[float],
        k: int,
        filters: SearchFilters,
        overfetch: int = 10,
    ) -> list[dict[str, str | float]]:
        """sqlite-vec KNN search with L2 distance."""
        where, params = self._build_where(filters)
        # Overfetch to account for post-filtering
        fetch_k = min(k * overfetch, 10000)
        sql = f"""
            SELECT node_id AS id, distance AS score
            FROM vec_nodes
            WHERE embedding MATCH ? AND k = ?
              AND node_id IN (SELECT id FROM nodes WHERE {where})
            ORDER BY score
            LIMIT ?
        """
        blob = sqlite_vec.serialize_float32(embedding)
        params = [blob, fetch_k, *params, k]
        rows = await self._storage.execute(sql, params, fetch=True)
        # Convert L2 distance to cosine similarity (assuming normalized vectors)
        return [{"id": row["id"], "score": 1.0 - row["score"] ** 2 / 2.0} for row in rows]

    async def graph_expansion(
        self,
        seed_ids: list[str],
        limit: int = 20,
    ) -> list[dict[str, str | float]]:
        """One-hop graph expansion via edges."""
        if not seed_ids:
            return []
        placeholders = ",".join(["?"] * len(seed_ids))
        sql = f"""
            SELECT n.id, MAX(e.weight) AS score
            FROM edges e
            JOIN nodes n ON (e.source_id = n.id OR e.target_id = n.id)
            WHERE (e.source_id IN ({placeholders}) OR e.target_id IN ({placeholders}))
              AND e.valid_until IS NULL
              AND n.valid_until IS NULL
              AND n.type != 'episodic'
              AND n.id NOT IN ({placeholders})
            GROUP BY n.id
            ORDER BY score DESC
            LIMIT ?
        """
        params = [*seed_ids, *seed_ids, *seed_ids, limit]
        rows = await self._storage.execute(sql, params, fetch=True)
        return [{"id": row["id"], "score": row["score"]} for row in rows]

    async def fetch_nodes(self, ids: list[str]) -> list[dict]:
        """Batch fetch nodes by ID."""
        return await self._storage.fetch_nodes(ids)

    async def fetch_entities(self, ids: list[str]) -> list[dict]:
        """Batch fetch entities by ID."""
        if not ids:
            return []
        placeholders = ",".join(["?"] * len(ids))
        sql = f"SELECT * FROM entities WHERE id IN ({placeholders})"
        rows = await self._storage.execute(sql, ids, fetch=True)
        return [dict(row) for row in rows]

    async def fetch_entity_embeddings(self, entity_id: str) -> list[list[float]]:
        """Fetch all embeddings for an entity."""
        sql = "SELECT embedding FROM vec_entities WHERE entity_id = ?"
        rows = await self._storage.execute(sql, (entity_id,), fetch=True)
        embeddings = []
        for row in rows:
            blob = row["embedding"]
            n_floats = len(blob) // 4
            floats = struct.unpack(f"<{n_floats}f", blob)
            embeddings.append(list(floats))
        return embeddings

    async def fetch_nodes_by_session(
        self,
        session_id: str,
        since_ts: int | None = None,
    ) -> list[dict]:
        """Fetch episodes from a session."""
        sql = "SELECT * FROM nodes WHERE session_id = ? AND type = 'episodic'"
        params = [session_id]
        if since_ts is not None:
            sql += " AND event_time >= ?"
            params.append(since_ts)
        sql += " ORDER BY event_time"
        rows = await self._storage.execute(sql, params, fetch=True)
        return [dict(row) for row in rows]

    def _build_where(self, filters: SearchFilters) -> tuple[str, list]:
        """Build WHERE clause from SearchFilters."""
        clauses = ["n.valid_until IS NULL"]
        params = []

        if filters.node_types:
            placeholders = ",".join(["?"] * len(filters.node_types))
            clauses.append(f"n.type IN ({placeholders})")
            params.extend(filters.node_types)
        elif not filters.include_episodes:
            # Default: exclude episodes unless explicitly included
            clauses.append("n.type != 'episodic'")

        if filters.time_from is not None:
            clauses.append("n.event_time >= ?")
            params.append(filters.time_from)

        if filters.time_to is not None:
            clauses.append("n.event_time <= ?")
            params.append(filters.time_to)

        if filters.exclude_ids:
            placeholders = ",".join(["?"] * len(filters.exclude_ids))
            clauses.append(f"n.id NOT IN ({placeholders})")
            params.extend(filters.exclude_ids)

        where = " AND ".join(clauses)
        return where, params
