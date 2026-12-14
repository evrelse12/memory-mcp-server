# memory_mcp/adapters/retrieval_sqlite.py
"""SQLite retrieval adapter: FTS5 bm25 + sqlite-vec KNN + edge expansion.

SQL here is copied verbatim from SearchService's channel methods; the service
keeps tokenization, fusion and decay weighting. Reads go through the read-only
connection — never through WriteQueue.
"""
from __future__ import annotations

import struct
from collections.abc import Sequence

import sqlite_vec

from memory_mcp.config.settings import settings
from memory_mcp.core.database import Database
from memory_mcp.ports.retrieval import NodeFilter


class SqliteRetrieval:
    """RetrievalPort implementation for SQLite."""

    def __init__(self, db: Database):
        self._db = db

    # ------------------------------------------------------------ filters
    @staticmethod
    def _where(flt: NodeFilter) -> tuple[str, list]:
        types = list(flt.types)
        clauses = [f"type IN ({','.join('?' for _ in types)})"]
        params: list = list(types)
        clauses.append("valid_until IS NULL")
        if flt.time_from:
            clauses.append("event_time >= ?")
            params.append(flt.time_from)
        if flt.time_to:
            clauses.append("event_time <= ?")
            params.append(flt.time_to)
        if flt.exclude_id:
            clauses.append("n.id != ?")
            params.append(flt.exclude_id)
        return " AND ".join(clauses), params

    # ------------------------------------------------------------ channels
    async def fts_search(
        self, tokens: Sequence[str], flt: NodeFilter, *, limit: int = 40
    ) -> list[tuple[str, float]]:
        toks = list(tokens)
        if not toks:
            return []
        fts_query = " OR ".join(f'"{t}"*' for t in toks)
        where, params = self._where(flt)
        # rowid works with or without the explicit rid column
        sql = f"""
            SELECT n.id, bm25(nodes_fts) AS rank
            FROM nodes_fts f JOIN nodes n ON n.rowid = f.rowid
            WHERE nodes_fts MATCH ? AND {where}
            ORDER BY rank LIMIT ?"""
        async with self._db.get_read_connection().execute(
            sql, (fts_query, *params, limit)
        ) as cur:
            rows = await cur.fetchall()
        return [(r["id"], -r["rank"]) for r in rows]

    async def knn_nodes(
        self, emb: Sequence[float], flt: NodeFilter, *, k: int, limit: int = 40
    ) -> list[tuple[str, float]]:
        where, params = self._where(flt)
        # Overfetch happens in the caller: the type/valid_until filter runs
        # AFTER KNN and episodes share vec_nodes.
        sql = f"""
            SELECT n.id, v.distance FROM (
                SELECT node_id, distance FROM vec_nodes
                WHERE embedding MATCH ? AND k = ?
            ) v JOIN nodes n ON n.id = v.node_id
            WHERE {where} ORDER BY v.distance LIMIT ?"""
        async with self._db.get_read_connection().execute(
            sql,
            (sqlite_vec.serialize_float32([float(x) for x in emb]), k, *params, limit),
        ) as cur:
            rows = await cur.fetchall()
        # embeddings are L2-normalized, so cosine == 1 - d^2 / 2
        return [(r["id"], 1.0 - r["distance"] ** 2 / 2.0) for r in rows]

    async def graph_neighbors(
        self, seeds: Sequence[str], *, limit: int = 20
    ) -> list[tuple[str, float]]:
        seeds = list(seeds)
        if not seeds:
            return []
        ph = ",".join("?" for _ in seeds)
        sql = f"""
            SELECT n.id, MAX(e.weight) AS w FROM edges e
            JOIN nodes n ON n.id = CASE WHEN e.source_id IN ({ph})
                                        THEN e.target_id ELSE e.source_id END
            WHERE (e.source_id IN ({ph}) OR e.target_id IN ({ph}))
              AND e.valid_until IS NULL AND n.valid_until IS NULL
              AND n.type != 'episodic'
            GROUP BY n.id ORDER BY w DESC LIMIT ?"""
        async with self._db.get_read_connection().execute(
            sql, (*seeds, *seeds, *seeds, limit)
        ) as cur:
            rows = await cur.fetchall()
        return [(r["id"], r["w"]) for r in rows]

    # ------------------------------------------------------------ vectors
    async def get_node_vector(self, node_id: str) -> list[float] | None:
        async with self._db.get_read_connection().execute(
            "SELECT embedding FROM vec_nodes WHERE node_id = ?", (node_id,)
        ) as cur:
            row = await cur.fetchone()
        if row is None:
            return None
        return list(struct.unpack(f"<{settings.embedding_dim}f", row["embedding"]))

    async def fetch_recent_facts(
        self, types: Sequence[str], *, limit: int
    ) -> list[dict]:
        types = list(types)
        if not types or limit <= 0:
            return []
        ph = ",".join("?" for _ in types)
        sql = f"""
            SELECT id, content, type, decay_rate FROM nodes
            WHERE type IN ({ph}) AND valid_until IS NULL
            ORDER BY rid DESC LIMIT ?"""
        async with self._db.get_read_connection().execute(sql, (*types, limit)) as cur:
            return [dict(r) for r in await cur.fetchall()]
