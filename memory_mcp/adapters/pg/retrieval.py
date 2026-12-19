# memory_mcp/adapters/pg/retrieval.py
"""Postgres RetrievalPort: tsvector+GIN lexical, pgvector HNSW dense, edge walk.

Scoring is numerically identical to the SQLite adapter:
  * lexical: higher-is-better rank (ts_rank_cd ~ -bm25)
  * dense:   cosine == 1 - d^2/2 for L2-normalized vectors (operator <->)
Query SYNTAX is built here from tokens; tokenization/stemming stays in the
service. Every statement owns its parameters ($N numbering is per-statement).
"""
from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from memory_mcp.config.settings import settings
from memory_mcp.ports.retrieval import NodeFilter


class _Q:
    """Per-statement positional params. Never share one across statements."""

    def __init__(self) -> None:
        self.params: list[Any] = []

    def add(self, val: Any) -> str:
        self.params.append(val)
        return f"${len(self.params)}"


class PgRetrieval:
    def __init__(self, pool):
        self._pool = pool

    # ------------------------------------------------------------ filters
    @staticmethod
    def _where(flt: NodeFilter, q: _Q) -> str:
        clauses = [f"n.type = ANY({q.add(list(flt.types))}::text[])",
                   "n.valid_until IS NULL"]
        if flt.time_from:
            clauses.append(f"n.event_time >= {q.add(flt.time_from)}")
        if flt.time_to:
            clauses.append(f"n.event_time <= {q.add(flt.time_to)}")
        if flt.exclude_id:
            clauses.append(f"n.id <> {q.add(flt.exclude_id)}")
        return " AND ".join(clauses)

    # ------------------------------------------------------------ channels
    async def fts_search(
        self, tokens: Sequence[str], flt: NodeFilter, *, limit: int = 40
    ) -> list[tuple[str, float]]:
        toks = list(tokens)
        if not toks:
            return []
        # tokens come from build_fts_tokens (\w{2,} only) — safe to join
        tsquery = " | ".join(f"{t}:*" for t in toks)
        q = _Q()
        tq = q.add(tsquery)
        where = self._where(flt, q)
        lim = q.add(limit)
        ref = settings.pg_fts_len_ref
        # Index 'simple' (service stems RU); query 'english' matches porter.
        # Ranking: ts_rank (TF) — bm25 is TF-IDF, so ts_rank is the analogue;
        # ts_rank_cd (cover density) gave mass zero-ties with unstable order.
        #
        # Length penalty reproduces bm25's SATURATING form (1-b + b*len/ref,
        # b=0.75) instead of ts_rank's flags: norm=2 divides by length linearly
        # and absolutely, which crushes long evidence turns; norm=0 has no
        # penalty and lets long documents dominate. Measured on 5 LongMemEval
        # items, neither flag hit all five. This is an approximation of bm25's
        # length factor — TF saturation and IDF still differ.
        sql = f"""
            SELECT n.id,
                   ts_rank(n.content_tsv, to_tsquery('english', {tq}))
                   / (0.25 + 0.75 * length(n.content_tsv)::float8 / {ref}) AS score
            FROM nodes n
            WHERE n.content_tsv @@ to_tsquery('english', {tq}) AND {where}
            ORDER BY score DESC LIMIT {lim}"""
        async with self._pool.acquire() as conn:
            rows = await conn.fetch(sql, *q.params)
        return [(r["id"], r["score"]) for r in rows]

    async def knn_nodes(
        self, emb: Sequence[float], flt: NodeFilter, *, k: int, limit: int = 40
    ) -> list[tuple[str, float]]:
        q = _Q()
        vec = q.add([float(x) for x in emb])
        kk = q.add(k)
        where = self._where(flt, q)
        lim = q.add(limit)
        # inner ORDER BY ... LIMIT lets the HNSW index serve the KNN;
        # type/valid_until filtering runs AFTER, exactly like sqlite-vec.
        sql = f"""
            SELECT n.id, 1.0 - (v.distance * v.distance) / 2.0 AS score
            FROM (
                SELECT node_id, embedding <-> {vec}::vector AS distance
                FROM node_vectors
                ORDER BY embedding <-> {vec}::vector
                LIMIT {kk}
            ) v JOIN nodes n ON n.id = v.node_id
            WHERE {where}
            ORDER BY v.distance LIMIT {lim}"""
        # HNSW is approximate. Measured (2000 random vectors, dim=256, k=512):
        #   ef_search=40  -> 512 rows, recall 0.959
        #   ef_search=100 -> 512 rows, recall 0.984
        #   ef_search=512 -> 512 rows, recall 0.996
        # Row count is NOT affected; WHICH neighbours come back is. Dedup needs
        # the real top-k, so raise ef_search to k for this statement only.
        # pgvector caps ef_search at 1000. Recall stays <1.0 — sqlite-vec is exact.
        ef = min(max(k, 40), 1000)
        async with self._pool.acquire() as conn:
            async with conn.transaction():
                await conn.execute(f"SET LOCAL hnsw.ef_search = {ef}")
                rows = await conn.fetch(sql, *q.params)
        return [(r["id"], r["score"]) for r in rows]

    async def graph_neighbors(
        self, seeds: Sequence[str], *, limit: int = 20
    ) -> list[tuple[str, float]]:
        seeds = list(seeds)
        if not seeds:
            return []
        q = _Q()
        s = q.add(seeds)
        lim = q.add(limit)
        sql = f"""
            SELECT n.id, MAX(e.weight) AS w FROM edges e
            JOIN nodes n ON n.id = CASE WHEN e.source_id = ANY({s}::text[])
                                        THEN e.target_id ELSE e.source_id END
            WHERE (e.source_id = ANY({s}::text[]) OR e.target_id = ANY({s}::text[]))
              AND e.valid_until IS NULL AND n.valid_until IS NULL
              AND n.type != 'episodic'
            GROUP BY n.id ORDER BY w DESC LIMIT {lim}"""
        async with self._pool.acquire() as conn:
            rows = await conn.fetch(sql, *q.params)
        return [(r["id"], r["w"]) for r in rows]

    # ------------------------------------------------------------ vectors
    async def get_node_vector(self, node_id: str) -> list[float] | None:
        async with self._pool.acquire() as conn:
            row = await conn.fetchval(
                "SELECT embedding FROM node_vectors WHERE node_id=$1", node_id)
        if row is None:
            return None
        # register_vector returns pgvector.Vector, not a list
        return row.to_list()

    async def fetch_recent_facts(
        self, types: Sequence[str], *, limit: int
    ) -> list[dict]:
        types = list(types)
        if not types or limit <= 0:
            return []
        async with self._pool.acquire() as conn:
            rows = await conn.fetch(
                "SELECT id, content, type, decay_rate FROM nodes "
                "WHERE type = ANY($1::text[]) AND valid_until IS NULL "
                "ORDER BY rid DESC LIMIT $2", types, limit)
        return [dict(r) for r in rows]
