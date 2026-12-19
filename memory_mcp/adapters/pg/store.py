# memory_mcp/adapters/pg/store.py
"""Postgres Store adapter. Mirrors core/storage.py semantics method-for-method.

Differences from SQLite are dialect-only, never behavioural:
  * $1..$n placeholders instead of ?
  * LEAST() instead of scalar MIN(), jsonb operators instead of json_*()
  * FK ON DELETE CASCADE replaces the vec0 cleanup triggers
  * no WriteQueue: Postgres handles concurrent writers via MVCC
Row shapes are identical (JSON stays TEXT, needs_embedding stays 0/1).

IMPORTANT: every statement owns its parameters. Placeholder numbering is
per-statement, so composite transactions carry (sql, params) pairs — never a
shared parameter list.
"""
from __future__ import annotations

import json
import time
import uuid
from collections.abc import Sequence
from typing import Any

from memory_mcp.adapters.pg.database import PgDatabase
from memory_mcp.config.settings import settings

NODE_COLS = (
    "id", "type", "content", "session_id", "event_time", "created_at",
    "last_accessed", "access_count", "confidence", "decay_rate",
    "needs_embedding", "valid_until", "metadata",
)
NODE_UPDATE_ALLOW = {"content", "confidence", "decay_rate", "valid_until",
                     "metadata", "session_id"}
EDGE_COLS = (
    "id", "source_id", "target_id", "relation_type", "predicate", "weight",
    "confidence", "valid_from", "valid_until", "evidence", "created_at",
)
FACT_TYPES = ("semantic", "procedural", "opinion")
_DAY = 86400.0


def _now() -> int:
    return int(time.time())


def _count(status: str) -> int:
    """asyncpg returns 'UPDATE 3' / 'DELETE 1' — take the trailing number."""
    try:
        return int(status.split()[-1])
    except (ValueError, IndexError):
        return 0


class _Q:
    """Per-statement positional params. Never share one across statements."""

    def __init__(self) -> None:
        self.params: list[Any] = []

    def add(self, val: Any) -> str:
        self.params.append(val)
        return f"${len(self.params)}"


class PgStore:
    def __init__(self, db: PgDatabase):
        self._db = db

    @property
    def pool(self):
        return self._db.pool

    @property
    def has_math_functions(self) -> bool:
        return True

    # ------------------------------------------------------------ builders
    @staticmethod
    def _node_row(data: dict) -> dict:
        now = _now()
        decay = data.get("decay_rate")
        et, ca = data.get("event_time"), data.get("created_at")
        return {
            "id": data.get("id") or uuid.uuid4().hex,
            "type": data.get("type", "episodic"),
            "content": data["content"],
            "session_id": data.get("session_id"),
            "event_time": now if et is None else et,
            "created_at": now if ca is None else ca,
            "last_accessed": data.get("last_accessed"),
            "access_count": data.get("access_count", 0),
            "confidence": data.get("confidence", 1.0),
            "decay_rate": settings.default_decay_rate if decay is None else decay,
            "needs_embedding": 1 if data.get("needs_embedding", True) else 0,
            "valid_until": data.get("valid_until"),
            "metadata": json.dumps(data.get("metadata") or {}, ensure_ascii=False),
        }

    def _node_stmt(self, data: dict) -> tuple[str, list, str]:
        q = _Q()
        row = self._node_row(data)
        ph = ",".join(q.add(row[c]) for c in NODE_COLS)
        sql = f"INSERT INTO nodes ({','.join(NODE_COLS)}) VALUES ({ph})"
        return sql, q.params, row["id"]

    def _edge_stmt(self, source_id: str, target_id: str, relation_type: str, *,
                   confidence: float = 1.0, weight: float = 1.0,
                   predicate: str | None = None, evidence: list | None = None,
                   now: int | None = None) -> tuple[str, list]:
        q = _Q()
        now = now or _now()
        vals = (uuid.uuid4().hex, source_id, target_id, relation_type, predicate,
                weight, confidence, now, None,
                json.dumps(evidence or [], ensure_ascii=False), now)
        ph = ",".join(q.add(v) for v in vals)
        sql = (f"INSERT INTO edges ({','.join(EDGE_COLS)}) VALUES ({ph}) "
               f"ON CONFLICT DO NOTHING")
        return sql, q.params

    @staticmethod
    def _vec_stmt(node_id: str, emb: Sequence[float]) -> tuple[str, list]:
        q = _Q()
        sql = (f"INSERT INTO node_vectors(node_id, embedding) "
               f"VALUES ({q.add(node_id)},{q.add([float(x) for x in emb])}) "
               f"ON CONFLICT (node_id) DO UPDATE SET embedding = EXCLUDED.embedding")
        return sql, q.params

    @staticmethod
    def _link_stmts(node_id: str, entity_ids: Sequence[str]) -> list[tuple[str, list]]:
        out = []
        for eid in entity_ids:
            q = _Q()
            sql = (f"INSERT INTO node_entities(node_id, entity_id) "
                   f"VALUES ({q.add(node_id)},{q.add(eid)}) ON CONFLICT DO NOTHING")
            out.append((sql, q.params))
        return out

    @staticmethod
    async def _run_stmts(conn, stmts: Sequence[tuple[str, list]]) -> None:
        async with conn.transaction():
            for sql, params in stmts:
                await conn.execute(sql, *params)

    # ------------------------------------------------------------ nodes
    async def insert_node(self, data: dict, *, wait: bool = True) -> str:
        sql, params, nid = self._node_stmt(data)
        async with self.pool.acquire() as conn:
            await conn.execute(sql, *params)
        return nid

    async def get_node(self, node_id: str, *, include_deleted: bool = False) -> dict | None:
        if include_deleted:
            sql, params = "SELECT * FROM nodes WHERE id=$1", [node_id]
        else:
            sql = "SELECT * FROM nodes WHERE id=$1 AND (valid_until IS NULL OR valid_until > $2)"
            params = [node_id, _now()]
        async with self.pool.acquire() as conn:
            row = await conn.fetchrow(sql, *params)
        return dict(row) if row else None

    async def fetch_nodes(self, ids: Sequence[str]) -> list[dict]:
        ids = list(ids)
        if not ids:
            return []
        async with self.pool.acquire() as conn:
            rows = await conn.fetch("SELECT * FROM nodes WHERE id = ANY($1::text[])", ids)
        return [dict(r) for r in rows]

    async def fetch_nodes_by_session(self, session_id: str,
                                     since_ts: int | None = None) -> list[dict]:
        q = _Q()
        sql = f"SELECT * FROM nodes WHERE session_id={q.add(session_id)}"
        if since_ts is not None:
            sql += f" AND event_time >= {q.add(since_ts)}"
        sql += " ORDER BY event_time, rid"
        async with self.pool.acquire() as conn:
            rows = await conn.fetch(sql, *q.params)
        return [dict(r) for r in rows]

    async def update_node_fields(self, node_id: str, fields: dict, *,
                                 wait: bool = True) -> int | None:
        bad = set(fields) - NODE_UPDATE_ALLOW
        if bad:
            raise ValueError(f"fields not updatable: {sorted(bad)}")
        q = _Q()
        sets = []
        for key, val in fields.items():
            if key == "metadata":
                val = json.dumps(val, ensure_ascii=False)
            sets.append(f"{key}={q.add(val)}")
        sql = f"UPDATE nodes SET {', '.join(sets)} WHERE id={q.add(node_id)}"
        async with self.pool.acquire() as conn:
            return _count(await conn.execute(sql, *q.params))

    async def access_nodes(self, ids, now=None):
        """Reinforce ONLY the top-3 ranked hits."""
        ids = list(ids)[:3]
        if not ids:
            return 0
        now = now or _now()
        async with self.pool.acquire() as conn:
            return _count(await conn.execute(
                "UPDATE nodes SET last_accessed=$1, access_count=access_count+1, "
                "confidence=LEAST(1.0, confidence * (1 + LN(access_count + 2) / 10)) "
                "WHERE id = ANY($2::text[]) AND valid_until IS NULL", now, ids))

    async def soft_delete_nodes(self, ids: Sequence[str], *, ts: int | None = None,
                                wait: bool = True) -> int | None:
        ids = list(ids)
        if not ids:
            return 0
        async with self.pool.acquire() as conn:
            return _count(await conn.execute(
                "UPDATE nodes SET valid_until=$1 "
                "WHERE id = ANY($2::text[]) AND valid_until IS NULL",
                ts if ts is not None else _now(), ids))

    async def hard_delete_nodes(self, ids: Sequence[str], *, wait: bool = True) -> int | None:
        ids = list(ids)
        if not ids:
            return 0
        # FK ON DELETE CASCADE clears vectors, links and edges.
        async with self.pool.acquire() as conn:
            return _count(await conn.execute(
                "DELETE FROM nodes WHERE id = ANY($1::text[])", ids))

    async def nodes_without_vectors(self, limit: int = 200) -> list[str]:
        async with self.pool.acquire() as conn:
            rows = await conn.fetch(
                "SELECT id FROM nodes WHERE needs_embedding=1 ORDER BY rid LIMIT $1", limit)
        return [r["id"] for r in rows]

    async def insert_embedding_and_clear_flag(self, node_id: str, emb: Sequence[float], *,
                                              wait: bool = True) -> int | None:
        vec_sql, vec_params = self._vec_stmt(node_id, emb)
        async with self.pool.acquire() as conn:
            async with conn.transaction():
                await conn.execute(vec_sql, *vec_params)
                return _count(await conn.execute(
                    "UPDATE nodes SET needs_embedding=0 WHERE id=$1", node_id))

    async def backdate_session(self, session_id: str, ts: int, *,
                               wait: bool = True) -> int | None:
        async with self.pool.acquire() as conn:
            return _count(await conn.execute(
                "UPDATE nodes SET event_time=$1, created_at=$1 WHERE session_id=$2",
                ts, session_id))

    # ------------------------------------------------------------ edges
    async def insert_edge(self, data: dict, *, wait: bool = True) -> str | None:
        sql, params = self._edge_stmt(
            data["source_id"], data["target_id"], data["relation_type"],
            confidence=data.get("confidence", 1.0), weight=data.get("weight", 1.0),
            predicate=data.get("predicate"), evidence=data.get("evidence"))
        async with self.pool.acquire() as conn:
            return await conn.fetchval(sql + " RETURNING id", *params)

    async def fetch_edges_for_nodes(self, ids: Sequence[str]) -> list[dict]:
        ids = list(ids)
        if not ids:
            return []
        async with self.pool.acquire() as conn:
            rows = await conn.fetch(
                "SELECT * FROM edges WHERE (source_id = ANY($1::text[]) "
                "OR target_id = ANY($1::text[])) "
                "AND (valid_until IS NULL OR valid_until > $2)", ids, _now())
        return [dict(r) for r in rows]

    # ------------------------------------------------------------ entities
    async def upsert_entity(self, *, name_norm: str, canonical: str,
                            etype: str = "concept", summary=None,
                            wait: bool = True) -> str:
        now = _now()
        async with self.pool.acquire() as conn:
            return await conn.fetchval("""
                INSERT INTO entities(id, name_norm, canonical_name, type, aliases,
                                     summary, first_seen, last_updated,
                                     mention_count, attributes)
                VALUES ($1,$2,$3,$4,'[]',$5,$6,$7,1,'{}')
                ON CONFLICT (name_norm) DO UPDATE SET
                    mention_count = entities.mention_count + 1,
                    last_updated  = EXCLUDED.last_updated,
                    type = CASE WHEN entities.type='concept'
                                THEN EXCLUDED.type ELSE entities.type END,
                    summary = COALESCE(EXCLUDED.summary, entities.summary)
                RETURNING id""",
                uuid.uuid4().hex, name_norm, canonical, etype, summary, now, now)

    async def merge_alias(self, entity_id: str, alias: str, wait: bool = True) -> None:
        """Atomic append with dedup — no read-merge-write race."""
        async with self.pool.acquire() as conn:
            await conn.execute("""
                UPDATE entities
                SET aliases = (aliases::jsonb || to_jsonb($1::text))::text
                WHERE id = $2 AND canonical_name <> $1
                  AND NOT EXISTS (
                      SELECT 1 FROM jsonb_array_elements_text(aliases::jsonb) a
                      WHERE a = $1)""", alias, entity_id)

    async def last_episode_id(self, session_id: str):
        async with self.pool.acquire() as conn:
            return await conn.fetchval(
                "SELECT id FROM nodes WHERE type='episodic' AND session_id=$1 "
                "ORDER BY event_time DESC, rid DESC LIMIT 1", session_id)

    async def link_node_entity(self, node_id: str, entity_id: str, *,
                               wait: bool = True) -> int | None:
        async with self.pool.acquire() as conn:
            return _count(await conn.execute(
                "INSERT INTO node_entities(node_id, entity_id) VALUES ($1,$2) "
                "ON CONFLICT DO NOTHING", node_id, entity_id))

    async def link_nodes_entities(self, pairs: Sequence[tuple[str, str]], *,
                                  wait: bool = True) -> int | None:
        if not pairs:
            return 0
        async with self.pool.acquire() as conn:
            async with conn.transaction():
                await conn.executemany(
                    "INSERT INTO node_entities(node_id, entity_id) VALUES ($1,$2) "
                    "ON CONFLICT DO NOTHING", [tuple(p) for p in pairs])
        return len(pairs)

    async def get_entities_for_nodes(self, node_ids: Sequence[str]) -> dict[str, list[dict]]:
        node_ids = list(node_ids)
        out: dict[str, list[dict]] = {nid: [] for nid in node_ids}
        if not node_ids:
            return out
        async with self.pool.acquire() as conn:
            rows = await conn.fetch(
                "SELECT ne.node_id AS node_id, e.* FROM node_entities ne "
                "JOIN entities e ON e.id = ne.entity_id "
                "WHERE ne.node_id = ANY($1::text[])", node_ids)
        for r in rows:
            d = dict(r)
            out.setdefault(d.pop("node_id"), []).append(d)
        return out

    async def get_entity(self, entity_id: str) -> dict | None:
        async with self.pool.acquire() as conn:
            row = await conn.fetchrow("SELECT * FROM entities WHERE id=$1", entity_id)
        return dict(row) if row else None

    async def get_entity_by_norm(self, norm: str) -> dict | None:
        async with self.pool.acquire() as conn:
            row = await conn.fetchrow("SELECT * FROM entities WHERE name_norm=$1", norm)
        return dict(row) if row else None

    async def fetch_entities(self, ids: Sequence[str]) -> list[dict]:
        ids = list(ids)
        if not ids:
            return []
        async with self.pool.acquire() as conn:
            rows = await conn.fetch(
                "SELECT * FROM entities WHERE id = ANY($1::text[])", ids)
        return [dict(r) for r in rows]

    async def fetch_nodes_for_entity(self, entity_id: str) -> list[dict]:
        async with self.pool.acquire() as conn:
            rows = await conn.fetch(
                "SELECT n.* FROM nodes n JOIN node_entities ne ON ne.node_id = n.id "
                "WHERE ne.entity_id = $1 AND n.valid_until IS NULL", entity_id)
        return [dict(r) for r in rows]

    async def fetch_entities_for_node(self, node_id: str) -> list[dict]:
        return (await self.get_entities_for_nodes([node_id])).get(node_id, [])

    async def fetch_entity_names(self) -> list[dict]:
        async with self.pool.acquire() as conn:
            rows = await conn.fetch(
                "SELECT id, name_norm, canonical_name, aliases FROM entities")
        return [dict(r) for r in rows]

    async def fetch_top_entities(self, *, min_mentions: int = 3, limit: int = 20) -> list[dict]:
        async with self.pool.acquire() as conn:
            rows = await conn.fetch(
                "SELECT * FROM entities WHERE mention_count >= $1 "
                "ORDER BY mention_count DESC LIMIT $2", min_mentions, limit)
        return [dict(r) for r in rows]

    async def update_entity_summary(self, entity_id: str, summary: str,
                                    attributes: dict, *, wait: bool = True) -> int | None:
        async with self.pool.acquire() as conn:
            return _count(await conn.execute(
                "UPDATE entities SET summary=$1, attributes=$2, last_updated=$3 "
                "WHERE id=$4",
                summary, json.dumps(attributes, ensure_ascii=False), _now(), entity_id))

    async def insert_entity_embedding(self, entity_id: str, emb: Sequence[float], *,
                                      wait: bool = True) -> int | None:
        async with self.pool.acquire() as conn:
            return _count(await conn.execute(
                "INSERT INTO entity_vectors(entity_id, embedding) VALUES ($1,$2) "
                "ON CONFLICT (entity_id) DO UPDATE SET embedding = EXCLUDED.embedding",
                entity_id, [float(x) for x in emb]))

    async def match_entities(self, emb: Sequence[float], k: int) -> list[dict]:
        """L2 distance, same scale as sqlite-vec (callers do 1 - d^2/2)."""
        vec = [float(x) for x in emb]
        async with self.pool.acquire() as conn:
            rows = await conn.fetch(
                "SELECT entity_id, (embedding <-> $1::vector) AS distance "
                "FROM entity_vectors ORDER BY embedding <-> $1::vector LIMIT $2",
                vec, k)
        return [dict(r) for r in rows]

    # ------------------------------------------------------------ directives
    async def fetch_directives(self, limit: int = 50) -> list[dict]:
        async with self.pool.acquire() as conn:
            rows = await conn.fetch("""
                SELECT id, type, content, metadata FROM nodes
                WHERE valid_until IS NULL
                  AND ((type = 'opinion' AND decay_rate = 0.0)
                       OR metadata::jsonb->>'kind' = 'constraint')
                ORDER BY CASE WHEN metadata::jsonb->>'kind' = 'constraint'
                              THEN 0 ELSE 1 END, event_time DESC
                LIMIT $1""", limit)
        out = []
        for r in rows:
            meta = json.loads(r["metadata"] or "{}")
            out.append({"id": r["id"], "type": r["type"],
                        "kind": "constraint" if meta.get("kind") == "constraint"
                                else "preference",
                        "content": r["content"]})
        return out

    async def fetch_profile(self, limit: int = 10) -> list[dict]:
        async with self.pool.acquire() as conn:
            rows = await conn.fetch(
                "SELECT id, type, content FROM nodes "
                "WHERE valid_until IS NULL AND type='semantic' AND decay_rate=0.0 "
                "ORDER BY event_time DESC LIMIT $1", limit)
        return [dict(r) for r in rows]

    async def fetch_episodes(self, *, entity_id: str | None = None,
                             time_from: int | None = None, time_to: int | None = None,
                             limit: int = 20) -> list[dict]:
        q = _Q()
        sql = "SELECT n.* FROM nodes n WHERE n.type='episodic' AND n.valid_until IS NULL"
        if entity_id:
            sql += (f" AND EXISTS(SELECT 1 FROM node_entities ne "
                    f"WHERE ne.node_id=n.id AND ne.entity_id={q.add(entity_id)})")
        if time_from is not None:
            sql += f" AND n.event_time >= {q.add(time_from)}"
        if time_to is not None:
            sql += f" AND n.event_time <= {q.add(time_to)}"
        sql += f" ORDER BY n.event_time DESC, n.rid DESC LIMIT {q.add(limit)}"
        async with self.pool.acquire() as conn:
            rows = await conn.fetch(sql, *q.params)
        return [dict(r) for r in rows]

    async def fetch_timeline(self, *, entity_id: str | None = None,
                             time_from: int | None = None, time_to: int | None = None,
                             limit: int = 20) -> list[dict]:
        """Last N episodes, returned in chronological (ASC) order."""
        rows = await self.fetch_episodes(entity_id=entity_id, time_from=time_from,
                                         time_to=time_to, limit=limit)
        rows.reverse()
        return rows

    # ------------------------------------------------------------ composite
    async def create_fact(self, *, content: str, node_type: str, confidence: float = 0.9,
                          decay_rate: float | None = None,
                          embedding: Sequence[float] | None = None,
                          session_id: str | None = None, event_time: int | None = None,
                          entity_ids: Sequence[str] = (),
                          source_episode_ids: Sequence[str] = (),
                          metadata: dict | None = None, wait: bool = True) -> str:
        sql, params, nid = self._node_stmt(
            {"type": node_type, "content": content, "confidence": confidence,
             "decay_rate": decay_rate, "session_id": session_id,
             "event_time": event_time, "needs_embedding": embedding is None,
             "metadata": metadata})
        stmts = [(sql, params)]
        if embedding is not None:
            stmts.append(self._vec_stmt(nid, embedding))
        stmts += self._link_stmts(nid, entity_ids)
        stmts += [self._edge_stmt(nid, ep, "derived_from", confidence=confidence)
                  for ep in source_episode_ids]
        async with self.pool.acquire() as conn:
            await self._run_stmts(conn, stmts)
        return nid

    async def supersede_fact(self, old_id, *, node_type: str = "semantic", content,
                             confidence=0.9, embedding=None, source_episode_ids=(),
                             entity_ids=(), wait: bool = True) -> str:
        now = _now()
        stmts = [("UPDATE nodes SET valid_until=$1 "
                  "WHERE id=$2 AND valid_until IS NULL", [now, old_id])]
        sql, params, nid = self._node_stmt(
            {"type": node_type, "content": content, "confidence": confidence,
             "event_time": now, "needs_embedding": embedding is None})
        stmts.append((sql, params))
        stmts.append(self._edge_stmt(nid, old_id, "supersedes", predicate="replaces"))
        stmts += self._link_stmts(nid, entity_ids)
        for ep in source_episode_ids:
            stmts.append(self._edge_stmt(nid, ep, "derived_from", predicate="from"))
        if embedding is not None:
            stmts.append(self._vec_stmt(nid, embedding))
            stmts.append(("UPDATE nodes SET needs_embedding=0 WHERE id=$1", [nid]))
        async with self.pool.acquire() as conn:
            await self._run_stmts(conn, stmts)
        return nid

    async def merge_duplicate_facts(self, keeper_id: str, loser_id: str, *,
                                    wait: bool = True) -> None:
        async with self.pool.acquire() as conn:
            async with conn.transaction():
                await conn.execute("""
                    INSERT INTO edges(id, source_id, target_id, relation_type,
                                      predicate, weight, confidence, valid_from,
                                      valid_until, evidence, created_at)
                    SELECT replace(gen_random_uuid()::text,'-',''), $1, e.target_id,
                           e.relation_type, e.predicate, e.weight, e.confidence,
                           e.valid_from, NULL, e.evidence, e.created_at
                    FROM edges e
                    WHERE e.source_id = $2 AND e.relation_type = 'derived_from'
                      AND e.valid_until IS NULL
                    ON CONFLICT DO NOTHING""", keeper_id, loser_id)
                await conn.execute(
                    "INSERT INTO node_entities(node_id, entity_id) "
                    "SELECT $1, entity_id FROM node_entities WHERE node_id = $2 "
                    "ON CONFLICT DO NOTHING", keeper_id, loser_id)
                await conn.execute(
                    "UPDATE nodes SET valid_until=$1 WHERE id=$2 AND valid_until IS NULL",
                    _now(), loser_id)

    async def record_episode(self, *, content: str, session_id: str, role: str = "user",
                             entity_ids: Sequence[str] = (),
                             event_time: int | None = None, wait: bool = True) -> str:
        sql, params, nid = self._node_stmt(
            {"type": "episodic", "content": content, "session_id": session_id,
             "event_time": event_time if event_time is not None else _now(),
             "confidence": 1.0, "decay_rate": 0.0, "needs_embedding": True,
             "metadata": {"role": role}})
        stmts = [(sql, params)] + self._link_stmts(nid, entity_ids)
        async with self.pool.acquire() as conn:
            await self._run_stmts(conn, stmts)
        return nid

    # ------------------------------------------------------------ sessions/meta
    async def mark_session_consolidated(self, session_id: str, ts: int | None = None, *,
                                        wait: bool = True) -> int | None:
        async with self.pool.acquire() as conn:
            return _count(await conn.execute(
                "INSERT INTO sessions(session_id, consolidated_at) VALUES ($1,$2) "
                "ON CONFLICT (session_id) DO UPDATE SET "
                "consolidated_at = EXCLUDED.consolidated_at",
                session_id, ts or _now()))

    async def session_consolidated_at(self, session_id: str) -> int | None:
        async with self.pool.acquire() as conn:
            return await conn.fetchval(
                "SELECT consolidated_at FROM sessions WHERE session_id=$1", session_id)

    async def meta_get(self, key: str) -> str | None:
        async with self.pool.acquire() as conn:
            return await conn.fetchval("SELECT value FROM meta WHERE key=$1", key)

    async def meta_set(self, key: str, value: str, *, wait: bool = True) -> int | None:
        async with self.pool.acquire() as conn:
            return _count(await conn.execute(
                "INSERT INTO meta(key, value) VALUES ($1,$2) "
                "ON CONFLICT (key) DO UPDATE SET value = EXCLUDED.value", key, value))

    # ------------------------------------------------------------ lifecycle
    async def set_status(self, node_id: str, status: str, *,
                         generator_model: str | None = None,
                         critic_model: str | None = None,
                         nli_score: float | None = None,
                         confidence: float | None = None, wait: bool = True) -> int | None:
        q = _Q()
        sets = [f"status={q.add(status)}"]
        for col, val in (("generator_model", generator_model),
                         ("critic_model", critic_model),
                         ("nli_score", nli_score), ("confidence", confidence)):
            if val is not None:
                sets.append(f"{col}={q.add(val)}")
        sql = f"UPDATE nodes SET {', '.join(sets)} WHERE id={q.add(node_id)}"
        async with self.pool.acquire() as conn:
            return _count(await conn.execute(sql, *q.params))

    async def set_nli_score(self, node_id: str, score: float, *, wait: bool = True) -> int | None:
        async with self.pool.acquire() as conn:
            return _count(await conn.execute(
                "UPDATE nodes SET nli_score=$1 WHERE id=$2", score, node_id))

    async def confirm_node(self, node_id: str, *, wait: bool = True) -> int | None:
        async with self.pool.acquire() as conn:
            return _count(await conn.execute(
                "UPDATE nodes SET confidence=1.0, decay_rate=0.0, last_accessed=$1 "
                "WHERE id=$2 AND valid_until IS NULL", _now(), node_id))

    async def fetch_by_status(self, status: str, *, unscored_only: bool = False,
                              limit: int = 1000) -> list[dict]:
        q = _Q()
        sql = f"SELECT * FROM nodes WHERE status={q.add(status)} AND valid_until IS NULL"
        if unscored_only:
            sql += " AND nli_score IS NULL"
        sql += f" ORDER BY created_at LIMIT {q.add(limit)}"
        async with self.pool.acquire() as conn:
            return [dict(r) for r in await conn.fetch(sql, *q.params)]

    async def filter_canonical(self, ids: Sequence[str]) -> list[str]:
        ids = list(ids)
        if not ids:
            return []
        async with self.pool.acquire() as conn:
            rows = await conn.fetch(
                "SELECT id FROM nodes WHERE id = ANY($1::text[]) "
                "AND (status IS NULL OR status='canonical')", ids)
        return [r["id"] for r in rows]

    # ------------------------------------------------------------ decay
    async def fetch_weak_facts(self, threshold: float, limit: int = 20) -> list[dict]:
        async with self.pool.acquire() as conn:
            rows = await conn.fetch("""
                SELECT id, type, content, eff FROM (
                    SELECT id, type, content,
                           confidence * EXP(-decay_rate *
                               POWER(($1 - COALESCE(last_accessed, created_at))::float8
                                     / $2, $3)) AS eff
                    FROM nodes
                    WHERE type = ANY($4::text[]) AND valid_until IS NULL
                ) s WHERE eff < $5 ORDER BY eff LIMIT $6""",
                _now(), _DAY, settings.decay_exponent, list(FACT_TYPES), threshold, limit)
        return [{"id": r["id"], "type": r["type"], "content": r["content"],
                 "effective_confidence": round(r["eff"], 4)} for r in rows]

    async def expire_weak_nodes(self, threshold: float, now: int) -> int:
        async with self.pool.acquire() as conn:
            return _count(await conn.execute("""
                UPDATE nodes SET valid_until = $1
                WHERE type = ANY($2::text[]) AND valid_until IS NULL
                  AND confidence * EXP(-decay_rate *
                      POWER(($1 - COALESCE(last_accessed, created_at))::float8
                            / $3, $4)) < $5""",
                now, list(FACT_TYPES), _DAY, settings.decay_exponent, threshold))

    async def fetch_decay_candidates(self) -> list[dict]:
        async with self.pool.acquire() as conn:
            rows = await conn.fetch(
                "SELECT id, confidence, decay_rate, created_at, last_accessed "
                "FROM nodes WHERE type = ANY($1::text[]) AND valid_until IS NULL",
                list(FACT_TYPES))
        return [dict(r) for r in rows]

    async def purge_expired_nodes(self, cutoff: int) -> int:
        async with self.pool.acquire() as conn:
            return _count(await conn.execute(
                "DELETE FROM nodes WHERE valid_until IS NOT NULL AND valid_until < $1",
                cutoff))

    async def purge_old_episodes(self, cutoff: int) -> int:
        async with self.pool.acquire() as conn:
            return _count(await conn.execute(
                "DELETE FROM nodes WHERE type='episodic' AND event_time < $1", cutoff))

    async def fetch_idle_sessions(self, cutoff: int) -> list[str]:
        async with self.pool.acquire() as conn:
            rows = await conn.fetch("""
                SELECT n.session_id FROM nodes n
                LEFT JOIN sessions s ON s.session_id = n.session_id
                WHERE n.type='episodic' AND n.session_id IS NOT NULL
                  AND n.valid_until IS NULL
                GROUP BY n.session_id, s.consolidated_at
                HAVING MAX(n.event_time) < $1
                   AND MAX(n.event_time) > COALESCE(s.consolidated_at, 0)""", cutoff)
        return [r["session_id"] for r in rows]

    # ------------------------------------------------------------ housekeeping
    async def stats(self) -> dict:
        async with self.pool.acquire() as conn:
            nodes_by_type = {r["type"]: r["cnt"] for r in await conn.fetch(
                "SELECT type, COUNT(*) AS cnt FROM nodes "
                "WHERE valid_until IS NULL GROUP BY type")}
            edges_by_type = {r["relation_type"]: r["cnt"] for r in await conn.fetch(
                "SELECT relation_type, COUNT(*) AS cnt FROM edges "
                "WHERE valid_until IS NULL GROUP BY relation_type")}
            entities_by_type = {r["type"]: r["cnt"] for r in await conn.fetch(
                "SELECT type, COUNT(*) AS cnt FROM entities GROUP BY type")}
            orphans = await conn.fetchval("""
                SELECT COUNT(*) FROM nodes n
                WHERE n.valid_until IS NULL AND n.type != 'episodic'
                  AND NOT EXISTS (SELECT 1 FROM edges e
                                  WHERE e.source_id = n.id OR e.target_id = n.id)
                  AND NOT EXISTS (SELECT 1 FROM node_entities ne
                                  WHERE ne.node_id = n.id)""")
            pending = await conn.fetchval(
                "SELECT COUNT(*) FROM nodes WHERE needs_embedding=1 AND valid_until IS NULL")
            size = await conn.fetchval("SELECT pg_database_size(current_database())")
        return {"nodes_by_type": nodes_by_type, "edges_by_type": edges_by_type,
                "entities_by_type": entities_by_type, "orphans": orphans,
                "pending_embeddings": pending,
                "db_size_mb": round(size / (1024 * 1024), 2)}

    async def provenance(self, node_id: str) -> tuple[list[dict], list[dict], list[dict]]:
        async with self.pool.acquire() as conn:
            sources = [dict(r) for r in await conn.fetch("""
                SELECT n.* FROM nodes n JOIN edges e ON e.target_id = n.id
                WHERE e.source_id = $1 AND e.relation_type = 'derived_from'
                  AND n.type = 'episodic'
                ORDER BY n.event_time""", node_id)]
            superseded, current, visited = [], node_id, set()
            while current and current not in visited:
                visited.add(current)
                old_id = await conn.fetchval(
                    "SELECT target_id FROM edges WHERE source_id=$1 "
                    "AND relation_type='supersedes' LIMIT 1", current)
                if not old_id:
                    break
                old = await self.get_node(old_id, include_deleted=True)
                if old:
                    superseded.append(old)
                current = old_id
        return sources, superseded, await self.fetch_entities_for_node(node_id)

    async def optimize(self) -> None:
        async with self.pool.acquire() as conn:
            await conn.execute("ANALYZE")

    async def quick_optimize(self) -> None:
        async with self.pool.acquire() as conn:
            await conn.execute("ANALYZE nodes")
