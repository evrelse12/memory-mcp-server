# memory_mcp/adapters/pg/database.py
"""Postgres connection pool + migration runner (asyncpg + pgvector).

No WriteQueue here: it exists only because SQLite is single-writer. Postgres
handles concurrent writers with MVCC, so adapters use plain transactions.
"""
from __future__ import annotations

import logging
import time

import asyncpg
from pgvector.asyncpg import register_vector

from memory_mcp.adapters.pg.schema import LATEST_VERSION, MIGRATIONS

logger = logging.getLogger(__name__)

# arbitrary but stable key so two processes cannot migrate concurrently
_MIGRATE_LOCK = 7_412_901


class PgDatabase:
    def __init__(self, dsn: str, *, embedding_dim: int, embedding_model: str = "",
                 min_size: int = 1, max_size: int = 10):
        self._dsn = dsn
        self._dim = embedding_dim
        self._model = embedding_model
        self._min = min_size
        self._max = max_size
        self._pool: asyncpg.Pool | None = None

    @property
    def pool(self) -> asyncpg.Pool:
        assert self._pool is not None, "PgDatabase not initialized"
        return self._pool

    async def initialize(self) -> None:
        async def _init(conn: asyncpg.Connection) -> None:
            await register_vector(conn)

        await self._ensure_extensions()
        self._pool = await asyncpg.create_pool(
            self._dsn, min_size=self._min, max_size=self._max, init=_init)
        await self._migrate()
        await self._check_embedding_meta()
        logger.info("Postgres initialized (schema v%d)", LATEST_VERSION)

    async def _ensure_extensions(self) -> None:
        conn = await asyncpg.connect(self._dsn)
        try:
            await conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
        finally:
            await conn.close()

    async def _migrate(self) -> None:
        async with self.pool.acquire() as conn:
            await conn.execute("SELECT pg_advisory_lock($1)", _MIGRATE_LOCK)
            try:
                await conn.execute("""
                    CREATE TABLE IF NOT EXISTS schema_migrations (
                        version INTEGER PRIMARY KEY,
                        applied_at BIGINT NOT NULL
                    )""")
                rows = await conn.fetch("SELECT version FROM schema_migrations")
                applied = {r["version"] for r in rows}
                for version, sql in MIGRATIONS:
                    if version in applied:
                        continue
                    # str.replace, not str.format: DDL has literal '{}' defaults
                    rendered = sql.replace("__DIM__", str(self._dim))
                    async with conn.transaction():
                        await conn.execute(rendered)
                        await conn.execute(
                            "INSERT INTO schema_migrations(version, applied_at) "
                            "VALUES ($1, $2)", version, int(time.time()))
                    logger.info("Postgres migration v%d applied", version)
            finally:
                await conn.execute("SELECT pg_advisory_unlock($1)", _MIGRATE_LOCK)

    async def _check_embedding_meta(self) -> None:
        """Fail fast when vector dimension/model changed since creation."""
        async with self.pool.acquire() as conn:
            rows = await conn.fetch(
                "SELECT key, value FROM meta "
                "WHERE key IN ('embedding_dim','embedding_model')")
            stored = {r["key"]: r["value"] for r in rows}
            dim = stored.get("embedding_dim")
            if dim is not None and int(dim) != self._dim:
                raise RuntimeError(
                    f"embedding_dim mismatch: DB has {dim}, config wants {self._dim}")
            model = stored.get("embedding_model")
            if model and self._model and model != self._model:
                raise RuntimeError(
                    f"embedding_model mismatch: DB has {model!r}, "
                    f"config wants {self._model!r}")
            await conn.execute(
                "INSERT INTO meta(key, value) VALUES ($1,$2) "
                "ON CONFLICT (key) DO UPDATE SET value = EXCLUDED.value",
                "embedding_dim", str(self._dim))
            await conn.execute(
                "INSERT INTO meta(key, value) VALUES ($1,$2) "
                "ON CONFLICT (key) DO UPDATE SET value = EXCLUDED.value",
                "embedding_model", self._model)

    async def schema_version(self) -> int:
        async with self.pool.acquire() as conn:
            return await conn.fetchval(
                "SELECT COALESCE(MAX(version), 0) FROM schema_migrations")

    async def close(self) -> None:
        if self._pool is not None:
            await self._pool.close()
            self._pool = None
