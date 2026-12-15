# tests/contract/conftest.py
"""Backend-parametrized fixture. The same contract suite runs on every backend.

Postgres activates when MEMORY_TEST_PG_DSN is set and PgStore exists; until
then it skips instead of failing, so the suite stays green mid-milestone.
Each test gets a clean slate — a failure must not poison the next run.
"""
import os

import pytest

from memory_mcp.config.settings import settings
from memory_mcp.core.database import Database
from memory_mcp.core.storage import Storage
from memory_mcp.core.write_queue import WriteQueue

_PG_KEEP_META = ("embedding_dim", "embedding_model")


@pytest.fixture(params=["sqlite", "postgres"])
async def store(request, tmp_path):
    if request.param == "sqlite":
        db = Database(tmp_path / "contract.db")
        await db.initialize()
        queue = WriteQueue(db.take_write_connection())
        await queue.start()
        s = Storage(db, queue)
        await s.ensure_vec_triggers()
        try:
            yield s
        finally:
            await queue.stop(timeout=3)
            await db.close()
        return

    dsn = os.environ.get("MEMORY_TEST_PG_DSN")
    if not dsn:
        pytest.skip("set MEMORY_TEST_PG_DSN to run Postgres contract tests")
    pytest.importorskip("asyncpg")
    pytest.importorskip("pgvector")
    try:
        from memory_mcp.adapters.pg.store import PgStore
    except ImportError:
        pytest.skip("PgStore not implemented yet (M2.2)")
    from memory_mcp.adapters.pg.database import PgDatabase

    db = PgDatabase(dsn, embedding_dim=settings.embedding_dim,
                    embedding_model=settings.embedding_model)
    await db.initialize()

    async def _clean():
        async with db.pool.acquire() as conn:
            await conn.execute(
                "TRUNCATE nodes, edges, entities, node_entities, sessions, "
                "node_vectors, entity_vectors CASCADE")
            await conn.execute(
                "DELETE FROM meta WHERE key <> ALL($1::text[])", list(_PG_KEEP_META))

    await _clean()
    try:
        yield PgStore(db)
    finally:
        await _clean()
        await db.close()
