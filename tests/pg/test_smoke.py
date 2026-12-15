# tests/pg/test_smoke.py
"""M2.1 smoke: Postgres pool, migrations, pgvector roundtrip.

Skipped unless MEMORY_TEST_PG_DSN is set and asyncpg/pgvector are installed.
Tests are self-cleaning: a mid-test failure must not poison the next run.
Vector assertions go through SQL, not through the driver's Python type.
"""
import os
import uuid

import pytest

from memory_mcp.config.settings import settings

DSN = os.environ.get("MEMORY_TEST_PG_DSN")

pytestmark = pytest.mark.skipif(
    not DSN, reason="set MEMORY_TEST_PG_DSN to run Postgres tests")


@pytest.fixture
async def pg_db():
    pytest.importorskip("asyncpg")
    pytest.importorskip("pgvector")
    from memory_mcp.adapters.pg.database import PgDatabase

    db = PgDatabase(DSN, embedding_dim=settings.embedding_dim,
                    embedding_model=settings.embedding_model)
    await db.initialize()
    try:
        yield db
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_migrations_applied(pg_db):
    from memory_mcp.adapters.pg.schema import LATEST_VERSION

    assert await pg_db.schema_version() == LATEST_VERSION
    async with pg_db.pool.acquire() as conn:
        for table in ("nodes", "edges", "entities", "node_entities",
                      "sessions", "meta", "node_vectors", "entity_vectors"):
            assert await conn.fetchval("SELECT to_regclass($1)", table) is not None


@pytest.mark.asyncio
async def test_migrations_idempotent(pg_db):
    from memory_mcp.adapters.pg.schema import LATEST_VERSION

    await pg_db._migrate()
    assert await pg_db.schema_version() == LATEST_VERSION


@pytest.mark.asyncio
async def test_vector_roundtrip(pg_db):
    nid = uuid.uuid4().hex
    vec = [0.0] * settings.embedding_dim
    vec[0] = 1.0
    async with pg_db.pool.acquire() as conn:
        try:
            await conn.execute(
                "INSERT INTO nodes(id, type, content, event_time, created_at) "
                "VALUES ($1,'semantic','oat milk latte', 1, 1)", nid)
            await conn.execute(
                "INSERT INTO node_vectors(node_id, embedding) VALUES ($1, $2)",
                nid, vec)

            dims = await conn.fetchval(
                "SELECT vector_dims(embedding) FROM node_vectors WHERE node_id=$1",
                nid)
            assert dims == settings.embedding_dim

            text = await conn.fetchval(
                "SELECT embedding::text FROM node_vectors WHERE node_id=$1", nid)
            assert text.startswith("[1,")

            # L2 distance to itself is zero -> cosine == 1 - d^2/2 == 1
            d = await conn.fetchval(
                "SELECT embedding <-> $1::vector FROM node_vectors "
                "WHERE node_id=$2", vec, nid)
            assert d == pytest.approx(0.0, abs=1e-6)
            assert 1.0 - d * d / 2.0 == pytest.approx(1.0, abs=1e-5)
        finally:
            await conn.execute("DELETE FROM nodes WHERE id=$1", nid)
        # ON DELETE CASCADE removed the vector row too
        assert await conn.fetchval(
            "SELECT count(*) FROM node_vectors WHERE node_id=$1", nid) == 0
