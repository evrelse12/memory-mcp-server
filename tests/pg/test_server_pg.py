# tests/pg/test_server_pg.py
"""M2.4: the whole server runs on Postgres, not just the adapters.

Skipped unless MEMORY_TEST_PG_DSN is set. Cleans the schema before and after,
so a failure cannot poison the next run.
"""
import os

import pytest

from memory_mcp.config.settings import settings
from memory_mcp.mcp_server import server

DSN = os.environ.get("MEMORY_TEST_PG_DSN")

pytestmark = pytest.mark.skipif(
    not DSN, reason="set MEMORY_TEST_PG_DSN to run Postgres server tests")

_KEEP_META = ("embedding_dim", "embedding_model")


async def _clean():
    import asyncpg

    conn = await asyncpg.connect(DSN)
    try:
        await conn.execute(
            "TRUNCATE nodes, edges, entities, node_entities, sessions, "
            "node_vectors, entity_vectors CASCADE")
        await conn.execute(
            "DELETE FROM meta WHERE key <> ALL($1::text[])", list(_KEEP_META))
    finally:
        await conn.close()


@pytest.fixture
async def pg_ctx(monkeypatch):
    pytest.importorskip("asyncpg")
    pytest.importorskip("pgvector")
    monkeypatch.setattr(settings, "backend", "postgres")
    monkeypatch.setattr(settings, "pg_dsn", DSN)
    await _clean()
    try:
        async with server.lifespan(server.mcp):
            yield server.ctx
    finally:
        await _clean()


@pytest.mark.asyncio
async def test_server_records_and_searches_on_postgres(pg_ctx):
    ctx = pg_ctx
    assert ctx.queue is None                      # no WriteQueue on Postgres

    ep = await ctx.hot_path.record_message("s-pg", "I drink oat milk lattes")
    assert ep

    r = await ctx.tools.remember_fact("User drinks oat milk latte",
                                      source_episode_ids=[ep])
    nid = r.get("node_id")
    assert nid, f"remember_fact returned no node_id: {r}"

    hits = await ctx.search.search("oat milk", limit=5)
    assert any("oat milk" in h["content"] for h in hits)

    sources, _, _ = await ctx.storage.provenance(nid)
    assert [s["id"] for s in sources] == [ep]

    stats = await ctx.storage.stats()
    assert {"nodes_by_type", "edges_by_type", "orphans"} <= set(stats)
