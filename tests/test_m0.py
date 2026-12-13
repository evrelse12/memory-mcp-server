# tests/test_m0.py
"""M0: ports, Principal, scope columns. Single-user behaviour must not change."""

import aiosqlite
import pytest

from memory_mcp.core.database import Database
from memory_mcp.core.principal import LOCAL, Principal
from memory_mcp.mcp_server import server
from memory_mcp.ports import hooks
from memory_mcp.ports.embedder import Embedder
from memory_mcp.services.embedding import EmbeddingService


async def _create_v4_schema(db_file):
    """Full v4 schema (no scope/classification) for migration tests."""
    async with aiosqlite.connect(db_file) as conn:
        await conn.execute("""
            CREATE TABLE nodes (
                rid INTEGER PRIMARY KEY AUTOINCREMENT,
                id TEXT NOT NULL UNIQUE,
                type TEXT NOT NULL,
                content TEXT NOT NULL,
                session_id TEXT,
                event_time INTEGER NOT NULL,
                created_at INTEGER NOT NULL,
                last_accessed INTEGER,
                access_count INTEGER NOT NULL DEFAULT 0,
                confidence REAL NOT NULL DEFAULT 1.0,
                decay_rate REAL NOT NULL DEFAULT 0.1,
                needs_embedding INTEGER NOT NULL DEFAULT 0,
                valid_until INTEGER,
                metadata TEXT NOT NULL DEFAULT '{}',
                status TEXT DEFAULT 'canonical',
                nli_score REAL,
                generator_model TEXT,
                critic_model TEXT
            )
        """)
        await conn.execute("""
            CREATE TABLE edges (
                id TEXT PRIMARY KEY,
                source_id TEXT NOT NULL,
                target_id TEXT NOT NULL,
                relation_type TEXT NOT NULL,
                predicate TEXT,
                weight REAL NOT NULL DEFAULT 1.0,
                confidence REAL NOT NULL DEFAULT 1.0,
                valid_from INTEGER NOT NULL,
                valid_until INTEGER,
                evidence TEXT NOT NULL DEFAULT '[]',
                created_at INTEGER NOT NULL
            )
        """)
        await conn.execute("""
            CREATE TABLE entities (
                id TEXT PRIMARY KEY,
                name_norm TEXT NOT NULL UNIQUE,
                canonical_name TEXT NOT NULL,
                type TEXT NOT NULL,
                aliases TEXT NOT NULL DEFAULT '[]',
                summary TEXT,
                first_seen INTEGER NOT NULL,
                last_updated INTEGER NOT NULL,
                mention_count INTEGER NOT NULL DEFAULT 1,
                attributes TEXT NOT NULL DEFAULT '{}'
            )
        """)
        await conn.execute("""
            CREATE TABLE node_entities (
                node_id TEXT NOT NULL,
                entity_id TEXT NOT NULL,
                PRIMARY KEY (node_id, entity_id)
            )
        """)
        await conn.execute("""
            CREATE TABLE sessions (
                session_id TEXT PRIMARY KEY,
                consolidated_at INTEGER
            )
        """)
        await conn.execute("CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT)")
        await conn.execute("PRAGMA user_version = 4")
        await conn.execute(
            "INSERT INTO nodes (id, type, content, event_time, created_at) "
            "VALUES ('n1', 'semantic', 'Pre-v5 fact', 1700000000, 1700000000)")
        await conn.execute(
            "INSERT INTO entities (id, name_norm, canonical_name, type, "
            "first_seen, last_updated) "
            "VALUES ('e1', 'acme', 'Acme', 'organization', 1700000000, 1700000000)")
        await conn.commit()


async def _version(db) -> int:
    async with db.get_read_connection().execute("PRAGMA user_version") as cur:
        return (await cur.fetchone())[0]


@pytest.mark.asyncio
async def test_new_db_at_v5_with_scope_columns(tmp_path):
    db = Database(tmp_path / "fresh.db")
    await db.initialize()
    assert await _version(db) == 5
    for table in ("nodes", "entities"):
        cols = await db._column_names(table)
        assert {"scope", "classification"} <= set(cols)
    await db.close()


@pytest.mark.asyncio
async def test_migration_v4_to_v5_preserves_data(tmp_path):
    db_file = tmp_path / "v4.db"
    await _create_v4_schema(db_file)

    db = Database(db_file)
    await db.initialize()
    assert await _version(db) == 5

    async with db.get_read_connection().execute(
            "SELECT content, scope, classification FROM nodes WHERE id='n1'") as cur:
        node = await cur.fetchone()
    assert node["content"] == "Pre-v5 fact"
    assert node["scope"] == "local"
    assert node["classification"] == "internal"

    async with db.get_read_connection().execute(
            "SELECT scope, classification FROM entities WHERE id='e1'") as cur:
        ent = await cur.fetchone()
    assert ent["scope"] == "local"
    assert ent["classification"] == "internal"
    await db.close()


def test_principal_defaults_and_scope():
    from dataclasses import FrozenInstanceError

    assert LOCAL.is_local and LOCAL.user_scope == "user:local"
    p = Principal(user_id="u1", groups=frozenset({"dept-ml"}), tenant_id="corp")
    assert p.user_scope == "user:u1"
    assert p.tenant_id == "corp"
    assert "dept-ml" in p.groups and not p.is_local
    with pytest.raises(FrozenInstanceError):
        p.user_id = "u2"

def test_hooks_default_allow_all():
    rows = [{"id": "a"}, {"id": "b"}]
    assert hooks.get_acl().filter_rows(None, rows) == rows
    assert hooks.get_acl().may_write(None, "group:dept-ml", "secret") is True
    assert hooks.get_audit().record(None, "read", node_id="a") is None


def test_hooks_can_be_replaced():
    class DenyAll:
        def filter_rows(self, principal, rows):
            return []

        def may_write(self, principal, scope, classification):
            return False

    class Recording:
        def __init__(self):
            self.events = []

        def record(self, principal, action, **kw):
            self.events.append((action, kw))

    old_acl, old_audit = hooks.get_acl(), hooks.get_audit()
    try:
        rec = Recording()
        hooks.set_acl(DenyAll())
        hooks.set_audit(rec)
        assert hooks.get_acl().filter_rows(None, [{"id": "a"}]) == []
        assert hooks.get_acl().may_write(None, "tenant", "internal") is False
        hooks.get_audit().record(None, "write", scope="group:x")
        assert rec.events == [("write", {"scope": "group:x"})]
    finally:
        hooks.set_acl(old_acl)
        hooks.set_audit(old_audit)
    assert hooks.get_acl().may_write(None, "tenant", "internal") is True


def test_embedding_service_satisfies_port():
    svc = EmbeddingService()
    assert isinstance(svc, Embedder)
    assert svc.dim > 0


@pytest.mark.asyncio
async def test_single_user_behavior_unchanged(fresh_db):
    """Regression: remember/search/turn-context work exactly as before."""
    async with server.lifespan(server.mcp):
        ctx = server.ctx
        ep = await ctx.hot_path.record_message("s1", "I drink oat milk lattes")
        r = await ctx.tools.remember_fact("User drinks oat milk latte",
                                          source_episode_ids=[ep])
        assert r["status"] == "created"
        hits = await ctx.tools.search_memory("oat milk")
        assert any(h["id"] == r["node_id"] for h in hits)
        tc = await ctx.tools.get_turn_context("oat milk")
        assert "<user_memory>" in tc["block"]
        async with ctx.storage.db.get_read_connection().execute(
                "SELECT scope, classification FROM nodes WHERE id=?",
                (r["node_id"],)) as cur:
            row = await cur.fetchone()
        assert row["scope"] == "local"
        assert row["classification"] == "internal"
