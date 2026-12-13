# tests/test_m1_0a.py
"""M1.0a: named Storage operations that will replace raw SQL in higher layers."""
import time

import pytest

from memory_mcp.mcp_server import server


@pytest.mark.asyncio
async def test_set_status_and_filter_canonical(fresh_db):
    async with server.lifespan(server.mcp):
        s = server.ctx.storage
        a = await s.create_fact(content="Alpha fact", node_type="semantic")
        b = await s.create_fact(content="Beta fact", node_type="semantic")
        await s.set_status(b, "hypothesis", critic_model="test-model")

        hyps = await s.fetch_by_status("hypothesis")
        assert [h["id"] for h in hyps] == [b]
        assert hyps[0]["critic_model"] == "test-model"

        keep = await s.filter_canonical([a, b])
        assert keep == [a]


@pytest.mark.asyncio
async def test_set_nli_score_and_unscored_filter(fresh_db):
    async with server.lifespan(server.mcp):
        s = server.ctx.storage
        a = await s.create_fact(content="Scored fact", node_type="semantic")
        b = await s.create_fact(content="Unscored fact", node_type="semantic")
        for nid in (a, b):
            await s.set_status(nid, "hypothesis")
        await s.set_nli_score(a, 0.75)

        unscored = await s.fetch_by_status("hypothesis", unscored_only=True)
        assert [u["id"] for u in unscored] == [b]
        scored = await s.fetch_by_status("hypothesis")
        assert {x["id"] for x in scored} == {a, b}


@pytest.mark.asyncio
async def test_confirm_node_pins(fresh_db):
    async with server.lifespan(server.mcp):
        s = server.ctx.storage
        nid = await s.create_fact(content="Pin me", node_type="opinion", confidence=0.4)
        await s.confirm_node(nid)
        row = await s.get_node(nid)
        assert row["confidence"] == 1.0
        assert row["decay_rate"] == 0.0
        assert row["last_accessed"] is not None


@pytest.mark.asyncio
async def test_fetch_weak_facts(fresh_db):
    async with server.lifespan(server.mcp):
        s = server.ctx.storage
        strong = await s.create_fact(content="Strong fact", node_type="semantic", confidence=0.95)
        weak = await s.create_fact(content="Weak fact", node_type="semantic", confidence=0.05)
        rows = await s.fetch_weak_facts(0.3, limit=10)
        ids = {r["id"] for r in rows}
        assert weak in ids and strong not in ids
        assert all(r["effective_confidence"] < 0.3 for r in rows)


@pytest.mark.asyncio
async def test_fetch_idle_sessions(fresh_db):
    async with server.lifespan(server.mcp):
        s = server.ctx.storage
        now = int(time.time())
        await s.insert_node(
            {"type": "episodic", "content": "old turn",
             "session_id": "idle-s", "event_time": now - 7200}
        )
        await s.insert_node(
            {"type": "episodic", "content": "fresh turn",
             "session_id": "busy-s", "event_time": now}
        )
        idle = await s.fetch_idle_sessions(now - 60)
        assert "idle-s" in idle and "busy-s" not in idle

        await s.mark_session_consolidated("idle-s", now)
        assert "idle-s" not in await s.fetch_idle_sessions(now - 60)


@pytest.mark.asyncio
async def test_top_entities_and_summary(fresh_db):
    async with server.lifespan(server.mcp):
        s = server.ctx.storage
        for _ in range(3):
            eid = await s.upsert_entity(name_norm="acme", canonical="Acme")
        top = await s.fetch_top_entities(min_mentions=3)
        assert any(e["id"] == eid for e in top)

        await s.update_entity_summary(eid, "Acme is a client.", {"summary_mentions": 3})
        row = await s.get_entity(eid)
        assert row["summary"] == "Acme is a client."
        assert "summary_mentions" in row["attributes"]


@pytest.mark.asyncio
async def test_optimize_runs(fresh_db):
    async with server.lifespan(server.mcp):
        await server.ctx.storage.optimize()
