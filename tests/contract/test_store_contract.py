# tests/contract/test_store_contract.py
"""Behavioural contract every storage backend must satisfy. Port methods only."""
import time

import pytest

from memory_mcp.config.settings import settings


def _vec() -> list[float]:
    return [0.1] * settings.embedding_dim


@pytest.mark.asyncio
async def test_episode_roundtrip(store):
    nid = await store.record_episode(content="hello there", session_id="s1")
    rows = await store.fetch_nodes_by_session("s1")
    assert [r["id"] for r in rows] == [nid]
    assert rows[0]["type"] == "episodic"
    assert await store.last_episode_id("s1") == nid


@pytest.mark.asyncio
async def test_fact_provenance(store):
    ep = await store.record_episode(content="I moved to Berlin", session_id="s1")
    nid = await store.create_fact(
        content="User lives in Berlin", node_type="semantic",
        source_episode_ids=[ep], embedding=_vec())
    sources, superseded, _ = await store.provenance(nid)
    assert [s["id"] for s in sources] == [ep]
    assert superseded == []


@pytest.mark.asyncio
async def test_supersede_chain(store):
    old = await store.create_fact(content="User lives in Moscow", node_type="semantic")
    new = await store.supersede_fact(old, content="User lives in Berlin",
                                     node_type="semantic")
    assert await store.get_node(old) is None                      # soft-deleted
    assert (await store.get_node(new))["content"] == "User lives in Berlin"
    _, superseded, _ = await store.provenance(new)
    assert [s["id"] for s in superseded] == [old]


@pytest.mark.asyncio
async def test_status_lifecycle(store):
    a = await store.create_fact(content="Canonical fact", node_type="semantic")
    b = await store.create_fact(content="Guessed fact", node_type="semantic")
    await store.set_status(b, "hypothesis", generator_model="m1")
    assert [h["id"] for h in await store.fetch_by_status("hypothesis")] == [b]
    assert await store.filter_canonical([a, b]) == [a]

    await store.set_nli_score(b, 0.9)
    assert await store.fetch_by_status("hypothesis", unscored_only=True) == []
    await store.set_status(b, "canonical", critic_model="m2", confidence=0.8)
    assert set(await store.filter_canonical([a, b])) == {a, b}


@pytest.mark.asyncio
async def test_confirm_pins(store):
    nid = await store.create_fact(content="Pin me", node_type="opinion", confidence=0.4)
    await store.confirm_node(nid)
    row = await store.get_node(nid)
    assert row["confidence"] == 1.0 and row["decay_rate"] == 0.0


@pytest.mark.asyncio
async def test_entities_and_links(store):
    e1 = await store.upsert_entity(name_norm="acme", canonical="Acme", etype="organization")
    e2 = await store.upsert_entity(name_norm="acme", canonical="Acme")
    assert e1 == e2                                               # idempotent by norm
    await store.merge_alias(e1, "ACME Corp")
    assert "ACME Corp" in (await store.get_entity(e1))["aliases"]

    nid = await store.create_fact(content="Acme is a client", node_type="semantic",
                                  entity_ids=[e1])
    assert [n["id"] for n in await store.fetch_nodes_for_entity(e1)] == [nid]
    assert (await store.fetch_entities_for_node(nid))[0]["id"] == e1
    assert (await store.get_entity_by_norm("acme"))["id"] == e1


@pytest.mark.asyncio
async def test_directives_and_profile(store):
    await store.create_fact(content="Always answer in Russian", node_type="opinion",
                            decay_rate=0.0, metadata={"kind": "constraint"})
    await store.create_fact(content="User is a backend engineer", node_type="semantic",
                            decay_rate=0.0)
    await store.create_fact(content="Transient chatter", node_type="semantic")
    kinds = [d["kind"] for d in await store.fetch_directives()]
    assert kinds[0] == "constraint"                               # constraints first
    assert len(await store.fetch_profile()) == 1


@pytest.mark.asyncio
async def test_session_watermark(store):
    assert await store.session_consolidated_at("sX") is None
    now = int(time.time())
    await store.mark_session_consolidated("sX", now)
    assert await store.session_consolidated_at("sX") == now


@pytest.mark.asyncio
async def test_delete_semantics(store):
    a = await store.create_fact(content="Soft gone", node_type="semantic")
    b = await store.create_fact(content="Hard gone", node_type="semantic")
    await store.soft_delete_nodes([a])
    assert await store.get_node(a) is None
    assert await store.get_node(a, include_deleted=True) is not None
    await store.hard_delete_nodes([b])
    assert await store.get_node(b, include_deleted=True) is None


@pytest.mark.asyncio
async def test_embedding_flag_lifecycle(store):
    nid = await store.create_fact(content="Needs a vector", node_type="semantic")
    assert nid in await store.nodes_without_vectors(100)
    await store.insert_embedding_and_clear_flag(nid, _vec())
    assert nid not in await store.nodes_without_vectors(100)


@pytest.mark.asyncio
async def test_decay_and_purge(store):
    weak = await store.create_fact(content="Fading", node_type="semantic", confidence=0.01)
    strong = await store.create_fact(content="Solid", node_type="semantic", confidence=1.0)
    now = int(time.time())
    if store.has_math_functions:
        assert await store.expire_weak_nodes(0.3, now) >= 1
    else:
        rows = await store.fetch_decay_candidates()
        assert any(r["id"] == weak for r in rows)
        await store.soft_delete_nodes([weak], ts=now)
    assert await store.get_node(weak) is None
    assert await store.get_node(strong) is not None
    assert await store.purge_expired_nodes(now + 1) >= 1


@pytest.mark.asyncio
async def test_timeline_and_stats(store):
    now = int(time.time())
    for i in range(3):
        await store.record_episode(content=f"turn {i}", session_id="sT",
                                   event_time=now + i)
    tl = await store.fetch_timeline(limit=10)
    assert [t["content"] for t in tl] == ["turn 0", "turn 1", "turn 2"]  # ASC

    st = await store.stats()
    assert {"nodes_by_type", "edges_by_type", "entities_by_type",
            "orphans", "pending_embeddings"} <= set(st)


@pytest.mark.asyncio
async def test_meta_roundtrip(store):
    assert await store.meta_get("k") is None
    await store.meta_set("k", "v1")
    await store.meta_set("k", "v2")
    assert await store.meta_get("k") == "v2"


@pytest.mark.asyncio
async def test_backdate_session(store):
    await store.record_episode(content="a", session_id="s-bd")
    await store.record_episode(content="b", session_id="s-bd")
    await store.record_episode(content="other", session_id="s-other")

    await store.backdate_session("s-bd", 1000)

    rows = await store.fetch_nodes_by_session("s-bd")
    assert {r["event_time"] for r in rows} == {1000}
    assert {r["created_at"] for r in rows} == {1000}
    other = await store.fetch_nodes_by_session("s-other")
    assert other[0]["event_time"] != 1000
