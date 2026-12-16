# tests/contract/test_retrieval_contract.py
"""Contract for RetrievalPort. Runs on SQLite now; Postgres joins in M2.3.

Only port methods are used here — no SQL. The same suite must pass unchanged
against any backend that implements RetrievalPort.
"""
import pytest

from memory_mcp.adapters.retrieval_sqlite import SqliteRetrieval
from memory_mcp.config.settings import settings
from memory_mcp.ports.retrieval import NodeFilter


def _vec() -> list[float]:
    """Unit vector: L2-normalized, so identical lookup gives cosine == 1.0."""
    v = [0.0] * settings.embedding_dim
    v[0] = 1.0
    return v


@pytest.fixture
def retrieval(store):
    if type(store).__module__.startswith("memory_mcp.adapters.pg"):
        try:
            from memory_mcp.adapters.pg.retrieval import PgRetrieval
        except ImportError:
            pytest.skip("PgRetrieval not implemented yet (M2.3)")
        return PgRetrieval(store.pool)
    return SqliteRetrieval(store.db)


@pytest.mark.asyncio
async def test_fts_finds_fact_and_excludes_episodes(store, retrieval):
    nid = await store.create_fact(content="User drinks oat milk latte",
                                  node_type="semantic")
    await store.record_episode(content="oat milk mentioned here", session_id="s1")
    ep_id = (await store.fetch_nodes_by_session("s1"))[0]["id"]

    hits = await retrieval.fts_search(["oat"], NodeFilter())
    ids = [i for i, _ in hits]
    assert nid in ids
    assert ep_id not in ids                      # episodes excluded by default

    scores = [s for _, s in hits]
    assert scores == sorted(scores, reverse=True)  # best first

    with_ep = await retrieval.fts_search(
        ["oat"], NodeFilter(types=("semantic", "procedural", "opinion", "episodic")))
    assert ep_id in [i for i, _ in with_ep]


@pytest.mark.asyncio
async def test_fts_empty_tokens_returns_empty(retrieval):
    assert await retrieval.fts_search([], NodeFilter()) == []


@pytest.mark.asyncio
async def test_knn_scores_are_cosine(store, retrieval):
    nid = await store.create_fact(content="Vector fact", node_type="semantic")
    await store.insert_embedding_and_clear_flag(nid, _vec())

    hits = await retrieval.knn_nodes(_vec(), NodeFilter(), k=10)
    assert hits, "expected at least one neighbour"
    top_id, top_score = hits[0]
    assert top_id == nid
    assert top_score == pytest.approx(1.0, abs=1e-5)


@pytest.mark.asyncio
async def test_knn_respects_exclude_id(store, retrieval):
    nid = await store.create_fact(content="Only fact", node_type="semantic")
    await store.insert_embedding_and_clear_flag(nid, _vec())

    hits = await retrieval.knn_nodes(_vec(), NodeFilter(exclude_id=nid), k=10)
    assert nid not in [i for i, _ in hits]


@pytest.mark.asyncio
async def test_graph_neighbors(store, retrieval):
    a = await store.create_fact(content="Seed fact", node_type="semantic")
    b = await store.create_fact(content="Neighbour fact", node_type="semantic")
    await store.insert_edge({"source_id": a, "target_id": b,
                             "relation_type": "derived_from", "weight": 0.7})

    hits = await retrieval.graph_neighbors([a])
    assert [i for i, _ in hits] == [b]
    assert hits[0][1] == pytest.approx(0.7)
    assert await retrieval.graph_neighbors([]) == []


@pytest.mark.asyncio
async def test_node_vector_roundtrip(store, retrieval):
    nid = await store.create_fact(content="Has vector", node_type="semantic")
    assert await retrieval.get_node_vector(nid) is None

    await store.insert_embedding_and_clear_flag(nid, _vec())
    got = await retrieval.get_node_vector(nid)
    assert got is not None
    assert len(got) == settings.embedding_dim
    assert got[0] == pytest.approx(1.0, abs=1e-6)


@pytest.mark.asyncio
async def test_recent_facts_newest_first(store, retrieval):
    old = await store.create_fact(content="Older fact", node_type="semantic")
    new = await store.create_fact(content="Newer fact", node_type="semantic")

    rows = await retrieval.fetch_recent_facts(("semantic",), limit=1)
    assert [r["id"] for r in rows] == [new]
    assert {"id", "content", "type", "decay_rate"} <= set(rows[0])

    both = await retrieval.fetch_recent_facts(("semantic",), limit=10)
    assert [r["id"] for r in both][:2] == [new, old]

    assert await retrieval.fetch_recent_facts(("semantic",), limit=0) == []

@pytest.mark.asyncio
async def test_fts_english_morphology_parity(store, retrieval):
    """Query 'drinks' must find a document containing 'drink'.

    SQLite FTS5 porter stems both sides. Postgres keeps a 'simple' index and
    stems the QUERY with the 'english' config to match. Measured, not assumed.
    """
    nid = await store.create_fact(content="User drink oat milk", node_type="semantic")
    hits = await retrieval.fts_search(["drinks"], NodeFilter())
    assert nid in [i for i, _ in hits]


@pytest.mark.asyncio
async def test_fts_russian_prefix_parity(store, retrieval):
    """The 'english' query config must not mangle Cyrillic tokens."""
    nid = await store.create_fact(content="Пользователь работает в Яндексе",
                                  node_type="semantic")
    hits = await retrieval.fts_search(["работа"], NodeFilter())
    assert nid in [i for i, _ in hits]
