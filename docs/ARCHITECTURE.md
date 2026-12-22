# Architecture

## Ports & adapters

Higher layers speak only ports; backends are adapters behind them.

- `memory_mcp/ports/` — `embedder`, `retrieval`, `hooks` interfaces.
- `memory_mcp/core/storage.py` — SQLite store (the default adapter).
- `memory_mcp/adapters/retrieval_sqlite.py` — SQLite retrieval.
- `memory_mcp/adapters/pg/` — `database`, `schema`, `store`, `retrieval`.

Services, agents and tools never emit backend-specific SQL. The same contract
suite (`tests/contract/`) runs against both adapters unchanged.

## Storage

**SQLite (default)** — one file, WAL mode. Two connections: a dedicated writer
owned by a single-writer `WriteQueue` (serialises all mutations) and a read-only
connection for queries. `sqlite-vec` loaded into both; `vec0` virtual tables for
exact KNN. FTS5 external-content table joined on `nodes.rid` (stable autoincrement
PK), triggers keep it in sync on insert/delete/content-update only.

**Postgres** — MVCC, so **no write queue**: `AppContext.queue` is `None` and
shutdown skips its flush. pgvector HNSW for approximate KNN; `tsvector` + GIN for
lexical search. Connection pool via asyncpg (`MEMORY_PG_POOL_MIN/MAX`).

## Schemas

Version numbers are **independent per backend**: SQLite is on `v5`
(`PRAGMA user_version`), Postgres on `v1` (`meta`). Older DBs migrate in place at
startup; newer DBs fail fast.

- `nodes`: episodic / semantic / procedural / opinion. Decay fields
  (`confidence`, `decay_rate`, `last_accessed`, `access_count`), lifecycle
  (`valid_until` soft-delete), Reflection (`status`, `nli_score`,
  `generator_model`, `critic_model`), multi-user scope (`scope`,
  `classification` — inert in single-user mode).
- `edges`: temporal / causal / entity / derived_from / supersedes, with weight,
  confidence and validity window. Unique (source,target,relation) dedupes edges.
- `entities` + `node_entities`: canonical names, aliases, mention counts,
  plus the same `scope` / `classification` pair.
- `sessions`: consolidation watermark per session.
- `meta`: embedding identity + maintenance timestamp. A model/dim mismatch
  raises at startup by design.
- vectors: `vec_nodes` (SQLite) / `node_vectors` (Postgres). SQLite `vec0` does not
  cascade, so triggers are installed explicitly; Postgres uses foreign keys.

## Retrieval (hybrid)

Query → parallel channels → **Reciprocal Rank Fusion**:

1. lexical — FTS5 bm25 (porter + unicode61) or `ts_rank` with a bm25-style
   saturating length penalty,
2. dense KNN — exact (`sqlite-vec`) or approximate (HNSW, `ef_search` raised to
   `k` per statement),
3. graph expansion over edges,
4. entity-channel boost via the in-memory entity index.

Results carry effective confidence (decay applied) so stale facts rank lower.
Ranking is **not identical** across backends; see POSTGRES.md for measurements.

## Memory lifecycle

- **Write path**: `record_message` stores the raw episode; `remember_fact` dedups
  against existing vectors (skip / conflict / insert) and links provenance.
- **Embedding input**: clamped at a word boundary before dispatch, with a warning
  naming the loss (`MEMORY_EMBEDDING_MAX_CHARS`). Over-limit input otherwise either
  fails with HTTP 400 — leaving the node unembedded forever — or is truncated
  silently by the tokenizer.
- **Decay**: Ebbinghaus `confidence * exp(-rate * idle^exponent)`; access reinforces;
  nightly job soft-deletes below threshold. Pinned facts (`decay_rate=0`) never decay.
- **Directives**: pinned constraints/preferences are always injected into context;
  conflicts return `requires_user_clarification` instead of overwriting.

## MCP surface

- Tools (14): record_message, get_turn_context, get_active_directives,
  search_memory, remember_fact, correct_fact, confirm_fact, forget_fact,
  get_entity_info, get_timeline, memory_stats, explain_fact, weak_facts,
  run_maintenance.
- Resources (6, application-driven hints): user/profile, user/constraints,
  user/preferences, episodes/recent, entities/{id}, session/{id}/summary.
- Prompt: `memory_protocol` (EN/RU) — see SYSTEM_PROMPT.md.

## Nightly pipeline

See CONSOLIDATION_REFLECTION.md.
