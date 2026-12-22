# Changelog

## v0.10.0 — Postgres backend

### Added
- **PostgreSQL + pgvector backend**, selected by `MEMORY_BACKEND`. Same ports,
  same contract suite; SQLite remains the default and needs no extra packages.
  `pip install -e ".[postgres]"` (asyncpg + pgvector), pool sizing via
  `MEMORY_PG_POOL_MIN/MAX`, automatic migrations, embedding identity pinned in
  `meta` with fail-fast on mismatch.
- **Ports & adapters**: `memory_mcp/ports/` (embedder, retrieval, hooks);
  SQLite and Postgres adapters behind them. Services, agents and tools no longer
  emit backend-specific SQL.
- **Benchmark harness**: `--retrieval-only` (deterministic, LLM-free A/B),
  `--only <ids>`, `--autopsy` (per-channel evidence ranks), per-backend isolation
  with a `bench`-name guard, explicit vector backfill, working `--fts-only`
  ablation with the ONNX backend.
- **CI Postgres job** against `pgvector/pgvector:pg19`; the main matrix stays lean
  and proves the core works without asyncpg.
- **Container image**: slim multi-stage Dockerfile (non-root uid 10001, `/data`
  and `/models` volumes), `docker-compose.yml`, multi-arch publish workflow
  (amd64 + arm64) pushing to GHCR and Docker Hub. See DOCKER.md.
- **Docs**: POSTGRES.md; CONFIGURATION.md covers all 67 settings and carries a
  self-check script; BENCHMARKS.md records the parity, ablation, ranking and
  HNSW measurements.

### Fixed
- **Silent embedding data loss.** Over-limit input either failed with HTTP 400 —
  leaving the node unembedded forever — or was truncated silently by the ONNX
  tokenizer. Input is now clamped at a word boundary before dispatch, with a
  warning naming the loss (`MEMORY_EMBEDDING_MAX_CHARS`, default 1200, `0` = off).
- **ONNX inference blocked the event loop** for the whole inference (measured
  348 ms stall). Moved to `asyncio.to_thread`; stall now ~5 ms. Session threads
  and tokenizer limit are configurable (`MEMORY_ONNX_THREADS`,
  `MEMORY_ONNX_MAX_TOKENS`).
- **Postgres lexical ranking**: `ts_rank` (term frequency) instead of
  `ts_rank_cd` (cover density), which was the wrong analogue for bm25 and produced
  zero-score ties whose order varied between plans. Added a bm25-style saturating
  length penalty (`MEMORY_PG_FTS_LEN_REF`, default 50).
- **HNSW recall**: `ef_search` raised to `k` per statement; the pgvector default
  of 40 lost ~4% of neighbours at k=512, silently degrading dedup.
- **HTTP without a token no longer refuses to start.** The default bind stays
  loopback; an explicit non-loopback bind without a token is allowed and logs a
  loud `INSECURE` warning instead of raising.
- **Packaging**: version had drifted from the tagged release; `postgres` extra
  added; test-only `uvicorn` and `pre-commit` declared in `dev`.

### Measured
- Retrieval parity, LongMemEval_S 30 stratified items, full haystack,
  retrieval-only, identical embedder: recall@8 **1.00 both backends**;
  p50/p95 23.6/38.4 ms (SQLite) vs 25.2/38.9 ms (Postgres).
- Lexical-only ablation: 1.00 SQLite vs 0.967 Postgres (one question of thirty).
- HNSW recall at k=512: 0.959 at `ef_search=40`, 0.996 at `ef_search=k`.
- Test-suite: 135 passed with Postgres; 108 passed + 27 skipped without.

### Notes
- Ranking is **not identical** across backends and dense search on Postgres is
  approximate — documented differences, not defects.
- The parity run used 512-token inputs on both sides: it validates backend
  parity, **not** long-episode handling.
- Similarity thresholds remain calibrated to the default embedder. Switching
  models requires re-embedding **and** re-calibration.
- SQLite schema is `v5` (`scope` / `classification`, inert in single-user
  mode); the Postgres schema mirrors the same columns.
- macOS still excluded from CI (python.org builds lack `enable_load_extension`).

## v0.9.0 — Single-user baseline (internal)

Refactoring release: the storage port is closed and raw SQL is confined to the
storage layer. No user-visible behaviour change. This is the foundation the
Postgres backend in v0.10.0 builds on.

### Changed
- Services, agents and tools speak the storage port instead of issuing raw SQL.
- Backend-specific SQL confined behind named storage methods.

### Notes
- Single-user by design: SQLite with a single-writer queue.

## v0.8.0 — Verified memory

### Added
- **Turn protocol:** `get_turn_context`, `get_active_directives`, `constraint=true`,
  structured conflict responses (`requires_user_clarification`), reference system
  prompt + MCP prompt `memory_protocol`.
- **MCP Resources:** user/profile, user/constraints, user/preferences,
  episodes/recent, entities/{id}, session/{id}/summary (priority/audience hints).
- **HTTP transport** with bearer auth (StaticTokenVerifier), loopback guard,
  multi-client sessions.
- **Consolidation → Reflection:** hypotheses quarantined; multilingual NLI shadow
  scoring grounded on source episodes; pure-code regulator (NLI gate, TTL archival,
  confidence calibration); adversarial LLM critic requiring cited evidence;
  `critic_approval_rate` observability.
- **Schema v4** with in-place live migration (`status`, `nli_score`,
  `generator_model`, `critic_model`); fail-fast only on newer DBs.
- **Benchmark harness** (LongMemEval / LoCoMo): inspect, stratify, evidence-preserving
  trimming, memory vs no-memory control, FTS-only ablation, latency percentiles.
- **Pluggable embedding backend** (`http` default, experimental `onnx` bge-m3).
- **Docs overhaul:** README as showcase; INSTALL / CONFIGURATION / ARCHITECTURE /
  CONSOLIDATION_REFLECTION / BENCHMARKS / TROUBLESHOOTING / CONTRIBUTING.

### Fixed
- Reasoning-model empty `content` fallback to `reasoning_content` (completed runs only).
- Consolidation conflict arbitration (regex verdict, adequate token budget).
- FastMCP `Literal` env pitfalls (`check_for_updates=off`, telemetry off by default).
- mcp-config `MEMORY_DATA_DIR` nesting and embedding-identity mismatch guidance.
- Test isolation: no background catch-up maintenance / network NLI downloads in tests.
- Bench honesty: answer token budget, embedding metadata reflects active backend.

### Notes
- Benchmarks use a local judge (internal comparison only). Embedding A/B
  (nomic vs bge-m3) inconclusive at n=20 → nomic remains default.
- macOS excluded from CI (python.org builds lack `enable_load_extension`).
