# PostgreSQL backend

Storage and retrieval run on either SQLite (default) or PostgreSQL + pgvector,
selected by `MEMORY_BACKEND`. Both adapters implement the same ports, and the
same contract suite runs unchanged against both.

## When to choose which

| | SQLite (default) | Postgres |
|---|---|---|
| Deployment | one portable file, nothing to run | external server you operate |
| Writers | single-writer queue serialises mutations | MVCC, concurrent writers |
| Dense search | `sqlite-vec`, exact scan | pgvector HNSW, approximate |
| Lexical search | FTS5 bm25 | `ts_rank` + length penalty |
| Extra dependency | none | `pip install -e ".[postgres]"` |

Choose SQLite for a personal, single-host memory. Choose Postgres when several
clients write concurrently, when the memory must live on a shared host, or when
you already operate Postgres.

## Prerequisites

**You install PostgreSQL and pgvector yourself.** This project does not ship or
start a database server.

```sql
CREATE DATABASE memory;
\c memory
CREATE EXTENSION IF NOT EXISTS vector;
```

Verified in CI against `pgvector/pgvector:pg19`. The server needs the pgvector
**package** available; the app runs `CREATE EXTENSION IF NOT EXISTS vector` itself
on first start, so the SQL above is optional.

## Install and configure

```bash
pip install -e ".[postgres]"
```

| Var | Default | Meaning |
|---|---|---|
| `MEMORY_BACKEND` | `sqlite` | set to `postgres` |
| `MEMORY_PG_DSN` | — | required; `postgresql://user:pass@host:5432/db` |
| `MEMORY_PG_POOL_MIN` | `1` | asyncpg pool minimum |
| `MEMORY_PG_POOL_MAX` | `10` | asyncpg pool maximum |
| `MEMORY_PG_FTS_LEN_REF` | `50` | reference document length (lexemes) for the length penalty |

```bash
MEMORY_BACKEND=postgres \
MEMORY_PG_DSN="postgresql://memory:memory@127.0.0.1:5432/memory" \
  ./venv/bin/memory-mcp
```

Without the `postgres` extra the core is unchanged: `asyncpg` is imported lazily,
so `MEMORY_BACKEND=sqlite` needs no extra packages.

## First start

Migrations apply automatically (Postgres schema `v1`; SQLite is on `v5` — the
numbers are independent per backend). Vector dimension and embedding model are
pinned in `meta`; a mismatch **fails fast** rather than mixing incompatible
vectors.

Expected log lines:

```
Postgres initialized (schema v1)
storage backend: postgres
```

## Verify

```bash
# extension and tables
psql "$MEMORY_PG_DSN" -c "\dx vector" -c "\dt"

# full suite against Postgres (27 Postgres-gated tests)
MEMORY_TEST_PG_DSN="postgresql://memory:memory@127.0.0.1:5432/memory" \
  ./venv/bin/pytest -q
```

Without `MEMORY_TEST_PG_DSN` those tests skip and the suite still passes — that
is the lean path CI checks on every push.

> The benchmark harness refuses to run against a database whose name does not
> contain `bench`: it TRUNCATEs between items. Create a dedicated database for
> benchmarking, never point it at live data.

## Measured parity

LongMemEval_S, 30 stratified items, **full haystack**, retrieval-only, identical
embedder on both backends (bge-m3 ONNX, dim 256):

| | SQLite | Postgres |
|---|---|---|
| recall@8 (session-level) | 1.00 | 1.00 |
| retrieval ms p50 | 23.6 | 25.2 |
| retrieval ms p95 | 38.4 | 38.9 |

## Known differences (by design, not defects)

**Ranking is not identical.** SQLite uses FTS5 bm25. Postgres uses `ts_rank`
(term frequency) with a bm25-style *saturating* length penalty
`1 - b + b·len/ref`, `b = 0.75`, `ref = MEMORY_PG_FTS_LEN_REF`. Top-k membership
matched on the measured set; the ordering does not.

`ts_rank_cd` (cover density) was tried first and rejected: it is the wrong
analogue for bm25 and produced mass zero-score ties whose order varied between
query plans.

**Lexical-only ablation diverges slightly.** With the dense channel disabled:
SQLite 1.00, Postgres 0.967 — one question of thirty. `ts_rank` lacks bm25's TF
saturation and IDF; no length-normalisation setting closes the gap. In the hybrid
configuration the dense channel compensates.

**Dense search is approximate.** Measured on 2000 random vectors, dim 256,
k = 512: HNSW recall 0.959 at the default `ef_search = 40`, 0.996 at
`ef_search = k`. `sqlite-vec` is exact. The adapter raises `ef_search` to `k` per
statement (`SET LOCAL`, scoped to the transaction) because dedup asks for the
real top-k. Full recall parity is not achievable by design.

## Operational notes

- **No write queue.** Postgres uses MVCC, so the single-writer `WriteQueue` is
  not created; `AppContext.queue` is `None` and shutdown skips its flush.
- **Pool sizing.** `MEMORY_PG_POOL_MAX` bounds concurrent connections. Raise it
  for many concurrent clients, keeping the server's `max_connections` in mind.
- **Vector index.** HNSW is built by the migration; `ef_search` is set per query,
  not per session, so it never leaks to other pooled clients.

## Scope of the measurement

- Session-level recall is coarse: hitting the evidence session does not guarantee
  the evidence turn was retrieved.
- Retrieval-only: no LLM answer/judge, so **no end-to-end accuracy claim**.
- 30 of ~500 items; one-question differences are within sample noise.
- Both backends ran with 512-token inputs. The result validates backend parity,
  **not** long-episode handling — see the input clamp in CONFIGURATION.md.

## Troubleshooting

- `MEMORY_BACKEND=postgres requires MEMORY_PG_DSN` — set the DSN.
- `relation "nodes" does not exist` on a fresh database — migrations run inside
  server startup; a tool that truncates before startup must tolerate it.
- Dimension or model mismatch at startup — deliberate fail-fast. Migrate
  deliberately; do not edit the var to silence it.
- See TROUBLESHOOTING.md for embedding-identity and connection issues.
