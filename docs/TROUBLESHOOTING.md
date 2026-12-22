# Troubleshooting

## Host reports "0 tools"

The client hides the child's stderr. Reproduce the spawn and read the real error:

```bash
./venv/bin/python main.py < /dev/null
```

Common causes:

- **Bad `FASTMCP_*` value.** Non-boolean FastMCP fields are `Literal`; e.g.
  `FASTMCP_CHECK_FOR_UPDATES=false` is invalid (use `off`) and kills the process at
  import. Check annotations before setting (see CONFIGURATION.md).
- **Embedding identity mismatch.** `embedding_model`/`embedding_dim` in DB meta differ
  from config → deliberate fail-fast. Align config to the DB, or migrate; don't silence.
- **`MEMORY_DATA_DIR` pointed at `db/`.** The `db/` segment is appended automatically,
  so you'd open/create `db/db/memory.db`. Point it at the project root.

## Postgres

- **`MEMORY_BACKEND=postgres requires MEMORY_PG_DSN`** — set the DSN.
- **`extension "vector" is not available`** — pgvector is not installed on the
  server. Install the package; the app creates the extension itself on next start.
- **`relation "nodes" does not exist`** — migrations run inside server startup.
  A tool that connects before startup (e.g. a cleanup script) must tolerate an
  empty schema.
- **Dimension/model mismatch at startup** — deliberate fail-fast; vectors from
  different models are not comparable. Migrate deliberately.
- **Postgres tests all skipped** — `MEMORY_TEST_PG_DSN` is not set. Without it the
  suite still passes on the lean path.

## Embeddings

- **HTTP 400 `input … is too large to process`** — the input exceeds the
  embedder's context. `MEMORY_EMBEDDING_MAX_CHARS` clamps input before dispatch;
  if you raised it above the model's capacity, lower it again.
- **`embedding input truncated … the tail is not represented`** — expected warning,
  not an error. The vector covers the head only. Raise the embedder's context (and
  the clamp) if full coverage matters.
- **`pending_embeddings > 0` in `memory_stats` or a bench report** — those nodes
  have no vector, so the dense channel is incomplete. Recall numbers from such a
  run are not comparable. Deferred embeddings are filled by the nightly backfill,
  not by waiting on in-flight tasks.
- **Dedup stopped firing after an embedder change** — the cosine thresholds are
  calibrated per model. Re-calibrate `dedup_similarity_threshold`,
  `conflict_band_min`, `entity_match_threshold`; do not carry them over.

## Retrieval quality on Postgres

Dense search is approximate (HNSW). The adapter raises `hnsw.ef_search` to `k`
per statement; if you query pgvector directly with the default 40, expect ~4% of
neighbours to be wrong at k=512. Lexical ranking also differs from SQLite bm25 —
see POSTGRES.md and BENCHMARKS.md for measurements.

## LLM returns empty content

Reasoning models may put short answers in `reasoning_content` with empty `content`.
The client falls back to the reasoning channel only when generation completed
(`finish_reason != length`). If answers are empty with `finish_reason=length`, raise
the token budget (bench uses 512 for answers).

## Tests: "Event loop is closed" warnings

The threaded-uvicorn HTTP test emits benign aiosqlite thread warnings on teardown.
The test passes; safe to ignore.

## macOS: sqlite-vec won't load

python.org builds disable `enable_load_extension`. Use Homebrew/conda Python or run
on Linux/Windows (CI covers ubuntu + windows, plus a Postgres service job).

## Downloaded models in git

NLI/ONNX weights land under `models/` and the HF cache. `.gitignore` excludes
`models/`, `*.onnx`, `*.gguf`, etc. If already staged:

```bash
git rm -r --cached --ignore-unmatch models
```
