# Configuration

Settings come from `memory_mcp/config/settings.py` (pydantic-settings).
Precedence: **process env > `.env` > defaults**. Env vars use the `MEMORY_` prefix.

Dump the authoritative full schema (names + current values):

```bash
./venv/bin/python -c "from memory_mcp.config.settings import settings; print(settings.model_dump_json(indent=2))"
```

## Storage backend

| Var | Default | Meaning |
|---|---|---|
| `MEMORY_BACKEND` | `sqlite` | `sqlite` or `postgres` |
| `MEMORY_PG_DSN` | — | required when backend is `postgres`; `postgresql://user:pass@host:5432/db` |
| `MEMORY_PG_POOL_MIN` | `1` | asyncpg pool minimum |
| `MEMORY_PG_POOL_MAX` | `10` | asyncpg pool maximum |
| `MEMORY_PG_FTS_LEN_REF` | `50` | Postgres only: reference document length (lexemes) for the bm25-style length penalty |

Postgres requires the **pgvector package** installed by you on the server. The app
runs `CREATE EXTENSION IF NOT EXISTS vector` itself on first start:

```sql
CREATE EXTENSION IF NOT EXISTS vector;
```

Install the driver with `pip install -e ".[postgres]"`. The core stays lean: without
the extra, `MEMORY_BACKEND=sqlite` works unchanged.

Migrations apply automatically on first start. See **POSTGRES.md** for setup,
measured parity and the known ranking differences.

## Data locations & logging

| Var | Default | Meaning |
|---|---|---|
| `MEMORY_DATA_DIR` | `~/memory` | project data root |
| `MEMORY_DB_PATH` | `<data_dir>/db/memory.db` | override SQLite file path |
| `MEMORY_LOG_PATH` | `<data_dir>/logs/memory.log` | override log file path |
| `MEMORY_LOG_LEVEL` | `INFO` | DEBUG/INFO/WARNING/ERROR (case-insensitive) |
| `MEMORY_LOG_TO_FILE` | `false` | also write a rotating log file |

> `MEMORY_DATA_DIR` must be the **project root**, not the `db/` folder — the `db/`
> segment is appended automatically.

## Transport

| Var | Default | Meaning |
|---|---|---|
| `MEMORY_TRANSPORT` | `stdio` | `stdio` (desktop hosts) or `http` (multi-client) |
| `MEMORY_HTTP_HOST` | `127.0.0.1` | HTTP bind address |
| `MEMORY_HTTP_PORT` | `8090` | HTTP port |
| `MEMORY_HTTP_PATH` | `/mcp` | streamable-HTTP endpoint path |
| `MEMORY_HTTP_TOKEN` | — | bearer token; **required** for non-loopback binds |

Details and security notes: **HTTP.md**.

## LLM (chat / consolidation / critic)

| Var | Default | Meaning |
|---|---|---|
| `MEMORY_LLM_API_URL` | `http://127.0.0.1:9931` | OpenAI-compatible base URL |
| `MEMORY_LLM_MODEL` | `gemma-4-E4B-it-qat-UD-Q4_K_XL` | model alias sent in requests |
| `MEMORY_LLM_TIMEOUT` | `60.0` | request timeout, seconds |
| `MEMORY_LLM_MAX_TOKENS` | `2048` | extraction budget |

Reasoning models are supported: empty `content` with text in `reasoning_content`
is handled automatically.

## Embeddings

| Var | Default | Meaning |
|---|---|---|
| `MEMORY_EMBEDDING_BACKEND` | `http` | `http` (external server) or `onnx` (in-process) |
| `MEMORY_EMBEDDING_API_URL` | `http://127.0.0.1:8081` | embedding server base URL |
| `MEMORY_EMBEDDING_API_KEY` | — | optional bearer key for the embedding server |
| `MEMORY_EMBEDDING_MODEL` | `nomic-embed-text-v2-moe-q8_0` | identity string; **must match DB meta** |
| `MEMORY_EMBEDDING_DIM` | `256` | vector dimension; **must match DB meta** |
| `MEMORY_EMBEDDING_TIMEOUT` | `10.0` | request timeout, seconds |
| `MEMORY_EMBEDDING_CONNECT_TIMEOUT` | `3.0` | connect timeout, seconds |
| `MEMORY_EMBEDDING_MAX_CHARS` | `1200` | explicit input clamp; `0` disables |
| `MEMORY_EMBEDDING_QUERY_PREFIX` | `search_query: ` | prefix for queries |
| `MEMORY_EMBEDDING_DOCUMENT_PREFIX` | `search_document: ` | prefix for documents |
| `MEMORY_EMBEDDING_TRUNCATE_MATRYOSHKA` | `true` | truncate vectors to `DIM` before L2-normalising |

Changing model or dim on an existing DB **raises at startup by design** — vectors
from different models are not comparable. Migrate deliberately; do not edit the
var to silence the check.

### Input clamp

`MEMORY_EMBEDDING_MAX_CHARS` cuts over-long input at a word boundary **before**
the request and logs a warning naming the loss. The default `1200` is calibrated
for a 512-token embedder (~3 chars/token for Russian).

Without it, an over-limit request either fails with HTTP 400 — leaving the node
unembedded forever — or is truncated silently by the tokenizer. Both lose data
without a signal.

**Raise this when using a long-context embedder**, otherwise you cap quality
needlessly. Set `0` to disable clamping entirely.

### ONNX backend

| Var | Default | Meaning |
|---|---|---|
| `MEMORY_ONNX_EMBEDDING_MODEL` | `gpahal/bge-m3-onnx-int8` | HF repo; downloaded on first use |
| `MEMORY_ONNX_EMBEDDING_FILE` | `model_quantized.onnx` | filename within that repo |
| `MEMORY_ONNX_MAX_TOKENS` | `512` | tokenizer truncation limit |
| `MEMORY_ONNX_THREADS` | `4` | `intra_op_num_threads` for the ORT session |

Requires `pip install -e ".[onnx]"`. Inference runs off the event loop, so it does
not stall the server. Matryoshka truncation applies to this backend too.

> Similarity thresholds below are **calibrated to the embedding model**. Switching
> models requires re-embedding and re-calibrating them — a paraphrase that scored
> 0.95 with one model may score 0.79 with another, silently breaking dedup.

## Sessions & consolidation

| Var | Default | Meaning |
|---|---|---|
| `MEMORY_SESSION_TIMEOUT_MINUTES` | `30` | idle gap before a session consolidates |
| `MEMORY_CONSOLIDATION_CRON_HOUR` | `3` | nightly maintenance hour |
| `MEMORY_CONSOLIDATION_CRON_MINUTE` | `0` | nightly maintenance minute |
| `MEMORY_CONSOLIDATION_CHUNK_CHARS` | `6000` | episode chunk size per LLM call |
| `MEMORY_MAX_FACTS_PER_LLM_CALL` | `12` | extraction cap per call |
| `MEMORY_CONSOLIDATE_ASSISTANT` | `false` | also extract from assistant turns |
| `MEMORY_MAX_EPISODE_CHARS` | `4000` | maximum stored episode length |
| `MEMORY_EPISODE_RETENTION_DAYS` | `0` | purge raw episodes after N days; `0` = keep |
| `MEMORY_SOFT_DELETE_RETENTION_DAYS` | `30` | audit grace period before hard delete |

> `MEMORY_MAX_EPISODE_CHARS` (4000) exceeds the default embedder's context. Longer
> episodes are clamped for embedding — see the clamp section above.

## Forgetting (Ebbinghaus decay)

| Var | Default | Meaning |
|---|---|---|
| `MEMORY_DEFAULT_DECAY_RATE` | `0.1` | base decay rate |
| `MEMORY_DECAY_THRESHOLD` | `0.05` | effective confidence below which a fact is purged |
| `MEMORY_DECAY_EXPONENT` | `0.8` | curve shape |

## Retrieval

| Var | Default | Meaning |
|---|---|---|
| `MEMORY_RRF_K` | `60` | reciprocal-rank-fusion constant |
| `MEMORY_KNN_K` | `20` | dense neighbours requested |
| `MEMORY_VEC_OVERFETCH` | `8` | KNN overfetch multiplier (`k = KNN_K × this`) |
| `MEMORY_RRF_WEIGHT_FTS` | `1.0` | lexical channel weight |
| `MEMORY_RRF_WEIGHT_VEC` | `1.0` | dense channel weight |
| `MEMORY_RRF_WEIGHT_GRAPH` | `1.0` | graph channel weight |
| `MEMORY_MAX_SEARCH_LIMIT` | `50` | hard cap on returned results |

## Dedup, conflicts, entities

| Var | Default | Meaning |
|---|---|---|
| `MEMORY_DEDUP_SIMILARITY_THRESHOLD` | `0.92` | above this a new fact is a duplicate |
| `MEMORY_DEDUP_KNN_K` | `512` | candidate overfetch for dedup |
| `MEMORY_DEDUP_SWEEP_LIMIT` | `200` | nightly retro-dedup batch; `0` = off |
| `MEMORY_CONFLICT_BAND_MIN` | `0.80` | lower bound of the contradiction band |
| `MEMORY_ENTITY_MATCH_THRESHOLD` | `0.90` | entity alias match threshold |
| `MEMORY_ENTITY_KNN_K` | `5` | entity candidates per lookup |

## Reflection (NLI + critic + regulator)

| Var | Default | Meaning |
|---|---|---|
| `MEMORY_NLI_MODEL_DIR` | `<data_dir>/models/nli` | NLI ONNX cache directory |
| `MEMORY_NLI_MODEL_REPO` | `MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli` | HF repo; downloaded on first use |
| `MEMORY_NLI_MODEL_FILE` | `onnx/model.onnx` | preferred filename; falls back to other exports |
| `MEMORY_NLI_TOP_K` | `3` | source episodes used as grounding |
| `MEMORY_NLI_REJECT_THRESHOLD` | `-0.5` | auto-reject below this score |
| `MEMORY_NLI_PROMOTE_THRESHOLD` | `0.6` | auto-promote above this (if enabled) |
| `MEMORY_NLI_AUTO_PROMOTE` | `false` | allow NLI-only promotion |
| `MEMORY_HYPOTHESIS_TTL_DAYS` | `7` | archive unresolved hypotheses after N days |

The NLI model loads lazily and is unloaded after the nightly run. Without the
`onnx` extra, Reflection runs critic-only.

## FastMCP runtime (host-side, `FASTMCP_` prefix)

These are **FastMCP's own** settings, not ours. Non-boolean fields are `Literal`:
a wrong value kills the server at import (the host shows "0 tools").

| Var | Valid | Recommended |
|---|---|---|
| `FASTMCP_CHECK_FOR_UPDATES` | stable/prerelease/off | `off` |
| `FASTMCP_TELEMETRY_MODE` | native/propagation_only/off | `off` |
| `FASTMCP_SHOW_SERVER_BANNER` | bool | `false` |
| `FASTMCP_LOG_LEVEL` | DEBUG..CRITICAL | `WARNING` |

Check allowed values before setting:

```bash
./venv/bin/python -c "from fastmcp import settings; print(type(settings.model_fields['telemetry_mode'].annotation))"
```

## Keeping this file in sync

```bash
./venv/bin/python - <<'PY'
import pathlib
from memory_mcp.config.settings import Settings
doc = pathlib.Path("docs/CONFIGURATION.md").read_text()
missing = [n for n in Settings.model_fields if f"MEMORY_{n.upper()}" not in doc]
print(f"{len(Settings.model_fields)} fields, {len(missing)} undocumented")
for n in missing:
    print("  MEMORY_" + n.upper())
PY
```

Expected output: `67 fields, 0 undocumented`.
