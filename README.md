<div align="center">

# 🧠 memory-mcp-server

**Persistent, verified long-term memory for local LLMs — one portable file, or your own Postgres.**

Fully offline · No cloud · No external vector DB required · No telemetry

Quick start ·
How it works ·
Benchmarks ·
Comparison ·
Docs ·
Roadmap

</div>

---

## Why this exists

Local LLMs forget everything between sessions. Bolting on a vector database gives
you *search*, not *memory*: no forgetting, no provenance, no guard against
confident-but-wrong inferences.

**memory-mcp-server** is a memory layer that behaves like memory: it consolidates
experience, forgets what stops mattering, traces every fact to its source, and
quarantines unverified LLM inferences until an adversarial critic proves them
against the original dialogue. By default it all lives in one portable `.db` file
on your machine — and the same engine runs on Postgres when you need concurrent
writers or a shared host.

## ✨ Highlights

- 🗃 **Two storage backends** — SQLite (WAL) + `sqlite-vec` by default, nothing to
  deploy; PostgreSQL + pgvector when you need it. Same ports, same contract suite.
- 🔍 **Hybrid retrieval** — FTS5 / `ts_rank` (RU/EN) + dense KNN + RRF + graph & entity channels.
- 📉 **Forgetting as a feature** — Ebbinghaus decay, reinforcement on use, nightly purge.
- 🛡 **Verified memory** — Consolidation → Reflection: NLI gate + adversarial LLM critic;
  hypotheses never reach answers until proven.
- 🧾 **Provenance** — `derived_from` source episodes and `supersedes` correction chains;
  `explain_fact` shows the full trail.
- 📌 **Directives & conflicts** — hard constraints always in context; contradictions
  trigger a user question, never a silent overwrite.
- 🔌 **Two transports** — stdio for desktop hosts, HTTP + bearer for multi-client.
- 🏠 **Local-first** — FastMCP telemetry & update checks disabled by default.

## 🚀 Quick start

```bash
git clone https://github.com/evrelse12/memory-mcp-server.git
cd memory-mcp-server
python3 -m venv venv && ./venv/bin/pip install -e .
```

Point it at an embedding server and a chat server (llama.cpp `llama-server` works):

```bash
# embeddings (CPU is fine)
llama-server -m nomic-embed-text-v2-moe-q8_0.gguf --embedding --pooling mean --port 8081
# chat
llama-server -m <chat-model>.gguf -a <alias> --jinja --port 9931
```

Run as an MCP server (stdio) or wire it into your host:

```json
{ "mcpServers": { "memory": {
  "command": "/path/to/venv/bin/python3",
  "args": ["/path/to/main.py"],
  "env": {
    "MEMORY_DATA_DIR": "/path/to/project",
    "MEMORY_LLM_API_URL": "http://localhost:9931",
    "MEMORY_EMBEDDING_API_URL": "http://localhost:8081",
    "FASTMCP_CHECK_FOR_UPDATES": "off",
    "FASTMCP_TELEMETRY_MODE": "off"
  }
}}}
```

Prefer Postgres? Install pgvector yourself, then:

```bash
./venv/bin/pip install -e ".[postgres]"
MEMORY_BACKEND=postgres MEMORY_PG_DSN="postgresql://user:pass@host:5432/memory" \
  ./venv/bin/memory-mcp
```

Full installation, systemd units, HTTP mode and Postgres setup:
**docs/INSTALL.md**, **docs/HTTP.md**, **docs/POSTGRES.md**.

## 🧠 How it works

**Per turn** — record, recall, answer, store:

```mermaid
flowchart LR
  U[User turn] --> R[record_message]
  R --> C[get_turn_context]
  C --> A[Answer]
  A --> S[remember_fact / correct_fact]
  S --> DB[(SQLite or Postgres)]
```

**Nightly** — Consolidation → Reflection:

```mermaid
flowchart LR
  E[Raw episodes] --> CO[Consolidate<br/>LLM hypotheses]
  CO --> N[NLI shadow<br/>grounding score]
  N --> G[Regulate<br/>gate + TTL archive]
  G --> CR[Critic<br/>approve / reject]
  CR --> DB[(canonical facts)]
```

A fact stated by the user is canonical immediately. A fact *inferred* by the LLM is a
hypothesis: hidden from answers, screened by a multilingual NLI model against its
source episodes, then judged by a critic that must cite evidence. Details:
**docs/CONSOLIDATION_REFLECTION.md**.

## 📊 Benchmarks

**Answer accuracy** — LongMemEval_S, 20 stratified items, local judge:

| Metric | Result |
|---|---|
| **Memory** answer accuracy | **0.53** |
| **No-memory** control accuracy | **0.20** |
| Retrieval recall@8 (session-level) | **1.00** |

Same 20 questions, same judge: memory more than doubles the no-memory control.

**Backend parity** — LongMemEval_S, 30 stratified items, full haystack,
retrieval-only, identical embedder on both backends:

| | SQLite | Postgres |
|---|---|---|
| recall@8 (session-level) | **1.00** | **1.00** |
| retrieval ms p50 / p95 | 23.6 / 38.4 | 25.2 / 38.9 |

**CI test-suite:** 135 passed with Postgres; 108 passed + 27 skipped without it
(Ubuntu + Windows, plus a Postgres service job).

Ranking is *not* identical between backends, and dense search on Postgres is
approximate — both are documented, measured differences, not defects. Full tables,
per-kind breakdown and caveats: **docs/BENCHMARKS.md**, **docs/POSTGRES.md**.

## 🆚 Comparison

| | memory-mcp | mem0 | Zep | Letta (MemGPT) | plain RAG |
|---|:---:|:---:|:---:|:---:|:---:|
| One portable file (SQLite mode) | ✅ | ❌ | ❌ | ❌ | ❌ |
| Fully offline | ✅ | optional | ❌ | optional | depends |
| Forgetting / decay | ✅ | partial | temporal | agent | ❌ |
| Hypothesis verification | ✅ | ❌ | ❌ | ❌ | ❌ |
| Provenance chain | ✅ | partial | ✅ | partial | ❌ |
| Hard directives | ✅ | ❌ | ❌ | ❌ | ❌ |

## ⚙️ Configuration

Everything is env-driven (`MEMORY_*`), with sane defaults:

```bash
MEMORY_DATA_DIR=/path/to/project
MEMORY_LLM_API_URL=http://localhost:9931
MEMORY_EMBEDDING_API_URL=http://localhost:8081
MEMORY_TRANSPORT=stdio          # or http (+ MEMORY_HTTP_TOKEN)
MEMORY_BACKEND=sqlite           # or postgres (+ MEMORY_PG_DSN)
```

All 67 settings, fail-fast rules and FastMCP runtime flags:
**docs/CONFIGURATION.md**.

## 📚 Documentation

| | |
|---|---|
| 📦 Installation | servers, systemd, host wiring |
| ⚙️ Configuration | every env var, fail-fast rules |
| 🐘 Postgres | setup, migrations, measured parity, known differences |
| 🏗 Architecture | ports & adapters, schemas, hybrid search |
| 🛡 Consolidation & Reflection | the verification pipeline |
| 🔌 HTTP transport | bearer auth, multi-client |
| 📝 System prompt | reference per-turn protocol |
| 📊 Benchmarks | protocol, results, caveats |
| 🧯 Troubleshooting | "0 tools", empty content, macOS |
| 🐳 Docker | image, volumes, compose, security |

## 🗺 Roadmap

- [x] Hybrid retrieval + Ebbinghaus forgetting
- [x] Directives, conflicts, provenance
- [x] HTTP transport + bearer auth
- [x] Consolidation → Reflection (NLI gate + adversarial critic)
- [x] Benchmark harness (LongMemEval / LoCoMo)
- [x] **Postgres backend + measured retrieval parity (v0.10.0)**
- [x] Container image (slim, multi-arch) with env-driven configuration
- [ ] Long-context embedder (requires re-embedding + threshold recalibration)
- [ ] Contextual chunking: chunk-level vectors for long episodes
- [ ] Turn-level evidence metrics + date-aware retrieval

## 🤝 Contributing

Issues and PRs welcome. Run `./venv/bin/pytest -q` and `./venv/bin/ruff check .`
before submitting. See docs/CONTRIBUTING.md.

## 📄 License

MIT © evrelse12

<div align="center">
<sub>Built for local-first, privacy-respecting AI. One file, real memory.</sub>
</div>
