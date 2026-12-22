# Installation

## Requirements

- Python 3.10–3.14 with a SQLite build that allows `enable_load_extension`.
  **macOS note:** python.org builds disable extension loading, so `sqlite-vec`
  cannot load; use a Homebrew/conda Python or run on Linux/Windows.
- An OpenAI-compatible **embedding** server and **chat** server (llama.cpp
  `llama-server` works well). Both can run on CPU.
- Optional: PostgreSQL + pgvector, installed by you (see below).

## Install

```bash
git clone https://github.com/evrelse12/memory-mcp-server.git
cd memory-mcp-server
python3 -m venv venv
./venv/bin/pip install -e .
```

Extras: `.[dev]` tests/lint/pre-commit · `.[postgres]` asyncpg + pgvector ·
`.[onnx]` in-process embeddings and NLI. Combine: `.[dev,postgres]`.

Nothing needs manual compilation: `sqlite-vec`, `asyncpg` and `onnxruntime` ship
binary wheels for linux/amd64, linux/arm64 and Windows. ONNX models download
automatically on first use.

## Embedding server (example: nomic, CPU)

```bash
llama-server -m nomic-embed-text-v2-moe-q8_0.gguf \
  --embedding --pooling mean -ngl 0 --host 127.0.0.1 --port 8081
```

Match `MEMORY_EMBEDDING_MODEL` / `MEMORY_EMBEDDING_DIM` to this model (see
CONFIGURATION.md). A systemd unit example:

```ini
[Unit]
Description=nomic embeddings
After=network.target
[Service]
User=blake
Environment=GGML_VULKAN=0 GGML_SYCL=0 GGML_CUDA=0
ExecStart=/home/blake/llama/bin/llama-server -m /home/blake/models/nomic-embed-text-v2-moe-q8_0.gguf \
  -c 512 -b 512 -ub 512 -ngl 0 --host 127.0.0.1 --port 8081 --embedding --pooling mean
Restart=always
[Install]
WantedBy=multi-user.target
```

> **512 is this model's context limit**, not a misconfiguration — raising `-c`
> does not lift it. `MEMORY_EMBEDDING_MAX_CHARS` (default 1200) is calibrated for
> it. With a long-context embedder, raise both `-c/-b/-ub` and that clamp,
> otherwise you cap quality needlessly.

## Chat server (example)

```bash
llama-server -m <chat-model>.gguf -a <alias> --jinja --host 127.0.0.1 --port 9931
```

Reasoning models are supported: empty `content` with text in `reasoning_content`
is handled automatically.

## Optional: PostgreSQL backend

Install PostgreSQL and the pgvector **package** yourself — this project does not
ship a database server. The extension itself is created automatically on first
start; the SQL below is optional.

```sql
CREATE DATABASE memory;
\c memory
CREATE EXTENSION IF NOT EXISTS vector;
```

```bash
./venv/bin/pip install -e ".[postgres]"
MEMORY_BACKEND=postgres \
MEMORY_PG_DSN="postgresql://memory:memory@127.0.0.1:5432/memory" \
  ./venv/bin/memory-mcp
```

Migrations apply on first start. Setup details, measured parity and known
differences: **POSTGRES.md**.

## Run as MCP server

stdio (default):

```bash
./venv/bin/memory-mcp
```

HTTP + bearer: see HTTP.md.

## Wire into a host (llama.cpp example)

`mcp-config.json`:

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

Full env reference: CONFIGURATION.md.

## Verify

```bash
./venv/bin/pytest -q                    # offline test-suite
./venv/bin/python main.py < /dev/null   # should start and log the storage backend
```

With Postgres available:

```bash
MEMORY_TEST_PG_DSN="postgresql://memory:memory@127.0.0.1:5432/memory" \
  ./venv/bin/pytest -q
```

If a host reports "0 tools", see TROUBLESHOOTING.md.
