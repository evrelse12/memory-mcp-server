# Contributing

Thanks for helping make local memory better!

## Setup

```bash
git clone https://github.com/evrelse12/memory-mcp-server.git
cd memory-mcp-server
python3 -m venv venv
./venv/bin/pip install -e ".[dev]"
./venv/bin/pre-commit install
```

Working on the Postgres adapter? Add the extra: `pip install -e ".[dev,postgres]"`.
Working on embeddings/NLI? `.[dev,onnx]`.

## Before you push

```bash
./venv/bin/ruff check . --fix                  # lint + autofix
env -u MEMORY_TEST_PG_DSN ./venv/bin/pytest -q # lean path: Postgres tests must SKIP
```

The lean run matters: it proves the core still works without `asyncpg` installed.
If you have Postgres with pgvector available, also run:

```bash
MEMORY_TEST_PG_DSN="postgresql://memory:memory@127.0.0.1:5432/memory" \
  ./venv/bin/pytest -q
```

CI runs Ubuntu + Windows on Python 3.10–3.14 (lean), plus a separate Ubuntu job
with a `pgvector/pgvector:pg19` service that runs the Postgres-gated tests. macOS
is excluded: python.org builds lack `enable_load_extension`, so `sqlite-vec`
cannot load.

## Working on storage or retrieval

Higher layers speak **ports only**. Services, agents and tools must not emit
backend-specific SQL — put it in an adapter (`core/storage.py`,
`adapters/retrieval_sqlite.py`, `adapters/pg/`).

Any new storage capability needs:

1. a named port method, not a raw-SQL escape hatch;
2. an implementation in **both** adapters;
3. a test in `tests/contract/` — that suite runs unchanged against both backends.

If a behaviour legitimately differs (approximate KNN, different ranking), document
it in POSTGRES.md with a measurement rather than hiding it.

## Benchmarking rules

- Use a **dedicated** database whose name contains `bench`. The harness TRUNCATEs
  between items and refuses to run otherwise.
- Check `pending_embeddings` before comparing recall. Nodes without vectors mean
  an incomplete dense channel, and the comparison is meaningless.
- `--retrieval-only` runs produce **no accuracy**. Never mix them with judged runs.
- Don't claim wins from unmatched samples: same items, same judged set, baseline
  in both arms.
- Tuning a threshold or ranking knob on a handful of items is overfitting. Evaluate
  candidates on the whole sample and report the aggregate.

## Style

- Async-first, type hints, small focused functions.
- CPU-bound work (ONNX inference) must run off the event loop.
- Conventional commits: `feat:`, `fix:`, `docs:`, `refactor:`, `test:`, `chore:`.
- Never commit secrets or model weights (`models/`, `*.onnx`, `*.gguf` are gitignored).
- Keep logs minimal; user-facing behaviour changes need a test.
- Fail loudly rather than losing data silently.

## Proposing a change / new phase

1. Open an issue describing the problem and the proposed design **before** coding.
2. Agree on the design, then implement in small staged steps.
3. Each step ships with tests; run the suite after every step.
4. Prefer full-file listings or precise anchored edits over vague diffs.
5. Benchmark-affecting changes must include a before/after run (see
   [BENCHMARKS.md](BENCHMARKS.md)); don't claim wins from unmatched samples.

## Reporting bugs

Include: OS + Python version, `MEMORY_BACKEND`, the command, and the real stderr
(`./venv/bin/python main.py < /dev/null` for MCP spawn issues). For Postgres, add
the server version and whether `CREATE EXTENSION vector` succeeded.
