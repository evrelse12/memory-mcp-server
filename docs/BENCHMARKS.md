# Benchmarks

Internal evaluation on LongMemEval / LoCoMo via `bench/`. **Not run in CI** (needs
live LLM + embeddings + a dataset file).

## Data

- LongMemEval: HF `xiaowu0162/longmemeval` (start with `_s`).
- LoCoMo: `github.com/snap-research/locomo`.

Download manually; pass with `--data`. Datasets are gitignored.

## Always inspect first

```bash
./venv/bin/python -m bench.cli --data <file>.json --inspect
```

Prints record count, keys, detected format, date/session-id samples, QA categories.

## Run

```bash
# answer accuracy: 20 stratified items + no-memory control
./venv/bin/python -m bench.cli --data <file>.json --limit 20 --stratify --baseline \
    --out bench/results/main20

# retrieval-only A/B between backends (no LLM needed, deterministic)
./venv/bin/python -m bench.cli --data <file>.json --limit 30 --stratify \
    --retrieval-only --out bench/results/ab-sqlite
MEMORY_BACKEND=postgres MEMORY_PG_DSN="postgresql://…/memory_bench" \
  ./venv/bin/python -m bench.cli --data <file>.json --limit 30 --stratify \
    --retrieval-only --out bench/results/ab-pg

# lexical-only ablation (isolates morphology/ranking from the dense channel)
... --retrieval-only --fts-only --out bench/results/fts-pg

# debug a single item: channel-level evidence ranks
... --only 6d550036,gpt4_f49edff3 --retrieval-only --autopsy
```

Output: `bench/results/<run>/{results.json,report.md}` (gitignored).

| Flag | Purpose |
|---|---|
| `--retrieval-only` | skip answer + judge; `recall` is LLM-independent |
| `--only <ids>` | run specific items (accepts `iid` or `iid/qid`) |
| `--autopsy` | print evidence rank per channel and after fusion |
| `--fts-only` | disable embeddings (forces the HTTP backend to a dead port) |

### Per-backend isolation and safety

SQLite gets a throwaway file per item. Postgres has no such thing, so the harness
TRUNCATEs between items — and **refuses to run unless the database name contains
`bench`**. Create a dedicated database; never point it at live data.

Vectors are backfilled explicitly after ingest. Deferred embeddings are flagged
for the nightly job, not queued as tasks, so `drain()` does not cover them: a run
with `pending_embeddings > 0` has an incomplete dense channel and its recall is
not comparable. The harness prints a warning in that case.

## Metrics

accuracy (LLM-as-judge, abstention handled separately), session-level recall@k,
retrieval latency p50/p95, judge_errors / pending_embeddings / unparsed_dates.

## Caveats (read before quoting)

- Judge is the **local** model, not the official GPT-4o protocol → internal
  comparison only, not comparable to published scores.
- Session-level recall is coarse (hitting the evidence session ≠ the evidence turn).
- `--max-sessions/--max-turns` truncate haystacks → inflated accuracy; smoke only.
- Reasoning models need a sufficient answer token budget or `content` stays empty.
- Retrieval-only runs produce **no accuracy** — do not mix them with judged runs.

## Results

### 1. Memory vs no-memory (LongMemEval_S, 20 stratified, nomic/http, local judge)

| arm | judged | accuracy | recall@8 |
|---|---|---|---|
| memory | 19/20 | **0.53** | 1.00 |
| no-memory | 20/20 | **0.20** | — |

Per-kind (memory): abstention 1.00 · information-extraction 0.75 ·
knowledge-updates 0.67 · multi-session 0.25 · temporal 0.00.
The no-memory control scores 0 on every non-abstention kind.

### 2. Backend parity (LongMemEval_S, 30 stratified, FULL haystack, retrieval-only)

Identical embedder on both backends (bge-m3 ONNX, dim 256), `pending_embeddings = 0`.

| | SQLite | Postgres |
|---|---|---|
| recall@8 (session-level) | **1.00** (30/30) | **1.00** (30/30) |
| retrieval ms p50 | 23.62 | 25.17 |
| retrieval ms p95 | 38.43 | 38.94 |

Both backends ran with 512-token inputs (the ONNX tokenizer limit and nomic's
context cap coincide). This validates **backend parity, not long-episode handling**.

### 3. Lexical-only ablation (same 30 items, dense channel disabled)

| | SQLite | Postgres |
|---|---|---|
| recall@8 | 1.00 | 0.9667 (29/30) |

One question of thirty. In the hybrid configuration the dense channel compensates.

### 4. Ranking function investigation (Postgres)

Evidence rank within the lexical channel; SQLite bm25 ranked the evidence **0**
for every item below. `top_k = 8`, so rank ≥ 8 is a miss.

| item | `ts_rank` norm=0 | norm=1 | norm=2 |
|---|---|---|---|
| 6d550036 | 0 | 0 | 5 |
| gpt4_f49edff3 | 5 | 5 | 1 |
| 118b2229 | 17 | 14 | 2 |
| bc8a6e93_abs | 39 | 18 | 4 |
| 29f2956b_abs | 4 | 6 | 15 |

No single flag hits all five. `ts_rank_cd` (cover density) was rejected outright:
it is the wrong analogue for bm25 (which is TF-IDF) and produced mass zero-score
ties whose order **varied between query plans** — the same item ranked 8 and 10
in two runs over identical data.

Aggregate recall@8 over the same 30 items:

| variant | recall |
|---|---|
| `ts_rank` norm=0 | 0.9333 |
| `ts_rank` norm=2 | 0.9667 |
| saturating penalty, ref=200 | 0.9333 |
| saturating penalty, ref=100 | 0.9333 |
| **saturating penalty, ref=50** | **0.9667** |
| SQLite bm25 | 1.00 |

Shipped: `ts_rank` with `1 - b + b·len/ref`, `b = 0.75`,
`ref = MEMORY_PG_FTS_LEN_REF` (default 50). Chosen over `norm=2` at equal recall
because it **bounds** the short-document boost: a 2-lexeme episode gets ~3.6×
instead of ~50×. The residual gap is TF saturation and IDF, which no length knob
compensates.

### 5. Dense recall: HNSW is approximate

2000 random vectors, dim 256, k = 512, HNSW index confirmed in the query plan:

| `hnsw.ef_search` | rows returned | recall vs exact |
|---|---|---|
| 40 (pgvector default) | 512 | 0.959 |
| 100 | 512 | 0.984 |
| 512 | 512 | 0.996 |

Row count is **not** affected by `ef_search` — which neighbours come back is.
`sqlite-vec` scans exactly. The adapter sets `ef_search = k` per statement
(`SET LOCAL`) because dedup asks for `k = 512`; at the default 40 roughly 4% of
neighbours are wrong, which silently degrades dedup.

### 6. Embedding backend measurements

| | nomic via HTTP | bge-m3 ONNX in-process |
|---|---|---|
| short query, p50 | 31.1 ms | **15.4 ms** |
| long doc (~2160 chars), `max_tokens=512` | fails (HTTP 400) | 344–416 ms |
| same, `max_tokens=1024` | — | 1188 ms |
| same, `max_tokens=2048` | — | 3862 ms |
| resident memory | **230 MB** (separate service) | 1139 MB (in-process) |
| event-loop stall during inference | none | 348 ms → **5 ms** after `to_thread` |

Session tuning (`intra_op_num_threads`, `enable_cpu_mem_arena=False`) did **not**
reduce ONNX RSS. Long-context cost grows superlinearly (attention on CPU).

**Matryoshka correction.** An earlier note here claimed bge-m3 "is not
Matryoshka". Measured on 5 texts / 10 pairs: truncating 1024 → 256 **preserved the
top-5 pair order exactly**; absolute cosines dropped 0.015–0.05. The sample is
tiny, so this is an indication, not proof — but the blanket claim was wrong.

### 7. Embedding A/B (preliminary, INCONCLUSIVE)

| run | backend | judged | accuracy | recall@8 |
|---|---|---|---|---|
| main20 | http/nomic | 19/20 | 0.53 | 1.00 |
| bge20 | onnx/bge-m3 | 15/20 | 0.73 | 1.00 |

**Do not read this as "bge-m3 wins".** The judged subsets differ (15 vs 19) and
per-kind counts differ, so the accuracies are not comparable. Temporal reasoning
is 0.00 in both. At n=20 with a local judge this A/B is under-powered.

**Decision: keep nomic (http) as default.** Not because of Matryoshka (see above),
but because a swap costs a full re-embedding plus re-calibration of the cosine
thresholds, and in-process ONNX measured ~5× the resident memory. A swap requires
a matched, larger A/B: same items, same judged set, baseline in both arms.

## Known weaknesses / next steps

- **Temporal reasoning is 0.00** even with perfect session recall: session-level
  recall does not guarantee the evidence *turn* is in top-8, and cross-session
  date reasoning is hard for the small local model. Next step: turn-level evidence
  metrics + date-aware retrieval, not an embedding swap.
- **Long episodes lose their tail.** The default embedder caps at 512 tokens while
  `MEMORY_MAX_EPISODE_CHARS` allows 4000. Input is now clamped explicitly with a
  warning (see CONFIGURATION.md), but full coverage needs a long-context embedder
  or chunk-level vectors.
- **Similarity thresholds are model-dependent.** `dedup 0.92`, `conflict 0.80`,
  `entity 0.90` are calibrated to the default model. A paraphrase scoring 0.79 under
  another model would silently stop dedup from firing.

## Methodological note

The first parity attempts were **invalid**: 8–17 nodes per item had no vector, so
the dense channel was silently empty and the comparison measured FTS alone. The
cause was not load or timeouts — over-limit inputs were rejected deterministically.
Always check `pending_embeddings` before comparing recall.
