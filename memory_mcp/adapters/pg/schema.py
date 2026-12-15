# memory_mcp/adapters/pg/schema.py
"""Postgres schema, versioned. Mirrors SQLite schema v5 row-for-row.

Row-shape parity rules (contract tests compare dicts):
  * JSON payloads stay TEXT, not JSONB — callers json.loads() them.
  * needs_embedding stays SMALLINT 0/1, not BOOLEAN.
  * rid is BIGSERIAL so ORDER BY rid matches SQLite insertion order.

__DIM__ is substituted at migration time via str.replace (NOT str.format:
the DDL contains literal '{}' JSON defaults). Vector dimension is fixed at
creation, exactly like sqlite-vec's vec0 tables.
"""
from __future__ import annotations

M1_BASELINE = """
CREATE TABLE nodes (
    rid BIGSERIAL PRIMARY KEY,
    id TEXT NOT NULL UNIQUE,
    type TEXT NOT NULL CHECK (type IN
        ('episodic','semantic','procedural','opinion')),
    content TEXT NOT NULL,
    session_id TEXT,
    event_time BIGINT NOT NULL,
    created_at BIGINT NOT NULL,
    last_accessed BIGINT,
    access_count INTEGER NOT NULL DEFAULT 0,
    confidence DOUBLE PRECISION NOT NULL DEFAULT 1.0,
    decay_rate DOUBLE PRECISION NOT NULL DEFAULT 0.1,
    needs_embedding SMALLINT NOT NULL DEFAULT 1,
    valid_until BIGINT,
    metadata TEXT NOT NULL DEFAULT '{}',
    status TEXT DEFAULT 'canonical',
    nli_score DOUBLE PRECISION,
    generator_model TEXT,
    critic_model TEXT,
    scope TEXT NOT NULL DEFAULT 'local',
    classification TEXT NOT NULL DEFAULT 'internal',
    content_tsv tsvector GENERATED ALWAYS AS
        (to_tsvector('simple', content)) STORED
);

CREATE TABLE edges (
    id TEXT PRIMARY KEY,
    source_id TEXT NOT NULL REFERENCES nodes(id) ON DELETE CASCADE,
    target_id TEXT NOT NULL REFERENCES nodes(id) ON DELETE CASCADE,
    relation_type TEXT NOT NULL CHECK (relation_type IN
        ('temporal','causal','entity','derived_from','supersedes')),
    predicate TEXT,
    weight DOUBLE PRECISION NOT NULL DEFAULT 1.0,
    confidence DOUBLE PRECISION NOT NULL DEFAULT 1.0,
    valid_from BIGINT NOT NULL,
    valid_until BIGINT,
    evidence TEXT NOT NULL DEFAULT '[]',
    created_at BIGINT NOT NULL
);

CREATE TABLE entities (
    id TEXT PRIMARY KEY,
    name_norm TEXT NOT NULL UNIQUE,
    canonical_name TEXT NOT NULL,
    type TEXT NOT NULL,
    aliases TEXT NOT NULL DEFAULT '[]',
    summary TEXT,
    first_seen BIGINT NOT NULL,
    last_updated BIGINT NOT NULL,
    mention_count INTEGER NOT NULL DEFAULT 1,
    attributes TEXT NOT NULL DEFAULT '{}',
    scope TEXT NOT NULL DEFAULT 'local',
    classification TEXT NOT NULL DEFAULT 'internal'
);

CREATE TABLE node_entities (
    node_id TEXT NOT NULL REFERENCES nodes(id) ON DELETE CASCADE,
    entity_id TEXT NOT NULL REFERENCES entities(id) ON DELETE CASCADE,
    PRIMARY KEY (node_id, entity_id)
);

CREATE TABLE sessions (
    session_id TEXT PRIMARY KEY,
    consolidated_at BIGINT
);

CREATE TABLE meta (
    key TEXT PRIMARY KEY,
    value TEXT
);

CREATE TABLE node_vectors (
    node_id TEXT PRIMARY KEY REFERENCES nodes(id) ON DELETE CASCADE,
    embedding vector(__DIM__) NOT NULL
);

CREATE TABLE entity_vectors (
    entity_id TEXT PRIMARY KEY REFERENCES entities(id) ON DELETE CASCADE,
    embedding vector(__DIM__) NOT NULL
);

CREATE INDEX idx_nodes_type_valid ON nodes(type, valid_until);
CREATE INDEX idx_nodes_session ON nodes(session_id, event_time);
CREATE INDEX idx_nodes_event_time ON nodes(event_time);
CREATE INDEX idx_nodes_scope ON nodes(scope, valid_until);
CREATE INDEX idx_nodes_content_tsv ON nodes USING gin (content_tsv);

CREATE INDEX idx_edges_relation ON edges(relation_type, valid_until);
CREATE INDEX idx_edges_source ON edges(source_id, valid_until);
CREATE INDEX idx_edges_target ON edges(target_id, valid_until);
CREATE UNIQUE INDEX idx_edges_triple
    ON edges(source_id, target_id, relation_type);

CREATE INDEX idx_entities_type ON entities(type);
CREATE INDEX idx_node_entities_entity ON node_entities(entity_id);

CREATE INDEX idx_node_vectors_hnsw
    ON node_vectors USING hnsw (embedding vector_l2_ops);
CREATE INDEX idx_entity_vectors_hnsw
    ON entity_vectors USING hnsw (embedding vector_l2_ops);
"""

# (version, sql). Apply in order; each runs in its own transaction.
MIGRATIONS: list[tuple[int, str]] = [
    (1, M1_BASELINE),
]

LATEST_VERSION = MIGRATIONS[-1][0]
