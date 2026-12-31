-- brill-brain schema v2: local SQLite memory ledger with space-scoped facts, two-case temporal truth,
-- epistemic quarantine, non-LWW disputes, replay-proof tombstones, irreversible supersessions,
-- audit log, redactions, recall receipts, and space-isolated FTS5 search index.

PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS projects (
    id          TEXT PRIMARY KEY,
    title       TEXT NOT NULL,
    parent_id   TEXT REFERENCES projects(id) ON DELETE SET NULL,
    status      TEXT NOT NULL DEFAULT 'active'
                CHECK (status IN ('active', 'parked', 'done', 'archived')),
    description TEXT NOT NULL DEFAULT '',
    created_at  TEXT NOT NULL,
    updated_at  TEXT NOT NULL,
    space       TEXT NOT NULL DEFAULT 'general'
                CHECK (space IN ('personal', 'work', 'general'))
);

CREATE TABLE IF NOT EXISTS sources (
    id          TEXT PRIMARY KEY,
    kind        TEXT NOT NULL
                CHECK (kind IN ('user', 'agent', 'session', 'file', 'web')),
    author      TEXT NOT NULL,
    title       TEXT NOT NULL,
    content     TEXT NOT NULL,
    location    TEXT NOT NULL DEFAULT '',
    created_at  TEXT NOT NULL,
    redacted_at TEXT,
    source_type TEXT NOT NULL DEFAULT 'tool_verified'
                CHECK (source_type IN (
                    'user_direct', 'tool_verified', 'file_canonical',
                    'assistant_inferred', 'untrusted_external'
                ))
);

-- Composite PK (space, key) prevents cross-space fact overwrites and history leaks even in shared ledgers.
CREATE TABLE IF NOT EXISTS facts (
    key              TEXT NOT NULL,
    value            TEXT NOT NULL,
    unit             TEXT NOT NULL DEFAULT '',
    status           TEXT NOT NULL DEFAULT 'current'
                     CHECK (status IN (
                         'current', 'inbox', 'disputed',
                         'superseded', 'expired', 'retracted', 'forgotten'
                     )),
    confidence       TEXT NOT NULL DEFAULT 'agent_observed'
                     CHECK (confidence IN ('user_confirmed', 'agent_observed')),
    project_id       TEXT NOT NULL DEFAULT 'general' REFERENCES projects(id),
    source_id        TEXT NOT NULL REFERENCES sources(id),
    quote            TEXT NOT NULL DEFAULT '',
    version          INTEGER NOT NULL DEFAULT 1,
    created_at       TEXT NOT NULL,
    updated_at       TEXT NOT NULL,
    updated_by       TEXT NOT NULL,
    space            TEXT NOT NULL DEFAULT 'general'
                     CHECK (space IN ('personal', 'work', 'general')),
    epistemic        TEXT NOT NULL DEFAULT 'settled'
                     CHECK (epistemic IN ('settled', 'tentative')),
    source_type      TEXT NOT NULL DEFAULT 'tool_verified'
                     CHECK (source_type IN (
                         'user_direct', 'tool_verified', 'file_canonical',
                         'assistant_inferred', 'untrusted_external'
                     )),
    applicability    TEXT NOT NULL DEFAULT 'project'
                     CHECK (applicability IN ('global', 'project', 'task', 'turn')),
    observed_at      TEXT NOT NULL DEFAULT '',
    valid_from       TEXT,
    expires_at       TEXT,
    inbox_expires_at TEXT,
    content_sha256   TEXT NOT NULL DEFAULT '',
    PRIMARY KEY (space, key)
);

CREATE TABLE IF NOT EXISTS fact_history (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    fact_key    TEXT NOT NULL,
    version     INTEGER NOT NULL,
    old_value   TEXT NOT NULL,
    new_value   TEXT NOT NULL,
    reason      TEXT NOT NULL DEFAULT '',
    source_id   TEXT NOT NULL REFERENCES sources(id),
    changed_by  TEXT NOT NULL,
    changed_at  TEXT NOT NULL,
    space       TEXT NOT NULL DEFAULT 'general'
                CHECK (space IN ('personal', 'work', 'general')),
    FOREIGN KEY (space, fact_key) REFERENCES facts(space, key)
);

-- Non-destructive temporary overlays on keyed facts: active on [valid_from, expires_at),
-- automatically restoring the base fact row once expires_at elapses.
CREATE TABLE IF NOT EXISTS fact_overrides (
    id          TEXT PRIMARY KEY,
    space       TEXT NOT NULL DEFAULT 'general'
                CHECK (space IN ('personal', 'work', 'general')),
    fact_key    TEXT NOT NULL,
    value       TEXT NOT NULL,
    unit        TEXT NOT NULL DEFAULT '',
    status      TEXT NOT NULL DEFAULT 'active'
                CHECK (status IN ('active', 'superseded', 'expired', 'retracted', 'forgotten')),
    source_type TEXT NOT NULL DEFAULT 'user_direct'
                CHECK (source_type IN (
                    'user_direct', 'tool_verified', 'file_canonical',
                    'assistant_inferred', 'untrusted_external'
                )),
    source_id   TEXT NOT NULL REFERENCES sources(id),
    quote       TEXT NOT NULL DEFAULT '',
    valid_from  TEXT NOT NULL,
    expires_at  TEXT NOT NULL,
    created_at  TEXT NOT NULL,
    updated_at  TEXT NOT NULL,
    updated_by  TEXT NOT NULL,
    FOREIGN KEY (space, fact_key) REFERENCES facts(space, key)
);

-- All 15 v1 columns appear first with identical names; v2 columns carry safe defaults.
CREATE TABLE IF NOT EXISTS records (
    id                  TEXT PRIMARY KEY,
    kind                TEXT NOT NULL
                        CHECK (kind IN (
                            'note', 'preference', 'decision', 'checkpoint', 'action',
                            'fact', 'constraint', 'task', 'hypothesis', 'episode'
                        )),
    title               TEXT NOT NULL,
    body                TEXT NOT NULL,
    status              TEXT NOT NULL DEFAULT 'active'
                        CHECK (status IN (
                            'active', 'open', 'waiting', 'done', 'parked',
                            'inbox', 'disputed', 'superseded', 'reversed',
                            'expired', 'retracted', 'cancelled', 'forgotten'
                        )),
    confidence          TEXT NOT NULL DEFAULT 'agent_observed'
                        CHECK (confidence IN ('user_confirmed', 'agent_observed')),
    project_id          TEXT NOT NULL DEFAULT 'general' REFERENCES projects(id),
    source_id           TEXT NOT NULL REFERENCES sources(id),
    next_step           TEXT NOT NULL DEFAULT '',
    due_date            TEXT NOT NULL DEFAULT '',
    owner               TEXT NOT NULL DEFAULT '',
    version             INTEGER NOT NULL DEFAULT 1,
    created_at          TEXT NOT NULL,
    updated_at          TEXT NOT NULL,
    updated_by          TEXT NOT NULL,
    space               TEXT NOT NULL DEFAULT 'general'
                        CHECK (space IN ('personal', 'work', 'general')),
    subject             TEXT,
    slot                TEXT,
    epistemic           TEXT NOT NULL DEFAULT 'settled'
                        CHECK (epistemic IN ('settled', 'tentative')),
    source_type         TEXT NOT NULL DEFAULT 'tool_verified'
                        CHECK (source_type IN (
                            'user_direct', 'tool_verified', 'file_canonical',
                            'assistant_inferred', 'untrusted_external'
                        )),
    applicability       TEXT NOT NULL DEFAULT 'project'
                        CHECK (applicability IN ('global', 'project', 'task', 'turn')),
    harness             TEXT NOT NULL DEFAULT 'unknown',
    observed_at         TEXT NOT NULL DEFAULT '',
    valid_from          TEXT,
    expires_at          TEXT,
    inbox_expires_at    TEXT,
    supersedes          TEXT,
    superseded_by       TEXT,
    overrides_target    TEXT,
    conflicts_with_json TEXT NOT NULL DEFAULT '[]',
    justified_by_json   TEXT NOT NULL DEFAULT '[]',
    keys_json           TEXT NOT NULL DEFAULT '[]',
    tags_json           TEXT NOT NULL DEFAULT '[]',
    standing            INTEGER NOT NULL DEFAULT 0 CHECK (standing IN (0, 1)),
    triggers_json       TEXT NOT NULL DEFAULT '[]',
    deictic_anchor      TEXT,
    content_sha256      TEXT NOT NULL DEFAULT ''
);

CREATE TABLE IF NOT EXISTS record_history (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    record_id   TEXT NOT NULL REFERENCES records(id),
    version     INTEGER NOT NULL,
    old_title   TEXT NOT NULL,
    old_body    TEXT NOT NULL,
    reason      TEXT NOT NULL DEFAULT '',
    source_id   TEXT NOT NULL REFERENCES sources(id),
    changed_by  TEXT NOT NULL,
    changed_at  TEXT NOT NULL,
    space       TEXT NOT NULL DEFAULT 'general'
                CHECK (space IN ('personal', 'work', 'general'))
);

CREATE TABLE IF NOT EXISTS redactions (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    target_type  TEXT NOT NULL CHECK (target_type IN ('fact', 'record', 'source', 'session')),
    target_id    TEXT NOT NULL,
    reason       TEXT NOT NULL DEFAULT '',
    redacted_by  TEXT NOT NULL,
    redacted_at  TEXT NOT NULL,
    space        TEXT NOT NULL DEFAULT 'general'
                 CHECK (space IN ('personal', 'work', 'general'))
);

-- Replay-proof, 100% content-free forget tombstones (blocks ID & normalized content-hash replay).
CREATE TABLE IF NOT EXISTS content_tombstones (
    id             INTEGER PRIMARY KEY AUTOINCREMENT,
    space          TEXT NOT NULL DEFAULT 'general'
                   CHECK (space IN ('personal', 'work', 'general')),
    target_type    TEXT NOT NULL CHECK (target_type IN ('fact', 'record', 'source', 'session')),
    target_id      TEXT NOT NULL,
    content_sha256 TEXT NOT NULL,
    subject_hash   TEXT,
    reason_code    TEXT NOT NULL DEFAULT 'user_forget',
    actor          TEXT NOT NULL DEFAULT 'human',
    forgotten_at   TEXT NOT NULL
);

-- Irreversible predecessor suppression: forgetting a successor never resurrects its ancestor.
CREATE TABLE IF NOT EXISTS superseded_tombstones (
    space         TEXT NOT NULL DEFAULT 'general'
                  CHECK (space IN ('personal', 'work', 'general')),
    record_id     TEXT NOT NULL,
    superseded_by TEXT NOT NULL,
    final_status  TEXT NOT NULL CHECK (final_status IN ('superseded', 'reversed')),
    superseded_at TEXT NOT NULL,
    PRIMARY KEY (space, record_id)
);

-- Cross-harness (actor, req_id) idempotency cache (content-free outcome metadata only).
CREATE TABLE IF NOT EXISTS idempotency_keys (
    actor       TEXT NOT NULL,
    req_id      TEXT NOT NULL,
    created_at  TEXT NOT NULL,
    result_json TEXT NOT NULL,
    PRIMARY KEY (actor, req_id)
);

-- Content-free injection audit log (zero query text, zero record content).
CREATE TABLE IF NOT EXISTS recall_receipts (
    receipt_id        TEXT PRIMARY KEY,
    space             TEXT NOT NULL DEFAULT 'general'
                      CHECK (space IN ('personal', 'work', 'general')),
    mode              TEXT NOT NULL CHECK (mode IN ('auto_turn', 'explicit_recall')),
    harness           TEXT NOT NULL DEFAULT 'unknown',
    item_ids_json     TEXT NOT NULL DEFAULT '[]',
    reason_codes_json TEXT NOT NULL DEFAULT '[]',
    tokens_injected   INTEGER NOT NULL DEFAULT 0,
    created_at        TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS write_log (
    seq            INTEGER PRIMARY KEY AUTOINCREMENT,
    change_id      TEXT NOT NULL UNIQUE,
    agent          TEXT NOT NULL,
    intent         TEXT NOT NULL,
    op             TEXT NOT NULL,
    target_type    TEXT NOT NULL,
    target_id      TEXT NOT NULL,
    payload_sha256 TEXT NOT NULL,
    receipt_json   TEXT NOT NULL,
    created_at     TEXT NOT NULL,
    space          TEXT NOT NULL DEFAULT 'general'
                   CHECK (space IN ('personal', 'work', 'general'))
);

CREATE TABLE IF NOT EXISTS maintenance_state (
    key        TEXT PRIMARY KEY,
    value      TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_facts_space_project ON facts(space, project_id, status);
CREATE INDEX IF NOT EXISTS idx_facts_status ON facts(status, updated_at DESC);
CREATE INDEX IF NOT EXISTS idx_fact_history_space_key ON fact_history(space, fact_key, version DESC);
CREATE INDEX IF NOT EXISTS idx_fact_overrides_lookup ON fact_overrides(space, fact_key, status);
CREATE UNIQUE INDEX IF NOT EXISTS idx_records_id_lower ON records(lower(id));
CREATE INDEX IF NOT EXISTS idx_records_space_project ON records(space, project_id, kind, status);
CREATE INDEX IF NOT EXISTS idx_records_slot ON records(space, project_id, slot) WHERE slot IS NOT NULL;
CREATE INDEX IF NOT EXISTS idx_records_overrides ON records(overrides_target) WHERE overrides_target IS NOT NULL;
CREATE INDEX IF NOT EXISTS idx_records_status ON records(status, epistemic, updated_at DESC);
CREATE INDEX IF NOT EXISTS idx_records_standing ON records(space, standing, status) WHERE standing = 1;
CREATE INDEX IF NOT EXISTS idx_records_space_hash ON records(space, content_sha256) WHERE content_sha256 != '';
CREATE INDEX IF NOT EXISTS idx_records_space_updated ON records(space, status, epistemic, kind, updated_at DESC);
CREATE INDEX IF NOT EXISTS idx_record_history_rec ON record_history(record_id, version DESC);
CREATE INDEX IF NOT EXISTS idx_redactions_target ON redactions(space, target_type, target_id);
CREATE INDEX IF NOT EXISTS idx_tombstones_space_target ON content_tombstones(space, target_id);
CREATE INDEX IF NOT EXISTS idx_tombstones_space_hash ON content_tombstones(space, content_sha256);
CREATE INDEX IF NOT EXISTS idx_write_log_target ON write_log(space, target_type, target_id, seq DESC);
CREATE INDEX IF NOT EXISTS idx_recall_receipts_created ON recall_receipts(created_at DESC);

-- Space-isolated FTS5 index across live, settled facts, records, projects, and non-redacted sources.
-- Forgotten, retracted, superseded, reversed, inbox, and tentative rows never enter search_fts.
CREATE VIRTUAL TABLE IF NOT EXISTS search_fts USING fts5(
    entity UNINDEXED,
    ref_id UNINDEXED,
    space UNINDEXED,
    project_id UNINDEXED,
    kind UNINDEXED,
    title,
    body,
    tokenize = 'unicode61'
);

PRAGMA user_version = 2;
