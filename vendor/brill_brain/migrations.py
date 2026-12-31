"""Idempotent, atomic SQLite schema v1 -> v2 migration with pre-migration backup."""
from __future__ import annotations

import os
import sqlite3
from pathlib import Path

from brill_brain import SCHEMA_VERSION
from brill_brain.truth import normalize_content_hash


class MigrationError(Exception):
    """Raised when a ledger cannot be safely migrated to schema v2."""


def schema_version(con: sqlite3.Connection) -> int:
    return int(con.execute("PRAGMA user_version").fetchone()[0])


def _table_columns(con: sqlite3.Connection, table: str) -> set[str]:
    return {str(r[1]) for r in con.execute(f"PRAGMA table_info({table})").fetchall()}


def _derive_project_spaces(con: sqlite3.Connection) -> dict[str, str]:
    rows = con.execute("SELECT id, parent_id FROM projects").fetchall()
    parent_of = {str(r[0]): (str(r[1]) if r[1] is not None else None) for r in rows}
    spaces: dict[str, str] = {}
    for pid in parent_of:
        cur: str | None = pid
        seen: set[str] = set()
        resolved = "general"
        while cur is not None and cur not in seen:
            seen.add(cur)
            if cur in ("personal", "work"):
                resolved = cur
                break
            cur = parent_of.get(cur)
        spaces[pid] = resolved
    return spaces


def _source_type_from_v1_source(kind: str) -> str:
    if kind == "user":
        return "user_direct"
    if kind == "file":
        return "file_canonical"
    if kind == "web":
        return "untrusted_external"
    return "tool_verified"


def migrate_v1_to_v2(con: sqlite3.Connection) -> dict:
    """Idempotently migrate a schema v1 SQLite connection to v2 in one atomic transaction.

    Precondition: caller is NOT inside an open transaction.
    """
    ver = schema_version(con)
    if ver == SCHEMA_VERSION:
        return {"migrated": False, "from_version": ver, "to_version": SCHEMA_VERSION, "rows_migrated": {}}
    if ver > SCHEMA_VERSION:
        raise MigrationError(f"unsupported schema version {ver}; upgrade brill-brain")
    if ver != 1:
        raise MigrationError(f"cannot migrate database at schema version {ver}; expected 1")

    con.execute("PRAGMA foreign_keys = OFF")
    con.execute("PRAGMA legacy_alter_table = OFF")
    try:
        con.execute("BEGIN IMMEDIATE")
        locked_ver = schema_version(con)
        if locked_ver == SCHEMA_VERSION:
            con.rollback()
            return {"migrated": False, "from_version": locked_ver, "to_version": SCHEMA_VERSION, "rows_migrated": {}}
        if locked_ver != 1:
            con.rollback()
            raise MigrationError(f"unexpected schema version {locked_ver} inside migration lock")

        # Pre-check legacy case-insensitive record ID collisions before rebuilding records.
        dups = con.execute(
            "SELECT lower(id) AS lid, count(*) AS c FROM records GROUP BY lower(id) HAVING c > 1"
        ).fetchall()
        if dups:
            names = ", ".join(str(r[0]) for r in dups[:5])
            raise MigrationError(f"cannot migrate to v2: case-colliding record IDs detected ({names})")

        # 1. Additive columns on preserved tables
        proj_cols = _table_columns(con, "projects")
        if "space" not in proj_cols:
            con.execute(
                "ALTER TABLE projects ADD COLUMN space TEXT NOT NULL DEFAULT 'general' "
                "CHECK (space IN ('personal', 'work', 'general'))"
            )
        proj_spaces = _derive_project_spaces(con)
        for pid, sp in proj_spaces.items():
            con.execute("UPDATE projects SET space = ? WHERE id = ?", (sp, pid))

        src_cols = _table_columns(con, "sources")
        if "source_type" not in src_cols:
            con.execute(
                "ALTER TABLE sources ADD COLUMN source_type TEXT NOT NULL DEFAULT 'tool_verified' "
                "CHECK (source_type IN ('user_direct', 'tool_verified', 'file_canonical', 'assistant_inferred', 'untrusted_external'))"
            )
        for row in con.execute("SELECT id, kind FROM sources").fetchall():
            con.execute(
                "UPDATE sources SET source_type = ? WHERE id = ?",
                (_source_type_from_v1_source(str(row[1])), str(row[0])),
            )

        for tbl in ("record_history", "redactions", "write_log"):
            if "space" not in _table_columns(con, tbl):
                con.execute(
                    f"ALTER TABLE {tbl} ADD COLUMN space TEXT NOT NULL DEFAULT 'general' "
                    "CHECK (space IN ('personal', 'work', 'general'))"
                )

        # 2. Rebuild facts & fact_history with composite PK (space, key) and scoped FK
        con.execute(
            """
            CREATE TABLE facts_v2 (
                key              TEXT NOT NULL,
                value            TEXT NOT NULL,
                unit             TEXT NOT NULL DEFAULT '',
                status           TEXT NOT NULL DEFAULT 'current'
                                 CHECK (status IN ('current', 'inbox', 'disputed', 'superseded', 'expired', 'retracted', 'forgotten')),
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
                                 CHECK (source_type IN ('user_direct', 'tool_verified', 'file_canonical', 'assistant_inferred', 'untrusted_external')),
                applicability    TEXT NOT NULL DEFAULT 'project'
                                 CHECK (applicability IN ('global', 'project', 'task', 'turn')),
                observed_at      TEXT NOT NULL DEFAULT '',
                valid_from       TEXT,
                expires_at       TEXT,
                inbox_expires_at TEXT,
                content_sha256   TEXT NOT NULL DEFAULT '',
                PRIMARY KEY (space, key)
            )
            """
        )
        con.execute(
            """
            CREATE TABLE fact_history_v2 (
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
                FOREIGN KEY (space, fact_key) REFERENCES facts_v2(space, key)
            )
            """
        )

        fact_spaces: dict[str, str] = {}
        old_facts = con.execute("SELECT * FROM facts").fetchall()
        for f in old_facts:
            fkey = str(f["key"])
            sp = proj_spaces.get(str(f["project_id"]), "general")
            fact_spaces[fkey] = sp
            st = str(f["status"])
            src_type = "user_direct" if str(f["confidence"]) == "user_confirmed" else "tool_verified"
            chash = "" if st == "forgotten" else normalize_content_hash(str(f["value"]))
            con.execute(
                """
                INSERT INTO facts_v2 (
                    key, value, unit, status, confidence, project_id, source_id, quote, version,
                    created_at, updated_at, updated_by, space, epistemic, source_type,
                    applicability, observed_at, valid_from, expires_at, inbox_expires_at, content_sha256
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'settled', ?, 'project', ?, NULL, NULL, NULL, ?)
                """,
                (
                    fkey, f["value"], f["unit"], st, f["confidence"], f["project_id"], f["source_id"],
                    f["quote"], f["version"], f["created_at"], f["updated_at"], f["updated_by"],
                    sp, src_type, f["created_at"], chash,
                ),
            )
        # Map legacy source_id -> space from v1 search_fts, write_log, facts, and records BEFORE dropping
        # search_fts, so cross-space legacy overwrites (personal <-> work <-> general) never leak historical
        # values, displaced sources, or receipts into another destination space.
        import json as _json

        source_spaces: dict[str, str] = {}
        source_projects: dict[str, str] = {}
        try:
            for srow in con.execute("SELECT ref_id, project_id FROM search_fts WHERE entity = 'source'").fetchall():
                sid = str(srow[0] or "")
                pid_s = str(srow[1] or "general")
                if sid:
                    source_spaces[sid] = proj_spaces.get(pid_s, "general")
                    source_projects[sid] = pid_s
        except sqlite3.Error:
            pass
        for f in old_facts:
            sid = str(f["source_id"] or "")
            pid_s = str(f["project_id"] or "general")
            if sid:
                source_spaces[sid] = proj_spaces.get(pid_s, "general")
                source_projects[sid] = pid_s
        old_recs = con.execute("SELECT * FROM records").fetchall()
        rec_spaces: dict[str, str] = {}
        rec_cur_source: dict[str, str] = {}
        for r in old_recs:
            rid = str(r["id"])
            pid_s = str(r["project_id"] or "general")
            sp_r = proj_spaces.get(pid_s, "general")
            rec_spaces[rid] = sp_r
            sid = str(r["source_id"] or "")
            rec_cur_source[rid] = sid
            if sid:
                source_spaces[sid] = sp_r
                source_projects[sid] = pid_s

        # Derive individual write_log receipt spaces AND enrich historical source ownership from write_log
        wl_spaces: dict[int, str] = {}
        try:
            for wrow in con.execute(
                "SELECT seq, target_type, target_id, receipt_json FROM write_log ORDER BY seq ASC"
            ).fetchall():
                wseq = int(wrow["seq"])
                wtype = str(wrow["target_type"] or "")
                wtid = str(wrow["target_id"] or "")
                w_sp: str | None = None
                try:
                    rec_obj = _json.loads(str(wrow["receipt_json"] or "{}"))
                except (ValueError, TypeError):
                    rec_obj = {}
                pid_w = str(rec_obj.get("project_id") or "")
                sid_w = str(rec_obj.get("source_id") or "")
                if pid_w and pid_w in proj_spaces:
                    w_sp = proj_spaces[pid_w]
                elif pid_w in ("personal", "work"):
                    w_sp = pid_w
                if sid_w and w_sp is not None:
                    source_spaces[sid_w] = w_sp
                    if pid_w:
                        source_projects[sid_w] = pid_w
                elif sid_w and sid_w in source_spaces:
                    w_sp = source_spaces[sid_w]
                if w_sp is None:
                    if wtype == "fact":
                        w_sp = fact_spaces.get(wtid, "general")
                    elif wtype == "record":
                        w_sp = rec_spaces.get(wtid, "general")
                    else:
                        w_sp = "general"
                wl_spaces[wseq] = w_sp
        except sqlite3.Error:
            pass

        old_fhist = con.execute("SELECT * FROM fact_history ORDER BY fact_key, version ASC, id ASC").fetchall()
        hist_by_key: dict[str, list[sqlite3.Row]] = {}
        for fh in old_fhist:
            hist_by_key.setdefault(str(fh["fact_key"]), []).append(fh)

        fact_cur_source: dict[str, str] = {str(f["key"]): str(f["source_id"]) for f in old_facts}
        migrated_fact_history_count = 0
        for fkey, rows in hist_by_key.items():
            sp = fact_spaces.get(fkey, "general")
            for idx_h, fh in enumerate(rows):
                old_src_sp = source_spaces.get(str(fh["source_id"]), sp)
                # The next version's source_id identifies the space of new_value (or current fact's source_id if last).
                next_src_id = str(rows[idx_h + 1]["source_id"]) if idx_h + 1 < len(rows) else fact_cur_source.get(fkey, "")
                new_src_sp = source_spaces.get(next_src_id, sp) if next_src_id else sp
                # Require BOTH old_value and new_value endpoints to belong to the destination space
                # for EVERY destination space (personal, work, AND general!).
                if old_src_sp != sp or new_src_sp != sp:
                    continue
                con.execute(
                    """
                    INSERT INTO fact_history_v2 (
                        id, fact_key, version, old_value, new_value, reason, source_id, changed_by, changed_at, space
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        fh["id"], fkey, fh["version"], fh["old_value"], fh["new_value"],
                        fh["reason"], fh["source_id"], fh["changed_by"], fh["changed_at"], sp,
                    ),
                )
                migrated_fact_history_count += 1
        con.execute("DROP TABLE fact_history")
        con.execute("DROP TABLE facts")
        con.execute("ALTER TABLE facts_v2 RENAME TO facts")
        con.execute("ALTER TABLE fact_history_v2 RENAME TO fact_history")

        for wseq, w_sp in wl_spaces.items():
            con.execute("UPDATE write_log SET space = ? WHERE seq = ?", (w_sp, wseq))

        # 3. Rebuild records with expanded v2 CHECK constraints and v2 columns
        con.execute(
            """
            CREATE TABLE records_v2 (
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
            )
            """
        )
        for r in old_recs:
            rid = str(r["id"])
            sp = rec_spaces.get(rid, proj_spaces.get(str(r["project_id"]), "general"))
            st = str(r["status"])
            src_type = "user_direct" if str(r["confidence"]) == "user_confirmed" else "tool_verified"
            chash = "" if st == "forgotten" else normalize_content_hash(str(r["body"]))
            con.execute(
                """
                INSERT INTO records_v2 (
                    id, kind, title, body, status, confidence, project_id, source_id,
                    next_step, due_date, owner, version, created_at, updated_at, updated_by,
                    space, epistemic, source_type, applicability, harness, observed_at, content_sha256
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'settled', ?, 'project', 'unknown', ?, ?)
                """,
                (
                    rid, r["kind"], r["title"], r["body"], st, r["confidence"], r["project_id"],
                    r["source_id"], r["next_step"], r["due_date"], r["owner"], r["version"],
                    r["created_at"], r["updated_at"], r["updated_by"],
                    sp, src_type, r["created_at"], chash,
                ),
            )
        con.execute("DROP TABLE records")
        con.execute("ALTER TABLE records_v2 RENAME TO records")

        # Scope record_history by historical source ownership and strip cross-space legacy entries
        # so a moved record never exposes a displaced personal source/body to work or general!
        for rh in con.execute("SELECT id, record_id, source_id FROM record_history").fetchall():
            rh_id = int(rh["id"])
            rid = str(rh["record_id"])
            dest_sp = rec_spaces.get(rid, "general")
            src_sp = source_spaces.get(str(rh["source_id"]), dest_sp)
            if src_sp != dest_sp:
                con.execute("DELETE FROM record_history WHERE id = ?", (rh_id,))
            else:
                con.execute("UPDATE record_history SET space = ? WHERE id = ?", (dest_sp, rh_id))

        # 4. Create new v2 tables
        con.execute(
            """
            CREATE TABLE IF NOT EXISTS fact_overrides (
                id          TEXT PRIMARY KEY,
                space       TEXT NOT NULL DEFAULT 'general' CHECK (space IN ('personal', 'work', 'general')),
                fact_key    TEXT NOT NULL,
                value       TEXT NOT NULL,
                unit        TEXT NOT NULL DEFAULT '',
                status      TEXT NOT NULL DEFAULT 'active'
                            CHECK (status IN ('active', 'superseded', 'expired', 'retracted', 'forgotten')),
                source_type TEXT NOT NULL DEFAULT 'user_direct'
                            CHECK (source_type IN ('user_direct', 'tool_verified', 'file_canonical', 'assistant_inferred', 'untrusted_external')),
                source_id   TEXT NOT NULL REFERENCES sources(id),
                quote       TEXT NOT NULL DEFAULT '',
                valid_from  TEXT NOT NULL,
                expires_at  TEXT NOT NULL,
                created_at  TEXT NOT NULL,
                updated_at  TEXT NOT NULL,
                updated_by  TEXT NOT NULL,
                FOREIGN KEY (space, fact_key) REFERENCES facts(space, key)
            )
            """
        )
        con.execute(
            """
            CREATE TABLE IF NOT EXISTS content_tombstones (
                id             INTEGER PRIMARY KEY AUTOINCREMENT,
                space          TEXT NOT NULL DEFAULT 'general' CHECK (space IN ('personal', 'work', 'general')),
                target_type    TEXT NOT NULL CHECK (target_type IN ('fact', 'record', 'source', 'session')),
                target_id      TEXT NOT NULL,
                content_sha256 TEXT NOT NULL,
                subject_hash   TEXT,
                reason_code    TEXT NOT NULL DEFAULT 'user_forget',
                actor          TEXT NOT NULL DEFAULT 'human',
                forgotten_at   TEXT NOT NULL
            )
            """
        )
        con.execute(
            """
            CREATE TABLE IF NOT EXISTS superseded_tombstones (
                space         TEXT NOT NULL DEFAULT 'general' CHECK (space IN ('personal', 'work', 'general')),
                record_id     TEXT NOT NULL,
                superseded_by TEXT NOT NULL,
                final_status  TEXT NOT NULL CHECK (final_status IN ('superseded', 'reversed')),
                superseded_at TEXT NOT NULL,
                PRIMARY KEY (space, record_id)
            )
            """
        )
        con.execute(
            """
            CREATE TABLE IF NOT EXISTS idempotency_keys (
                actor       TEXT NOT NULL,
                req_id      TEXT NOT NULL,
                created_at  TEXT NOT NULL,
                result_json TEXT NOT NULL,
                PRIMARY KEY (actor, req_id)
            )
            """
        )
        con.execute(
            """
            CREATE TABLE IF NOT EXISTS recall_receipts (
                receipt_id        TEXT PRIMARY KEY,
                space             TEXT NOT NULL DEFAULT 'general' CHECK (space IN ('personal', 'work', 'general')),
                mode              TEXT NOT NULL CHECK (mode IN ('auto_turn', 'explicit_recall')),
                harness           TEXT NOT NULL DEFAULT 'unknown',
                item_ids_json     TEXT NOT NULL DEFAULT '[]',
                reason_codes_json TEXT NOT NULL DEFAULT '[]',
                tokens_injected   INTEGER NOT NULL DEFAULT 0,
                created_at        TEXT NOT NULL
            )
            """
        )
        con.execute(
            """
            CREATE TABLE IF NOT EXISTS maintenance_state (
                key        TEXT PRIMARY KEY,
                value      TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
            """
        )

        # 5. Recreate v2 indexes
        for ddl in (
            "CREATE INDEX IF NOT EXISTS idx_facts_space_project ON facts(space, project_id, status)",
            "CREATE INDEX IF NOT EXISTS idx_facts_status ON facts(status, updated_at DESC)",
            "CREATE INDEX IF NOT EXISTS idx_fact_history_space_key ON fact_history(space, fact_key, version DESC)",
            "CREATE INDEX IF NOT EXISTS idx_fact_overrides_lookup ON fact_overrides(space, fact_key, status)",
            "CREATE UNIQUE INDEX IF NOT EXISTS idx_records_id_lower ON records(lower(id))",
            "CREATE INDEX IF NOT EXISTS idx_records_space_project ON records(space, project_id, kind, status)",
            "CREATE INDEX IF NOT EXISTS idx_records_slot ON records(space, project_id, slot) WHERE slot IS NOT NULL",
            "CREATE INDEX IF NOT EXISTS idx_records_overrides ON records(overrides_target) WHERE overrides_target IS NOT NULL",
            "CREATE INDEX IF NOT EXISTS idx_records_status ON records(status, epistemic, updated_at DESC)",
            "CREATE INDEX IF NOT EXISTS idx_records_standing ON records(space, standing, status) WHERE standing = 1",
            "CREATE INDEX IF NOT EXISTS idx_records_space_hash ON records(space, content_sha256) WHERE content_sha256 != ''",
            "CREATE INDEX IF NOT EXISTS idx_records_space_updated ON records(space, status, epistemic, kind, updated_at DESC)",
            "CREATE INDEX IF NOT EXISTS idx_record_history_rec ON record_history(record_id, version DESC)",
            "CREATE INDEX IF NOT EXISTS idx_redactions_target ON redactions(space, target_type, target_id)",
            "CREATE INDEX IF NOT EXISTS idx_tombstones_space_target ON content_tombstones(space, target_id)",
            "CREATE INDEX IF NOT EXISTS idx_tombstones_space_hash ON content_tombstones(space, content_sha256)",
            "CREATE INDEX IF NOT EXISTS idx_write_log_target ON write_log(space, target_type, target_id, seq DESC)",
            "CREATE INDEX IF NOT EXISTS idx_recall_receipts_created ON recall_receipts(created_at DESC)",
        ):
            con.execute(ddl)

        # 6. Rebuild 7-column space-isolated search_fts
        con.execute("DROP TABLE IF EXISTS search_fts")
        con.execute(
            """
            CREATE VIRTUAL TABLE search_fts USING fts5(
                entity UNINDEXED,
                ref_id UNINDEXED,
                space UNINDEXED,
                project_id UNINDEXED,
                kind UNINDEXED,
                title,
                body,
                tokenize = 'unicode61'
            )
            """
        )
        for p in con.execute("SELECT id, space, title, description FROM projects WHERE status = 'active'").fetchall():
            con.execute(
                "INSERT INTO search_fts (entity, ref_id, space, project_id, kind, title, body) VALUES ('project', ?, ?, ?, 'project', ?, ?)",
                (p["id"], p["space"], p["id"], p["title"], p["description"]),
            )
        for f in con.execute(
            "SELECT key, space, project_id, value, unit, quote FROM facts WHERE status IN ('current', 'disputed') AND epistemic = 'settled'"
        ).fetchall():
            fkey = str(f["key"])
            con.execute(
                "INSERT INTO search_fts (entity, ref_id, space, project_id, kind, title, body) VALUES ('fact', ?, ?, ?, 'fact', ?, ?)",
                (
                    fkey,
                    f["space"],
                    f["project_id"],
                    f"{fkey} {fkey.replace('.', ' ').replace('_', ' ')}",
                    f"{f['value']} {f['unit']} {f['quote']}".strip(),
                ),
            )
        for r in con.execute(
            "SELECT id, space, project_id, kind, title, body, next_step, subject, keys_json, tags_json "
            "FROM records WHERE status IN ('active', 'open', 'waiting', 'done', 'parked', 'disputed') AND epistemic = 'settled'"
        ).fetchall():
            con.execute(
                "INSERT INTO search_fts (entity, ref_id, space, project_id, kind, title, body) VALUES ('record', ?, ?, ?, ?, ?, ?)",
                (r["id"], r["space"], r["project_id"], r["kind"], r["title"], f"{r['body']} {r['next_step']}".strip()),
            )
        for s in con.execute("SELECT id, kind, title, content FROM sources WHERE redacted_at IS NULL").fetchall():
            sid = str(s["id"])
            if sid in source_spaces:
                sp = source_spaces[sid]
                pid = source_projects.get(sid, sp if sp in ("personal", "work") else "general")
            else:
                ref_row = con.execute(
                    "SELECT space, project_id FROM facts WHERE source_id = ? LIMIT 1", (sid,)
                ).fetchone() or con.execute(
                    "SELECT space, project_id FROM records WHERE source_id = ? LIMIT 1", (sid,)
                ).fetchone()
                if ref_row is not None:
                    sp = str(ref_row["space"])
                    pid = str(ref_row["project_id"])
                else:
                    sp = "general"
                    pid = "general"
            con.execute(
                "INSERT INTO search_fts (entity, ref_id, space, project_id, kind, title, body) VALUES ('source', ?, ?, ?, ?, ?, ?)",
                (sid, sp, pid, s["kind"], s["title"], s["content"]),
            )

        fk_issues = con.execute("PRAGMA foreign_key_check").fetchall()
        if fk_issues:
            raise MigrationError(f"foreign key check failed after v2 migration: {len(fk_issues)} violation(s)")

        con.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
        con.commit()
        return {
            "migrated": True,
            "from_version": 1,
            "to_version": SCHEMA_VERSION,
            "rows_migrated": {
                "projects": len(proj_spaces),
                "facts": len(old_facts),
                "fact_history": migrated_fact_history_count,
                "records": len(old_recs),
            },
        }
    except Exception:
        if con.in_transaction:
            con.rollback()
        raise
    finally:
        try:
            con.execute("PRAGMA foreign_keys = ON")
        except sqlite3.Error:
            pass


def migrate_instance(instance_dir: str | Path, *, backup: bool = True) -> dict:
    """Safely migrate an on-disk brill-brain SQLite instance from v1 to v2 with optional .v1.bak snapshot."""
    root = Path(instance_dir).expanduser().resolve()
    db = root / "brain.sqlite3"
    if not db.is_file():
        raise MigrationError(f"brain database not found at {db}")
    con = sqlite3.connect(str(db), timeout=5.0)
    con.row_factory = sqlite3.Row
    try:
        ver = schema_version(con)
        if ver == SCHEMA_VERSION:
            return {
                "migrated": False,
                "from_version": ver,
                "to_version": SCHEMA_VERSION,
                "backup_path": None,
                "rows_migrated": {},
            }
        if ver > SCHEMA_VERSION:
            raise MigrationError(f"unsupported schema version {ver}; upgrade brill-brain")
        bak_path: str | None = None
        if backup:
            bak = root / "brain.sqlite3.v1.bak"
            if not bak.exists():
                dst = sqlite3.connect(str(bak))
                try:
                    con.backup(dst)
                finally:
                    dst.close()
                try:
                    os.chmod(bak, 0o600)
                except OSError:
                    pass
            bak_path = str(bak)
        res = migrate_v1_to_v2(con)
        res["backup_path"] = bak_path
        return res
    finally:
        con.close()
