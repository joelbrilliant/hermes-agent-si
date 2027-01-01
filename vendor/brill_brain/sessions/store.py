"""SQLite storage, secret scrubbing (messages AND titles/metadata), FTS5 search,
and ledger-synced tombstoning for past sessions.
"""
from __future__ import annotations

import json
import os
import re
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import unquote, urlparse

from brill_brain import wording
from brill_brain.config import load_config
from brill_brain.sessions.adapters import (
    ADAPTER_VERSION,
    SECRET_PATTERNS as _SECRET_PATTERNS,
    UNSAFE_CWD_SENTINEL,
    SessionDescriptor,
    SessionRoots,
    contains_secret,
    discover_sources,
    load_messages,
    single_line,
)
from brill_brain.store import (
    SESSIONS_FILENAME,
    StoreError,
    complete_pending_physical_scrub,
    connect_ro as connect_ledger_ro,
    has_pending_physical_scrub,
    mark_pending_physical_scrub_in_tx,
    utc_now,
)

_SESSIONS_SCHEMA = """
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS sessions (
    id                TEXT PRIMARY KEY,
    harness           TEXT NOT NULL,
    session_id        TEXT NOT NULL,
    native_session_id TEXT NOT NULL DEFAULT '',
    source_path       TEXT NOT NULL,
    fingerprint       TEXT NOT NULL,
    title             TEXT NOT NULL,
    cwd               TEXT NOT NULL DEFAULT '',
    cwds_json         TEXT NOT NULL DEFAULT '[]',
    started_at        REAL NOT NULL DEFAULT 0,
    updated_at        REAL NOT NULL DEFAULT 0,
    message_count     INTEGER NOT NULL DEFAULT 0,
    adapter_version   INTEGER NOT NULL DEFAULT 1
);

CREATE TABLE IF NOT EXISTS messages (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    session_fk TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    seq        INTEGER NOT NULL,
    msg_key    TEXT NOT NULL,
    role       TEXT NOT NULL,
    content    TEXT NOT NULL,
    timestamp  REAL NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS forgotten_sessions (
    id           TEXT PRIMARY KEY,
    forgotten_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS maintenance_state (
    key        TEXT PRIMARY KEY,
    value      TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_messages_session ON messages(session_fk, seq);
CREATE INDEX IF NOT EXISTS idx_sessions_updated ON sessions(updated_at DESC);

CREATE VIRTUAL TABLE IF NOT EXISTS messages_fts USING fts5(
    session_fk UNINDEXED,
    seq UNINDEXED,
    role UNINDEXED,
    content,
    tokenize = 'unicode61'
);

PRAGMA user_version = 2;
"""


def sessions_db_path(instance_dir: str | Path) -> Path:
    return Path(instance_dir).expanduser().resolve() / SESSIONS_FILENAME


def _connect_rw(instance_dir: str | Path, *, timeout: float = 5.0) -> sqlite3.Connection:
    path = sessions_db_path(instance_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(str(path), timeout=timeout)
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA foreign_keys = ON")
    con.execute("PRAGMA secure_delete = ON")
    con.execute(f"PRAGMA busy_timeout = {int(timeout * 1000)}")
    con.execute("PRAGMA journal_mode = WAL")
    con.executescript(_SESSIONS_SCHEMA)
    # Upgrade v1/v2 databases cleanly if adapter_version or cwds_json columns were absent
    cols = {r[1] for r in con.execute("PRAGMA table_info(sessions)").fetchall()}
    if "adapter_version" not in cols:
        con.execute("ALTER TABLE sessions ADD COLUMN adapter_version INTEGER NOT NULL DEFAULT 1")
    if "cwds_json" not in cols:
        con.execute("ALTER TABLE sessions ADD COLUMN cwds_json TEXT NOT NULL DEFAULT '[]'")
    try:
        os.chmod(path, 0o600)
    except OSError:
        pass
    return con


def _connect_ro(instance_dir: str | Path) -> sqlite3.Connection | None:
    path = sessions_db_path(instance_dir)
    if not path.is_file():
        return None
    con = sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True, timeout=5.0)
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA busy_timeout = 5000")
    con.execute("PRAGMA query_only = ON")
    return con


def _ledger_forgotten_sessions(instance_dir: str | Path) -> set[str]:
    """Read durable session tombstones from brain.sqlite3.

    B1: Fails closed if brain.sqlite3 cannot be opened or queried so forgotten sessions can
    NEVER become readable or re-imported when the ledger is unreadable or corrupt.
    """
    try:
        lcon = connect_ledger_ro(instance_dir)
    except Exception as exc:
        raise StoreError(f"cannot verify session tombstones in brain.sqlite3: {exc}") from exc
    try:
        rows = lcon.execute("SELECT target_id FROM redactions WHERE target_type = 'session'").fetchall()
        return {r["target_id"] for r in rows}
    except sqlite3.Error as exc:
        raise StoreError(f"cannot read session tombstones from brain.sqlite3: {exc}") from exc
    finally:
        lcon.close()


def _scrub_sessions_fts_and_vacuum(con: sqlite3.Connection, *, rebuild_fts: bool = True) -> tuple[bool, str]:
    """Physically purge deleted tokens from FTS5 shadow tables (`messages_fts_data`) and WAL/DB pages.

    H1/H4 (crash-safe & CAS-guarded): Persists a unique `pending_physical_scrub` generation INSIDE the commit
    transaction BEFORE compaction, then clears ONLY that exact generation after verified VACUUM + checkpoint.
    """
    gen: str | None = None
    if rebuild_fts:
        gen = mark_pending_physical_scrub_in_tx(con, "pending session physical scrub")
        con.execute("INSERT INTO messages_fts(messages_fts) VALUES('rebuild')")
        con.commit()
    elif con.in_transaction:
        con.commit()
    return complete_pending_physical_scrub(con, expected_gen=gen)


def session_exists(instance_dir: str | Path, session_id: str) -> bool:
    sid = session_id.split("#", 1)[0].strip()
    con = _connect_ro(instance_dir)
    if con is None:
        return False
    try:
        row = con.execute("SELECT 1 FROM sessions WHERE id = ?", (sid,)).fetchone()
        return row is not None
    finally:
        con.close()


def _roots_from_config(instance_dir: str | Path) -> SessionRoots:
    cfg = load_config(instance_dir)
    ov = {
        "claude_root": cfg.sessions.claude_root,
        "codex_root": cfg.sessions.codex_root,
        "grok_root": cfg.sessions.grok_root,
        "hermes_db": cfg.sessions.hermes_db,
        "antigravity_root": cfg.sessions.antigravity_root,
    }
    return SessionRoots.default(
        antigravity_profiles=cfg.sessions.antigravity_profiles,
        overrides={k: v for k, v in ov.items() if v},
    )


def _safe_title(desc: SessionDescriptor, kept_messages: list) -> str:
    """Derive a clean, secret-free session title strictly from retained dialogue or safe metadata."""
    # Prefer the raw adapter title ONLY if it contains no secret and no T3 wrapper tag and matches retained dialogue
    if (
        desc.title
        and not contains_secret(desc.title)
        and "<t3_code_instructions>" not in desc.title.lower()
        and any(m.role == "user" for m in kept_messages)
    ):
        # For Grok/Hermes explicit generated titles, keep if secret-free; for transcript-derived titles, derive from retained user turn!
        if desc.harness in ("grok", "hermes") and desc.title != desc.session_id:
            return single_line(desc.title)
    for m in kept_messages:
        if m.role == "user" and not contains_secret(m.content):
            return single_line(m.content)
    for m in kept_messages:
        if not contains_secret(m.content):
            return single_line(m.content)
    return f"{desc.harness} session"


def _normalize_cwd_path(raw: str | None) -> Path | None:
    s = str(raw or "").strip()
    if not s:
        return None
    if s.lower().startswith("file://"):
        parsed = urlparse(s)
        s = unquote(parsed.path or "")
        if not s:
            return None
    try:
        return Path(s).expanduser().resolve()
    except OSError:
        return None


def _path_under_prefix(candidate: Path, prefix: Path) -> bool:
    if candidate == prefix or prefix in candidate.parents:
        return True
    c_low = str(candidate).lower().rstrip("/")
    p_low = str(prefix).lower().rstrip("/")
    return c_low == p_low or c_low.startswith(p_low + "/")


def _extract_cwds(cwd: str | None, cwds: tuple[str, ...] | list[str] = ()) -> tuple[str, ...]:
    out: list[str] = []
    seen: set[str] = set()
    for raw in (cwd, *cwds):
        s = str(raw or "").strip()
        if s and s not in seen:
            seen.add(s)
            out.append(s)
    return tuple(out)


def _decode_cwds_json(raw: str | None) -> tuple[str, ...]:
    if not raw:
        return ()
    try:
        loaded = json.loads(raw)
        if isinstance(loaded, list):
            return tuple(str(x).strip() for x in loaded if isinstance(x, str) and x.strip())
    except ValueError:
        pass
    return ()


def _cwd_allowed(
    cwd_or_cwds: str | tuple[str, ...] | list[str] | None,
    *,
    include_prefixes: tuple[Path, ...],
    exclude_prefixes: tuple[Path, ...],
) -> bool:
    if not include_prefixes and not exclude_prefixes:
        return True
    if isinstance(cwd_or_cwds, str) or cwd_or_cwds is None:
        raw_list: tuple[str, ...] = (cwd_or_cwds,) if cwd_or_cwds else ()
    else:
        raw_list = tuple(cwd_or_cwds)
    if not raw_list:
        # Fail closed whenever workspace boundaries are configured and the session has no recorded cwd.
        return False
    paths: list[Path] = []
    for raw in raw_list:
        if raw == UNSAFE_CWD_SENTINEL:
            # A secret-shaped cwd could not be retained safely -> fail closed under workspace boundaries!
            return False
        cand = _normalize_cwd_path(raw)
        if cand is None:
            return False
        paths.append(cand)
    if exclude_prefixes and any(
        _path_under_prefix(cand, pref) for cand in paths for pref in exclude_prefixes
    ):
        return False
    if include_prefixes and any(
        not any(_path_under_prefix(cand, pref) for pref in include_prefixes) for cand in paths
    ):
        return False
    return True


def sync_sessions(
    instance_dir: str | Path,
    *,
    roots: SessionRoots | None = None,
    force: bool = False,
) -> dict:
    """Incrementally index local harness sessions with per-session caching, secret scrubbing, and atomic tombstone checks."""
    cfg = load_config(instance_dir)
    if not cfg.sessions.record and not force:
        return {"status": "disabled", "sessions_indexed": 0, "messages_indexed": 0, "skipped_secrets": 0}

    use_roots = roots or _roots_from_config(instance_dir)
    con = _connect_rw(instance_dir)
    try:
        # Mirror any durable tombstones from brain.sqlite3 (survives backup restore!)
        ledger_fgt = _ledger_forgotten_sessions(instance_dir)
        physical_scrub_ok = True
        physical_scrub_warning = ""
        purged_any = False
        if ledger_fgt:
            now = utc_now()
            for fsid in ledger_fgt:
                had_rows = (
                    con.execute("SELECT 1 FROM sessions WHERE id = ? LIMIT 1", (fsid,)).fetchone() is not None
                    or con.execute("SELECT 1 FROM messages WHERE session_fk = ? LIMIT 1", (fsid,)).fetchone() is not None
                    or con.execute("SELECT 1 FROM messages_fts WHERE session_fk = ? LIMIT 1", (fsid,)).fetchone() is not None
                )
                con.execute("INSERT OR IGNORE INTO forgotten_sessions (id, forgotten_at) VALUES (?, ?)", (fsid, now))
                con.execute("DELETE FROM messages_fts WHERE session_fk = ?", (fsid,))
                con.execute("DELETE FROM messages WHERE session_fk = ?", (fsid,))
                con.execute("DELETE FROM sessions WHERE id = ?", (fsid,))
                if had_rows:
                    purged_any = True
            if purged_any:
                physical_scrub_ok, detail = _scrub_sessions_fts_and_vacuum(con, rebuild_fts=True)
                if not physical_scrub_ok:
                    physical_scrub_warning = detail
            else:
                con.commit()
        if not purged_any and has_pending_physical_scrub(con) is not None:
            physical_scrub_ok, detail = _scrub_sessions_fts_and_vacuum(con, rebuild_fts=True)
            if not physical_scrub_ok:
                physical_scrub_warning = detail

        # Enforce configured workspace CWD boundaries: retroactively purge any pre-existing excluded sessions!
        include_prefixes = tuple(
            p for p in (_normalize_cwd_path(x) for x in cfg.sessions.include_cwd_prefixes) if p is not None
        )
        exclude_prefixes = tuple(
            p for p in (_normalize_cwd_path(x) for x in cfg.sessions.exclude_cwd_prefixes) if p is not None
        )
        purged_excluded = 0
        if include_prefixes or exclude_prefixes:
            violating: list[str] = []
            for r in con.execute("SELECT id, cwd, cwds_json, adapter_version, source_path FROM sessions").fetchall():
                cwds_all = _extract_cwds(r["cwd"], _decode_cwds_json(r["cwds_json"]))
                if not _cwd_allowed(cwds_all, include_prefixes=include_prefixes, exclude_prefixes=exclude_prefixes):
                    violating.append(str(r["id"]))
                elif int(r["adapter_version"] or 0) < ADAPTER_VERSION:
                    # Legacy pre-v5 rows only captured the first cwd; if the source transcript is gone,
                    # we cannot verify later cwds -> fail closed and purge.
                    sp = str(r["source_path"] or "")
                    if not sp or not Path(sp).is_file():
                        violating.append(str(r["id"]))
            if violating:
                con.execute("BEGIN IMMEDIATE")
                for sid in violating:
                    con.execute("DELETE FROM messages_fts WHERE session_fk = ?", (sid,))
                    con.execute("DELETE FROM messages WHERE session_fk = ?", (sid,))
                    con.execute("DELETE FROM sessions WHERE id = ?", (sid,))
                purged_excluded = len(violating)
                mark_pending_physical_scrub_in_tx(con, f"purged {purged_excluded} excluded session(s)")
                con.commit()
                physical_scrub_ok, detail = _scrub_sessions_fts_and_vacuum(con, rebuild_fts=True)
                if not physical_scrub_ok:
                    physical_scrub_warning = detail

        # Key cache by full_id (per-session!) AND by source_path for single-session transcript files.
        known_by_id: dict[str, SessionDescriptor] = {}
        known_by_path: dict[str, SessionDescriptor] = {}
        for row in con.execute("SELECT * FROM sessions").fetchall():
            row_cwds = _extract_cwds(row["cwd"], _decode_cwds_json(row["cwds_json"]))
            d = SessionDescriptor(
                harness=row["harness"],
                session_id=row["session_id"],
                source_path=row["source_path"],
                fingerprint=row["fingerprint"],
                title=row["title"],
                cwd=row["cwd"],
                started_at=float(row["started_at"]),
                updated_at=float(row["updated_at"]),
                native_session_id=row["native_session_id"],
                adapter_version=int(row["adapter_version"]),
                cwds=row_cwds,
            )
            known_by_id[row["id"]] = d
            if row["harness"] != "hermes":
                known_by_path[row["source_path"]] = d

        descriptors, errors = discover_sources(use_roots, known=known_by_path)

        indexed_sessions = 0
        indexed_messages = 0
        skipped_secrets = 0
        skipped_excluded = 0
        purged_during_loop = False

        for desc in descriptors:
            full_id = f"{desc.harness}:{desc.session_id}"
            desc_cwds = _extract_cwds(desc.cwd, desc.cwds)
            if not _cwd_allowed(desc_cwds, include_prefixes=include_prefixes, exclude_prefixes=exclude_prefixes):
                skipped_excluded += 1
                if full_id in known_by_id:
                    con.execute("BEGIN IMMEDIATE")
                    con.execute("DELETE FROM messages_fts WHERE session_fk = ?", (full_id,))
                    con.execute("DELETE FROM messages WHERE session_fk = ?", (full_id,))
                    con.execute("DELETE FROM sessions WHERE id = ?", (full_id,))
                    purged_excluded += 1
                    purged_during_loop = True
                    mark_pending_physical_scrub_in_tx(con, f"purged newly excluded session {full_id}")
                    con.commit()
                    known_by_id.pop(full_id, None)
                continue
            prev = known_by_id.get(full_id)
            if (
                prev is not None
                and prev.fingerprint == desc.fingerprint
                and prev.adapter_version >= ADAPTER_VERSION
                and "<t3_code_instructions>" not in (prev.title or "").lower()
                and not contains_secret(prev.title or "")
            ):
                continue

            raw_msgs = load_messages(desc)
            kept = []
            for m in raw_msgs:
                if contains_secret(m.content):
                    skipped_secrets += 1
                    continue
                kept.append(m)

            safe_title = _safe_title(desc, kept)
            safe_cwd = "" if (desc.cwd == UNSAFE_CWD_SENTINEL or contains_secret(desc.cwd or "")) else (desc.cwd or "")
            safe_cwds = [
                UNSAFE_CWD_SENTINEL if (c == UNSAFE_CWD_SENTINEL or contains_secret(c)) else c
                for c in desc_cwds
            ]

            # Atomic re-check of tombstones inside BEGIN IMMEDIATE so an interleaved `forget` NEVER loses!
            con.execute("BEGIN IMMEDIATE")
            is_fgt = con.execute("SELECT 1 FROM forgotten_sessions WHERE id = ?", (full_id,)).fetchone() is not None
            if not is_fgt and full_id in _ledger_forgotten_sessions(instance_dir):
                con.execute("INSERT OR IGNORE INTO forgotten_sessions (id, forgotten_at) VALUES (?, ?)", (full_id, utc_now()))
                is_fgt = True
            if is_fgt:
                con.commit()
                continue

            con.execute("DELETE FROM messages_fts WHERE session_fk = ?", (full_id,))
            con.execute("DELETE FROM messages WHERE session_fk = ?", (full_id,))
            con.execute(
                """
                INSERT OR REPLACE INTO sessions (
                    id, harness, session_id, native_session_id, source_path, fingerprint,
                    title, cwd, cwds_json, started_at, updated_at, message_count, adapter_version
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    full_id, desc.harness, desc.session_id, desc.native_session_id,
                    desc.source_path, desc.fingerprint, safe_title, safe_cwd,
                    json.dumps(safe_cwds),
                    desc.started_at, desc.updated_at, len(kept), ADAPTER_VERSION,
                ),
            )
            for idx, m in enumerate(kept, start=1):
                con.execute(
                    "INSERT INTO messages (session_fk, seq, msg_key, role, content, timestamp) VALUES (?, ?, ?, ?, ?, ?)",
                    (full_id, idx, m.message_key, m.role, m.content, m.timestamp),
                )
                con.execute(
                    "INSERT INTO messages_fts (session_fk, seq, role, content) VALUES (?, ?, ?, ?)",
                    (full_id, idx, m.role, m.content),
                )
            con.commit()
            indexed_sessions += 1
            indexed_messages += len(kept)

        if purged_during_loop or has_pending_physical_scrub(con) is not None:
            physical_scrub_ok, detail = _scrub_sessions_fts_and_vacuum(con, rebuild_fts=True)
            if not physical_scrub_ok:
                physical_scrub_warning = detail

        totals = sessions_status(instance_dir)
    finally:
        con.close()

    return {
        "status": "synced",
        "sessions_indexed": indexed_sessions,
        "messages_indexed": indexed_messages,
        "skipped_secrets": skipped_secrets,
        "skipped_excluded": skipped_excluded,
        "purged_excluded": purged_excluded,
        "physical_scrub_complete": physical_scrub_ok,
        **({"physical_scrub_warning": physical_scrub_warning} if physical_scrub_warning else {}),
        "totals": totals,
        "root_errors": errors,
    }


def sessions_status(instance_dir: str | Path, *, check_integrity: bool = False) -> dict:
    """Return fast O(1) session counts for TOC/status, with optional full PRAGMA integrity_check for doctor."""
    fgt_ledger = len(_ledger_forgotten_sessions(instance_dir))
    con = _connect_ro(instance_dir)
    if con is None:
        return {"sessions": 0, "messages": 0, "forgotten": fgt_ledger, "by_harness": {}, "integrity": "absent", "pending_physical_scrub": None}
    try:
        integ = str(con.execute("PRAGMA integrity_check").fetchone()[0]) if check_integrity else "skipped"
        sess_n = int(con.execute("SELECT count(*) FROM sessions").fetchone()[0])
        msg_n = int(con.execute("SELECT count(*) FROM messages").fetchone()[0])
        fgt_n = int(con.execute("SELECT count(*) FROM forgotten_sessions").fetchone()[0])
        by_h = {
            r["harness"]: int(r["n"])
            for r in con.execute("SELECT harness, count(*) AS n FROM sessions GROUP BY harness").fetchall()
        }
        pending_scrub = has_pending_physical_scrub(con)
    finally:
        con.close()
    return {
        "sessions": sess_n,
        "messages": msg_n,
        "forgotten": fgt_n,
        "by_harness": by_h,
        "integrity": integ,
        "pending_physical_scrub": pending_scrub,
    }


def _unpurged_forgotten_sessions(instance_dir: str | Path, con: sqlite3.Connection) -> list[str]:
    """Return any ledger-tombstoned session IDs still present anywhere in sessions.sqlite3."""
    suppressed = _ledger_forgotten_sessions(instance_dir)
    if not suppressed:
        return []
    pending: set[str] = set()
    ids = sorted(suppressed)
    marks = ",".join("?" for _ in ids)
    for sql in (
        f"SELECT id FROM sessions WHERE id IN ({marks})",
        f"SELECT DISTINCT session_fk FROM messages WHERE session_fk IN ({marks})",
        f"SELECT DISTINCT session_fk FROM messages_fts WHERE session_fk IN ({marks})",
    ):
        try:
            for row in con.execute(sql, ids).fetchall():
                pending.add(str(row[0]))
        except sqlite3.Error:
            # Fail closed if archive tables are unreadable while tombstones exist.
            return ids
    return sorted(pending)


def _match_terms_in(text: str, terms: tuple[str, ...]) -> bool:
    folded = f" {wording.phrase(text)} "
    return any(f" {p} " in folded for t in terms if (p := wording.phrase(t)))


def search_sessions(instance_dir: str | Path, query: str, *, limit: int = 5) -> list[dict]:
    # B1: verify ledger tombstones first (fails closed if brain.sqlite3 is inaccessible)
    suppressed = _ledger_forgotten_sessions(instance_dir)
    con = _connect_ro(instance_dir)
    if con is None:
        return []
    groups = wording.query_groups(query, max_groups=6)
    if not groups:
        raw = [w for w in wording.words(query) if len(w) >= 2][:6]
        groups = [((w,), ()) for w in raw]
    if not groups:
        con.close()
        return []

    def _expr(req_all: bool, *, literal_only: bool = False) -> str:
        clauses = []
        for lit, syns in groups:
            # M6: preserve full bounded forms & synonyms (do not slice away camel_split, deck, preserve, or organise!)
            pool = lit if literal_only else (*lit, *syns)
            terms = [f'"{t.replace(chr(34), "")}"' for t in pool if t]
            if terms:
                clauses.append("(" + " OR ".join(terms) + ")" if len(terms) > 1 else terms[0])
        return (" AND " if req_all else " OR ").join(clauses)

    grouped: dict[str, dict] = {}
    try:
        passes: list[tuple[bool, bool]] = [(True, True), (True, False)]
        if len(groups) > 1:
            passes.append((False, False))
        fetch_cap = max(limit * 8, 32)
        for req_all, lit_only in passes:
            expr = _expr(req_all, literal_only=lit_only)
            if not expr:
                continue
            try:
                rows = con.execute(
                    """
                    SELECT m.session_fk, m.seq, m.role, m.content AS raw_content,
                           snippet(messages_fts, 3, '[', ']', '...', 28) AS text,
                           bm25(messages_fts) AS rank,
                           s.title, s.harness, s.updated_at
                    FROM messages_fts m
                    JOIN sessions s ON s.id = m.session_fk
                    WHERE messages_fts MATCH ?
                    ORDER BY rank LIMIT ?
                    """,
                    (expr, fetch_cap),
                ).fetchall()
            except sqlite3.OperationalError:
                rows = []
            for r in rows:
                sid = r["session_fk"]
                if sid in suppressed:
                    continue
                combined = f"{r['title'] or ''} {r['raw_content'] or ''}"
                lit_groups = sum(1 for lit, _syns in groups if _match_terms_in(combined, lit))
                syn_groups = sum(1 for lit, syns in groups if not _match_terms_in(combined, lit) and _match_terms_in(combined, syns))
                matched_groups = lit_groups + syn_groups
                bm25_pos = max(0.0, -float(r["rank"]))
                updated_ts = float(r["updated_at"] or 0.0)
                score_key = (
                    1 if matched_groups >= len(groups) else 0,
                    matched_groups,
                    lit_groups,
                    bm25_pos,
                    updated_ts,
                )
                entry = grouped.get(sid)
                if entry is None:
                    dt = datetime.fromtimestamp(updated_ts, tz=timezone.utc).strftime("%Y-%m-%d")
                    entry = {
                        "id": f"{sid}#{r['seq']}",
                        "session_id": sid,
                        "harness": r["harness"],
                        "title": r["title"],
                        "date": dt,
                        "excerpts": [],
                        "_score_key": score_key,
                        "_seen_seq": set(),
                    }
                    grouped[sid] = entry
                elif score_key > entry["_score_key"]:
                    entry["_score_key"] = score_key
                    entry["id"] = f"{sid}#{r['seq']}"
                seq_num = int(r["seq"])
                if seq_num not in entry["_seen_seq"] and len(entry["excerpts"]) < 3:
                    entry["_seen_seq"].add(seq_num)
                    entry["excerpts"].append({"n": seq_num, "role": r["role"], "text": r["text"]})
    finally:
        con.close()

    ranked = sorted(grouped.values(), key=lambda e: e["_score_key"], reverse=True)[:limit]
    return [
        {k: v for k, v in item.items() if not k.startswith("_")}
        for item in ranked
    ]


def get_session(instance_dir: str | Path, session_id: str, *, max_messages: int = 100) -> dict:
    sid = session_id.split("#", 1)[0].strip()
    if sid in _ledger_forgotten_sessions(instance_dir):
        return {"entity": "session", "found": False, "item": None}
    con = _connect_ro(instance_dir)
    if con is None:
        return {"entity": "session", "found": False, "item": None}
    try:
        sess = con.execute("SELECT * FROM sessions WHERE id = ?", (sid,)).fetchone()
        if sess is None:
            return {"entity": "session", "found": False, "item": None}
        msgs = con.execute(
            "SELECT seq, role, content, timestamp FROM messages WHERE session_fk = ? ORDER BY seq LIMIT ?",
            (sid, max_messages),
        ).fetchall()
    finally:
        con.close()
    return {
        "entity": "session",
        "found": True,
        "item": {**dict(sess), "messages": [dict(m) for m in msgs]},
    }


def forget_session(instance_dir: str | Path, session_id: str, *, timeout: float = 5.0) -> dict:
    """Remove a session, tombstone it, and physically rebuild FTS5 + VACUUM + checkpoint, reporting honestly if a reader blocks compaction."""
    sid = session_id.split("#", 1)[0].strip()
    con = _connect_rw(instance_dir, timeout=timeout)
    try:
        con.execute("BEGIN IMMEDIATE")
        con.execute("DELETE FROM messages_fts WHERE session_fk = ?", (sid,))
        con.execute("DELETE FROM messages WHERE session_fk = ?", (sid,))
        con.execute("DELETE FROM sessions WHERE id = ?", (sid,))
        con.execute(
            "INSERT OR IGNORE INTO forgotten_sessions (id, forgotten_at) VALUES (?, ?)",
            (sid, utc_now()),
        )
        physical_ok, detail = _scrub_sessions_fts_and_vacuum(con, rebuild_fts=True)
    finally:
        con.close()
    return {
        "status": "forgotten",
        "id": sid,
        "physical_scrub_complete": physical_ok,
        "physical_scrub_detail": detail,
    }


_ALLOWED_SESSION_TABLES = frozenset({"sessions", "messages", "messages_fts", "forgotten_sessions"})
_FTS_SHADOW_TABLES = frozenset({
    "messages_fts_config",
    "messages_fts_data",
    "messages_fts_idx",
    "messages_fts_content",
    "messages_fts_docsize",
})
_FORBIDDEN_SQL_IDENT_RE = re.compile(
    r"\b(?:messages_fts_(?:data|idx|content|docsize|config)|sqlite_(?:temp_)?(?:master|schema)|pragma_[A-Za-z0-9_]+)\b",
    re.IGNORECASE,
)


def _strip_sql_literals_and_comments(sql: str) -> str:
    """Replace single-quoted string literals and SQL comments with spaces for safe identifier scanning."""
    out: list[str] = []
    i = 0
    n = len(sql)
    while i < n:
        ch = sql[i]
        if ch == "'":
            out.append(" ")
            i += 1
            while i < n:
                if sql[i] == "'":
                    if i + 1 < n and sql[i + 1] == "'":
                        i += 2
                        continue
                    i += 1
                    break
                i += 1
            continue
        if ch == "-" and i + 1 < n and sql[i + 1] == "-":
            out.append(" ")
            i += 2
            while i < n and sql[i] != "\n":
                i += 1
            continue
        if ch == "/" and i + 1 < n and sql[i + 1] == "*":
            out.append(" ")
            i += 2
            while i + 1 < n and not (sql[i] == "*" and sql[i + 1] == "/"):
                i += 1
            i += 2
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def sessions_query(instance_dir: str | Path, sql: str, *, limit: int = 50) -> dict:
    """Strictly read-only SQL query over approved logical session tables.

    B1: Fails closed if brain.sqlite3 tombstones cannot be read.
    H3: Performs ZERO writes (never mutates sessions.sqlite3 on MCP read).
    H4: Restricts SQL strictly to logical tables (`sessions`, `messages`, `messages_fts`, `forgotten_sessions`),
        blocking FTS5 shadow tables (`messages_fts_data`, etc.) and catalog tables.
    """
    q = str(sql or "").strip()
    if not q or not re.match(r"^(?:SELECT|WITH)\b", q, re.IGNORECASE) or ";" in q.rstrip(";"):
        raise ValueError("sessions_query allows a single read-only SELECT or WITH statement")

    stripped_sql = _strip_sql_literals_and_comments(q.rstrip(";"))
    if _FORBIDDEN_SQL_IDENT_RE.search(stripped_sql):
        raise ValueError(
            "sessions_query only allows logical tables (sessions, messages, messages_fts, forgotten_sessions); "
            "shadow and catalog tables are not permitted"
        )
    uses_fts = bool(re.search(r"\bmessages_fts\b", stripped_sql, re.IGNORECASE))

    # B1: verify ledger tombstones BEFORE touching archive (fails closed on unreadable brain.sqlite3)
    suppressed = _ledger_forgotten_sessions(instance_dir)

    con = _connect_ro(instance_dir)
    if con is None:
        return {"rows": [], "count": 0}
    try:
        if suppressed:
            pending = _unpurged_forgotten_sessions(instance_dir, con)
            if pending:
                raise RuntimeError(
                    "sessions_query is blocked while forgotten session purge is pending "
                    f"({len(pending)} session(s)); run `brill-brain sessions sync` or `brill-brain forget` to finish purging"
                )

        def _authorizer(action, arg1, arg2, dbname, source):
            if action in (sqlite3.SQLITE_SELECT, sqlite3.SQLITE_FUNCTION):
                return sqlite3.SQLITE_OK
            if action == sqlite3.SQLITE_PRAGMA and arg1 == "data_version":
                return sqlite3.SQLITE_OK
            if action == sqlite3.SQLITE_READ:
                if arg1 in _ALLOWED_SESSION_TABLES:
                    return sqlite3.SQLITE_OK
                if uses_fts and arg1 in _FTS_SHADOW_TABLES:
                    return sqlite3.SQLITE_OK
                return sqlite3.SQLITE_DENY
            return sqlite3.SQLITE_DENY

        con.set_authorizer(_authorizer)
        rows = [dict(r) for r in con.execute(q.rstrip(";")).fetchmany(max(1, min(int(limit), 200)))]
    finally:
        con.close()
    return {"rows": rows, "count": len(rows)}
