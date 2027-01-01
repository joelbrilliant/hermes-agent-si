"""SQLite storage lifecycle, safe connections, initialization, and backups."""
from __future__ import annotations

import hashlib
import json
import os
import re
import secrets
import sqlite3
import tarfile
import tempfile
import tomllib
from datetime import datetime, timezone
from importlib.resources import files
from pathlib import Path

from brill_brain import SCHEMA_VERSION, __version__
from brill_brain.config import (
    BrainConfig,
    default_ledger_name,
    load_config,
    local_timezone,
    render_brain_toml,
    render_router_md,
    sanitize_name,
)
from brill_brain.migrations import MigrationError, migrate_instance, migrate_v1_to_v2, schema_version

DB_FILENAME = "brain.sqlite3"
SESSIONS_FILENAME = "sessions.sqlite3"


class StoreError(Exception):
    """Raised on database initialization, migration, or integrity errors."""


def utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).strftime("%Y-%m-%dT%H:%M:%SZ")


def db_path(instance_dir: str | Path) -> Path:
    return Path(instance_dir).expanduser().resolve() / DB_FILENAME


def _chmod_private(path: Path) -> None:
    try:
        os.chmod(path, 0o600)
    except OSError:
        pass


def connect_rw(instance_dir: str | Path, *, auto_migrate: bool = True) -> sqlite3.Connection:
    path = db_path(instance_dir)
    if not path.is_file():
        raise StoreError(f"brain database not found at {path}; run `brill-brain init` first")
    con = sqlite3.connect(str(path), timeout=5.0)
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA foreign_keys = ON")
    con.execute("PRAGMA secure_delete = ON")
    con.execute("PRAGMA busy_timeout = 5000")
    con.execute("PRAGMA journal_mode = WAL")
    ver = schema_version(con)
    if ver > SCHEMA_VERSION:
        con.close()
        raise StoreError(f"unsupported schema version {ver}; upgrade brill-brain")
    if ver == 1:
        if auto_migrate:
            con.close()
            try:
                migrate_instance(instance_dir, backup=True)
            except MigrationError as exc:
                raise StoreError(str(exc)) from exc
            con = sqlite3.connect(str(path), timeout=5.0)
            con.row_factory = sqlite3.Row
            con.execute("PRAGMA foreign_keys = ON")
            con.execute("PRAGMA secure_delete = ON")
            con.execute("PRAGMA busy_timeout = 5000")
            con.execute("PRAGMA journal_mode = WAL")
        else:
            con.close()
            raise StoreError("ledger is schema v1; run `brill-brain migrate` to upgrade to v2")
    return con


def ensure_maintenance_table(con: sqlite3.Connection) -> None:
    con.execute(
        """
        CREATE TABLE IF NOT EXISTS maintenance_state (
            key        TEXT PRIMARY KEY,
            value      TEXT NOT NULL,
            updated_at TEXT NOT NULL
        )
        """
    )


def has_pending_physical_scrub(con: sqlite3.Connection) -> str | None:
    """Return pending physical-scrub reason if recorded in maintenance_state, else None."""
    try:
        row = con.execute(
            "SELECT value FROM maintenance_state WHERE key = 'pending_physical_scrub'"
        ).fetchone()
        if not row:
            return None
        raw = str(row[0])
        try:
            parsed = json.loads(raw)
            if isinstance(parsed, dict) and isinstance(parsed.get("reason"), str):
                return parsed["reason"]
        except ValueError:
            pass
        return raw
    except sqlite3.OperationalError:
        return None


def _read_pending_scrub_gen(con: sqlite3.Connection) -> str | None:
    try:
        row = con.execute(
            "SELECT value FROM maintenance_state WHERE key = 'pending_physical_scrub'"
        ).fetchone()
        if not row:
            return None
        raw = str(row[0])
        try:
            parsed = json.loads(raw)
            if isinstance(parsed, dict) and isinstance(parsed.get("gen"), str):
                return parsed["gen"]
        except ValueError:
            pass
        return raw
    except sqlite3.OperationalError:
        return None


def mark_pending_physical_scrub_in_tx(con: sqlite3.Connection, reason: str = "pending") -> str:
    """Record durable pending physical-scrub intent with a unique CAS generation INSIDE the caller's transaction (H1/H4)."""
    ensure_maintenance_table(con)
    gen = secrets.token_hex(12)
    payload = json.dumps({"gen": gen, "reason": reason}, sort_keys=True)
    con.execute(
        """
        INSERT OR REPLACE INTO maintenance_state (key, value, updated_at)
        VALUES ('pending_physical_scrub', ?, ?)
        """,
        (payload, utc_now()),
    )
    return gen


def set_pending_physical_scrub(con: sqlite3.Connection, reason: str, *, expected_gen: str | None = None) -> None:
    """Update pending_physical_scrub reason without overwriting a newer writer or resurrecting cleared state (M1/L1)."""
    ensure_maintenance_table(con)
    now = utc_now()
    if expected_gen is not None:
        payload = json.dumps({"gen": expected_gen, "reason": reason}, sort_keys=True)
        con.execute("BEGIN IMMEDIATE")
        con.execute(
            """
            UPDATE maintenance_state
            SET value = ?, updated_at = ?
            WHERE key = 'pending_physical_scrub'
              AND (
                CASE WHEN json_valid(value) AND json_type(value) = 'object'
                     THEN json_extract(value, '$.gen') END = ?
                OR value = ?
              )
            """,
            (payload, now, expected_gen, expected_gen),
        )
        con.commit()
        return
    gen = secrets.token_hex(12)
    payload = json.dumps({"gen": gen, "reason": reason}, sort_keys=True)
    con.execute("BEGIN IMMEDIATE")
    con.execute(
        """
        INSERT OR REPLACE INTO maintenance_state (key, value, updated_at)
        VALUES ('pending_physical_scrub', ?, ?)
        """,
        (payload, now),
    )
    con.commit()


def clear_pending_physical_scrub_after_verified_scrub(con: sqlite3.Connection, expected_gen: str) -> bool:
    """CAS-clear pending_physical_scrub ONLY if its generation still matches the one that completed compaction (H1/M1)."""
    con.execute("BEGIN IMMEDIATE")
    ensure_maintenance_table(con)
    cur = con.execute(
        """
        DELETE FROM maintenance_state
        WHERE key = 'pending_physical_scrub'
          AND (
            CASE WHEN json_valid(value) AND json_type(value) = 'object'
                 THEN json_extract(value, '$.gen') END = ?
            OR value = ?
          )
        """,
        (expected_gen, expected_gen),
    )
    con.commit()
    cleared = cur.rowcount > 0
    if cleared:
        try:
            con.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        except sqlite3.OperationalError:
            pass
    return cleared


def complete_pending_physical_scrub(con: sqlite3.Connection, *, expected_gen: str | None = None) -> tuple[bool, str]:
    """Crash-safe, CAS-guarded physical cleanup: never erases a newer concurrent writer's pending scrub generation!"""
    target_gen = expected_gen if expected_gen is not None else _read_pending_scrub_gen(con)
    if target_gen is None:
        return True, "scrubbed"
    ok, detail = run_physical_vacuum_and_checkpoint(con)
    if ok:
        clear_pending_physical_scrub_after_verified_scrub(con, target_gen)
        return True, "scrubbed"
    set_pending_physical_scrub(con, detail, expected_gen=target_gen)
    return False, detail


def run_physical_vacuum_and_checkpoint(con: sqlite3.Connection) -> tuple[bool, str]:
    """Compact free pages (VACUUM) and truncate WAL, verifying zero uncheckpointed frames remain.

    H4: Checks both VACUUM success and `PRAGMA wal_checkpoint(TRUNCATE)` return tuple `(busy, log, checkpointed)`
    so concurrent read-only snapshots never silently report physical deletion complete.
    Uses a short busy_timeout (250 ms) during compaction so active readers don't stall CLI forget for 5 seconds.
    """
    prev_timeout = int(con.execute("PRAGMA busy_timeout").fetchone()[0])
    try:
        con.execute("PRAGMA busy_timeout = 250")
        con.execute("VACUUM")
        row = con.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()
        if row is None:
            return False, "WAL checkpoint returned no status"
        busy, log_frames, ckpt_frames = int(row[0]), int(row[1]), int(row[2])
        if busy != 0 or (log_frames > 0 and ckpt_frames < log_frames):
            return (
                False,
                f"WAL checkpoint incomplete while another reader holds a snapshot "
                f"(busy={busy}, log={log_frames}, checkpointed={ckpt_frames})",
            )
        return True, "scrubbed"
    except sqlite3.OperationalError as exc:
        return False, f"physical compaction deferred while another connection holds a snapshot ({exc})"
    finally:
        try:
            con.execute(f"PRAGMA busy_timeout = {prev_timeout}")
        except sqlite3.Error:
            pass


def connect_ro(instance_dir: str | Path, *, allow_v1: bool = False) -> sqlite3.Connection:
    path = db_path(instance_dir)
    if not path.is_file():
        raise StoreError(f"brain database not found at {path}; run `brill-brain init` first")
    uri = f"{path.resolve().as_uri()}?mode=ro"
    con = sqlite3.connect(uri, uri=True, timeout=5.0)
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA busy_timeout = 5000")
    con.execute("PRAGMA query_only = ON")
    ver = schema_version(con)
    if ver > SCHEMA_VERSION:
        con.close()
        raise StoreError(f"unsupported schema version {ver}; upgrade brill-brain")
    if ver == 1 and not allow_v1:
        con.close()
        raise StoreError("ledger is schema v1; run `brill-brain migrate` or a write command to upgrade to v2")
    return con


def _load_schema_sql() -> str:
    return files("brill_brain").joinpath("schema.sql").read_text(encoding="utf-8")


def _toml_header(line: str) -> str | None:
    """Extract normalized TOML table header (ignoring trailing `# comments`), or None."""
    stripped = line.strip()
    if not stripped.startswith("["):
        return None
    # Strip trailing comment outside brackets
    in_sq = False
    in_dq = False
    for idx, ch in enumerate(stripped):
        if ch == "'" and not in_dq:
            in_sq = not in_sq
        elif ch == '"' and not in_sq and (idx == 0 or stripped[idx - 1] != "\\"):
            in_dq = not in_dq
        elif ch == "#" and not in_sq and not in_dq:
            stripped = stripped[:idx].rstrip()
            break
    if stripped.startswith("[") and stripped.endswith("]"):
        return stripped
    return None


def set_sessions_record(instance_dir: str | Path, enabled: bool) -> None:
    """Persist [sessions] record = true/false cleanly inside an existing brain.toml, validating TOML before replacing."""
    toml_path = Path(instance_dir).expanduser().resolve() / "brain.toml"
    text = toml_path.read_text(encoding="utf-8")
    # Ensure existing file is valid TOML before mutating
    try:
        tomllib.loads(text)
    except tomllib.TOMLDecodeError as exc:
        raise StoreError(f"existing {toml_path} is not valid TOML: {exc}") from exc

    target_val = "true" if enabled else "false"
    lines = text.splitlines()
    in_sessions = False
    sessions_idx: int | None = None
    replaced = False
    out: list[str] = []
    for line in lines:
        hdr = _toml_header(line)
        if hdr is not None:
            in_sessions = hdr == "[sessions]"
            if in_sessions and sessions_idx is None:
                sessions_idx = len(out)
        elif in_sessions and re.match(r"^\s*record\s*=", line):
            out.append(f"record = {target_val}")
            replaced = True
            continue
        out.append(line)
    if not replaced:
        if sessions_idx is not None:
            out.insert(sessions_idx + 1, f"record = {target_val}")
        else:
            out.extend(["", "[sessions]", f"record = {target_val}"])

    rendered = "\n".join(out) + "\n"
    try:
        parsed = tomllib.loads(rendered)
    except tomllib.TOMLDecodeError as exc:
        raise StoreError(f"refusing to write invalid brain.toml: {exc}") from exc
    if not isinstance(parsed.get("sessions"), dict) or parsed["sessions"].get("record") is not enabled:
        raise StoreError("refusing to write brain.toml: rendered [sessions].record did not validate")

    tmp = toml_path.with_name(f".{toml_path.name}.{os.getpid()}.tmp")
    tmp.write_text(rendered, encoding="utf-8")
    os.replace(tmp, toml_path)
    _chmod_private(toml_path)


def check_writable(instance_dir: str | Path) -> tuple[bool, str]:
    """Verify SQLite ledger and directory accept a real write transaction cleanly without persisting any change."""
    path = db_path(instance_dir)
    if not path.is_file():
        return False, f"database file missing: {path}"
    if not os.access(path, os.W_OK):
        return False, f"database file is read-only: {path}"
    if not os.access(path.parent, os.W_OK):
        return False, f"instance directory is read-only: {path.parent}"
    try:
        con = connect_rw(instance_dir)
    except Exception as exc:
        return False, str(exc)
    try:
        con.execute("BEGIN IMMEDIATE")
        # Force an actual B-tree/WAL write attempt, then immediately roll back so zero rows change.
        con.execute("PRAGMA user_version = " + str(int(con.execute("PRAGMA user_version").fetchone()[0])))
        con.rollback()
        return True, "writable"
    except sqlite3.Error as exc:
        if con.in_transaction:
            con.rollback()
        return False, str(exc)
    finally:
        con.close()


def init_instance(
    instance_dir: str | Path,
    *,
    name: str | None = None,
    principal: str = "",
    timezone_name: str | None = None,
    record_sessions: bool | None = None,
    antigravity_profiles: dict[str, str] | None = None,
    scope: str = "shared",
    exist_ok: bool = False,
) -> dict:
    """Create (or update opt-in flags on) a brill-brain v2 instance with schema, starter projects, brain.toml, ROUTER.md, and OVERVIEW.md."""
    root = Path(instance_dir).expanduser().resolve()
    brain_name = sanitize_name(name or root.name or default_ledger_name(principal))
    tz = (timezone_name or local_timezone()).strip() or "UTC"

    root.mkdir(parents=True, exist_ok=True)
    db = root / DB_FILENAME
    toml_path = root / "brain.toml"
    router_path = root / "ROUTER.md"

    already = db.is_file() and toml_path.is_file()
    if already and not exist_ok:
        raise StoreError(f"brain already exists at {root}")

    if not toml_path.is_file():
        toml_path.write_text(
            render_brain_toml(
                name=brain_name,
                principal=principal.strip(),
                timezone=tz,
                record_sessions=bool(record_sessions) if record_sessions is not None else False,
                antigravity_profiles=antigravity_profiles,
                scope=scope,
            ),
            encoding="utf-8",
        )
        _chmod_private(toml_path)
    elif record_sessions is True:
        # Persist explicit opt-in when re-running setup --import-sessions on an existing brain.
        cfg_before = load_config(root)
        if not cfg_before.sessions.record:
            set_sessions_record(root, True)

    cfg = load_config(root)
    if not router_path.is_file():
        router_path.write_text(render_router_md(cfg.name, root), encoding="utf-8")

    con = sqlite3.connect(str(db), timeout=5.0)
    try:
        con.row_factory = sqlite3.Row
        con.execute("PRAGMA foreign_keys = ON")
        con.execute("PRAGMA journal_mode = WAL")
        ver = schema_version(con)
        if ver == 0:
            con.executescript(_load_schema_sql())
        elif ver == 1:
            try:
                migrate_v1_to_v2(con)
            except MigrationError as exc:
                raise StoreError(str(exc)) from exc
        elif ver > SCHEMA_VERSION:
            raise StoreError(f"unsupported schema version {ver}; upgrade brill-brain")

        now = utc_now()
        if cfg.scope == "personal":
            starter_projects = (
                ("personal", "Personal", "Personal preferences, life admin and working style.", "personal"),
                ("general", "General", "General notes, projects, actions and facts in this vault.", "personal"),
            )
        elif cfg.scope == "work":
            starter_projects = (
                ("work", "Work", "Work projects, colleagues, systems and employer context.", "work"),
                ("general", "General", "General notes, projects, actions and facts in this vault.", "work"),
            )
        else:
            starter_projects = (
                ("personal", "Personal", "Personal preferences, life admin and working style.", "personal"),
                ("work", "Work", "Work projects, colleagues, systems and employer context.", "work"),
                ("general", "General", "Shared notes, actions and facts across spaces.", "general"),
            )
        for pid, title, desc, proj_space in starter_projects:
            eff_space = cfg.scope if cfg.scope in ("personal", "work") else proj_space
            con.execute(
                """
                INSERT OR IGNORE INTO projects (id, title, parent_id, status, description, created_at, updated_at, space)
                VALUES (?, ?, NULL, 'active', ?, ?, ?, ?)
                """,
                (pid, title, desc, now, now, eff_space),
            )
            con.execute(
                "DELETE FROM search_fts WHERE entity = 'project' AND ref_id = ?",
                (pid,),
            )
            con.execute(
                """
                INSERT INTO search_fts (entity, ref_id, space, project_id, kind, title, body)
                VALUES ('project', ?, ?, ?, 'project', ?, ?)
                """,
                (pid, eff_space, pid, title, desc),
            )
        con.commit()
    finally:
        con.close()
    _chmod_private(db)

    try:
        from brill_brain.human_md import write_overview_md

        write_overview_md(root)
    except Exception:
        pass

    return {
        "status": "existing" if already else "created",
        "name": cfg.name,
        "scope": cfg.scope,
        "instance": str(root),
        "principal": cfg.principal,
        "timezone": cfg.timezone,
        "schema_version": SCHEMA_VERSION,
        "version": __version__,
        "record_sessions": cfg.sessions.record,
    }


def verify_integrity(instance_dir: str | Path) -> dict:
    """Verify SQLite integrity, schema version, config readability, and write log chain."""
    root = Path(instance_dir).expanduser().resolve()
    cfg: BrainConfig = load_config(root)
    con = connect_ro(root, allow_v1=True)
    try:
        check = con.execute("PRAGMA integrity_check").fetchone()[0]
        schema_ver = int(con.execute("PRAGMA user_version").fetchone()[0])
        counts = {
            "projects": int(con.execute("SELECT count(*) FROM projects").fetchone()[0]),
            "facts": int(con.execute("SELECT count(*) FROM facts WHERE status = 'current'").fetchone()[0]),
            "records": int(con.execute("SELECT count(*) FROM records WHERE status != 'forgotten'").fetchone()[0]),
            "sources": int(con.execute("SELECT count(*) FROM sources WHERE redacted_at IS NULL").fetchone()[0]),
            "write_log": int(con.execute("SELECT count(*) FROM write_log").fetchone()[0]),
        }
        if schema_ver >= 2:
            counts["inbox"] = int(con.execute("SELECT count(*) FROM records WHERE status = 'inbox'").fetchone()[0])
            counts["disputed"] = int(con.execute("SELECT count(*) FROM records WHERE status = 'disputed'").fetchone()[0])
            counts["tombstones"] = int(con.execute("SELECT count(*) FROM content_tombstones").fetchone()[0])
        fts_ok = True
        try:
            con.execute("SELECT count(*) FROM search_fts").fetchone()
        except sqlite3.Error:
            fts_ok = False
        pending_scrub = has_pending_physical_scrub(con)
    finally:
        con.close()
    return {
        "ok": check == "ok" and schema_ver == SCHEMA_VERSION and fts_ok,
        "integrity_check": check,
        "schema_version": schema_ver,
        "needs_migration": schema_ver == 1,
        "fts_ok": fts_ok,
        "name": cfg.name,
        "scope": cfg.scope,
        "counts": counts,
        "pending_physical_scrub": pending_scrub,
    }


def backup_instance(instance_dir: str | Path, out_dir: str | Path, *, label: str = "backup") -> dict:
    """Create a consistent SQLite backup archive containing brain.sqlite3 (incl. session tombstones), brain.toml, ROUTER.md, and manifest.json."""
    root = Path(instance_dir).expanduser().resolve()
    cfg = load_config(root)
    out = Path(out_dir).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    clean_label = sanitize_name(label)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")

    with tempfile.TemporaryDirectory(prefix="brill-brain-backup-") as td:
        stage = Path(td)
        snap_db = stage / DB_FILENAME
        src = connect_ro(root)
        dst = sqlite3.connect(str(snap_db))
        try:
            src.backup(dst)
            seq_row = src.execute("SELECT coalesce(max(seq), 0) FROM write_log").fetchone()
            last_seq = int(seq_row[0]) if seq_row else 0
        finally:
            dst.close()
            src.close()

        manifest = {
            "format": "brill-brain.backup.v1",
            "version": __version__,
            "schema_version": SCHEMA_VERSION,
            "name": cfg.name,
            "created_at": utc_now(),
            "last_write_seq": last_seq,
        }
        manifest_path = stage / "manifest.json"
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

        bundle_path = out / f"{cfg.name}-{stamp}-seq{last_seq}-{clean_label}.tar.gz"
        with tarfile.open(bundle_path, "w:gz") as tar:
            tar.add(snap_db, arcname=DB_FILENAME)
            tar.add(root / "brain.toml", arcname="brain.toml")
            if (root / "ROUTER.md").is_file():
                tar.add(root / "ROUTER.md", arcname="ROUTER.md")
            tar.add(manifest_path, arcname="manifest.json")
        _chmod_private(bundle_path)

    digest = hashlib.sha256(bundle_path.read_bytes()).hexdigest()
    return {
        "status": "backed_up",
        "bundle": str(bundle_path),
        "bytes": bundle_path.stat().st_size,
        "sha256": digest,
        "last_write_seq": last_seq,
    }
