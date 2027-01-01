"""10-second human overview (OVERVIEW.md) and version-checked Markdown editing for brill-brain v0.2.

SQLite remains the canonical store. This module provides:
- `render_overview_md` / `write_overview_md`: deterministic, read-only (`0o400`) 1-screen skim view
  evaluated strictly through `truth.py` so forgotten, expired, superseded, retracted, and tentative
  rows never leak into active sections.
- `export_markdown`: single-snapshot Markdown + TOML frontmatter export (`0o600`) with per-item
  `version` and `base_sha256` optimistic concurrency tags.
- `plan_edit_apply`: zero-write validation (commit barrier + standing cap + concurrency checks) and
  color-free unified diff preview with deterministic `plan_sha256`. Explicit-only deletion.
- `commit_edit_apply`: single-transaction (`BEGIN IMMEDIATE`) TOCTOU-safe apply with full history,
  7-column FTS5 maintenance, tombstone-first forget redaction + physical scrub, and OVERVIEW.md refresh.
"""
from __future__ import annotations

import contextlib
import difflib
import errno
import hashlib
import json
import os
import re
import secrets
import sqlite3
import stat
import tempfile
import time
import tomllib
from collections.abc import Callable, Iterator
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

try:
    import fcntl
except ImportError:  # pragma: no cover
    fcntl = None  # type: ignore[assignment]

from brill_brain.config import FACT_KEY_RE, BrainConfig, load_config, sanitize_name
from brill_brain.store import (
    StoreError,
    complete_pending_physical_scrub,
    connect_ro,
    connect_rw,
    mark_pending_physical_scrub_in_tx,
    utc_now,
)
from brill_brain.truth import (
    CONTROL_CHAR_RE,
    LIVE_RECORD_STATUSES,
    MAX_STANDING_PER_VAULT,
    STORABLE_RECORD_KINDS,
    TRIVIAL_SCALAR_HASHES,
    VALID_SPACES,
    FactView,
    TruthRecord,
    TruthSnapshot,
    TruthValidationError,
    contains_secret,
    evaluate_effective_truth,
    evaluate_fact_truth,
    format_iso_utc,
    is_single_valued_slot,
    is_trivial_scalar_value,
    load_truth_snapshot,
    normalize_content_hash,
    normalize_iso_utc,
    normalize_slug,
    parse_iso_utc,
    row_to_truth_record,
    sanitize_reason_code,
    validate_record_id,
    validate_standing_triggers,
    validate_strict_enum,
)

EDIT_FORMAT_VERSION = "brill-brain.edit.v2"
ITEM_MARKER = "<!-- brill-brain:item -->"
REDACTED_MARKER = "[redacted]"
OVERVIEW_GROUP_CAP = 15

_EDIT_ACTIONS = frozenset({"keep", "update", "create", "retract", "forget"})
_WRITABLE_FACT_STATUSES = frozenset({"current", "inbox", "disputed"})
_WRITABLE_RECORD_STATUSES = frozenset({"active", "open", "waiting", "done", "parked", "inbox", "disputed"})
_WRITABLE_EPISTEMIC = frozenset({"settled", "tentative"})
_VALID_CONFIDENCE = frozenset({"user_confirmed", "agent_observed"})
_FTS_LIVE_FACT_STATUSES = frozenset({"current", "disputed"})
_FTS_LIVE_RECORD_STATUSES = LIVE_RECORD_STATUSES
_INACTIVE_RECORD_STATUSES = frozenset({
    "superseded",
    "reversed",
    "retracted",
    "forgotten",
    "expired",
    "cancelled",
})
_INACTIVE_FACT_STATUSES = frozenset({"superseded", "retracted", "forgotten", "expired"})
_STANDING_EXCLUDED_STATUSES = frozenset({
    "superseded",
    "reversed",
    "retracted",
    "forgotten",
    "expired",
    "cancelled",
    "done",
    "parked",
    "inbox",
})

_ITEM_BLOCK_RE = re.compile(r"^<!--\s*brill-brain:item\s*-->$")


class EditConflictError(Exception):
    """Raised when live SQLite version/hash drifted since export-md or a target was tombstoned."""


@dataclass(frozen=True)
class EditPlan:
    instance: str
    export_seq: int
    live_seq: int
    plan_sha256: str
    creates: list[dict[str, Any]]
    updates: list[dict[str, Any]]
    retracts: list[dict[str, Any]]
    forgets: list[dict[str, Any]]
    unchanged_count: int
    unified_diff: str


# ---------------------------------------------------------------------------
# Internal helpers: hashing, formatting, TOML rendering, safe I/O
# ---------------------------------------------------------------------------


def _sha256_canonical(payload: Any) -> str:
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _one_line(text: str, max_len: int = 96) -> str:
    collapsed = " ".join(str(text or "").split())
    if len(collapsed) <= max_len:
        return collapsed
    return collapsed[: max_len - 3].rstrip() + "..."


def _clip(text: str, max_len: int = 100) -> str:
    return _one_line(text, max_len=max_len)


def _date_ymd(iso_str: str | None) -> str:
    s = str(iso_str or "").strip()
    return s[:10] if len(s) >= 10 else "unknown"


def _scope_label(scope: str) -> str:
    mapping = {"personal": "Personal", "work": "Work", "shared": "Shared"}
    return mapping.get(scope, scope.capitalize())


def _json_str_list(raw: Any) -> list[str]:
    if not raw:
        return []
    if isinstance(raw, list):
        return [str(x).strip() for x in raw if x is not None and str(x).strip()]
    try:
        parsed = json.loads(str(raw))
        if isinstance(parsed, list):
            return [str(x).strip() for x in parsed if x is not None and str(x).strip()]
    except (ValueError, TypeError):
        pass
    return []


def _toml_str(value: str) -> str:
    out: list[str] = ['"']
    for ch in str(value):
        code = ord(ch)
        if ch == "\\":
            out.append("\\\\")
        elif ch == '"':
            out.append('\\"')
        elif ch == "\b":
            out.append("\\b")
        elif ch == "\t":
            out.append("\\t")
        elif ch == "\n":
            out.append("\\n")
        elif ch == "\f":
            out.append("\\f")
        elif ch == "\r":
            out.append("\\r")
        elif code < 0x20 or code == 0x7F:
            out.append(f"\\u{code:04x}")
        else:
            out.append(ch)
    out.append('"')
    return "".join(out)


def _toml_list(items: list[str]) -> str:
    return "[" + ", ".join(_toml_str(x) for x in items) + "]"


def _toml_bool(val: bool) -> str:
    return "true" if val else "false"


class _StaleRenderError(Exception):
    """Internal signal that SQLite advanced before atomic OVERVIEW.md replace."""


def _atomic_write_text(
    target: Path,
    content: str,
    *,
    mode: int,
    label: str,
    pre_replace_check: Callable[[], bool] | None = None,
    exclusive: bool = False,
) -> Path:
    if target.is_symlink():
        raise StoreError(f"refusing to overwrite symlinked {label}: {target}")
    if target.exists():
        if not target.is_file():
            raise StoreError(f"{label} exists and is not a regular file: {target}")
        if exclusive:
            raise FileExistsError(str(target))
    parent = target.parent
    if parent.is_symlink():
        raise StoreError(f"refusing symlinked parent directory for {label}: {parent}")
    fd, tmp_name = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=str(parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(content.encode("utf-8"))
            handle.flush()
            os.fsync(handle.fileno())
        os.chmod(tmp_path, mode)
        if target.is_symlink():
            raise StoreError(f"refusing to overwrite symlinked {label}: {target}")
        if pre_replace_check is not None and not pre_replace_check():
            raise _StaleRenderError("SQLite watermark advanced before atomic replace")
        if exclusive:
            try:
                os.link(tmp_path, target)
            except OSError as exc:
                fallback_errnos = (
                    errno.EPERM,
                    errno.ENOTSUP,
                    getattr(errno, "EOPNOTSUPP", errno.ENOTSUP),
                    errno.ENOSYS,
                )
                if exc.errno in fallback_errnos:
                    if target.is_symlink():
                        raise StoreError(f"refusing to overwrite symlinked {label}: {target}") from exc
                    if target.exists():
                        raise FileExistsError(str(target)) from exc
                    os.replace(tmp_path, target)
                else:
                    raise
            else:
                try:
                    tmp_path.unlink()
                except OSError:
                    pass
        else:
            os.replace(tmp_path, target)
    except Exception:
        try:
            if tmp_path.exists():
                os.chmod(tmp_path, 0o600)
                tmp_path.unlink()
        except OSError:
            pass
        raise
    return target


def _safe_norm_iso(raw: str | None) -> str:
    if raw is None:
        return ""
    s = str(raw).strip()
    if not s:
        return ""
    return normalize_iso_utc(s) or ""


def _parse_optional_iso(raw: str | None) -> float | None:
    if not raw:
        return None
    try:
        return parse_iso_utc(raw)
    except TruthValidationError:
        return None


def _resolve_author(
    source_id: str,
    fallback: str,
    sources_map: dict[str, str],
) -> str:
    src_author = sources_map.get(source_id, "").strip()
    if src_author and src_author != REDACTED_MARKER:
        return src_author
    fb = str(fallback or "").strip()
    if fb and fb != REDACTED_MARKER:
        return fb
    return "unknown"


# ---------------------------------------------------------------------------
# Canonical state dicts for deterministic optimistic concurrency hashing
# ---------------------------------------------------------------------------


def _fact_state_dict(
    *,
    space: str,
    key: str,
    project_id: str,
    value: str,
    unit: str,
    status: str,
    epistemic: str,
    confidence: str,
    valid_from: str,
    expires_at: str,
) -> dict[str, Any]:
    return {
        "entity": "fact",
        "space": space,
        "key": key,
        "project_id": project_id,
        "value": value,
        "unit": unit,
        "status": status,
        "epistemic": epistemic,
        "confidence": confidence,
        "valid_from": valid_from,
        "expires_at": expires_at,
    }


def _fact_state_from_row(row: sqlite3.Row) -> dict[str, Any]:
    cols = set(row.keys())
    return _fact_state_dict(
        space=str(row["space"] if "space" in cols else "general"),
        key=str(row["key"]),
        project_id=str(row["project_id"]),
        value=str(row["value"]).strip(),
        unit=str(row["unit"]).strip(),
        status=str(row["status"]),
        epistemic=str(row["epistemic"] if "epistemic" in cols else "settled"),
        confidence=str(row["confidence"]),
        valid_from=_safe_norm_iso(row["valid_from"] if "valid_from" in cols else None),
        expires_at=_safe_norm_iso(row["expires_at"] if "expires_at" in cols else None),
    )


def _record_state_dict(
    *,
    record_id: str,
    space: str,
    kind: str,
    project_id: str,
    subject: str,
    title: str,
    body: str,
    status: str,
    epistemic: str,
    confidence: str,
    standing: bool,
    triggers: list[str],
    keys: list[str],
    tags: list[str],
    valid_from: str,
    expires_at: str,
    next_step: str,
    due_date: str,
    owner: str,
) -> dict[str, Any]:
    return {
        "entity": "record",
        "id": record_id,
        "space": space,
        "kind": kind,
        "project_id": project_id,
        "subject": subject,
        "title": title,
        "body": body,
        "status": status,
        "epistemic": epistemic,
        "confidence": confidence,
        "standing": bool(standing),
        "triggers": list(triggers),
        "keys": list(keys),
        "tags": list(tags),
        "valid_from": valid_from,
        "expires_at": expires_at,
        "next_step": next_step,
        "due_date": due_date,
        "owner": owner,
    }


def _record_state_from_row(row: sqlite3.Row) -> dict[str, Any]:
    cols = set(row.keys())
    raw_subj = row["subject"] if "subject" in cols else None
    raw_slot = row["slot"] if "slot" in cols else None
    subj = str(raw_subj or raw_slot or "").strip()
    return _record_state_dict(
        record_id=str(row["id"]),
        space=str(row["space"] if "space" in cols else "general"),
        kind=str(row["kind"]),
        project_id=str(row["project_id"]),
        subject=subj,
        title=str(row["title"]).strip(),
        body=str(row["body"]).strip(),
        status=str(row["status"]),
        epistemic=str(row["epistemic"] if "epistemic" in cols else "settled"),
        confidence=str(row["confidence"]),
        standing=bool(row["standing"]) if "standing" in cols else False,
        triggers=_json_str_list(row["triggers_json"] if "triggers_json" in cols else "[]"),
        keys=_json_str_list(row["keys_json"] if "keys_json" in cols else "[]"),
        tags=_json_str_list(row["tags_json"] if "tags_json" in cols else "[]"),
        valid_from=_safe_norm_iso(row["valid_from"] if "valid_from" in cols else None),
        expires_at=_safe_norm_iso(row["expires_at"] if "expires_at" in cols else None),
        next_step=str(row["next_step"]).strip(),
        due_date=str(row["due_date"]).strip(),
        owner=str(row["owner"]).strip(),
    )


# ---------------------------------------------------------------------------
# 1-Screen Human Overview (OVERVIEW.md)
# ---------------------------------------------------------------------------


def _format_record_summary(rec: TruthRecord, max_len: int = 96) -> str:
    title = " ".join(rec.title.split())
    body = " ".join(rec.body.split())
    if not body:
        return _clip(title, max_len)
    if not title or body.startswith(title) or title == _one_line(body):
        return _clip(body, max_len)
    return _clip(f"{title}: {body}", max_len)


def _append_capped_lines(
    out: list[str],
    lines: list[str],
    cap: int = OVERVIEW_GROUP_CAP,
    *,
    total_count: int | None = None,
) -> None:
    eff_total = max(len(lines), int(total_count)) if total_count is not None else len(lines)
    if eff_total <= cap:
        out.extend(lines)
        return
    out.extend(lines[:cap])
    out.append(f"- ... and {eff_total - cap} more")


_LARGE_OVERVIEW_THRESHOLD = 200
_OVERVIEW_PER_BUCKET_FETCH = OVERVIEW_GROUP_CAP + 10


def _load_bounded_record_snapshot(
    con: sqlite3.Connection,
    space: str,
    eval_now_iso: str,
    extra_tomb_hashes: set[str] | None,
) -> tuple[TruthSnapshot, dict[str, int], dict[str, int]]:
    """Bounded O(log N) working-set loader + exact SQL counts for large vaults (>200 records)."""
    superseded_cnt = int(
        con.execute(
            "SELECT count(*) FROM records WHERE space = ? AND status IN ('superseded', 'reversed')",
            (space,),
        ).fetchone()[0]
    )
    forgotten_cnt = int(
        con.execute(
            "SELECT count(*) FROM records WHERE space = ? AND status = 'forgotten'",
            (space,),
        ).fetchone()[0]
    )
    expired_cnt = int(
        con.execute(
            """
            SELECT count(*) FROM records
            WHERE space = ? AND (
                status = 'expired'
                OR (status IN ('active', 'open', 'waiting', 'disputed') AND expires_at IS NOT NULL AND expires_at <= ?)
                OR (status = 'inbox' AND (
                    (inbox_expires_at IS NOT NULL AND inbox_expires_at <= ?)
                    OR (expires_at IS NOT NULL AND expires_at <= ?)
                ))
            )
            """,
            (space, eval_now_iso, eval_now_iso, eval_now_iso),
        ).fetchone()[0]
    )
    tentative_cnt = int(
        con.execute(
            """
            SELECT count(*) FROM records
            WHERE space = ? AND epistemic = 'tentative' AND status = 'active'
              AND (expires_at IS NULL OR expires_at > ?)
            """,
            (space, eval_now_iso),
        ).fetchone()[0]
    )
    kind_counts: dict[str, int] = {}
    for krow in con.execute(
        """
        SELECT kind, count(*) AS cnt FROM records
        WHERE space = ? AND epistemic = 'settled' AND status IN ('active', 'open', 'waiting')
          AND (expires_at IS NULL OR expires_at > ?)
          AND (valid_from IS NULL OR valid_from <= ?)
        GROUP BY kind
        """,
        (space, eval_now_iso, eval_now_iso),
    ).fetchall():
        kind_counts[str(krow["kind"])] = int(krow["cnt"])

    by_id: dict[str, TruthRecord] = {}

    def _add(rows: list[sqlite3.Row]) -> bool:
        added = False
        for r in rows:
            rec = row_to_truth_record(r)
            if rec.status != "forgotten" and not rec.content_sha256 and rec.body:
                rec.content_sha256 = normalize_content_hash(rec.body)
            if rec.id not in by_id:
                by_id[rec.id] = rec
                added = True
        return added

    # Standing, disputed, and top inbox items
    _add(con.execute("SELECT * FROM records WHERE space = ? AND standing = 1 AND status = 'active'", (space,)).fetchall())
    _add(con.execute("SELECT * FROM records WHERE space = ? AND status = 'disputed' ORDER BY id ASC LIMIT 40", (space,)).fetchall())
    _add(
        con.execute(
            """
            SELECT * FROM records WHERE space = ? AND status = 'inbox'
            ORDER BY coalesce(inbox_expires_at, expires_at, '9999-99-99') ASC, id ASC
            LIMIT ?
            """,
            (space, _OVERVIEW_PER_BUCKET_FETCH),
        ).fetchall()
    )

    # Top recent live settled records per display group
    for kinds in (
        ("fact",),
        ("preference", "constraint"),
        ("decision",),
        ("action", "task", "checkpoint"),
        ("note", "episode", "hypothesis"),
    ):
        ph = ",".join("?" for _ in kinds)
        _add(
            con.execute(
                f"""
                SELECT * FROM records
                WHERE space = ? AND epistemic = 'settled' AND status IN ('active', 'open', 'waiting')
                  AND kind IN ({ph})
                  AND (expires_at IS NULL OR expires_at > ?)
                  AND (valid_from IS NULL OR valid_from <= ?)
                ORDER BY updated_at DESC, id ASC
                LIMIT ?
                """,
                (space, *kinds, eval_now_iso, eval_now_iso, _OVERVIEW_PER_BUCKET_FETCH),
            ).fetchall()
        )

    # Hydrate overrides, justifications, conflicts, and reverse overrides for working set (2 hops)
    for _ in range(2):
        needed: set[str] = set()
        for rec in by_id.values():
            if rec.overrides_target and rec.overrides_target not in by_id:
                needed.add(rec.overrides_target)
            for dep in rec.justified_by:
                if dep and dep not in by_id:
                    needed.add(dep)
            for peer in rec.conflicts_with:
                if peer and peer not in by_id:
                    needed.add(peer)
        changed = False
        if needed:
            nl = sorted(needed)
            ph = ",".join("?" for _ in nl)
            if _add(con.execute(f"SELECT * FROM records WHERE space = ? AND id IN ({ph})", (space, *nl)).fetchall()):
                changed = True
        curr_ids = sorted(by_id.keys())
        if curr_ids:
            ph = ",".join("?" for _ in curr_ids)
            if _add(con.execute(f"SELECT * FROM records WHERE space = ? AND overrides_target IN ({ph})", (space, *curr_ids)).fetchall()):
                changed = True
        if not changed:
            break

    tomb_ids: set[str] = set()
    tomb_hashes: set[str] = set(extra_tomb_hashes or ())
    if by_id:
        try:
            ids_lower = [rid.lower() for rid in by_id]
            ph = ",".join("?" for _ in ids_lower)
            for tr in con.execute(
                f"SELECT target_id, content_sha256 FROM content_tombstones WHERE space = ? AND target_type = 'record' AND lower(target_id) IN ({ph})",
                (space, *ids_lower),
            ).fetchall():
                if tr["target_id"]:
                    tomb_ids.add(str(tr["target_id"]))
                if tr["content_sha256"] and str(tr["content_sha256"]) not in TRIVIAL_SCALAR_HASHES:
                    tomb_hashes.add(str(tr["content_sha256"]))
        except sqlite3.OperationalError:
            pass

    sup_ids: set[str] = set()
    if by_id:
        try:
            ids_list = sorted(by_id.keys())
            ph = ",".join("?" for _ in ids_list)
            for sr in con.execute(
                f"SELECT record_id FROM superseded_tombstones WHERE space = ? AND record_id IN ({ph})",
                (space, *ids_list),
            ).fetchall():
                if sr["record_id"]:
                    sup_ids.add(str(sr["record_id"]))
        except sqlite3.OperationalError:
            pass
        for rec in by_id.values():
            if (
                rec.supersedes
                and rec.overrides_target is None
                and rec.epistemic == "settled"
                and rec.status not in ("inbox", "retracted", "forgotten")
            ):
                sup_ids.add(rec.supersedes)

    snap = TruthSnapshot(
        records=list(by_id.values()),
        tombstoned_ids=frozenset(tomb_ids),
        tombstoned_hashes=frozenset(tomb_hashes),
        permanently_superseded_ids=frozenset(sup_ids),
    )
    hidden = {
        "superseded": superseded_cnt,
        "expired": expired_cnt,
        "tentative": tentative_cnt,
        "forgotten": forgotten_cnt,
    }
    return snap, hidden, kind_counts


def render_overview_md(instance_dir: str | Path, *, now_ts: float | None = None) -> str:
    """Render Frank's crisp, deterministic 1-screen OVERVIEW.md from a read-only SQLite snapshot."""
    root = Path(instance_dir).expanduser().resolve()
    cfg: BrainConfig = load_config(root)
    eval_now = time.time() if now_ts is None else float(now_ts)
    eval_now_iso = format_iso_utc(eval_now)

    large_records_mode = False
    large_facts_mode = False
    large_hidden_counts = {"superseded": 0, "expired": 0, "tentative": 0, "forgotten": 0}
    large_kind_totals: dict[str, int] = {}
    large_settled_facts_total = 0

    con = connect_ro(root)
    try:
        seq_row = con.execute(
            "SELECT coalesce(max(seq), 0) AS seq, max(created_at) AS ts FROM write_log"
        ).fetchone()
        write_seq = int(seq_row["seq"]) if seq_row else 0
        timestamps: list[str] = []
        if seq_row and seq_row["ts"]:
            timestamps.append(str(seq_row["ts"]))
        for tbl in ("records", "facts", "projects"):
            row = con.execute(f"SELECT max(updated_at) AS ts FROM {tbl}").fetchone()
            if row and row["ts"]:
                timestamps.append(str(row["ts"]))
        updated_stamp = max(timestamps) if timestamps else eval_now_iso

        total_recs = int(con.execute("SELECT count(*) FROM records").fetchone()[0])
        total_facts = int(con.execute("SELECT count(*) FROM facts").fetchone()[0])
        large_records_mode = total_recs > _LARGE_OVERVIEW_THRESHOLD
        large_facts_mode = total_facts > _LARGE_OVERVIEW_THRESHOLD

        # Load tombstones strictly keyed by space so tombstones in one space never leak into another space.
        fact_tomb_keys: set[tuple[str, str]] = set()
        tomb_space_hashes: set[tuple[str, str]] = set()
        tomb_hashes_by_space: dict[str, set[str]] = {}
        try:
            if con.execute("SELECT 1 FROM content_tombstones LIMIT 1").fetchone() is not None:
                for trow in con.execute(
                    "SELECT space, target_type, target_id, content_sha256 FROM content_tombstones"
                ).fetchall():
                    tspace = str(trow["space"])
                    ttype = str(trow["target_type"])
                    tid = str(trow["target_id"] or "")
                    thash = str(trow["content_sha256"] or "")
                    if ttype == "fact" and tid:
                        fact_tomb_keys.add((tspace, tid.lower()))
                    if thash and thash not in TRIVIAL_SCALAR_HASHES:
                        tomb_space_hashes.add((tspace, thash))
                        tomb_hashes_by_space.setdefault(tspace, set()).add(thash)
        except sqlite3.OperationalError:
            pass

        # Evaluate records strictly PER SPACE so tombstones and overrides never cross space boundaries.
        record_spaces = [
            str(r["space"])
            for r in con.execute("SELECT DISTINCT space FROM records ORDER BY space ASC").fetchall()
            if r["space"]
        ]
        per_space_snapshots: list[tuple[str, Any]] = []
        for sp in record_spaces:
            if large_records_mode:
                sp_snapshot, sp_hidden, sp_kinds = _load_bounded_record_snapshot(
                    con, sp, eval_now_iso, tomb_hashes_by_space.get(sp)
                )
                for hk, hv in sp_hidden.items():
                    large_hidden_counts[hk] += hv
                for kk, kv in sp_kinds.items():
                    large_kind_totals[kk] = large_kind_totals.get(kk, 0) + kv
            else:
                sp_snapshot = load_truth_snapshot(con, space=sp)  # type: ignore[arg-type]
                for rec in sp_snapshot.records:
                    if rec.status != "forgotten" and not rec.content_sha256 and rec.body:
                        rec.content_sha256 = normalize_content_hash(rec.body)
                extra_hashes = tomb_hashes_by_space.get(sp)
                if extra_hashes:
                    sp_snapshot = replace(
                        sp_snapshot,
                        tombstoned_hashes=sp_snapshot.tombstoned_hashes | extra_hashes,
                    )
            per_space_snapshots.append((sp, sp_snapshot))

        # Load fact overrides grouped by (space, fact_key.lower()), dropping tombstoned overrides by ID/key only.
        overrides_by_fact: dict[tuple[str, str], list[sqlite3.Row]] = {}
        try:
            for ov in con.execute("SELECT * FROM fact_overrides WHERE status = 'active'").fetchall():
                ov_space = str(ov["space"])
                ov_id = str(ov["id"])
                ov_key = str(ov["fact_key"])
                if (
                    (ov_space, ov_id.lower()) in fact_tomb_keys
                    or (ov_space, ov_key.lower()) in fact_tomb_keys
                ):
                    continue
                overrides_by_fact.setdefault((ov_space, ov_key.lower()), []).append(ov)
        except sqlite3.OperationalError:
            pass

        if large_facts_mode:
            large_hidden_counts["superseded"] += int(
                con.execute("SELECT count(*) FROM facts WHERE status = 'superseded'").fetchone()[0]
            )
            large_hidden_counts["forgotten"] += int(
                con.execute("SELECT count(*) FROM facts WHERE status = 'forgotten'").fetchone()[0]
            )
            large_hidden_counts["expired"] += int(
                con.execute(
                    """
                    SELECT count(*) FROM facts WHERE status = 'expired'
                       OR (status IN ('current', 'disputed') AND expires_at IS NOT NULL AND expires_at <= ?)
                       OR (status = 'inbox' AND (
                           (inbox_expires_at IS NOT NULL AND inbox_expires_at <= ?)
                           OR (expires_at IS NOT NULL AND expires_at <= ?)
                       ))
                    """,
                    (eval_now_iso, eval_now_iso, eval_now_iso),
                ).fetchone()[0]
            )
            large_hidden_counts["tentative"] += int(
                con.execute(
                    "SELECT count(*) FROM facts WHERE status = 'current' AND epistemic = 'tentative' AND (expires_at IS NULL OR expires_at > ?)",
                    (eval_now_iso,),
                ).fetchone()[0]
            )
            large_settled_facts_total = int(
                con.execute(
                    """
                    SELECT count(*) FROM facts
                    WHERE status = 'current' AND epistemic = 'settled'
                      AND (expires_at IS NULL OR expires_at > ?)
                      AND (valid_from IS NULL OR valid_from <= ?)
                    """,
                    (eval_now_iso, eval_now_iso),
                ).fetchone()[0]
            )
            fact_rows = list(
                con.execute("SELECT * FROM facts WHERE status IN ('inbox', 'disputed') ORDER BY space ASC, key ASC LIMIT 50").fetchall()
            ) + list(
                con.execute(
                    """
                    SELECT * FROM facts
                    WHERE status = 'current' AND epistemic = 'settled'
                      AND (expires_at IS NULL OR expires_at > ?)
                      AND (valid_from IS NULL OR valid_from <= ?)
                    ORDER BY space ASC, key ASC
                    LIMIT ?
                    """,
                    (eval_now_iso, eval_now_iso, _OVERVIEW_PER_BUCKET_FETCH),
                ).fetchall()
            )
        else:
            fact_rows = con.execute("SELECT * FROM facts ORDER BY space ASC, key ASC").fetchall()

        # Load ONLY sources referenced by working-set records/facts (O(1) PK lookup instead of full sources scan)
        needed_sids: set[str] = set()
        for _sp, sp_snapshot in per_space_snapshots:
            for rec in sp_snapshot.records:
                if rec.source_id:
                    needed_sids.add(rec.source_id)
        for frow in fact_rows:
            if frow["source_id"]:
                needed_sids.add(str(frow["source_id"]))
        for ov_list in overrides_by_fact.values():
            for ov in ov_list:
                if ov["source_id"]:
                    needed_sids.add(str(ov["source_id"]))

        sources_map: dict[str, str] = {}
        if needed_sids:
            sid_list = sorted(needed_sids)
            for idx in range(0, len(sid_list), 400):
                chunk = sid_list[idx : idx + 400]
                ph = ",".join("?" for _ in chunk)
                for srow in con.execute(
                    f"SELECT id, author FROM sources WHERE redacted_at IS NULL AND id IN ({ph})",
                    chunk,
                ).fetchall():
                    sources_map[str(srow["id"])] = str(srow["author"])
    finally:
        con.close()

    eligible_records: list[TruthRecord] = []
    inbox_recs: list[tuple[str, str, TruthRecord]] = []
    superseded_count = large_hidden_counts["superseded"]
    expired_count = large_hidden_counts["expired"]
    tentative_count = large_hidden_counts["tentative"]
    forgotten_count = large_hidden_counts["forgotten"]

    for _sp, sp_snapshot in per_space_snapshots:
        sp_evaluated = evaluate_effective_truth(
            sp_snapshot,
            now_ts=eval_now,
            include_tentative=False,
            include_closed=False,
        )
        eligible_records.extend(sp_evaluated.eligible)
        if not large_records_mode:
            superseded_count += sp_evaluated.not_loaded_counts.get("superseded", 0)
            expired_count += sp_evaluated.not_loaded_counts.get("expired", 0)
            tentative_count += sp_evaluated.not_loaded_counts.get("tentative", 0)
            forgotten_count += sp_evaluated.not_loaded_counts.get("forgotten", 0)

        sp_tomb_rec_ids_lower = {tid.lower() for tid in sp_snapshot.tombstoned_ids}
        sp_sup_rec_ids_lower = {sid.lower() for sid in sp_snapshot.permanently_superseded_ids}
        for rec in sp_snapshot.records:
            if rec.status != "inbox":
                continue
            if (
                rec.id.lower() in sp_tomb_rec_ids_lower
                or (rec.content_sha256 and rec.content_sha256 in sp_snapshot.tombstoned_hashes)
                or rec.id.lower() in sp_sup_rec_ids_lower
            ):
                continue
            inb_ts = _parse_optional_iso(rec.inbox_expires_at)
            ex_ts = _parse_optional_iso(rec.expires_at)
            if (inb_ts is not None and eval_now >= inb_ts) or (ex_ts is not None and eval_now >= ex_ts):
                if not large_records_mode:
                    expired_count += 1
                continue
            exp_sort = str(rec.inbox_expires_at or rec.expires_at or "9999-99-99")
            inbox_recs.append((exp_sort, rec.id, rec))

    # Evaluate facts strictly through truth.evaluate_fact_truth + inbox/count tracking.
    settled_facts: list[FactView] = []
    disputed_facts: list[FactView] = []
    inbox_facts: list[tuple[str, str, sqlite3.Row]] = []
    for frow in fact_rows:
        cols = set(frow.keys())
        fspace = str(frow["space"] if "space" in cols else "general")
        fkey = str(frow["key"])
        fstatus = str(frow["status"])
        fepistemic = str(frow["epistemic"] if "epistemic" in cols else "settled")
        raw_fhash = str((frow["content_sha256"] if "content_sha256" in cols else "") or "")
        val_fhash = normalize_content_hash(str(frow["value"] or ""))

        if (
            fstatus == "forgotten"
            or (fspace, fkey.lower()) in fact_tomb_keys
        ):
            if not large_facts_mode:
                forgotten_count += 1
            continue
        if fstatus == "superseded":
            if not large_facts_mode:
                superseded_count += 1
            continue
        if fstatus == "retracted":
            continue
        if fstatus == "expired":
            if not large_facts_mode:
                expired_count += 1
            continue

        vf_ts = _parse_optional_iso(frow["valid_from"] if "valid_from" in cols else None)
        ex_ts = _parse_optional_iso(frow["expires_at"] if "expires_at" in cols else None)
        inb_ex_ts = _parse_optional_iso(frow["inbox_expires_at"] if "inbox_expires_at" in cols else None)

        if fstatus == "inbox":
            if (inb_ex_ts is not None and eval_now >= inb_ex_ts) or (ex_ts is not None and eval_now >= ex_ts):
                if not large_facts_mode:
                    expired_count += 1
                continue
            exp_sort = str(
                (frow["inbox_expires_at"] if "inbox_expires_at" in cols else None)
                or (frow["expires_at"] if "expires_at" in cols else None)
                or "9999-99-99"
            )
            inbox_facts.append((exp_sort, f"{fspace}:{fkey}", frow))
            continue

        if ex_ts is not None and eval_now >= ex_ts:
            if not large_facts_mode:
                expired_count += 1
            continue
        if vf_ts is not None and eval_now < vf_ts:
            continue
        if fepistemic == "tentative":
            if not large_facts_mode:
                tentative_count += 1
            continue

        fv = evaluate_fact_truth(
            frow,
            overrides_by_fact.get((fspace, fkey.lower()), []),
            now_ts=eval_now,
            include_tentative=False,
        )
        if fv is None:
            continue
        if fstatus == "disputed":
            disputed_facts.append(fv)
        else:
            settled_facts.append(fv)

    # ------------------------------------------------------------------
    # Section 1: ## Needs you (active disputes + non-expired inbox items)
    # ------------------------------------------------------------------
    needs_you_lines: list[str] = []

    disputed_recs = {r.id: r for r in eligible_records if r.status == "disputed"}
    seen_pairs: set[tuple[str, str]] = set()
    paired_ids: set[str] = set()
    for rid in sorted(disputed_recs.keys()):
        rec = disputed_recs[rid]
        for peer_id in sorted(rec.conflicts_with):
            if peer_id not in disputed_recs or peer_id == rid:
                continue
            pair = (min(rid, peer_id), max(rid, peer_id))
            if pair in seen_pairs:
                continue
            seen_pairs.add(pair)
            left = disputed_recs[pair[0]]
            right = disputed_recs[pair[1]]
            paired_ids.add(left.id)
            paired_ids.add(right.id)
            l_author = _resolve_author(left.source_id, left.updated_by, sources_map)
            l_date = _date_ymd(left.observed_at or left.updated_at or left.created_at)
            needs_you_lines.append(
                f"- **disputed** `{left.id}` ↔ `{right.id}` · "
                f"{_format_record_summary(left, 44)} vs {_format_record_summary(right, 44)} "
                f"({l_author} · {l_date})"
            )
    for rid in sorted(disputed_recs.keys()):
        if rid in paired_ids:
            continue
        rec = disputed_recs[rid]
        author = _resolve_author(rec.source_id, rec.updated_by, sources_map)
        date_str = _date_ymd(rec.observed_at or rec.updated_at or rec.created_at)
        needs_you_lines.append(
            f"- **disputed** `{rec.id}` · {_format_record_summary(rec, 76)} ({author} · {date_str})"
        )

    for fv in sorted(disputed_facts, key=lambda x: (x.space, x.key)):
        author = _resolve_author(fv.source_id, fv.updated_by, sources_map)
        date_str = _date_ymd(fv.updated_at)
        val_disp = f"{fv.value} {fv.unit}".strip()
        needs_you_lines.append(
            f"- **disputed fact** `{fv.key}` = `{val_disp}` ({author} · {date_str})"
        )

    for _, _, rec in sorted(inbox_recs, key=lambda item: (item[0], item[1])):
        exp_raw = rec.inbox_expires_at or rec.expires_at
        exp_label = f"expires {_date_ymd(exp_raw)}" if exp_raw else "no expiry"
        author = _resolve_author(rec.source_id, rec.updated_by, sources_map)
        date_str = _date_ymd(rec.observed_at or rec.updated_at or rec.created_at)
        needs_you_lines.append(
            f"- **inbox** ({exp_label}) · {_format_record_summary(rec, 76)} "
            f"(`{rec.id}` · {author} · {date_str})"
        )

    for _, _, frow in sorted(inbox_facts, key=lambda item: (item[0], item[1])):
        cols = set(frow.keys())
        exp_raw = (
            (frow["inbox_expires_at"] if "inbox_expires_at" in cols else None)
            or (frow["expires_at"] if "expires_at" in cols else None)
        )
        exp_label = f"expires {_date_ymd(str(exp_raw))}" if exp_raw else "no expiry"
        author = _resolve_author(str(frow["source_id"]), str(frow["updated_by"]), sources_map)
        date_str = _date_ymd(str(frow["updated_at"]))
        val_disp = f"{frow['value']} {frow['unit']}".strip()
        needs_you_lines.append(
            f"- **inbox fact** ({exp_label}) · `{frow['key']}` = `{val_disp}` ({author} · {date_str})"
        )

    # ------------------------------------------------------------------
    # Section 2: ## Always on (<= 5 active human standing constraints)
    # ------------------------------------------------------------------
    standing_candidates = [
        rec
        for rec in eligible_records
        if rec.standing
        and rec.kind == "constraint"
        and rec.source_type == "user_direct"
        and rec.epistemic == "settled"
        and rec.status != "disputed"
    ]
    standing_candidates.sort(key=lambda r: r.id)
    standing_candidates.sort(key=lambda r: r.updated_at, reverse=True)
    standing_active = standing_candidates[:MAX_STANDING_PER_VAULT]
    shown_standing_ids = {r.id for r in standing_active}

    always_on_lines: list[str] = []
    for rec in standing_active:
        author = _resolve_author(rec.source_id, rec.updated_by, sources_map)
        date_str = _date_ymd(rec.observed_at or rec.updated_at or rec.created_at)
        trig_part = f" · triggers: {', '.join(rec.triggers)}" if rec.triggers else ""
        always_on_lines.append(
            f"- {_format_record_summary(rec, 96)}{trig_part} (`{rec.id}` · {author} · {date_str})"
        )

    # ------------------------------------------------------------------
    # Section 3: ## Only when asked (settled active facts & records)
    # ------------------------------------------------------------------
    settled_recs = [
        rec
        for rec in eligible_records
        if rec.status != "disputed"
        and rec.epistemic == "settled"
        and rec.id not in shown_standing_ids
    ]
    settled_recs.sort(key=lambda r: r.id)
    settled_recs.sort(key=lambda r: r.updated_at, reverse=True)

    fact_lines: list[str] = []
    for fv in sorted(settled_facts, key=lambda x: (x.space, x.key)):
        author = _resolve_author(fv.source_id, fv.updated_by, sources_map)
        date_str = _date_ymd(fv.updated_at)
        val_disp = f"{fv.value} {fv.unit}".strip()
        space_tag = f"[{fv.space}] " if cfg.scope == "shared" and fv.space != "general" else ""
        if fv.is_override:
            exp_day = _date_ymd(fv.expires_at)
            base_val = fv.base_value if fv.base_value is not None else ""
            fact_lines.append(
                f"- {space_tag}`{fv.key}` = `{val_disp}` "
                f"(temporary until {exp_day}; base: `{base_val}`) ({author} · {date_str})"
            )
        else:
            fact_lines.append(f"- {space_tag}`{fv.key}` = `{val_disp}` ({author} · {date_str})")

    def _rec_line(rec: TruthRecord) -> str:
        author = _resolve_author(rec.source_id, rec.updated_by, sources_map)
        date_str = _date_ymd(rec.observed_at or rec.updated_at or rec.created_at)
        space_tag = f"[{rec.space}] " if cfg.scope == "shared" and rec.space != "general" else ""
        summary = _format_record_summary(rec, 92)
        if rec.overrides_target and rec.expires_at:
            override_note = f" (temporary until {_date_ymd(rec.expires_at)}; overrides `{rec.overrides_target}`)"
        else:
            override_note = ""
        if rec.kind in ("action", "task") and rec.next_step:
            return (
                f"- {space_tag}[{rec.status}] {_format_record_summary(rec, 68)} · "
                f"next: {_clip(rec.next_step, 40)} (`{rec.id}` · {author} · {date_str})"
            )
        if rec.kind in ("action", "task", "checkpoint"):
            return f"- {space_tag}[{rec.status}] {summary}{override_note} (`{rec.id}` · {author} · {date_str})"
        return f"- {space_tag}{summary}{override_note} (`{rec.id}` · {author} · {date_str})"

    for rec in settled_recs:
        if rec.kind == "fact":
            fact_lines.append(_rec_line(rec))

    pref_lines = [_rec_line(r) for r in settled_recs if r.kind in ("preference", "constraint")]
    decision_lines = [_rec_line(r) for r in settled_recs if r.kind == "decision"]
    action_lines = [_rec_line(r) for r in settled_recs if r.kind in ("action", "task", "checkpoint")]
    note_lines = [_rec_line(r) for r in settled_recs if r.kind in ("note", "episode", "hypothesis")]

    # Assemble deterministic 1-screen Markdown
    lines: list[str] = [
        f"# {_scope_label(cfg.scope)} · {cfg.name}",
        "",
        f"SQLite is the store. This page is generated (write seq {write_seq} · updated {updated_stamp}).",
        "To edit with diff preview: `brill-brain export-md` then `brill-brain edit-apply <file>`.",
        "",
        "## Needs you",
    ]
    if needs_you_lines:
        _append_capped_lines(lines, needs_you_lines, OVERVIEW_GROUP_CAP)
    else:
        lines.append("_Nothing waiting for review._")

    lines.extend(["", "## Always on"])
    if always_on_lines:
        lines.extend(always_on_lines)
    else:
        lines.append("_No standing safety rules._")

    lines.extend(["", "## Only when asked"])
    facts_total = (
        (large_settled_facts_total if large_facts_mode else len(settled_facts))
        + (large_kind_totals.get("fact", 0) if large_records_mode else sum(1 for r in settled_recs if r.kind == "fact"))
    )
    pref_total = (
        max(0, large_kind_totals.get("preference", 0) + large_kind_totals.get("constraint", 0) - len(shown_standing_ids))
        if large_records_mode
        else len(pref_lines)
    )
    decision_total = large_kind_totals.get("decision", 0) if large_records_mode else len(decision_lines)
    action_total = (
        sum(large_kind_totals.get(k, 0) for k in ("action", "task", "checkpoint"))
        if large_records_mode
        else len(action_lines)
    )
    note_total = (
        sum(large_kind_totals.get(k, 0) for k in ("note", "episode", "hypothesis"))
        if large_records_mode
        else len(note_lines)
    )
    subgroups = (
        ("Facts", fact_lines, facts_total),
        ("Preferences", pref_lines, pref_total),
        ("Decisions", decision_lines, decision_total),
        ("Open actions", action_lines, action_total),
        ("Notes & episodes", note_lines, note_total),
    )
    any_subgroup = False
    for heading, group_lines, group_total in subgroups:
        if not group_lines:
            continue
        any_subgroup = True
        lines.extend(["", f"### {heading}"])
        _append_capped_lines(lines, group_lines, OVERVIEW_GROUP_CAP, total_count=group_total)
    if not any_subgroup:
        lines.append("_No active memories._")

    lines.extend([
        "",
        "---",
        f"Hidden from recall: Superseded {superseded_count} · Expired {expired_count} · "
        f"Tentative {tentative_count} · Forgotten {forgotten_count} · Write seq {write_seq}",
    ])
    return "\n".join(lines) + "\n"


def _overview_watermark(instance_dir: Path) -> tuple[int, int, int]:
    """Capture monotonic (max_write_seq, max_redaction_id, max_tombstone_id) from SQLite."""
    con = connect_ro(instance_dir)
    try:
        seq_row = con.execute("SELECT coalesce(max(seq), 0) FROM write_log").fetchone()
        max_seq = int(seq_row[0]) if seq_row else 0
        try:
            red_row = con.execute("SELECT coalesce(max(id), 0) FROM redactions").fetchone()
            max_red = int(red_row[0]) if red_row else 0
        except sqlite3.OperationalError:
            max_red = 0
        try:
            tomb_row = con.execute("SELECT coalesce(max(id), 0) FROM content_tombstones").fetchone()
            max_tomb = int(tomb_row[0]) if tomb_row else 0
        except sqlite3.OperationalError:
            max_tomb = 0
        return (max_seq, max_red, max_tomb)
    finally:
        con.close()


@contextlib.contextmanager
def _overview_file_lock(raw_dir: Path, root: Path) -> Iterator[None]:
    """Serialize OVERVIEW.md writers via exclusive flock on `<instance>/.overview.lock` (`0o600`)."""
    raw_lock = raw_dir / ".overview.lock"
    if raw_lock.is_symlink():
        raise StoreError(f"refusing symlinked overview lock file: {raw_lock}")
    lock_path = root / ".overview.lock"
    if lock_path.is_symlink():
        raise StoreError(f"refusing symlinked overview lock file: {lock_path}")
    if lock_path.exists() and not lock_path.is_file():
        raise StoreError(f"overview lock path exists and is not a regular file: {lock_path}")

    flags = os.O_CREAT | os.O_RDWR | getattr(os, "O_NOFOLLOW", 0)
    try:
        fd = os.open(str(lock_path), flags, 0o600)
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            raise StoreError(f"refusing symlinked overview lock file: {lock_path}") from exc
        raise StoreError(f"failed to open overview lock file {lock_path}: {exc}") from exc

    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise StoreError(f"overview lock path is not a regular file: {lock_path}")
        try:
            os.fchmod(fd, 0o600)
        except OSError:
            pass
        if fcntl is not None:
            fcntl.flock(fd, fcntl.LOCK_EX)
        try:
            yield
        finally:
            if fcntl is not None:
                try:
                    fcntl.flock(fd, fcntl.LOCK_UN)
                except OSError:
                    pass
    finally:
        os.close(fd)


def write_overview_md(instance_dir: str | Path, *, now_ts: float | None = None) -> Path:
    """Atomically write read-only (`0o400`) `<instance_dir>/OVERVIEW.md`, serialized and rejecting symlinks."""
    raw_dir = Path(instance_dir).expanduser()
    raw_target = raw_dir / "OVERVIEW.md"
    if raw_target.is_symlink():
        raise StoreError(f"refusing to overwrite symlinked OVERVIEW.md: {raw_target}")
    root = raw_dir.resolve()
    target = root / "OVERVIEW.md"
    if target.is_symlink():
        raise StoreError(f"refusing to overwrite symlinked OVERVIEW.md: {target}")

    max_attempts = 3
    with _overview_file_lock(raw_dir, root):
        for attempt in range(max_attempts):
            if raw_target.is_symlink() or target.is_symlink():
                raise StoreError(f"refusing to overwrite symlinked OVERVIEW.md: {target}")
            wm_before = _overview_watermark(root)
            rendered = render_overview_md(root, now_ts=now_ts)
            try:
                return _atomic_write_text(
                    target,
                    rendered,
                    mode=0o400,
                    label="OVERVIEW.md",
                    pre_replace_check=lambda expected=wm_before: _overview_watermark(root) == expected,
                )
            except _StaleRenderError as exc:
                if attempt + 1 >= max_attempts:
                    raise StoreError(
                        f"concurrent writes kept advancing SQLite while rendering OVERVIEW.md ({max_attempts} attempts)"
                    ) from exc
    raise StoreError("failed to write OVERVIEW.md")


# ---------------------------------------------------------------------------
# Version-checked Markdown export (`export_markdown`)
# ---------------------------------------------------------------------------


def _render_fact_block(row: sqlite3.Row) -> str:
    state = _fact_state_from_row(row)
    base_sha = _sha256_canonical(state)
    lines = [
        ITEM_MARKER,
        "+++",
        'entity = "fact"',
        f"space = {_toml_str(state['space'])}",
        f"key = {_toml_str(state['key'])}",
        f"project_id = {_toml_str(state['project_id'])}",
        f"version = {int(row['version'])}",
        f"base_sha256 = {_toml_str(base_sha)}",
        f"status = {_toml_str(state['status'])}",
        f"epistemic = {_toml_str(state['epistemic'])}",
        f"confidence = {_toml_str(state['confidence'])}",
        f"unit = {_toml_str(state['unit'])}",
        f"valid_from = {_toml_str(state['valid_from'])}",
        f"expires_at = {_toml_str(state['expires_at'])}",
        'action = "keep"',
        "+++",
        state["value"],
    ]
    return "\n".join(lines)


def _render_record_block(row: sqlite3.Row) -> str:
    state = _record_state_from_row(row)
    base_sha = _sha256_canonical(state)
    lines = [
        ITEM_MARKER,
        "+++",
        'entity = "record"',
        f"id = {_toml_str(state['id'])}",
        f"space = {_toml_str(state['space'])}",
        f"kind = {_toml_str(state['kind'])}",
        f"project_id = {_toml_str(state['project_id'])}",
        f"subject = {_toml_str(state['subject'])}",
        f"version = {int(row['version'])}",
        f"base_sha256 = {_toml_str(base_sha)}",
        f"status = {_toml_str(state['status'])}",
        f"epistemic = {_toml_str(state['epistemic'])}",
        f"confidence = {_toml_str(state['confidence'])}",
        f"standing = {_toml_bool(state['standing'])}",
        f"triggers = {_toml_list(state['triggers'])}",
        f"keys = {_toml_list(state['keys'])}",
        f"tags = {_toml_list(state['tags'])}",
        f"valid_from = {_toml_str(state['valid_from'])}",
        f"expires_at = {_toml_str(state['expires_at'])}",
        f"next_step = {_toml_str(state['next_step'])}",
        f"due_date = {_toml_str(state['due_date'])}",
        f"owner = {_toml_str(state['owner'])}",
        f"title = {_toml_str(state['title'])}",
        'action = "keep"',
        "+++",
        state["body"],
    ]
    return "\n".join(lines)


def export_markdown(
    instance_dir: str | Path,
    out_path: str | Path | None = None,
    *,
    space: str | None = None,
    include_inbox: bool = True,
    include_tentative: bool = False,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Export live SQLite items from a single read-only snapshot to editable Markdown + TOML blocks."""
    root = Path(instance_dir).expanduser().resolve()
    cfg: BrainConfig = load_config(root)
    if space is not None:
        validate_strict_enum(space, VALID_SPACES, "space")

    if out_path is not None:
        raw_out = Path(out_path).expanduser()
        if raw_out.is_symlink():
            raise StoreError(f"refusing symlinked export path: {raw_out}")
        if raw_out.parent.exists():
            resolved_out = raw_out.parent.resolve() / raw_out.name
            if resolved_out.is_symlink():
                raise StoreError(f"refusing symlinked export path: {resolved_out}")
            if not overwrite and resolved_out.exists():
                if not resolved_out.is_file():
                    raise StoreError(f"edit export exists and is not a regular file: {resolved_out}")
                raise StoreError(
                    f"export file already exists: {resolved_out}; pass --overwrite (or overwrite=True) or choose a new path"
                )

    con = connect_ro(root)
    try:
        seq_row = con.execute("SELECT coalesce(max(seq), 0) AS seq FROM write_log").fetchone()
        export_seq = int(seq_row["seq"]) if seq_row else 0

        fact_tomb_keys: set[tuple[str, str]] = set()
        rec_tomb_space_ids: set[tuple[str, str]] = set()
        tomb_space_hashes: set[tuple[str, str]] = set()
        sup_rec_space_ids: set[tuple[str, str]] = set()
        try:
            for trow in con.execute(
                "SELECT space, target_type, target_id, content_sha256 FROM content_tombstones"
            ).fetchall():
                tspace = str(trow["space"])
                ttype = str(trow["target_type"])
                tid = str(trow["target_id"] or "")
                thash = str(trow["content_sha256"] or "")
                if ttype == "fact" and tid:
                    fact_tomb_keys.add((tspace, tid.lower()))
                elif ttype == "record" and tid:
                    rec_tomb_space_ids.add((tspace, tid.lower()))
                if thash and thash not in TRIVIAL_SCALAR_HASHES:
                    tomb_space_hashes.add((tspace, thash))
        except sqlite3.OperationalError:
            pass
        try:
            for srow in con.execute("SELECT space, record_id FROM superseded_tombstones").fetchall():
                if srow["record_id"]:
                    sup_rec_space_ids.add((str(srow["space"]), str(srow["record_id"]).lower()))
        except sqlite3.OperationalError:
            pass

        if space is not None:
            raw_facts = con.execute(
                "SELECT * FROM facts WHERE space = ? ORDER BY space ASC, key ASC",
                (space,),
            ).fetchall()
            raw_recs = con.execute(
                "SELECT * FROM records WHERE space = ? ORDER BY space ASC, kind ASC, updated_at DESC, id ASC",
                (space,),
            ).fetchall()
        else:
            raw_facts = con.execute("SELECT * FROM facts ORDER BY space ASC, key ASC").fetchall()
            raw_recs = con.execute(
                "SELECT * FROM records ORDER BY space ASC, kind ASC, updated_at DESC, id ASC"
            ).fetchall()
    finally:
        con.close()

    exported_facts: list[sqlite3.Row] = []
    for frow in raw_facts:
        cols = set(frow.keys())
        fspace = str(frow["space"] if "space" in cols else "general")
        fkey = str(frow["key"])
        fstatus = str(frow["status"])
        fepistemic = str(frow["epistemic"] if "epistemic" in cols else "settled")
        raw_fhash = str((frow["content_sha256"] if "content_sha256" in cols else "") or "")
        val_fhash = normalize_content_hash(str(frow["value"] or ""))
        if (
            fstatus in _INACTIVE_FACT_STATUSES
            or (fspace, fkey.lower()) in fact_tomb_keys
        ):
            continue
        if fstatus == "inbox":
            if not include_inbox:
                continue
        elif fepistemic == "tentative" and not include_tentative:
            continue
        exported_facts.append(frow)

    exported_recs: list[sqlite3.Row] = []
    for rrow in raw_recs:
        cols = set(rrow.keys())
        rid = str(rrow["id"])
        rspace = str(rrow["space"] if "space" in cols else "general")
        rstatus = str(rrow["status"])
        repistemic = str(rrow["epistemic"] if "epistemic" in cols else "settled")
        raw_rhash = str((rrow["content_sha256"] if "content_sha256" in cols else "") or "")
        body_rhash = normalize_content_hash(str(rrow["body"] or ""))
        if (
            rstatus in _INACTIVE_RECORD_STATUSES
            or (rspace, rid.lower()) in rec_tomb_space_ids
            or (raw_rhash and (rspace, raw_rhash) in tomb_space_hashes)
            or (body_rhash and (rspace, body_rhash) in tomb_space_hashes)
            or (rspace, rid.lower()) in sup_rec_space_ids
        ):
            continue
        if rstatus == "inbox":
            if not include_inbox:
                continue
        elif repistemic == "tentative" and not include_tentative:
            continue
        exported_recs.append(rrow)

    exported_at = utc_now()
    header_lines = [
        "+++",
        f"format = {_toml_str(EDIT_FORMAT_VERSION)}",
        f"instance_name = {_toml_str(cfg.name)}",
        f"vault_scope = {_toml_str(cfg.scope)}",
        f"export_seq = {export_seq}",
        f"exported_at = {_toml_str(exported_at)}",
        "+++",
    ]
    chunks: list[str] = ["\n".join(header_lines)]
    for frow in exported_facts:
        chunks.append(_render_fact_block(frow))
    for rrow in exported_recs:
        chunks.append(_render_record_block(rrow))
    rendered = "\n\n".join(chunks) + "\n"

    if out_path is None:
        edits_dir = root / "edits"
        if edits_dir.is_symlink():
            raise StoreError(f"refusing symlinked edits directory: {edits_dir}")
        edits_dir.mkdir(parents=True, exist_ok=True)
        try:
            os.chmod(edits_dir, 0o700)
        except OSError:
            pass
        space_slug = space or "all"
        target: Path | None = None
        for _ in range(16):
            candidate = edits_dir / f"export-seq{export_seq}-{space_slug}-{secrets.token_hex(3)}.md"
            try:
                _atomic_write_text(candidate, rendered, mode=0o600, label="edit export", exclusive=True)
                target = candidate
                break
            except FileExistsError:
                continue
        if target is None:
            raise StoreError("could not allocate unique export filename")
    else:
        raw_out = Path(out_path).expanduser()
        if raw_out.is_symlink():
            raise StoreError(f"refusing symlinked export path: {raw_out}")
        raw_out.parent.mkdir(parents=True, exist_ok=True)
        target = raw_out.parent.resolve() / raw_out.name
        if target.is_symlink():
            raise StoreError(f"refusing symlinked export path: {target}")
        try:
            _atomic_write_text(
                target,
                rendered,
                mode=0o600,
                label="edit export",
                exclusive=not overwrite,
            )
        except FileExistsError as exc:
            if target.is_symlink():
                raise StoreError(f"refusing symlinked export path: {target}") from exc
            raise StoreError(
                f"export file already exists: {target}; pass overwrite=True or choose a new path"
            ) from exc

    return {
        "status": "exported",
        "instance": str(root),
        "path": str(target),
        "format": EDIT_FORMAT_VERSION,
        "export_seq": export_seq,
        "exported_at": exported_at,
        "facts_count": len(exported_facts),
        "records_count": len(exported_recs),
        "total_items": len(exported_facts) + len(exported_recs),
        "space": space,
    }


# ---------------------------------------------------------------------------
# Parsing & commit-barrier validation for edit-apply
# ---------------------------------------------------------------------------


def _parse_edit_document(text: str) -> tuple[dict[str, Any], list[tuple[dict[str, Any], str]]]:
    cleaned = text.lstrip("\ufeff")
    lines = cleaned.splitlines()
    idx = 0
    while idx < len(lines) and not lines[idx].strip():
        idx += 1
    if idx >= len(lines) or lines[idx].strip() != "+++":
        raise TruthValidationError("missing opening '+++' TOML header in edit file")
    hdr_start = idx + 1
    hdr_end: int | None = None
    for j in range(hdr_start, len(lines)):
        if lines[j].strip() == "+++":
            hdr_end = j
            break
    if hdr_end is None:
        raise TruthValidationError("unclosed TOML header '+++' in edit file")
    try:
        header = tomllib.loads("\n".join(lines[hdr_start:hdr_end]))
    except tomllib.TOMLDecodeError as exc:
        raise TruthValidationError(f"invalid header TOML: {exc}") from exc
    if not isinstance(header, dict) or header.get("format") != EDIT_FORMAT_VERSION:
        raise TruthValidationError(
            f"unsupported edit file format: expected {EDIT_FORMAT_VERSION!r}, got {header.get('format')!r}"
        )

    # Locate all <!-- brill-brain:item --> markers after the header.
    marker_indices: list[int] = []
    for pos in range(hdr_end + 1, len(lines)):
        if _ITEM_BLOCK_RE.match(lines[pos].strip()):
            # Verify a '+++' frontmatter block follows (ignoring blank lines) so stray comments in prose don't break.
            k = pos + 1
            while k < len(lines) and not lines[k].strip():
                k += 1
            if k < len(lines) and lines[k].strip() == "+++":
                marker_indices.append(pos)

    blocks: list[tuple[dict[str, Any], str]] = []
    for b_idx, start_pos in enumerate(marker_indices):
        end_pos = marker_indices[b_idx + 1] if b_idx + 1 < len(marker_indices) else len(lines)
        k = start_pos + 1
        while k < end_pos and not lines[k].strip():
            k += 1
        if k >= end_pos or lines[k].strip() != "+++":
            raise TruthValidationError(f"item block #{b_idx + 1} is missing opening '+++' frontmatter")
        fm_start = k + 1
        fm_end: int | None = None
        for j in range(fm_start, end_pos):
            if lines[j].strip() == "+++":
                fm_end = j
                break
        if fm_end is None:
            raise TruthValidationError(f"item block #{b_idx + 1} has unclosed '+++' frontmatter")
        try:
            meta = tomllib.loads("\n".join(lines[fm_start:fm_end]))
        except tomllib.TOMLDecodeError as exc:
            raise TruthValidationError(f"invalid TOML in item block #{b_idx + 1}: {exc}") from exc
        if not isinstance(meta, dict):
            raise TruthValidationError(f"item block #{b_idx + 1} frontmatter must be a TOML table")
        body = "\n".join(lines[fm_end + 1 : end_pos]).strip()
        blocks.append((meta, body))

    return header, blocks


def _require_str_list(raw: Any, field_name: str) -> list[str]:
    if raw is None:
        return []
    if not isinstance(raw, list) or not all(isinstance(x, str) for x in raw):
        raise TruthValidationError(f"{field_name} must be a list of strings")
    out: list[str] = []
    for item in raw:
        val = item.strip()
        if not val:
            continue
        if CONTROL_CHAR_RE.search(val):
            raise TruthValidationError(f"{field_name} contains invalid control characters")
        out.append(val)
    return out


def _validate_time_window(valid_from_raw: Any, expires_at_raw: Any) -> tuple[str, str]:
    vf_str = str(valid_from_raw or "").strip()
    ex_str = str(expires_at_raw or "").strip()
    vf_ts = parse_iso_utc(vf_str) if vf_str else None
    ex_ts = parse_iso_utc(ex_str) if ex_str else None
    if vf_ts is not None and ex_ts is not None and vf_ts >= ex_ts:
        raise TruthValidationError("valid_from must be strictly earlier than expires_at")
    return (format_iso_utc(vf_ts) if vf_ts is not None else ""), (format_iso_utc(ex_ts) if ex_ts is not None else "")


def _check_space_allowed(cfg: BrainConfig, space: str) -> str:
    validate_strict_enum(space, VALID_SPACES, "space")
    if cfg.scope in ("personal", "work") and space != cfg.scope:
        raise TruthValidationError(f"space {space!r} is not allowed in {cfg.scope!r} vault")
    return space


def _check_project_allowed(cfg: BrainConfig, project_id: str) -> str:
    pid = sanitize_name(project_id)
    if cfg.scope in ("personal", "work") and pid in ("personal", "work") and pid != cfg.scope:
        raise TruthValidationError(
            f"ERR_SCOPE_MISMATCH: vault scope is {cfg.scope!r}, cannot use project_id {pid!r} here"
        )
    return pid


def _default_space(cfg: BrainConfig, project_id: str) -> str:
    if cfg.scope in ("personal", "work"):
        return cfg.scope
    if project_id in ("personal", "work"):
        return project_id
    return "general"


def _render_state_lines(state: dict[str, Any]) -> list[str]:
    if state["entity"] == "fact":
        lines = [
            f"entity = fact",
            f"space = {state['space']}",
            f"key = {state['key']}",
            f"project_id = {state['project_id']}",
            f"status = {state['status']}",
            f"epistemic = {state['epistemic']}",
            f"confidence = {state['confidence']}",
            f"unit = {state['unit']}",
            f"valid_from = {state['valid_from']}",
            f"expires_at = {state['expires_at']}",
            "---",
        ]
        lines.extend(state["value"].splitlines() or [""])
        return lines

    lines = [
        f"entity = record",
        f"id = {state['id'] or '(auto)'}",
        f"space = {state['space']}",
        f"kind = {state['kind']}",
        f"project_id = {state['project_id']}",
        f"subject = {state['subject']}",
        f"title = {state['title']}",
        f"status = {state['status']}",
        f"epistemic = {state['epistemic']}",
        f"confidence = {state['confidence']}",
        f"standing = {_toml_bool(bool(state['standing']))}",
        f"triggers = {_toml_list(list(state['triggers']))}",
        f"keys = {_toml_list(list(state['keys']))}",
        f"tags = {_toml_list(list(state['tags']))}",
        f"valid_from = {state['valid_from']}",
        f"expires_at = {state['expires_at']}",
        f"next_step = {state['next_step']}",
        f"due_date = {state['due_date']}",
        f"owner = {state['owner']}",
        "---",
    ]
    lines.extend(state["body"].splitlines() or [""])
    return lines


def _load_tombstone_sets(
    con: sqlite3.Connection,
) -> tuple[set[tuple[str, str]], set[tuple[str, str]], set[str], set[tuple[str, str]]]:
    fact_tombs: set[tuple[str, str]] = set()
    rec_space_tombs: set[tuple[str, str]] = set()
    rec_all_tombs_lower: set[str] = set()
    content_hash_tombs: set[tuple[str, str]] = set()
    try:
        for row in con.execute("SELECT space, target_type, target_id, content_sha256 FROM content_tombstones").fetchall():
            tspace = str(row["space"])
            tid = str(row["target_id"] or "")
            chash = str(row["content_sha256"] or "")
            if chash and chash not in TRIVIAL_SCALAR_HASHES:
                content_hash_tombs.add((tspace, chash))
            if row["target_type"] == "fact" and tid:
                fact_tombs.add((tspace, tid.lower()))
            elif row["target_type"] == "record" and tid:
                rec_space_tombs.add((tspace, tid.lower()))
                rec_all_tombs_lower.add(tid.lower())
    except sqlite3.OperationalError:
        pass
    return fact_tombs, rec_space_tombs, rec_all_tombs_lower, content_hash_tombs


def _verify_standing_cap(
    con: sqlite3.Connection,
    *,
    creates: list[dict[str, Any]],
    updates: list[dict[str, Any]],
    retracts: list[dict[str, Any]],
    forgets: list[dict[str, Any]],
) -> None:
    """Enforce projected standing safety constraint count <= MAX_STANDING_PER_VAULT per space.

    Pure forgets/retracts never fail the cap; any surviving disputed peer whose activation
    would exceed MAX_STANDING_PER_VAULT is safely demoted inside _detach_disputed_peers.
    """
    touched_standing_spaces: set[str] = set()
    active_standing: dict[str, str] = {}
    for row in con.execute(
        "SELECT id, space, status, epistemic FROM records WHERE standing = 1"
    ).fetchall():
        if str(row["status"]) not in _STANDING_EXCLUDED_STATUSES and str(row["status"]) != "disputed" and str(row["epistemic"]) == "settled":
            active_standing[str(row["id"])] = str(row["space"])

    for item in forgets:
        if item["entity"] == "record":
            active_standing.pop(item["id"], None)
    for item in retracts:
        if item["entity"] == "record":
            active_standing.pop(item["id"], None)
    for item in updates:
        if item["entity"] != "record":
            continue
        rid = item["id"]
        st = item["after"]
        if (
            st["standing"]
            and st["kind"] == "constraint"
            and st["status"] not in _STANDING_EXCLUDED_STATUSES
            and st["status"] != "disputed"
            and st["epistemic"] == "settled"
        ):
            active_standing[rid] = st["space"]
            touched_standing_spaces.add(st["space"])
        else:
            active_standing.pop(rid, None)

    new_standing_by_space: dict[str, int] = {}
    for item in creates:
        if item["entity"] != "record":
            continue
        st = item["after"]
        if (
            st["standing"]
            and st["kind"] == "constraint"
            and st["status"] not in _STANDING_EXCLUDED_STATUSES
            and st["status"] != "disputed"
            and st["epistemic"] == "settled"
        ):
            sp = st["space"]
            new_standing_by_space[sp] = new_standing_by_space.get(sp, 0) + 1
            touched_standing_spaces.add(sp)

    if not touched_standing_spaces:
        return
    by_space: dict[str, int] = {}
    for sp in active_standing.values():
        by_space[sp] = by_space.get(sp, 0) + 1
    for sp in touched_standing_spaces:
        projected = by_space.get(sp, 0) + new_standing_by_space.get(sp, 0)
        if projected > MAX_STANDING_PER_VAULT:
            raise TruthValidationError(
                f"standing safety constraint cap exceeded in space {sp!r}: "
                f"{projected} > {MAX_STANDING_PER_VAULT}"
            )


def _check_fact_commit_barrier(state: dict[str, Any], cfg: BrainConfig) -> None:
    _check_space_allowed(cfg, state["space"])
    if not FACT_KEY_RE.match(state["key"]):
        raise TruthValidationError(
            f"invalid fact key {state['key']!r}: use dotted lowercase segments like 'app.region'"
        )
    _check_project_allowed(cfg, state["project_id"])
    if not state["value"]:
        raise TruthValidationError(f"fact {state['key']!r} value cannot be empty")
    validate_strict_enum(state["status"], _WRITABLE_FACT_STATUSES, "fact status")
    validate_strict_enum(state["epistemic"], _WRITABLE_EPISTEMIC, "epistemic")
    validate_strict_enum(state["confidence"], _VALID_CONFIDENCE, "confidence")
    if CONTROL_CHAR_RE.search(state["unit"]):
        raise TruthValidationError(f"fact {state['key']!r} unit contains control characters")
    _validate_time_window(state["valid_from"], state["expires_at"])
    for field_name in ("key", "value", "unit"):
        if contains_secret(state[field_name]):
            raise TruthValidationError(f"secret material detected in fact {state['key']!r} ({field_name})")


def _check_record_commit_barrier(state: dict[str, Any], cfg: BrainConfig, *, is_create: bool) -> None:
    _check_space_allowed(cfg, state["space"])
    if is_create:
        if state["id"]:
            validate_record_id(state["id"])
    else:
        if not state["id"]:
            raise TruthValidationError("record id is required for existing record")
    validate_strict_enum(state["kind"], STORABLE_RECORD_KINDS, "kind")
    _check_project_allowed(cfg, state["project_id"])
    if not state["body"]:
        raise TruthValidationError("record body cannot be empty")
    if not state["title"]:
        raise TruthValidationError("record title cannot be empty")
    validate_strict_enum(state["status"], _WRITABLE_RECORD_STATUSES, "record status")
    validate_strict_enum(state["epistemic"], _WRITABLE_EPISTEMIC, "epistemic")
    validate_strict_enum(state["confidence"], _VALID_CONFIDENCE, "confidence")
    if not isinstance(state["standing"], bool):
        raise TruthValidationError("standing must be a boolean")
    if state["standing"]:
        if state["kind"] != "constraint":
            raise TruthValidationError("standing = true is only permitted on kind = 'constraint'")
        if state["epistemic"] != "settled" or state["status"] == "inbox":
            raise TruthValidationError("standing constraints must be settled and active (not inbox/tentative)")
        state["triggers"] = validate_standing_triggers(state["triggers"])
    _validate_time_window(state["valid_from"], state["expires_at"])
    for text_field in ("title", "body", "subject", "next_step", "due_date", "owner"):
        if contains_secret(state[text_field]):
            raise TruthValidationError(f"secret material detected in record ({text_field})")
    for list_field in ("triggers", "keys", "tags"):
        for val in state[list_field]:
            if contains_secret(val):
                raise TruthValidationError(f"secret material detected in record ({list_field})")


def plan_edit_apply(
    instance_dir: str | Path,
    edited_path: str | Path,
    *,
    actor: str = "human",
) -> EditPlan:
    """Validate an edited Markdown file against live SQLite and build a zero-write diff plan."""
    del actor  # Kept in signature for caller symmetry; human_md validates uniformly.
    root = Path(instance_dir).expanduser().resolve()
    cfg: BrainConfig = load_config(root)

    raw_edited = Path(edited_path).expanduser()
    if raw_edited.is_symlink():
        raise StoreError(f"refusing symlinked edit file: {raw_edited}")
    if not raw_edited.is_file():
        raise FileNotFoundError(f"edit file not found: {raw_edited}")

    text = raw_edited.read_text(encoding="utf-8")
    header, blocks = _parse_edit_document(text)
    export_seq = int(header.get("export_seq", 0))
    hdr_scope = str(header.get("vault_scope") or "").strip().lower()
    if hdr_scope and cfg.scope in ("personal", "work") and hdr_scope != cfg.scope:
        raise EditConflictError(
            f"export vault_scope {hdr_scope!r} does not match target instance scope {cfg.scope!r}"
        )

    creates: list[dict[str, Any]] = []
    updates: list[dict[str, Any]] = []
    retracts: list[dict[str, Any]] = []
    forgets: list[dict[str, Any]] = []
    diff_chunks: list[str] = []
    unchanged_count = 0

    seen_fact_targets: set[tuple[str, str]] = set()
    seen_record_targets: set[str] = set()

    con = connect_ro(root)
    try:
        seq_row = con.execute("SELECT coalesce(max(seq), 0) AS seq FROM write_log").fetchone()
        live_seq = int(seq_row["seq"]) if seq_row else 0
        fact_tombs, rec_space_tombs, rec_tombs_lower, content_hash_tombs = _load_tombstone_sets(con)

        for idx, (meta, body) in enumerate(blocks, start=1):
            entity = str(meta.get("entity") or "").strip().lower()
            if entity not in ("fact", "record"):
                raise TruthValidationError(f"item block #{idx}: invalid entity {entity!r} (expected 'fact' or 'record')")
            action = str(meta.get("action") or "keep").strip().lower()
            if action not in _EDIT_ACTIONS:
                raise TruthValidationError(
                    f"item block #{idx}: invalid action {action!r}; expected one of {sorted(_EDIT_ACTIONS)}"
                )

            if entity == "fact":
                fkey = str(meta.get("key") or "").strip()
                if not fkey:
                    raise TruthValidationError(f"item block #{idx}: fact key is required")
                project_id = sanitize_name(str(meta.get("project_id") or "general"))
                space = str(meta.get("space") or _default_space(cfg, project_id)).strip().lower()
                _check_space_allowed(cfg, space)

                target_key = (space, fkey)
                if target_key in seen_fact_targets:
                    raise TruthValidationError(f"duplicate fact block for {space}:{fkey}")
                seen_fact_targets.add(target_key)

                if action == "create":
                    raw_ver = meta.get("version", 0)
                    if isinstance(raw_ver, bool) or not isinstance(raw_ver, int) or raw_ver != 0:
                        raise TruthValidationError(f"fact {space}:{fkey}: action='create' requires integer version = 0")
                    vf_norm, ex_norm = _validate_time_window(meta.get("valid_from"), meta.get("expires_at"))
                    state = _fact_state_dict(
                        space=space,
                        key=fkey,
                        project_id=project_id,
                        value=body.strip(),
                        unit=str(meta.get("unit") or "").strip(),
                        status=str(meta.get("status") or "current").strip(),
                        epistemic=str(meta.get("epistemic") or "settled").strip(),
                        confidence="user_confirmed",
                        valid_from=vf_norm,
                        expires_at=ex_norm,
                    )
                    _check_fact_commit_barrier(state, cfg)
                    if (space, fkey.lower()) in fact_tombs:
                        raise EditConflictError(f"fact {space}:{fkey} is tombstoned and cannot be recreated")
                    val_hash = normalize_content_hash(state["value"])
                    if val_hash and (space, val_hash) in content_hash_tombs:
                        raise EditConflictError(f"fact {space}:{fkey} contains previously forgotten content in space {space!r}")
                    existing = con.execute(
                        "SELECT status FROM facts WHERE space = ? AND key = ?",
                        (space, fkey),
                    ).fetchone()
                    if existing is not None:
                        raise EditConflictError(
                            f"fact {space}:{fkey} already exists (status={existing['status']}); "
                            "edit the existing block instead of action='create'"
                        )
                    creates.append({"entity": "fact", "space": space, "key": fkey, "after": state})
                    diff = "\n".join(
                        difflib.unified_diff(
                            [],
                            _render_state_lines(state),
                            fromfile="/dev/null",
                            tofile=f"create:fact:{space}:{fkey}",
                            lineterm="",
                        )
                    )
                    if diff:
                        diff_chunks.append(diff)
                    continue

                # Existing fact: keep, update, retract, or forget.
                if "version" not in meta or not isinstance(meta["version"], int) or isinstance(meta["version"], bool):
                    raise TruthValidationError(f"fact {space}:{fkey}: integer version is required")
                block_version = int(meta["version"])
                block_base_sha = str(meta.get("base_sha256") or "").strip()
                if not block_base_sha:
                    raise TruthValidationError(f"fact {space}:{fkey}: base_sha256 is required")

                if action in ("retract", "forget"):
                    live = con.execute(
                        "SELECT * FROM facts WHERE space = ? AND key = ?",
                        (space, fkey),
                    ).fetchone()
                    if live is None:
                        raise EditConflictError(f"fact {space}:{fkey} no longer exists")
                    if str(live["status"]) == "forgotten" or (space, fkey.lower()) in fact_tombs:
                        raise EditConflictError(f"fact {space}:{fkey} was already forgotten")
                    live_state = _fact_state_from_row(live)
                    live_sha = _sha256_canonical(live_state)
                    if int(live["version"]) != block_version or live_sha != block_base_sha:
                        raise EditConflictError(
                            f"conflict on fact {space}:{fkey}: expected v{block_version} ({block_base_sha[:12]}), "
                            f"live is v{live['version']} ({live_sha[:12]})"
                        )
                    op_entry = {
                        "entity": "fact",
                        "space": space,
                        "key": fkey,
                        "expected_version": block_version,
                        "base_sha256": block_base_sha,
                        "before": live_state,
                    }
                    if action == "retract":
                        retracts.append(op_entry)
                        after_lines = ["status = retracted"]
                        tofile = f"retract:fact:{space}:{fkey}"
                    else:
                        forgets.append(op_entry)
                        after_lines = []
                        tofile = f"forget:fact:{space}:{fkey}"
                    diff = "\n".join(
                        difflib.unified_diff(
                            _render_state_lines(live_state),
                            after_lines,
                            fromfile=f"live:fact:{space}:{fkey}@v{block_version}",
                            tofile=tofile,
                            lineterm="",
                        )
                    )
                    if diff:
                        diff_chunks.append(diff)
                    continue

                # action is "keep" or "update"
                vf_norm, ex_norm = _validate_time_window(meta.get("valid_from"), meta.get("expires_at"))
                parsed_state = _fact_state_dict(
                    space=space,
                    key=fkey,
                    project_id=project_id,
                    value=body.strip(),
                    unit=str(meta.get("unit") or "").strip(),
                    status=str(meta.get("status") or "current").strip(),
                    epistemic=str(meta.get("epistemic") or "settled").strip(),
                    confidence=str(meta.get("confidence") or "user_confirmed").strip(),
                    valid_from=vf_norm,
                    expires_at=ex_norm,
                )
                parsed_sha = _sha256_canonical(parsed_state)
                if action == "keep" and parsed_sha == block_base_sha:
                    unchanged_count += 1
                    continue

                live = con.execute(
                    "SELECT * FROM facts WHERE space = ? AND key = ?",
                    (space, fkey),
                ).fetchone()
                if live is None:
                    raise EditConflictError(f"fact {space}:{fkey} no longer exists")
                if str(live["status"]) == "forgotten" or (space, fkey.lower()) in fact_tombs:
                    raise EditConflictError(f"fact {space}:{fkey} was forgotten")
                live_state = _fact_state_from_row(live)
                live_sha = _sha256_canonical(live_state)
                if int(live["version"]) != block_version or live_sha != block_base_sha:
                    raise EditConflictError(
                        f"conflict on fact {space}:{fkey}: expected v{block_version} ({block_base_sha[:12]}), "
                        f"live is v{live['version']} ({live_sha[:12]})"
                    )
                if parsed_sha == block_base_sha:
                    unchanged_count += 1
                    continue

                applied_state = dict(parsed_state)
                applied_state["confidence"] = "user_confirmed"
                _check_fact_commit_barrier(applied_state, cfg)
                val_hash = normalize_content_hash(applied_state["value"])
                if val_hash and (space, val_hash) in content_hash_tombs:
                    raise EditConflictError(f"fact {space}:{fkey} contains previously forgotten content in space {space!r}")
                updates.append({
                    "entity": "fact",
                    "space": space,
                    "key": fkey,
                    "expected_version": block_version,
                    "base_sha256": block_base_sha,
                    "before": live_state,
                    "after": applied_state,
                })
                diff = "\n".join(
                    difflib.unified_diff(
                        _render_state_lines(live_state),
                        _render_state_lines(applied_state),
                        fromfile=f"live:fact:{space}:{fkey}@v{block_version}",
                        tofile=f"edit:fact:{space}:{fkey}@v{block_version + 1}",
                        lineterm="",
                    )
                )
                if diff:
                    diff_chunks.append(diff)
                continue

            # Record block
            rid = str(meta.get("id") or "").strip()
            project_id = sanitize_name(str(meta.get("project_id") or "general"))
            space = str(meta.get("space") or _default_space(cfg, project_id)).strip().lower()
            _check_space_allowed(cfg, space)

            if rid:
                rid_lower = rid.lower()
                if rid_lower in seen_record_targets:
                    raise TruthValidationError(f"duplicate record block for id {rid!r}")
                seen_record_targets.add(rid_lower)

            if action == "create":
                raw_ver = meta.get("version", 0)
                if isinstance(raw_ver, bool) or not isinstance(raw_ver, int) or raw_ver != 0:
                    raise TruthValidationError(f"record block #{idx}: action='create' requires integer version = 0")
                if rid:
                    validate_record_id(rid)
                    if rid.lower() in rec_tombs_lower:
                        raise EditConflictError(f"record id {rid!r} is tombstoned and cannot be reused")
                    existing = con.execute(
                        "SELECT id FROM records WHERE lower(id) = lower(?)",
                        (rid,),
                    ).fetchone()
                    if existing is not None:
                        raise EditConflictError(f"record id {rid!r} already exists")
                kind = str(meta.get("kind") or "note").strip()
                raw_standing = meta.get("standing", False)
                if not isinstance(raw_standing, bool):
                    raise TruthValidationError(f"record block #{idx}: standing must be a TOML boolean")
                vf_norm, ex_norm = _validate_time_window(meta.get("valid_from"), meta.get("expires_at"))
                raw_subj = normalize_slug(str(meta.get("subject") or "").strip()) or ""
                rec_body = body.strip()
                raw_title = str(meta.get("title") or "").strip()
                rec_title = raw_title if raw_title else _one_line(rec_body)
                default_status = "open" if kind == "action" else "active"
                tags = _require_str_list(meta.get("tags"), "tags")
                if raw_subj and not is_single_valued_slot(raw_subj) and raw_subj not in tags:
                    tags.append(raw_subj)
                state = _record_state_dict(
                    record_id=rid,
                    space=space,
                    kind=kind,
                    project_id=project_id,
                    subject=raw_subj,
                    title=rec_title,
                    body=rec_body,
                    status=str(meta.get("status") or default_status).strip(),
                    epistemic=str(meta.get("epistemic") or "settled").strip(),
                    confidence="user_confirmed",
                    standing=raw_standing,
                    triggers=_require_str_list(meta.get("triggers"), "triggers"),
                    keys=_require_str_list(meta.get("keys"), "keys"),
                    tags=tags,
                    valid_from=vf_norm,
                    expires_at=ex_norm,
                    next_step=str(meta.get("next_step") or "").strip(),
                    due_date=str(meta.get("due_date") or "").strip(),
                    owner=str(meta.get("owner") or "").strip(),
                )
                _check_record_commit_barrier(state, cfg, is_create=True)
                body_hash = normalize_content_hash(state["body"])
                if body_hash and (space, body_hash) in content_hash_tombs:
                    raise EditConflictError(f"record contains previously forgotten content in space {space!r}")
                creates.append({"entity": "record", "id": rid, "space": space, "after": state})
                label = rid or f"new-{kind}-{len(creates)}"
                diff = "\n".join(
                    difflib.unified_diff(
                        [],
                        _render_state_lines(state),
                        fromfile="/dev/null",
                        tofile=f"create:record:{label}",
                        lineterm="",
                    )
                )
                if diff:
                    diff_chunks.append(diff)
                continue

            # Existing record: keep, update, retract, or forget.
            if not rid:
                raise TruthValidationError(f"item block #{idx}: record id is required for action={action!r}")
            if "version" not in meta or not isinstance(meta["version"], int) or isinstance(meta["version"], bool):
                raise TruthValidationError(f"record {rid}: integer version is required")
            block_version = int(meta["version"])
            block_base_sha = str(meta.get("base_sha256") or "").strip()
            if not block_base_sha:
                raise TruthValidationError(f"record {rid}: base_sha256 is required")

            if action in ("retract", "forget"):
                live = con.execute("SELECT * FROM records WHERE id = ?", (rid,)).fetchone()
                if live is None:
                    raise EditConflictError(f"record {rid} no longer exists")
                if str(live["status"]) == "forgotten" or (str(live["space"]), rid.lower()) in rec_space_tombs:
                    raise EditConflictError(f"record {rid} was already forgotten")
                live_state = _record_state_from_row(live)
                live_sha = _sha256_canonical(live_state)
                if int(live["version"]) != block_version or live_sha != block_base_sha:
                    raise EditConflictError(
                        f"conflict on record {rid}: expected v{block_version} ({block_base_sha[:12]}), "
                        f"live is v{live['version']} ({live_sha[:12]})"
                    )
                op_entry = {
                    "entity": "record",
                    "id": rid,
                    "space": live_state["space"],
                    "expected_version": block_version,
                    "base_sha256": block_base_sha,
                    "before": live_state,
                }
                if action == "retract":
                    retracts.append(op_entry)
                    after_lines = ["status = retracted"]
                    tofile = f"retract:record:{rid}"
                else:
                    forgets.append(op_entry)
                    after_lines = []
                    tofile = f"forget:record:{rid}"
                diff = "\n".join(
                    difflib.unified_diff(
                        _render_state_lines(live_state),
                        after_lines,
                        fromfile=f"live:record:{rid}@v{block_version}",
                        tofile=tofile,
                        lineterm="",
                    )
                )
                if diff:
                    diff_chunks.append(diff)
                continue

            # action is "keep" or "update"
            raw_standing = meta.get("standing", False)
            if not isinstance(raw_standing, bool):
                raise TruthValidationError(f"record {rid}: standing must be a TOML boolean")
            vf_norm, ex_norm = _validate_time_window(meta.get("valid_from"), meta.get("expires_at"))
            parsed_state = _record_state_dict(
                record_id=rid,
                space=space,
                kind=str(meta.get("kind") or "note").strip(),
                project_id=project_id,
                subject=str(meta.get("subject") or "").strip(),
                title=str(meta.get("title") or "").strip(),
                body=body.strip(),
                status=str(meta.get("status") or "active").strip(),
                epistemic=str(meta.get("epistemic") or "settled").strip(),
                confidence=str(meta.get("confidence") or "user_confirmed").strip(),
                standing=raw_standing,
                triggers=_require_str_list(meta.get("triggers"), "triggers"),
                keys=_require_str_list(meta.get("keys"), "keys"),
                tags=_require_str_list(meta.get("tags"), "tags"),
                valid_from=vf_norm,
                expires_at=ex_norm,
                next_step=str(meta.get("next_step") or "").strip(),
                due_date=str(meta.get("due_date") or "").strip(),
                owner=str(meta.get("owner") or "").strip(),
            )
            parsed_sha = _sha256_canonical(parsed_state)
            if action == "keep" and parsed_sha == block_base_sha:
                unchanged_count += 1
                continue

            live = con.execute("SELECT * FROM records WHERE id = ?", (rid,)).fetchone()
            if live is None:
                raise EditConflictError(f"record {rid} no longer exists")
            if str(live["status"]) == "forgotten" or (str(live["space"]), rid.lower()) in rec_space_tombs:
                raise EditConflictError(f"record {rid} was forgotten")
            live_state = _record_state_from_row(live)
            live_sha = _sha256_canonical(live_state)
            if int(live["version"]) != block_version or live_sha != block_base_sha:
                raise EditConflictError(
                    f"conflict on record {rid}: expected v{block_version} ({block_base_sha[:12]}), "
                    f"live is v{live['version']} ({live_sha[:12]})"
                )
            if parsed_sha == block_base_sha:
                unchanged_count += 1
                continue

            applied_state = dict(parsed_state)
            applied_state["confidence"] = "user_confirmed"
            if not applied_state["title"] or (
                applied_state["body"] != live_state["body"]
                and applied_state["title"] == live_state["title"]
                and live_state["title"] == _one_line(live_state["body"])
            ):
                applied_state["title"] = _one_line(applied_state["body"])
            norm_subj = normalize_slug(applied_state["subject"]) or ""
            applied_state["subject"] = norm_subj
            if norm_subj and not is_single_valued_slot(norm_subj) and norm_subj not in applied_state["tags"]:
                applied_state["tags"] = [*applied_state["tags"], norm_subj]
            _check_record_commit_barrier(applied_state, cfg, is_create=False)
            body_hash = normalize_content_hash(applied_state["body"])
            if body_hash and (applied_state["space"], body_hash) in content_hash_tombs:
                raise EditConflictError(
                    f"record {rid} contains previously forgotten content in space {applied_state['space']!r}"
                )

            updates.append({
                "entity": "record",
                "id": rid,
                "space": applied_state["space"],
                "expected_version": block_version,
                "base_sha256": block_base_sha,
                "before": live_state,
                "after": applied_state,
            })
            diff = "\n".join(
                difflib.unified_diff(
                    _render_state_lines(live_state),
                    _render_state_lines(applied_state),
                    fromfile=f"live:record:{rid}@v{block_version}",
                    tofile=f"edit:record:{rid}@v{block_version + 1}",
                    lineterm="",
                )
            )
            if diff:
                diff_chunks.append(diff)

        # Verify projected standing safety rule cap across the whole batch.
        _verify_standing_cap(
            con,
            creates=creates,
            updates=updates,
            retracts=retracts,
            forgets=forgets,
        )
    finally:
        con.close()

    plan_digest = _sha256_canonical({
        "instance": str(root),
        "export_seq": export_seq,
        "creates": creates,
        "updates": updates,
        "retracts": retracts,
        "forgets": forgets,
    })
    return EditPlan(
        instance=str(root),
        export_seq=export_seq,
        live_seq=live_seq,
        plan_sha256=plan_digest,
        creates=creates,
        updates=updates,
        retracts=retracts,
        forgets=forgets,
        unchanged_count=unchanged_count,
        unified_diff="\n\n".join(diff_chunks),
    )


# ---------------------------------------------------------------------------
# Atomic TOCTOU-safe commit (`commit_edit_apply`)
# ---------------------------------------------------------------------------


def _ensure_project_v2(con: sqlite3.Connection, project_id: str, space: str, now: str) -> str:
    pid = sanitize_name(project_id)
    row = con.execute("SELECT id FROM projects WHERE id = ?", (pid,)).fetchone()
    if row is not None:
        return pid
    proj_space = pid if pid in ("personal", "work") else space
    title = pid.replace("-", " ").replace("_", " ").title()
    con.execute(
        """
        INSERT INTO projects (id, title, parent_id, status, description, created_at, updated_at, space)
        VALUES (?, ?, NULL, 'active', '', ?, ?, ?)
        """,
        (pid, title, now, now, proj_space),
    )
    con.execute("DELETE FROM search_fts WHERE entity = 'project' AND ref_id = ?", (pid,))
    con.execute(
        """
        INSERT INTO search_fts (entity, ref_id, space, project_id, kind, title, body)
        VALUES ('project', ?, ?, ?, 'project', ?, '')
        """,
        (pid, proj_space, pid, title),
    )
    return pid


def _insert_user_source(
    con: sqlite3.Connection,
    *,
    author: str,
    title: str,
    content: str,
    space: str,
    project_id: str,
    now: str,
    index_fts: bool,
) -> str:
    src_id = f"src-{secrets.token_hex(7)}"
    con.execute(
        """
        INSERT INTO sources (id, kind, author, title, content, location, created_at, source_type)
        VALUES (?, 'user', ?, ?, ?, '', ?, 'user_direct')
        """,
        (src_id, author, title, content, now),
    )
    con.execute("DELETE FROM search_fts WHERE entity = 'source' AND ref_id = ?", (src_id,))
    if index_fts:
        con.execute(
            """
            INSERT INTO search_fts (entity, ref_id, space, project_id, kind, title, body)
            VALUES ('source', ?, ?, ?, 'user', ?, ?)
            """,
            (src_id, space, project_id, title, content),
        )
    return src_id


def _upsert_fts_fact(
    con: sqlite3.Connection,
    *,
    key: str,
    space: str,
    project_id: str,
    value: str,
    unit: str,
    quote: str,
    status: str,
    epistemic: str,
) -> None:
    con.execute("DELETE FROM search_fts WHERE entity = 'fact' AND ref_id = ? AND space = ?", (key, space))
    if status in _FTS_LIVE_FACT_STATUSES and epistemic == "settled":
        con.execute(
            """
            INSERT INTO search_fts (entity, ref_id, space, project_id, kind, title, body)
            VALUES ('fact', ?, ?, ?, 'fact', ?, ?)
            """,
            (
                key,
                space,
                project_id,
                f"{key} {key.replace('.', ' ').replace('_', ' ')}",
                f"{value} {unit} {quote}".strip(),
            ),
        )


def _upsert_fts_record(
    con: sqlite3.Connection,
    *,
    record_id: str,
    space: str,
    project_id: str,
    kind: str,
    title: str,
    body: str,
    next_step: str,
    status: str,
    epistemic: str,
) -> None:
    con.execute("DELETE FROM search_fts WHERE entity = 'record' AND ref_id = ?", (record_id,))
    if status in _FTS_LIVE_RECORD_STATUSES and epistemic == "settled":
        con.execute(
            """
            INSERT INTO search_fts (entity, ref_id, space, project_id, kind, title, body)
            VALUES ('record', ?, ?, ?, ?, ?, ?)
            """,
            (record_id, space, project_id, kind, title, f"{body} {next_step}".strip()),
        )


def _log_write_v2(
    con: sqlite3.Connection,
    *,
    agent: str,
    intent: str,
    op: str,
    target_type: str,
    target_id: str,
    space: str,
    payload: dict[str, Any],
    receipt: dict[str, Any],
    now: str,
) -> None:
    cid = f"{sanitize_name(agent)}-edit-{secrets.token_hex(8)}"
    digest = _sha256_canonical(payload)
    con.execute(
        """
        INSERT INTO write_log (
            change_id, agent, intent, op, target_type, target_id,
            payload_sha256, receipt_json, created_at, space
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (cid, agent, intent, op, target_type, target_id, digest, json.dumps(receipt, sort_keys=True), now, space),
    )


def _detach_disputed_peers(con: sqlite3.Connection, removed_id: str, now: str, actor: str) -> None:
    """Remove a retracted/forgotten record ID from any surviving disputed peer's conflicts_with_json."""
    rows = con.execute(
        "SELECT id, space, status, standing, conflicts_with_json FROM records WHERE conflicts_with_json LIKE ?",
        (f"%{removed_id}%",),
    ).fetchall()
    for peer in rows:
        pid = str(peer["id"])
        if pid == removed_id:
            continue
        peers = _json_str_list(peer["conflicts_with_json"])
        if removed_id not in peers:
            continue
        remaining = [x for x in peers if x != removed_id]
        new_status = "active" if (not remaining and str(peer["status"]) == "disputed") else str(peer["status"])
        new_standing = int(peer["standing"])
        if new_status == "active" and new_standing == 1:
            active_standing = int(
                con.execute(
                    "SELECT count(*) FROM records WHERE space = ? AND standing = 1 AND status = 'active' AND id != ?",
                    (str(peer["space"]), pid),
                ).fetchone()[0]
            )
            if active_standing >= MAX_STANDING_PER_VAULT:
                new_standing = 0
        con.execute(
            "UPDATE records SET conflicts_with_json = ?, status = ?, standing = ?, updated_at = ?, updated_by = ? WHERE id = ?",
            (json.dumps(remaining), new_status, new_standing, now, actor, pid),
        )


def _redact_sources_in_tx(con: sqlite3.Connection, source_ids: set[str], now: str) -> None:
    for sid in source_ids:
        if not sid:
            continue
        con.execute(
            "UPDATE sources SET author = ?, title = ?, content = ?, location = '', redacted_at = ? WHERE id = ?",
            (REDACTED_MARKER, REDACTED_MARKER, REDACTED_MARKER, now, sid),
        )
        con.execute("DELETE FROM search_fts WHERE entity = 'source' AND ref_id = ?", (sid,))


def _unique_opaque_record_id(con: sqlite3.Connection, kind: str, tomb_lower: set[str]) -> str:
    prefix = kind[:4]
    for _ in range(32):
        candidate = f"rec-{prefix}-{secrets.token_hex(6)}"
        if candidate.lower() in tomb_lower:
            continue
        if con.execute("SELECT 1 FROM records WHERE lower(id) = lower(?)", (candidate,)).fetchone() is None:
            return candidate
    raise StoreError("could not allocate unique opaque record id")


def commit_edit_apply(
    instance_dir: str | Path,
    edited_path: str | Path,
    *,
    plan_sha256: str | None = None,
    actor: str = "human",
    reason: str = "human_edit",
    cleanup_file: bool = False,
) -> dict[str, Any]:
    """Atomically apply an edited Markdown file inside ONE BEGIN IMMEDIATE transaction (TOCTOU-safe)."""
    root = Path(instance_dir).expanduser().resolve()
    cfg: BrainConfig = load_config(root)
    plan = plan_edit_apply(root, edited_path, actor=actor)

    if plan_sha256 is not None and plan.plan_sha256 != plan_sha256.strip():
        raise EditConflictError(
            f"plan_sha256 mismatch: expected {plan_sha256.strip()!r}, computed {plan.plan_sha256!r}"
        )

    if not (plan.creates or plan.updates or plan.retracts or plan.forgets):
        cleaned = False
        if cleanup_file:
            raw_ed = Path(edited_path).expanduser()
            if not raw_ed.is_symlink() and raw_ed.is_file():
                raw_ed.unlink()
                cleaned = True
        return {
            "status": "noop",
            "instance": str(root),
            "plan_sha256": plan.plan_sha256,
            "created": [],
            "updated": [],
            "retracted": [],
            "forgotten": [],
            "unchanged_count": plan.unchanged_count,
            "applied_count": 0,
            "overview_path": str(root / "OVERVIEW.md"),
            "physical_scrub_complete": True,
            "cleaned_up": cleaned,
        }

    clean_actor = (actor or "human").strip() or "human"
    src_author = (cfg.principal if clean_actor == "human" and cfg.principal else clean_actor).strip() or clean_actor
    forget_reason_code = sanitize_reason_code(reason, "user_forget")
    edit_reason = str(reason or "human_edit").strip() or "human_edit"
    now = utc_now()

    created_ids: list[str] = []
    updated_ids: list[str] = []
    retracted_ids: list[str] = []
    forgotten_ids: list[str] = []
    had_forgets = False
    scrub_gen: str | None = None
    phys_ok = True
    phys_warning: str | None = None

    con = connect_rw(root)
    try:
        con.execute("BEGIN IMMEDIATE")

        # 1. TOCTOU-safe re-verification inside the write lock BEFORE any mutation.
        fact_tombs, rec_space_tombs, rec_tombs_lower, content_hash_tombs = _load_tombstone_sets(con)

        locked_fact_rows: dict[tuple[str, str], sqlite3.Row] = {}
        locked_rec_rows: dict[str, sqlite3.Row] = {}

        for bucket in (plan.updates, plan.retracts, plan.forgets):
            for item in bucket:
                if item["entity"] == "fact":
                    key_tuple = (item["space"], item["key"])
                    live = con.execute(
                        "SELECT * FROM facts WHERE space = ? AND key = ?",
                        key_tuple,
                    ).fetchone()
                    if live is None:
                        raise EditConflictError(f"fact {item['space']}:{item['key']} vanished before commit")
                    if str(live["status"]) == "forgotten" or (item["space"], item["key"].lower()) in fact_tombs:
                        raise EditConflictError(f"fact {item['space']}:{item['key']} was forgotten before commit")
                    live_sha = _sha256_canonical(_fact_state_from_row(live))
                    if int(live["version"]) != item["expected_version"] or live_sha != item["base_sha256"]:
                        raise EditConflictError(
                            f"concurrent drift on fact {item['space']}:{item['key']}: "
                            f"expected v{item['expected_version']} ({item['base_sha256'][:12]}), "
                            f"live is v{live['version']} ({live_sha[:12]})"
                        )
                    locked_fact_rows[key_tuple] = live
                else:
                    rid = item["id"]
                    live = con.execute("SELECT * FROM records WHERE id = ?", (rid,)).fetchone()
                    if live is None:
                        raise EditConflictError(f"record {rid} vanished before commit")
                    if str(live["status"]) == "forgotten" or (str(live["space"]), rid.lower()) in rec_space_tombs:
                        raise EditConflictError(f"record {rid} was forgotten before commit")
                    live_sha = _sha256_canonical(_record_state_from_row(live))
                    if int(live["version"]) != item["expected_version"] or live_sha != item["base_sha256"]:
                        raise EditConflictError(
                            f"concurrent drift on record {rid}: "
                            f"expected v{item['expected_version']} ({item['base_sha256'][:12]}), "
                            f"live is v{live['version']} ({live_sha[:12]})"
                        )
                    locked_rec_rows[rid] = live

        for item in plan.creates:
            if item["entity"] == "fact":
                key_tuple = (item["space"], item["key"])
                if (item["space"], item["key"].lower()) in fact_tombs:
                    raise EditConflictError(f"fact {item['space']}:{item['key']} was tombstoned before commit")
                val_hash = normalize_content_hash(item["after"]["value"])
                if val_hash and (item["space"], val_hash) in content_hash_tombs:
                    raise EditConflictError(f"fact {item['space']}:{item['key']} contains forgotten content in space {item['space']!r}")
                if con.execute("SELECT 1 FROM facts WHERE space = ? AND key = ?", key_tuple).fetchone() is not None:
                    raise EditConflictError(f"fact {item['space']}:{item['key']} was created concurrently")
            else:
                rid = item["id"]
                body_hash = normalize_content_hash(item["after"]["body"])
                if body_hash and (item["space"], body_hash) in content_hash_tombs:
                    raise EditConflictError(f"record contains forgotten content in space {item['space']!r}")
                if rid:
                    if rid.lower() in rec_tombs_lower:
                        raise EditConflictError(f"record id {rid!r} was tombstoned before commit")
                    if con.execute("SELECT 1 FROM records WHERE lower(id) = lower(?)", (rid,)).fetchone() is not None:
                        raise EditConflictError(f"record id {rid!r} was created concurrently")

        for item in plan.updates:
            if item["entity"] == "fact":
                val_hash = normalize_content_hash(item["after"]["value"])
                if val_hash and (item["space"], val_hash) in content_hash_tombs:
                    raise EditConflictError(f"fact {item['space']}:{item['key']} contains forgotten content in space {item['space']!r}")
            else:
                body_hash = normalize_content_hash(item["after"]["body"])
                if body_hash and (item["space"], body_hash) in content_hash_tombs:
                    raise EditConflictError(f"record {item['id']} contains forgotten content in space {item['space']!r}")

        _verify_standing_cap(
            con,
            creates=plan.creates,
            updates=plan.updates,
            retracts=plan.retracts,
            forgets=plan.forgets,
        )

        # 2. Apply creates
        for item in plan.creates:
            st = item["after"]
            if item["entity"] == "fact":
                sp = st["space"]
                fkey = st["key"]
                pid = _ensure_project_v2(con, st["project_id"], sp, now)
                quote = f"{fkey} = {st['value']} {st['unit']}".strip()
                src_id = _insert_user_source(
                    con,
                    author=src_author,
                    title=f"Human edit create fact {fkey}",
                    content=quote,
                    space=sp,
                    project_id=pid,
                    now=now,
                    index_fts=(st["epistemic"] == "settled" and st["status"] in _FTS_LIVE_FACT_STATUSES),
                )
                chash = normalize_content_hash(st["value"])
                vf_db = st["valid_from"] or None
                ex_db = st["expires_at"] or None
                con.execute(
                    """
                    INSERT INTO facts (
                        key, value, unit, status, confidence, project_id, source_id, quote, version,
                        created_at, updated_at, updated_by, space, epistemic, source_type,
                        applicability, observed_at, valid_from, expires_at, inbox_expires_at, content_sha256
                    ) VALUES (?, ?, ?, ?, 'user_confirmed', ?, ?, ?, 1, ?, ?, ?, ?, ?, 'user_direct',
                              'project', ?, ?, ?, NULL, ?)
                    """,
                    (
                        fkey, st["value"], st["unit"], st["status"], pid, src_id, quote,
                        now, now, clean_actor, sp, st["epistemic"], now, vf_db, ex_db, chash,
                    ),
                )
                _upsert_fts_fact(
                    con,
                    key=fkey,
                    space=sp,
                    project_id=pid,
                    value=st["value"],
                    unit=st["unit"],
                    quote=quote,
                    status=st["status"],
                    epistemic=st["epistemic"],
                )
                _log_write_v2(
                    con,
                    agent=clean_actor,
                    intent=f"Edit-apply create fact {fkey}",
                    op="edit_create_fact",
                    target_type="fact",
                    target_id=fkey,
                    space=sp,
                    payload={"op": "edit_create_fact", "space": sp, "key": fkey, "version": 1},
                    receipt={"status": "applied", "action": "created", "entity": "fact", "space": sp, "id": fkey, "version": 1},
                    now=now,
                )
                created_ids.append(f"{sp}:{fkey}")
            else:
                sp = st["space"]
                pid = _ensure_project_v2(con, st["project_id"], sp, now)
                rid = st["id"] or _unique_opaque_record_id(con, st["kind"], rec_tombs_lower)
                subj_val = st["subject"] or None
                slot_val = subj_val if (subj_val and is_single_valued_slot(subj_val)) else None
                src_id = _insert_user_source(
                    con,
                    author=src_author,
                    title=f"Human edit create {st['kind']} {rid}",
                    content=st["body"],
                    space=sp,
                    project_id=pid,
                    now=now,
                    index_fts=(st["epistemic"] == "settled" and st["status"] in LIVE_RECORD_STATUSES),
                )
                chash = normalize_content_hash(st["body"])
                vf_db = st["valid_from"] or None
                ex_db = st["expires_at"] or None
                con.execute(
                    """
                    INSERT INTO records (
                        id, kind, title, body, status, confidence, project_id, source_id,
                        next_step, due_date, owner, version, created_at, updated_at, updated_by,
                        space, subject, slot, epistemic, source_type, applicability, harness,
                        observed_at, valid_from, expires_at, inbox_expires_at,
                        keys_json, tags_json, standing, triggers_json, content_sha256
                    ) VALUES (?, ?, ?, ?, ?, 'user_confirmed', ?, ?, ?, ?, ?, 1, ?, ?, ?,
                              ?, ?, ?, ?, 'user_direct', 'project', 'human_md',
                              ?, ?, ?, NULL, ?, ?, ?, ?, ?)
                    """,
                    (
                        rid, st["kind"], st["title"], st["body"], st["status"], pid, src_id,
                        st["next_step"], st["due_date"], st["owner"], now, now, clean_actor,
                        sp, subj_val, slot_val, st["epistemic"], now, vf_db, ex_db,
                        json.dumps(st["keys"]), json.dumps(st["tags"]),
                        1 if st["standing"] else 0, json.dumps(st["triggers"]), chash,
                    ),
                )
                _upsert_fts_record(
                    con,
                    record_id=rid,
                    space=sp,
                    project_id=pid,
                    kind=st["kind"],
                    title=st["title"],
                    body=st["body"],
                    next_step=st["next_step"],
                    status=st["status"],
                    epistemic=st["epistemic"],
                )
                _log_write_v2(
                    con,
                    agent=clean_actor,
                    intent=f"Edit-apply create {st['kind']} {rid}",
                    op="edit_create_record",
                    target_type="record",
                    target_id=rid,
                    space=sp,
                    payload={"op": "edit_create_record", "space": sp, "id": rid, "version": 1},
                    receipt={"status": "applied", "action": "created", "entity": "record", "kind": st["kind"], "id": rid, "version": 1},
                    now=now,
                )
                created_ids.append(rid)

        # 3. Apply updates
        for item in plan.updates:
            st = item["after"]
            if item["entity"] == "fact":
                key_tuple = (item["space"], item["key"])
                live = locked_fact_rows[key_tuple]
                sp, fkey = key_tuple
                pid = _ensure_project_v2(con, st["project_id"], sp, now)
                new_ver = int(live["version"]) + 1
                quote = f"{fkey} = {st['value']} {st['unit']}".strip()
                src_id = _insert_user_source(
                    con,
                    author=src_author,
                    title=f"Human edit update fact {fkey}",
                    content=quote,
                    space=sp,
                    project_id=pid,
                    now=now,
                    index_fts=(st["epistemic"] == "settled" and st["status"] in _FTS_LIVE_FACT_STATUSES),
                )
                con.execute(
                    """
                    INSERT INTO fact_history (
                        fact_key, version, old_value, new_value, reason, source_id, changed_by, changed_at, space
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (fkey, new_ver, live["value"], st["value"], edit_reason, live["source_id"], clean_actor, now, sp),
                )
                chash = normalize_content_hash(st["value"])
                vf_db = st["valid_from"] or None
                ex_db = st["expires_at"] or None
                inb_ex = live["inbox_expires_at"] if st["status"] == "inbox" else None
                con.execute(
                    """
                    UPDATE facts
                    SET value = ?, unit = ?, status = ?, confidence = 'user_confirmed', project_id = ?,
                        source_id = ?, quote = ?, version = ?, updated_at = ?, updated_by = ?,
                        epistemic = ?, source_type = 'user_direct',
                        valid_from = ?, expires_at = ?, inbox_expires_at = ?, content_sha256 = ?
                    WHERE space = ? AND key = ?
                    """,
                    (
                        st["value"], st["unit"], st["status"], pid, src_id, quote, new_ver, now, clean_actor,
                        st["epistemic"], vf_db, ex_db, inb_ex, chash, sp, fkey,
                    ),
                )
                _upsert_fts_fact(
                    con,
                    key=fkey,
                    space=sp,
                    project_id=pid,
                    value=st["value"],
                    unit=st["unit"],
                    quote=quote,
                    status=st["status"],
                    epistemic=st["epistemic"],
                )
                _log_write_v2(
                    con,
                    agent=clean_actor,
                    intent=f"Edit-apply update fact {fkey}",
                    op="edit_update_fact",
                    target_type="fact",
                    target_id=fkey,
                    space=sp,
                    payload={"op": "edit_update_fact", "space": sp, "key": fkey, "version": new_ver},
                    receipt={"status": "applied", "action": "updated", "entity": "fact", "space": sp, "id": fkey, "version": new_ver},
                    now=now,
                )
                updated_ids.append(f"{sp}:{fkey}")
            else:
                rid = item["id"]
                live = locked_rec_rows[rid]
                sp = st["space"]
                pid = _ensure_project_v2(con, st["project_id"], sp, now)
                new_ver = int(live["version"]) + 1
                subj_val = st["subject"] or None
                slot_val = subj_val if (subj_val and is_single_valued_slot(subj_val)) else None
                src_id = _insert_user_source(
                    con,
                    author=src_author,
                    title=f"Human edit update {st['kind']} {rid}",
                    content=st["body"],
                    space=sp,
                    project_id=pid,
                    now=now,
                    index_fts=(st["epistemic"] == "settled" and st["status"] in LIVE_RECORD_STATUSES),
                )
                con.execute(
                    """
                    INSERT INTO record_history (
                        record_id, version, old_title, old_body, reason, source_id, changed_by, changed_at, space
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (rid, new_ver, live["title"], live["body"], edit_reason, live["source_id"], clean_actor, now, sp),
                )
                chash = normalize_content_hash(st["body"])
                vf_db = st["valid_from"] or None
                ex_db = st["expires_at"] or None
                inb_ex = live["inbox_expires_at"] if st["status"] == "inbox" else None
                con.execute(
                    """
                    UPDATE records
                    SET kind = ?, title = ?, body = ?, status = ?, confidence = 'user_confirmed',
                        project_id = ?, source_id = ?, next_step = ?, due_date = ?, owner = ?,
                        version = ?, updated_at = ?, updated_by = ?, space = ?, subject = ?, slot = ?,
                        epistemic = ?, source_type = 'user_direct',
                        valid_from = ?, expires_at = ?, inbox_expires_at = ?,
                        keys_json = ?, tags_json = ?, standing = ?, triggers_json = ?, content_sha256 = ?
                    WHERE id = ?
                    """,
                    (
                        st["kind"], st["title"], st["body"], st["status"], pid, src_id,
                        st["next_step"], st["due_date"], st["owner"], new_ver, now, clean_actor,
                        sp, subj_val, slot_val, st["epistemic"], vf_db, ex_db, inb_ex,
                        json.dumps(st["keys"]), json.dumps(st["tags"]),
                        1 if st["standing"] else 0, json.dumps(st["triggers"]), chash, rid,
                    ),
                )
                _upsert_fts_record(
                    con,
                    record_id=rid,
                    space=sp,
                    project_id=pid,
                    kind=st["kind"],
                    title=st["title"],
                    body=st["body"],
                    next_step=st["next_step"],
                    status=st["status"],
                    epistemic=st["epistemic"],
                )
                _log_write_v2(
                    con,
                    agent=clean_actor,
                    intent=f"Edit-apply update {st['kind']} {rid}",
                    op="edit_update_record",
                    target_type="record",
                    target_id=rid,
                    space=sp,
                    payload={"op": "edit_update_record", "space": sp, "id": rid, "version": new_ver},
                    receipt={"status": "applied", "action": "updated", "entity": "record", "kind": st["kind"], "id": rid, "version": new_ver},
                    now=now,
                )
                updated_ids.append(rid)

        # 4. Apply retracts
        for item in plan.retracts:
            if item["entity"] == "fact":
                key_tuple = (item["space"], item["key"])
                live = locked_fact_rows[key_tuple]
                sp, fkey = key_tuple
                new_ver = int(live["version"]) + 1
                con.execute(
                    """
                    UPDATE facts
                    SET status = 'retracted', version = ?, updated_at = ?, updated_by = ?
                    WHERE space = ? AND key = ?
                    """,
                    (new_ver, now, clean_actor, sp, fkey),
                )
                con.execute(
                    """
                    UPDATE fact_overrides
                    SET status = 'retracted', updated_at = ?, updated_by = ?
                    WHERE space = ? AND fact_key = ? AND status = 'active'
                    """,
                    (now, clean_actor, sp, fkey),
                )
                con.execute("DELETE FROM search_fts WHERE entity = 'fact' AND ref_id = ? AND space = ?", (fkey, sp))
                _log_write_v2(
                    con,
                    agent=clean_actor,
                    intent=f"Edit-apply retract fact {fkey}",
                    op="edit_retract_fact",
                    target_type="fact",
                    target_id=fkey,
                    space=sp,
                    payload={"op": "edit_retract_fact", "space": sp, "key": fkey, "version": new_ver},
                    receipt={"status": "applied", "action": "retracted", "entity": "fact", "space": sp, "id": fkey, "version": new_ver},
                    now=now,
                )
                retracted_ids.append(f"{sp}:{fkey}")
            else:
                rid = item["id"]
                live = locked_rec_rows[rid]
                sp = str(live["space"])
                new_ver = int(live["version"]) + 1
                con.execute(
                    """
                    UPDATE records
                    SET status = 'retracted', standing = 0, conflicts_with_json = '[]',
                        version = ?, updated_at = ?, updated_by = ?
                    WHERE id = ?
                    """,
                    (new_ver, now, clean_actor, rid),
                )
                _detach_disputed_peers(con, rid, now, clean_actor)
                con.execute("DELETE FROM search_fts WHERE entity = 'record' AND ref_id = ?", (rid,))
                _log_write_v2(
                    con,
                    agent=clean_actor,
                    intent=f"Edit-apply retract record {rid}",
                    op="edit_retract_record",
                    target_type="record",
                    target_id=rid,
                    space=sp,
                    payload={"op": "edit_retract_record", "space": sp, "id": rid, "version": new_ver},
                    receipt={"status": "applied", "action": "retracted", "entity": "record", "id": rid, "version": new_ver},
                    now=now,
                )
                retracted_ids.append(rid)

        # 5. Apply forgets (tombstone-first hard redaction + FTS5 rebuild + CAS physical scrub mark)
        for item in plan.forgets:
            had_forgets = True
            if item["entity"] == "fact":
                key_tuple = (item["space"], item["key"])
                live = locked_fact_rows[key_tuple]
                sp, fkey = key_tuple
                new_ver = int(live["version"]) + 1
                live_val = str(live["value"] or "")
                chash = "" if is_trivial_scalar_value(live_val) else (
                    str(live["content_sha256"] or "") or normalize_content_hash(live_val)
                )
                hist_rows_f = con.execute(
                    "SELECT old_value, new_value, source_id FROM fact_history WHERE space = ? AND fact_key = ?",
                    (sp, fkey),
                ).fetchall()
                ov_rows_f = con.execute(
                    "SELECT value, source_id FROM fact_overrides WHERE space = ? AND fact_key = ?",
                    (sp, fkey),
                ).fetchall()
                extra_f_hashes: set[str] = set()
                for hr in hist_rows_f:
                    for vs in (str(hr["old_value"] or ""), str(hr["new_value"] or "")):
                        if vs and vs != REDACTED_MARKER and not is_trivial_scalar_value(vs):
                            h = normalize_content_hash(vs)
                            if h and h != chash:
                                extra_f_hashes.add(h)
                for ovr in ov_rows_f:
                    vs = str(ovr["value"] or "")
                    if vs and vs != REDACTED_MARKER and not is_trivial_scalar_value(vs):
                        h = normalize_content_hash(vs)
                        if h and h != chash:
                            extra_f_hashes.add(h)

                con.execute(
                    """
                    INSERT INTO content_tombstones (
                        space, target_type, target_id, content_sha256, subject_hash, reason_code, actor, forgotten_at
                    ) VALUES (?, 'fact', ?, ?, NULL, ?, ?, ?)
                    """,
                    (sp, fkey, chash, forget_reason_code, clean_actor, now),
                )
                for eh in sorted(extra_f_hashes):
                    con.execute(
                        """
                        INSERT INTO content_tombstones (
                            space, target_type, target_id, content_sha256, subject_hash, reason_code, actor, forgotten_at
                        ) VALUES (?, 'fact', ?, ?, NULL, ?, ?, ?)
                        """,
                        (sp, f"__hist__:{fkey}", eh, forget_reason_code, clean_actor, now),
                    )
                con.execute(
                    """
                    INSERT INTO redactions (target_type, target_id, reason, redacted_by, redacted_at, space)
                    VALUES ('fact', ?, ?, ?, ?, ?)
                    """,
                    (fkey, forget_reason_code, clean_actor, now, sp),
                )

                wl_sources_f: set[str] = set()
                for wrow in con.execute(
                    "SELECT receipt_json FROM write_log WHERE space = ? AND target_type = 'fact' AND target_id = ?",
                    (sp, fkey),
                ).fetchall():
                    try:
                        robj = json.loads(str(wrow["receipt_json"] or "{}"))
                        sid_w = str(robj.get("source_id") or "")
                        if sid_w:
                            wl_sources_f.add(sid_w)
                    except (ValueError, TypeError):
                        pass
                hist_sources = {str(r["source_id"]) for r in hist_rows_f if r["source_id"]}
                ov_sources = {str(r["source_id"]) for r in ov_rows_f if r["source_id"]}
                all_sources = {str(live["source_id"]), *hist_sources, *ov_sources, *wl_sources_f}

                con.execute(
                    """
                    UPDATE facts
                    SET value = ?, unit = '', quote = '', content_sha256 = '',
                        valid_from = NULL, expires_at = NULL, inbox_expires_at = NULL,
                        status = 'forgotten', version = ?, updated_at = ?, updated_by = ?
                    WHERE space = ? AND key = ?
                    """,
                    (REDACTED_MARKER, new_ver, now, clean_actor, sp, fkey),
                )
                con.execute(
                    """
                    UPDATE fact_history
                    SET old_value = ?, new_value = ?, reason = ?
                    WHERE space = ? AND fact_key = ?
                    """,
                    (REDACTED_MARKER, REDACTED_MARKER, REDACTED_MARKER, sp, fkey),
                )
                con.execute(
                    """
                    UPDATE fact_overrides
                    SET value = ?, unit = '', quote = '', status = 'forgotten', updated_at = ?, updated_by = ?
                    WHERE space = ? AND fact_key = ?
                    """,
                    (REDACTED_MARKER, now, clean_actor, sp, fkey),
                )
                _redact_sources_in_tx(con, all_sources, now)
                con.execute(
                    """
                    UPDATE write_log
                    SET intent = 'redacted', receipt_json = ?
                    WHERE space = ? AND target_type = 'fact' AND target_id = ?
                    """,
                    (json.dumps({"status": "redacted", "entity": "fact", "space": sp, "id": fkey}, sort_keys=True), sp, fkey),
                )
                con.execute(
                    "DELETE FROM idempotency_keys WHERE (actor LIKE ? OR actor NOT LIKE '%:%') AND result_json LIKE ?",
                    (f"{sp}:%", f'%"{fkey}"%'),
                )
                con.execute("DELETE FROM search_fts WHERE entity = 'fact' AND ref_id = ? AND space = ?", (fkey, sp))
                _log_write_v2(
                    con,
                    agent=clean_actor,
                    intent="Forget fact",
                    op="edit_forget_fact",
                    target_type="fact",
                    target_id=fkey,
                    space=sp,
                    payload={"op": "edit_forget_fact", "space": sp, "key": fkey, "version": new_ver},
                    receipt={"status": "applied", "action": "forgotten", "entity": "fact", "space": sp, "id": fkey, "version": new_ver},
                    now=now,
                )
                forgotten_ids.append(f"{sp}:{fkey}")
            else:
                rid = item["id"]
                live = locked_rec_rows[rid]
                sp = str(live["space"])
                new_ver = int(live["version"]) + 1
                chash = str(live["content_sha256"] or "") or normalize_content_hash(str(live["body"]))
                subj_hash = normalize_content_hash(str(live["subject"])) if live["subject"] else None

                con.execute(
                    """
                    INSERT INTO content_tombstones (
                        space, target_type, target_id, content_sha256, subject_hash, reason_code, actor, forgotten_at
                    ) VALUES (?, 'record', ?, ?, ?, ?, ?, ?)
                    """,
                    (sp, rid, chash, subj_hash, forget_reason_code, clean_actor, now),
                )
                con.execute(
                    """
                    INSERT INTO redactions (target_type, target_id, reason, redacted_by, redacted_at, space)
                    VALUES ('record', ?, ?, ?, ?, ?)
                    """,
                    (rid, forget_reason_code, clean_actor, now, sp),
                )

                hist_rows_r = con.execute(
                    "SELECT old_body, source_id FROM record_history WHERE record_id = ?",
                    (rid,),
                ).fetchall()
                extra_r_hashes: set[str] = set()
                for hr in hist_rows_r:
                    ob = str(hr["old_body"] or "")
                    if ob and ob != REDACTED_MARKER:
                        h = normalize_content_hash(ob)
                        if h and h != chash:
                            extra_r_hashes.add(h)
                for eh in sorted(extra_r_hashes):
                    con.execute(
                        """
                        INSERT INTO content_tombstones (
                            space, target_type, target_id, content_sha256, subject_hash, reason_code, actor, forgotten_at
                        ) VALUES (?, 'record', ?, ?, NULL, ?, ?, ?)
                        """,
                        (sp, f"__hist__:{rid}", eh, forget_reason_code, clean_actor, now),
                    )
                wl_sources_r: set[str] = set()
                for wrow in con.execute(
                    "SELECT receipt_json FROM write_log WHERE space = ? AND target_type = 'record' AND target_id = ?",
                    (sp, rid),
                ).fetchall():
                    try:
                        robj = json.loads(str(wrow["receipt_json"] or "{}"))
                        sid_w = str(robj.get("source_id") or "")
                        if sid_w:
                            wl_sources_r.add(sid_w)
                    except (ValueError, TypeError):
                        pass
                hist_sources = {str(r["source_id"]) for r in hist_rows_r if r["source_id"]}
                all_sources = {str(live["source_id"]), *hist_sources, *wl_sources_r}

                con.execute(
                    """
                    UPDATE records
                    SET title = ?, body = ?, next_step = '', owner = '', due_date = '',
                        subject = NULL, slot = NULL, keys_json = '[]', tags_json = '[]',
                        triggers_json = '[]', deictic_anchor = NULL, content_sha256 = '',
                        conflicts_with_json = '[]', valid_from = NULL, expires_at = NULL,
                        inbox_expires_at = NULL, standing = 0, status = 'forgotten',
                        version = ?, updated_at = ?, updated_by = ?
                    WHERE id = ?
                    """,
                    (REDACTED_MARKER, REDACTED_MARKER, new_ver, now, clean_actor, rid),
                )
                _detach_disputed_peers(con, rid, now, clean_actor)
                con.execute(
                    """
                    UPDATE record_history
                    SET old_title = ?, old_body = ?, reason = ?
                    WHERE record_id = ?
                    """,
                    (REDACTED_MARKER, REDACTED_MARKER, REDACTED_MARKER, rid),
                )
                _redact_sources_in_tx(con, all_sources, now)
                con.execute(
                    """
                    UPDATE write_log
                    SET intent = 'redacted', receipt_json = ?
                    WHERE space = ? AND target_type = 'record' AND target_id = ?
                    """,
                    (json.dumps({"status": "redacted", "entity": "record", "space": sp, "id": rid}, sort_keys=True), sp, rid),
                )
                con.execute(
                    "DELETE FROM idempotency_keys WHERE (actor LIKE ? OR actor NOT LIKE '%:%') AND result_json LIKE ?",
                    (f"{sp}:%", f'%"{rid}"%'),
                )
                con.execute("DELETE FROM search_fts WHERE entity = 'record' AND ref_id = ?", (rid,))
                _log_write_v2(
                    con,
                    agent=clean_actor,
                    intent="Forget record",
                    op="edit_forget_record",
                    target_type="record",
                    target_id=rid,
                    space=sp,
                    payload={"op": "edit_forget_record", "space": sp, "id": rid, "version": new_ver},
                    receipt={"status": "applied", "action": "forgotten", "entity": "record", "id": rid, "version": new_ver},
                    now=now,
                )
                forgotten_ids.append(rid)

        if had_forgets:
            con.execute("INSERT INTO search_fts(search_fts) VALUES('rebuild')")
            con.execute("INSERT INTO search_fts(search_fts) VALUES('optimize')")
            scrub_gen = mark_pending_physical_scrub_in_tx(con, "pending edit_apply physical scrub")

        con.commit()

        if had_forgets and scrub_gen is not None:
            phys_ok, phys_detail = complete_pending_physical_scrub(con, expected_gen=scrub_gen)
            if not phys_ok:
                phys_warning = f"logical deletion committed, but physical compaction deferred: {phys_detail}"
    except Exception:
        if con.in_transaction:
            con.rollback()
        raise
    finally:
        con.close()

    overview_path = write_overview_md(root)
    cleaned = False
    if cleanup_file:
        raw_ed = Path(edited_path).expanduser()
        if not raw_ed.is_symlink() and raw_ed.is_file():
            raw_ed.unlink()
            cleaned = True

    result: dict[str, Any] = {
        "status": "applied",
        "instance": str(root),
        "plan_sha256": plan.plan_sha256,
        "created": created_ids,
        "updated": updated_ids,
        "retracted": retracted_ids,
        "forgotten": forgotten_ids,
        "unchanged_count": plan.unchanged_count,
        "applied_count": len(created_ids) + len(updated_ids) + len(retracted_ids) + len(forgotten_ids),
        "overview_path": str(overview_path),
        "physical_scrub_complete": phys_ok,
        "cleaned_up": cleaned,
    }
    if phys_warning is not None:
        result["physical_scrub_warning"] = phys_warning
    return result


__all__ = [
    "EDIT_FORMAT_VERSION",
    "EditConflictError",
    "EditPlan",
    "commit_edit_apply",
    "export_markdown",
    "plan_edit_apply",
    "render_overview_md",
    "write_overview_md",
]
