"""Native sourced, audited, idempotent write operations and v2 truth reconciliation for brill-brain.

Every mutation passes through one BEGIN IMMEDIATE transaction, creates or cites a real source,
maintains 7-column space-isolated FTS5 cleanly, uses opaque record IDs when auto-generated,
persists content-free tombstones and irreversible supersessions, preserves CAS physical scrub,
and refreshes OVERVIEW.md.
"""
from __future__ import annotations

import hashlib
import json
import re
import secrets
import sqlite3
from pathlib import Path

from brill_brain.config import FACT_KEY_RE, BrainConfig, load_config, sanitize_name
from brill_brain.store import (
    complete_pending_physical_scrub,
    connect_rw,
    has_pending_physical_scrub,
    mark_pending_physical_scrub_in_tx,
    utc_now,
)
from brill_brain.truth import (
    LIVE_RECORD_STATUSES,
    MAX_STANDING_PER_VAULT,
    POLICY_KINDS,
    STORABLE_RECORD_KINDS,
    TRIVIAL_SCALAR_HASHES,
    VALID_CONFLICT_RESOLUTIONS,
    VALID_SOURCE_TYPES,
    VALID_SPACES,
    ConflictResolution,
    MemoryEvent,
    Space,
    TruthRecord,
    TruthValidationError,
    contains_secret,
    is_single_valued_slot,
    is_trivial_scalar_value,
    normalize_content_hash,
    normalize_iso_utc,
    normalize_slug,
    parse_iso_utc,
    row_to_truth_record,
    sanitize_reason_code,
    validate_record_id,
    validate_standing_triggers,
)

REDACTED_MARKER = "[redacted]"
VALID_RECORD_KINDS = ("note", "preference", "decision", "checkpoint", "action")
WRITABLE_RECORD_STATUSES = ("active", "open", "waiting", "done", "parked")
VALID_RECORD_STATUSES = (*WRITABLE_RECORD_STATUSES, "forgotten")
RECORD_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,127}$")


class LedgerError(Exception):
    """Raised on validation, policy, conflict, or not-found errors."""


def _validate_record_id(raw_id: str) -> str:
    try:
        return validate_record_id(str(raw_id or "").strip(), allow_checkpoint_prefix=False)
    except TruthValidationError as exc:
        raise LedgerError(str(exc)) from exc


def _validate_writable_status(status: str) -> str:
    if status == "forgotten":
        raise LedgerError("status 'forgotten' is reserved for `brill-brain forget` so redaction and audit logs run")
    if status not in WRITABLE_RECORD_STATUSES:
        raise LedgerError(f"invalid status {status!r}; choose from {', '.join(WRITABLE_RECORD_STATUSES)}")
    return status


def _validate_fact_status(status: str | None) -> None:
    if status is None:
        return
    if status == "forgotten":
        raise LedgerError("status 'forgotten' is reserved for `brill-brain forget` so redaction and audit logs run")
    if status != "current":
        raise LedgerError(f"invalid fact status {status!r}; facts only support 'current' (use `brill-brain forget` to redact)")


def _sha256_json(payload: dict) -> str:
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _one_line(text: str, max_len: int = 96) -> str:
    s = " ".join(str(text or "").split())
    return s if len(s) <= max_len else s[: max_len - 3].rstrip() + "..."


def _opaque_record_id(kind: str) -> str:
    """Opaque record ID containing zero user content so redactions never leak title substrings."""
    return f"rec-{kind[:4]}-{secrets.token_hex(6)}"


def _unique_change_id(agent: str, prefix: str) -> str:
    return f"{sanitize_name(agent)}-{prefix}-{secrets.token_hex(8)}"


def _unique_source_id() -> str:
    return f"src-{secrets.token_hex(7)}"


def _refresh_overview(instance_dir: str | Path) -> None:
    try:
        from brill_brain.human_md import write_overview_md

        write_overview_md(instance_dir)
    except Exception:
        pass


def resolve_space(
    con: sqlite3.Connection,
    cfg: BrainConfig,
    *,
    project_id: str,
    explicit_space: str | None = None,
) -> Space:
    """Resolve canonical space ('personal' | 'work' | 'general') respecting physical vault boundaries."""
    clean_exp: str | None = None
    if explicit_space is not None:
        clean_exp = str(explicit_space).strip().lower()
        if clean_exp not in VALID_SPACES:
            raise LedgerError(f"invalid space {explicit_space!r}; choose from personal, work, general")

    if cfg.scope in ("personal", "work"):
        if clean_exp is not None and clean_exp != cfg.scope:
            raise LedgerError(f"ERR_SCOPE_MISMATCH: vault scope is {cfg.scope!r}, got {clean_exp!r}")
        pid_check = sanitize_name(project_id)
        if pid_check in ("personal", "work") and pid_check != cfg.scope:
            raise LedgerError(
                f"ERR_SCOPE_MISMATCH: vault scope is {cfg.scope!r}, cannot store --project {pid_check!r} here "
                f"(create a separate vault with `brill-brain setup --name {pid_check}-ledger --scope {pid_check}`)"
            )
        return cfg.scope  # type: ignore[return-value]

    if clean_exp is not None:
        return clean_exp  # type: ignore[return-value]

    pid = sanitize_name(project_id)
    if pid in ("personal", "work"):
        return pid  # type: ignore[return-value]
    row = con.execute("SELECT space, parent_id FROM projects WHERE id = ?", (pid,)).fetchone()
    if row is not None:
        sp = str(row["space"] or "general")
        if sp in ("personal", "work"):
            return sp  # type: ignore[return-value]
        parent = row["parent_id"]
        seen = {pid}
        while parent and parent not in seen:
            seen.add(parent)
            if parent in ("personal", "work"):
                return parent  # type: ignore[return-value]
            prow = con.execute("SELECT space, parent_id FROM projects WHERE id = ?", (parent,)).fetchone()
            if prow is None:
                break
            if str(prow["space"] or "general") in ("personal", "work"):
                return str(prow["space"])  # type: ignore[return-value]
            parent = prow["parent_id"]
    return "general"


def resolve_instance_space(
    instance_dir: str | Path,
    *,
    project_id: str = "general",
    explicit_space: str | None = None,
) -> Space:
    """Resolve effective space for CLI commands that construct a MemoryEvent before opening a write tx."""
    from brill_brain.store import connect_ro

    cfg = load_config(instance_dir)
    con = connect_ro(instance_dir)
    try:
        return resolve_space(con, cfg, project_id=project_id, explicit_space=explicit_space)
    finally:
        con.close()


def _ensure_project(
    con: sqlite3.Connection,
    project_id: str,
    *,
    space: Space = "general",
    title: str | None = None,
    now: str | None = None,
) -> str:
    pid = sanitize_name(project_id)
    row = con.execute("SELECT id FROM projects WHERE id = ?", (pid,)).fetchone()
    if row is not None:
        return pid
    ts = now or utc_now()
    proj_title = (title or pid.replace("-", " ").replace("_", " ").title()).strip()
    con.execute(
        """
        INSERT INTO projects (id, title, parent_id, status, description, created_at, updated_at, space)
        VALUES (?, ?, NULL, 'active', '', ?, ?, ?)
        """,
        (pid, proj_title, ts, ts, space),
    )
    con.execute(
        """
        INSERT INTO search_fts (entity, ref_id, space, project_id, kind, title, body)
        VALUES ('project', ?, ?, ?, 'project', ?, '')
        """,
        (pid, space, pid, proj_title),
    )
    return pid


def _upsert_fts(
    con: sqlite3.Connection,
    *,
    entity: str,
    ref_id: str,
    space: str,
    project_id: str,
    kind: str,
    title: str,
    body: str,
    is_new: bool = False,
) -> None:
    if not is_new:
        con.execute("DELETE FROM search_fts WHERE entity = ? AND ref_id = ? AND space = ?", (entity, ref_id, space))
    con.execute(
        """
        INSERT INTO search_fts (entity, ref_id, space, project_id, kind, title, body)
        VALUES (?, ?, ?, ?, ?, ?, ?)
        """,
        (entity, ref_id, space, project_id, kind, title, body),
    )


def _delete_fts(con: sqlite3.Connection, entity: str, ref_id: str, space: str | None = None) -> None:
    if space is not None:
        con.execute("DELETE FROM search_fts WHERE entity = ? AND ref_id = ? AND space = ?", (entity, ref_id, space))
    else:
        con.execute("DELETE FROM search_fts WHERE entity = ? AND ref_id = ?", (entity, ref_id))


def _record_fts_fields(rec: TruthRecord) -> tuple[str, str]:
    """Compose searchable title and body including subject, slot, keys, and tags for FTS5 discovery."""
    extras: list[str] = []
    if rec.subject:
        extras.append(rec.subject.replace(".", " ").replace("-", " ").replace("_", " "))
    if rec.slot and rec.slot != rec.subject:
        extras.append(rec.slot.replace(".", " ").replace("-", " ").replace("_", " "))
    for k in rec.keys:
        extras.append(k.replace(".", " ").replace("-", " ").replace("_", " "))
    for t in rec.tags:
        extras.append(t.replace("-", " ").replace("_", " "))
    title_str = " ".join([rec.title, *extras]).strip()
    body_str = f"{rec.body} {rec.next_step}".strip()
    return title_str, body_str


def _sync_record_fts(con: sqlite3.Connection, rec: TruthRecord, *, is_new: bool = False) -> None:
    if rec.epistemic == "settled" and rec.status in LIVE_RECORD_STATUSES:
        ftitle, fbody = _record_fts_fields(rec)
        _upsert_fts(
            con,
            entity="record",
            ref_id=rec.id,
            space=rec.space,
            project_id=rec.project_id,
            kind=rec.kind,
            title=ftitle,
            body=fbody,
            is_new=is_new,
        )
    elif not is_new:
        _delete_fts(con, "record", rec.id, rec.space)


def _check_explicit_change(con: sqlite3.Connection, change_id: str, *, expected_space: str | None = None) -> dict | None:
    row = con.execute(
        "SELECT seq, space, receipt_json FROM write_log WHERE change_id = ?",
        (change_id,),
    ).fetchone()
    if row is None:
        return None
    if expected_space is not None and str(row["space"]) != expected_space:
        raise LedgerError(
            f"ERR_SCOPE_MISMATCH: change_id {change_id!r} belongs to space {row['space']!r}, not {expected_space!r}"
        )
    receipt = json.loads(row["receipt_json"])
    receipt["idempotent_replay"] = True
    receipt["seq"] = int(row["seq"])
    return receipt


def _log_write(
    con: sqlite3.Connection,
    *,
    change_id: str,
    agent: str,
    intent: str,
    op: str,
    target_type: str,
    target_id: str,
    payload: dict,
    receipt: dict,
    now: str,
    space: str = "general",
) -> dict:
    digest = _sha256_json(payload)
    cur = con.execute(
        """
        INSERT INTO write_log (change_id, agent, intent, op, target_type, target_id, payload_sha256, receipt_json, created_at, space)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (change_id, agent, intent, op, target_type, target_id, digest, json.dumps(receipt, sort_keys=True), now, space),
    )
    out = dict(receipt)
    out["seq"] = int(cur.lastrowid)
    out["change_id"] = change_id
    out["payload_sha256"] = digest
    out["idempotent_replay"] = False
    return out


def _insert_source(
    con: sqlite3.Connection,
    *,
    source_id: str,
    kind: str,
    author: str,
    title: str,
    content: str,
    location: str,
    project_id: str,
    space: str,
    now: str,
    source_type: str = "tool_verified",
    index_fts: bool = True,
) -> str:
    con.execute(
        """
        INSERT INTO sources (id, kind, author, title, content, location, created_at, source_type)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (source_id, kind, author, title, content, location, now, source_type),
    )
    if index_fts:
        _upsert_fts(
            con,
            entity="source",
            ref_id=source_id,
            space=space,
            project_id=project_id,
            kind=kind,
            title=title,
            body=content,
            is_new=True,
        )
    return source_id


def _retry_pending_ledger_scrub(con: sqlite3.Connection) -> None:
    if has_pending_physical_scrub(con) is None:
        return
    complete_pending_physical_scrub(con)


def _finish_ledger_forget_scrub(
    con: sqlite3.Connection,
    *,
    change_id: str,
    base_receipt: dict,
    out: dict,
    expected_gen: str,
) -> dict:
    ok, detail = complete_pending_physical_scrub(con, expected_gen=expected_gen)
    out["physical_scrub_complete"] = ok
    if not ok:
        warning = f"logical deletion committed, but physical compaction deferred: {detail}"
        out["physical_scrub_warning"] = warning
        stored_receipt = {**base_receipt, "physical_scrub_complete": False, "physical_scrub_warning": warning}
        con.execute("BEGIN IMMEDIATE")
        con.execute(
            "UPDATE write_log SET receipt_json = ? WHERE change_id = ?",
            (json.dumps(stored_receipt, sort_keys=True), change_id),
        )
        con.commit()
    return out


def _redact_sources(con: sqlite3.Connection, source_ids: set[str], now: str) -> None:
    for sid in source_ids:
        if not sid:
            continue
        con.execute(
            "UPDATE sources SET author = ?, content = ?, title = ?, location = '', redacted_at = ? WHERE id = ?",
            (REDACTED_MARKER, REDACTED_MARKER, REDACTED_MARKER, now, sid),
        )
        _delete_fts(con, "source", sid)


def remember(
    instance_dir: str | Path,
    text: str = "",
    *,
    key: str | None = None,
    value: str | None = None,
    unit: str = "",
    kind: str = "note",
    project: str = "general",
    space: str | None = None,
    subject: str | None = None,
    slot: str | None = None,
    title: str | None = None,
    source_text: str | None = None,
    source_kind: str | None = None,
    source_type: str | None = None,
    source_location: str = "",
    confirmed: bool = False,
    epistemic: str | None = None,
    applicability: str = "project",
    observed_at: str | None = None,
    valid_from: str | None = None,
    expires_at: str | None = None,
    standing: bool | None = None,
    triggers: tuple[str, ...] | None = None,
    keys: tuple[str, ...] = (),
    tags: tuple[str, ...] = (),
    justified_by: tuple[str, ...] = (),
    author: str | None = None,
    agent: str = "assistant",
    record_id: str | None = None,
    next_step: str = "",
    due_date: str = "",
    owner: str = "",
    status: str | None = None,
    change_id: str | None = None,
    allow_tombstoned_recreate: bool = False,
) -> dict:
    """Save a sourced fact, preference, note, decision, action, or v2 record cleanly.

    Preserves 100% v1 semantics (including sla.response across general projects and
    remember -> forget -> remember) while enforcing composite (space, key) isolation on facts
    and the unified v2 commit barrier (secrets, taint, quarantine, standing cap, tombstones).
    """
    cfg = load_config(instance_dir)
    if not cfg.allow_agent_writes:
        raise LedgerError("writes are disabled in brain.toml (allow_agent_writes = false)")

    is_fact = key is not None or kind == "fact"
    if is_fact:
        _validate_fact_status(status)
    elif status is not None:
        _validate_writable_status(status)

    confidence = "user_confirmed" if confirmed else "agent_observed"
    eff_source_type = source_type or ("user_direct" if confirmed else "tool_verified")
    if eff_source_type not in VALID_SOURCE_TYPES:
        raise LedgerError(f"invalid source_type: {eff_source_type!r}")
    if eff_source_type == "assistant_inferred" and not confirmed:
        eff_epistemic = "tentative"
    else:
        eff_epistemic = epistemic or ("tentative" if kind == "hypothesis" else "settled")
    is_tentative = eff_epistemic == "tentative"
    src_author = (author or (cfg.principal if confirmed and cfg.principal else agent)).strip() or agent
    src_kind = source_kind or ("user" if confirmed else "agent")
    if src_kind not in ("user", "agent", "session", "file", "web"):
        raise LedgerError(f"invalid source_kind: {src_kind!r}")

    # Shared commit-barrier checks across remember(): secrets on ALL fields (including unit), untrusted taint, and standing provenance/kind.
    raw_triggers = tuple(triggers or ())
    for candidate_text in (text, value, unit, title, source_text, next_step, owner, due_date, *tags, *keys, *raw_triggers):
        if contains_secret(candidate_text):
            raise LedgerError("ERR_SECRET_REJECTED: secret material is not permitted in memory")
    if eff_source_type == "untrusted_external" and (kind in POLICY_KINDS or bool(standing)):
        raise LedgerError("ERR_TAINT_BLOCKED: untrusted_external cannot write policy or standing records")
    validated_triggers: list[str] = []
    if standing is True:
        if is_fact or kind != "constraint":
            raise LedgerError("ERR_STANDING_INVALID: standing=True is permitted only on kind='constraint'")
        if not (confirmed and eff_source_type == "user_direct") or is_tentative:
            raise LedgerError("ERR_STANDING_PROVENANCE: standing constraints require confirmed user_direct provenance")
        try:
            validated_triggers = validate_standing_triggers(raw_triggers)
        except TruthValidationError as exc:
            raise LedgerError(str(exc)) from exc

    try:
        vf_iso = normalize_iso_utc(valid_from)
        ex_iso = normalize_iso_utc(expires_at)
        obs_iso = normalize_iso_utc(observed_at)
    except TruthValidationError as exc:
        raise LedgerError(str(exc)) from exc
    if vf_iso and ex_iso and (parse_iso_utc(vf_iso) or 0) >= (parse_iso_utc(ex_iso) or 0):
        raise LedgerError("valid_from must be strictly earlier than expires_at")

    now = utc_now()
    eff_obs = obs_iso or now
    inbox_ex_iso: str | None = None
    if is_tentative:
        from brill_brain.truth import format_iso_utc

        now_ts_val = parse_iso_utc(now) or 0.0
        seven_days = now_ts_val + 7 * 86400.0
        ex_ts_val = parse_iso_utc(ex_iso) if ex_iso else None
        inbox_ex_iso = format_iso_utc(min(seven_days, ex_ts_val) if ex_ts_val is not None else seven_days)
    con = connect_rw(instance_dir)
    try:
        con.execute("BEGIN IMMEDIATE")

        eff_space = resolve_space(con, cfg, project_id=project, explicit_space=space)
        if change_id:
            replay = _check_explicit_change(con, change_id, expected_space=eff_space)
            if replay is not None:
                con.rollback()
                return replay

        pid = _ensure_project(con, project, space=eff_space, now=now)

        if is_fact:
            if not key or not FACT_KEY_RE.match(key.strip()):
                raise LedgerError(
                    f"invalid fact key {key!r}: use dotted lowercase segments like 'app.region' or 'prefs.editor'"
                )
            fkey = key.strip()
            fval = (value if value is not None else text).strip()
            funit = unit.strip()
            if not fval:
                raise LedgerError("fact value cannot be empty")
            src_body = (source_text or text or f"{fkey} = {fval} {funit}".strip()).strip()
            chash = normalize_content_hash(fval)

            # Enforce same-space content tombstones across entities/keys (preserving explicit same-key recreation
            # and never poisoning common trivial scalars like 'true'/'false'/'1' across unrelated keys).
            if chash and not is_trivial_scalar_value(fval) and not (allow_tombstoned_recreate and confirmed):
                trows = con.execute(
                    "SELECT target_type, target_id FROM content_tombstones WHERE space = ? AND content_sha256 = ?",
                    (eff_space, chash),
                ).fetchall()
                if trows:
                    if is_tentative or eff_source_type in ("assistant_inferred", "untrusted_external"):
                        raise LedgerError("ERR_TOMBSTONED_REPLAY: forgotten content cannot be re-entered by inferred/external writes")
                    for tr in trows:
                        if str(tr["target_type"]) != "fact" or str(tr["target_id"]) != fkey:
                            raise LedgerError("ERR_TOMBSTONED_REPLAY: forgotten content cannot be recreated under another entity or key")

            existing = con.execute(
                """
                SELECT f.*, s.author AS source_author, s.content AS source_content
                FROM facts f JOIN sources s ON s.id = f.source_id
                WHERE f.space = ? AND f.key = ?
                """,
                (eff_space, fkey),
            ).fetchone()
            fact_target_status = "inbox" if is_tentative else "current"
            if (
                existing is not None
                and existing["status"] == fact_target_status
                and existing["epistemic"] == eff_epistemic
                and existing["value"] == fval
                and existing["unit"] == funit
                and existing["confidence"] == confidence
                and existing["project_id"] == pid
                and existing["source_content"] == src_body
                and existing["source_author"] == src_author
                and existing["expires_at"] == ex_iso
                and existing["valid_from"] == vf_iso
            ):
                last = con.execute(
                    "SELECT seq, change_id FROM write_log WHERE space = ? AND target_type = 'fact' AND target_id = ? ORDER BY seq DESC LIMIT 1",
                    (eff_space, fkey),
                ).fetchone()
                con.rollback()
                return {
                    "status": "applied",
                    "action": "unchanged",
                    "entity": "fact",
                    "space": eff_space,
                    "id": fkey,
                    "value": existing["value"],
                    "unit": existing["unit"],
                    "confidence": existing["confidence"],
                    "project_id": existing["project_id"],
                    "source_id": existing["source_id"],
                    "version": int(existing["version"]),
                    "seq": int(last["seq"]) if last else 0,
                    "change_id": last["change_id"] if last else "",
                    "idempotent_replay": True,
                }

            if (
                existing is not None
                and existing["status"] == "current"
                and (
                    is_tentative
                    or (
                        existing["confidence"] == "user_confirmed"
                        and (not confirmed or eff_source_type in ("assistant_inferred", "untrusted_external"))
                    )
                )
            ):
                raise LedgerError(
                    "ERR_AUTHORITY_BLOCKED: unconfirmed, tentative, inferred, or external writes cannot overwrite a user_confirmed fact "
                    "(pass --confirmed or use `brill-brain correct`)"
                )

            src_id = _unique_source_id()
            _insert_source(
                con,
                source_id=src_id,
                kind=src_kind,
                author=src_author,
                title=f"Source for fact {fkey}",
                content=src_body,
                location=source_location,
                project_id=pid,
                space=eff_space,
                now=now,
                source_type=eff_source_type,
                index_fts=(not is_tentative),
            )

            if existing is None:
                version = 1
                con.execute(
                    """
                    INSERT INTO facts (
                        key, value, unit, status, confidence, project_id, source_id, quote, version,
                        created_at, updated_at, updated_by, space, epistemic, source_type,
                        applicability, observed_at, valid_from, expires_at, inbox_expires_at, content_sha256
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 1, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        fkey, fval, funit, fact_target_status, confidence, pid, src_id, src_body, now, now, agent,
                        eff_space, eff_epistemic, eff_source_type, applicability, eff_obs, vf_iso, ex_iso, inbox_ex_iso, chash,
                    ),
                )
                action_label = "quarantined" if is_tentative else "created"
            else:
                version = int(existing["version"]) + 1
                if existing["status"] == "current":
                    con.execute(
                        """
                        INSERT INTO fact_history (fact_key, version, old_value, new_value, reason, source_id, changed_by, changed_at, space)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (fkey, version, existing["value"], fval, "updated via remember", existing["source_id"], agent, now, eff_space),
                    )
                    action_label = "superseded"
                else:
                    action_label = "quarantined" if is_tentative else "recreated"
                if existing["status"] == "forgotten" and not is_tentative:
                    # Retire key-ID tombstones for this authorised fresh incarnation while preserving all erased content_sha256 tombstones!
                    con.execute(
                        """
                        UPDATE content_tombstones
                        SET target_id = '__retired__:' || target_id
                        WHERE space = ? AND target_type = 'fact' AND lower(target_id) = lower(?)
                        """,
                        (eff_space, fkey),
                    )
                con.execute(
                    """
                    UPDATE facts
                    SET value = ?, unit = ?, status = ?, confidence = ?, project_id = ?,
                        source_id = ?, quote = ?, version = ?, updated_at = ?, updated_by = ?,
                        epistemic = ?, source_type = ?, applicability = ?, observed_at = ?,
                        valid_from = ?, expires_at = ?, inbox_expires_at = ?, content_sha256 = ?
                    WHERE space = ? AND key = ?
                    """,
                    (
                        fval, funit, fact_target_status, confidence, pid, src_id, src_body, version, now, agent,
                        eff_epistemic, eff_source_type, applicability, eff_obs, vf_iso, ex_iso, inbox_ex_iso, chash,
                        eff_space, fkey,
                    ),
                )

            if not is_tentative:
                _upsert_fts(
                    con,
                    entity="fact",
                    ref_id=fkey,
                    space=eff_space,
                    project_id=pid,
                    kind="fact",
                    title=f"{fkey} {fkey.replace('.', ' ').replace('_', ' ')}",
                    body=f"{fval} {funit} {src_body}".strip(),
                )
            else:
                _delete_fts(con, "fact", fkey, eff_space)

            payload = {
                "op": "remember_fact",
                "space": eff_space,
                "key": fkey,
                "value": fval,
                "unit": funit,
                "confidence": confidence,
                "project": pid,
                "version": version,
            }
            cid = change_id or _unique_change_id(agent, "fact")
            receipt = {
                "status": "applied",
                "action": action_label,
                "entity": "fact",
                "space": eff_space,
                "id": fkey,
                "value": fval,
                "unit": funit,
                "confidence": confidence,
                "project_id": pid,
                "source_id": src_id,
                "version": version,
            }
            out = _log_write(
                con,
                change_id=cid,
                agent=agent,
                intent=f"Remember fact {fkey}",
                op="remember_fact",
                target_type="fact",
                target_id=fkey,
                payload=payload,
                receipt=receipt,
                now=now,
                space=eff_space,
            )
            con.commit()
            _retry_pending_ledger_scrub(con)
            _refresh_overview(instance_dir)
            return out

        # Record write
        if kind not in STORABLE_RECORD_KINDS:
            raise LedgerError(f"invalid kind {kind!r}; choose from {', '.join(sorted(STORABLE_RECORD_KINDS))} or 'fact'")
        body = text.strip()
        if not body:
            raise LedgerError("memory text cannot be empty")
        rec_title = _one_line(title or body)
        rec_status = "inbox" if is_tentative else _validate_writable_status(status or ("open" if kind == "action" else "active"))
        src_body = (source_text or body).strip()
        chash = normalize_content_hash(body)

        clean_rid = _validate_record_id(record_id) if record_id else None

        # Enforce same-space content tombstones across entities/kinds (preserving explicit same-kind recreation
        # and ignoring legacy trivial-scalar tombstones).
        if chash and not is_trivial_scalar_value(body) and not (allow_tombstoned_recreate and confirmed):
            trows = con.execute(
                "SELECT target_type, target_id FROM content_tombstones WHERE space = ? AND content_sha256 = ?",
                (eff_space, chash),
            ).fetchall()
            if trows:
                if is_tentative or eff_source_type in ("assistant_inferred", "untrusted_external"):
                    raise LedgerError("ERR_TOMBSTONED_REPLAY: forgotten content cannot be re-entered by inferred/external writes")
                for tr in trows:
                    if str(tr["target_type"]) != "record":
                        raise LedgerError("ERR_TOMBSTONED_REPLAY: forgotten content cannot be recreated under another entity")
                    tid_t = str(tr["target_id"] or "")
                    if clean_rid and tid_t and clean_rid.lower() != tid_t.lower():
                        raise LedgerError("ERR_TOMBSTONED_REPLAY: forgotten content cannot be recreated under a different record id")
                    trec = con.execute("SELECT kind, project_id FROM records WHERE id = ?", (tid_t,)).fetchone()
                    if trec is None or str(trec["kind"]) != kind or str(trec["project_id"]) != pid:
                        raise LedgerError("ERR_TOMBSTONED_REPLAY: forgotten content cannot be recreated under another kind or project")

        norm_subj = normalize_slug(subject)
        eff_slot = normalize_slug(slot) if (slot and is_single_valued_slot(slot)) else (
            norm_subj if (norm_subj and is_single_valued_slot(norm_subj)) else None
        )
        tag_list = list(dict.fromkeys([*(t.strip().lower() for t in tags if t.strip()), *([norm_subj] if norm_subj and eff_slot is None else [])]))
        key_list = list(dict.fromkeys(k.strip() for k in keys if k.strip()))
        just_list = list(dict.fromkeys(j.strip() for j in justified_by if j.strip()))

        existing = None
        if clean_rid:
            existing = con.execute(
                """
                SELECT r.*, s.author AS source_author, s.content AS source_content
                FROM records r JOIN sources s ON s.id = r.source_id
                WHERE lower(r.id) = lower(?)
                """,
                (clean_rid,),
            ).fetchone()
            if existing is not None and str(existing["space"]) != eff_space:
                raise LedgerError(
                    f"ERR_SCOPE_MISMATCH: record {clean_rid!r} belongs to space {existing['space']!r}, not {eff_space!r}"
                )
            if (
                existing is not None
                and existing["status"] not in ("forgotten", "inbox")
                and (
                    is_tentative
                    or (
                        existing["confidence"] == "user_confirmed"
                        and eff_source_type in ("assistant_inferred", "untrusted_external")
                    )
                )
            ):
                raise LedgerError("ERR_AUTHORITY_BLOCKED: tentative, inferred, or external writes cannot overwrite a settled record")

        # Preserve existing standing metadata on explicit record_id replays when standing is omitted (standing=None).
        if standing is None and existing is not None and existing["status"] != "forgotten" and int(existing["standing"] or 0) == 1:
            eff_standing = True
            if triggers is not None:
                try:
                    trig_list = validate_standing_triggers(raw_triggers)
                except TruthValidationError as exc:
                    raise LedgerError(str(exc)) from exc
            else:
                try:
                    trig_list = list(json.loads(existing["triggers_json"] or "[]"))
                except ValueError:
                    trig_list = []
        else:
            eff_standing = bool(standing)
            trig_list = validated_triggers if eff_standing else list(dict.fromkeys(t.strip().lower() for t in raw_triggers if t.strip()))
        if eff_standing:
            if kind != "constraint":
                raise LedgerError("ERR_STANDING_INVALID: standing=True is permitted only on kind='constraint'")
            if not (confirmed and eff_source_type == "user_direct") or is_tentative:
                raise LedgerError("ERR_STANDING_PROVENANCE: standing constraints require confirmed user_direct provenance")
            try:
                trig_list = validate_standing_triggers(trig_list)
            except TruthValidationError as exc:
                raise LedgerError(str(exc)) from exc
        trig_json = json.dumps(trig_list)

        if not clean_rid:
            existing = con.execute(
                """
                SELECT r.*, s.author AS source_author, s.content AS source_content
                FROM records r JOIN sources s ON s.id = r.source_id
                WHERE r.space = ? AND r.kind = ? AND r.project_id = ? AND r.title = ? AND r.body = ?
                  AND r.status = ? AND r.confidence = ? AND r.next_step = ? AND r.due_date = ? AND r.owner = ?
                  AND r.standing = ? AND COALESCE(r.triggers_json, '[]') = ?
                  AND COALESCE(r.subject, '') = ? AND COALESCE(r.valid_from, '') = ? AND COALESCE(r.expires_at, '') = ?
                  AND s.content = ? AND s.author = ?
                  AND r.status != 'forgotten'
                ORDER BY r.updated_at DESC LIMIT 1
                """,
                (
                    eff_space, kind, pid, rec_title, body, rec_status, confidence,
                    next_step.strip(), due_date.strip(), owner.strip(),
                    int(eff_standing), trig_json,
                    (norm_subj or ""), (vf_iso or ""), (ex_iso or ""),
                    src_body, src_author,
                ),
            ).fetchone()

        if (
            existing is not None
            and existing["status"] != "forgotten"
            and existing["space"] == eff_space
            and existing["kind"] == kind
            and existing["project_id"] == pid
            and existing["title"] == rec_title
            and existing["body"] == body
            and existing["status"] == rec_status
            and existing["confidence"] == confidence
            and existing["next_step"] == next_step.strip()
            and existing["due_date"] == due_date.strip()
            and existing["owner"] == owner.strip()
            and int(existing["standing"] or 0) == int(eff_standing)
            and str(existing["triggers_json"] or "[]") == trig_json
            and str(existing["subject"] or "") == (norm_subj or "")
            and str(existing["valid_from"] or "") == (vf_iso or "")
            and str(existing["expires_at"] or "") == (ex_iso or "")
            and existing["source_content"] == src_body
            and existing["source_author"] == src_author
        ):
            last = con.execute(
                "SELECT seq, change_id FROM write_log WHERE target_type = 'record' AND target_id = ? ORDER BY seq DESC LIMIT 1",
                (existing["id"],),
            ).fetchone()
            con.rollback()
            return {
                "status": "applied",
                "action": "unchanged",
                "entity": "record",
                "space": eff_space,
                "kind": existing["kind"],
                "id": existing["id"],
                "title": existing["title"],
                "record_status": existing["status"],
                "confidence": existing["confidence"],
                "project_id": existing["project_id"],
                "source_id": existing["source_id"],
                "version": int(existing["version"]),
                "seq": int(last["seq"]) if last else 0,
                "change_id": last["change_id"] if last else "",
                "idempotent_replay": True,
            }

        if eff_standing:
            other_standing = int(
                con.execute(
                    "SELECT count(*) FROM records WHERE space = ? AND standing = 1 AND status IN ('active','open','waiting','disputed') AND id != ?",
                    (eff_space, existing["id"] if existing is not None else ""),
                ).fetchone()[0]
            )
            if other_standing >= MAX_STANDING_PER_VAULT:
                raise LedgerError(f"ERR_STANDING_CAP: at most {MAX_STANDING_PER_VAULT} standing constraints per space")

        rid = existing["id"] if (clean_rid and existing is not None) else (clean_rid or _opaque_record_id(kind))
        src_id = _unique_source_id()
        _insert_source(
            con,
            source_id=src_id,
            kind=src_kind,
            author=src_author,
            title=f"Source for {kind} {rid}",
            content=src_body,
            location=source_location,
            project_id=pid,
            space=eff_space,
            now=now,
            source_type=eff_source_type,
            index_fts=(not is_tentative and rec_status in LIVE_RECORD_STATUSES),
        )

        if existing is None:
            version = 1
            con.execute(
                """
                INSERT INTO records (
                    id, kind, title, body, status, confidence, project_id, source_id,
                    next_step, due_date, owner, version, created_at, updated_at, updated_by,
                    space, subject, slot, epistemic, source_type, applicability, harness, observed_at,
                    valid_from, expires_at, inbox_expires_at, justified_by_json, keys_json, tags_json,
                    standing, triggers_json, content_sha256
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    rid, kind, rec_title, body, rec_status, confidence, pid, src_id,
                    next_step.strip(), due_date.strip(), owner.strip(), now, now, agent,
                    eff_space, norm_subj, eff_slot, eff_epistemic, eff_source_type, applicability, agent, eff_obs,
                    vf_iso, ex_iso, inbox_ex_iso, json.dumps(just_list), json.dumps(key_list), json.dumps(tag_list),
                    1 if eff_standing else 0, trig_json, chash,
                ),
            )
            action_label = "quarantined" if is_tentative else "created"
        else:
            version = int(existing["version"]) + 1
            con.execute(
                """
                INSERT INTO record_history (record_id, version, old_title, old_body, reason, source_id, changed_by, changed_at, space)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (rid, version, existing["title"], existing["body"], "updated via remember", existing["source_id"], agent, now, eff_space),
            )
            con.execute(
                """
                UPDATE records
                SET kind = ?, title = ?, body = ?, status = ?, confidence = ?, project_id = ?,
                    source_id = ?, next_step = ?, due_date = ?, owner = ?, version = ?,
                    updated_at = ?, updated_by = ?, space = ?, subject = ?, slot = ?,
                    epistemic = ?, source_type = ?, applicability = ?, observed_at = ?,
                    valid_from = ?, expires_at = ?, inbox_expires_at = ?, justified_by_json = ?, keys_json = ?,
                    tags_json = ?, standing = ?, triggers_json = ?, content_sha256 = ?
                WHERE id = ?
                """,
                (
                    kind, rec_title, body, rec_status, confidence, pid, src_id,
                    next_step.strip(), due_date.strip(), owner.strip(), version, now, agent,
                    eff_space, norm_subj, eff_slot, eff_epistemic, eff_source_type, applicability, eff_obs,
                    vf_iso, ex_iso, inbox_ex_iso, json.dumps(just_list), json.dumps(key_list), json.dumps(tag_list),
                    1 if eff_standing else 0, trig_json, chash, rid,
                ),
            )
            action_label = "quarantined" if is_tentative else "updated"

        stored_row = con.execute("SELECT * FROM records WHERE id = ?", (rid,)).fetchone()
        if stored_row is not None:
            _sync_record_fts(con, row_to_truth_record(stored_row))

        payload = {
            "op": "remember_record",
            "space": eff_space,
            "id": rid,
            "kind": kind,
            "project": pid,
            "version": version,
        }
        cid = change_id or _unique_change_id(agent, "rec")
        receipt = {
            "status": "applied",
            "action": action_label,
            "entity": "record",
            "space": eff_space,
            "kind": kind,
            "id": rid,
            "title": rec_title,
            "record_status": rec_status,
            "confidence": confidence,
            "project_id": pid,
            "source_id": src_id,
            "version": version,
        }
        out = _log_write(
            con,
            change_id=cid,
            agent=agent,
            intent=f"Remember {kind} {rid}",
            op="remember_record",
            target_type="record",
            target_id=rid,
            payload=payload,
            receipt=receipt,
            now=now,
            space=eff_space,
        )
        con.commit()
        _retry_pending_ledger_scrub(con)
        _refresh_overview(instance_dir)
        return out
    except Exception:
        if con.in_transaction:
            con.rollback()
        raise
    finally:
        con.close()


def _resolve_fact_row(
    con: sqlite3.Connection,
    cfg: BrainConfig,
    target: str,
    *,
    space: str | None = None,
    project: str | None = None,
) -> sqlite3.Row | None:
    if space is not None or project is not None or cfg.scope in ("personal", "work"):
        sp = resolve_space(con, cfg, project_id=project or "general", explicit_space=space)
        return con.execute("SELECT * FROM facts WHERE space = ? AND key = ?", (sp, target)).fetchone()
    rows = con.execute("SELECT * FROM facts WHERE key = ?", (target,)).fetchall()
    if not rows:
        return None
    if len(rows) > 1:
        spaces = ", ".join(sorted(str(r["space"]) for r in rows))
        raise LedgerError(f"ambiguous fact key {target!r} across spaces ({spaces}); pass --space or --project")
    return rows[0]


def correct(
    instance_dir: str | Path,
    target: str,
    new_value: str,
    *,
    space: str | None = None,
    project: str | None = None,
    reason: str = "",
    confirmed: bool = False,
    source_text: str | None = None,
    source_type: str | None = None,
    author: str | None = None,
    agent: str = "assistant",
    expected_version: int | None = None,
    status: str | None = None,
    next_step: str | None = None,
    due_date: str | None = None,
    owner: str | None = None,
    title: str | None = None,
    expires_at: str | None = None,
) -> dict:
    """Supersede an existing fact or update an existing record with full audit history."""
    cfg = load_config(instance_dir)
    if not cfg.allow_agent_writes:
        raise LedgerError("writes are disabled in brain.toml (allow_agent_writes = false)")
    target = target.strip()
    new_val = new_value.strip()
    if not target or not new_val:
        raise LedgerError("target and new value are required")
    if status == "forgotten":
        raise LedgerError("status 'forgotten' is reserved for `brill-brain forget` so redaction and audit logs run")

    try:
        ex_iso = normalize_iso_utc(expires_at)
    except TruthValidationError as exc:
        raise LedgerError(str(exc)) from exc

    now = utc_now()
    src_author = (author or (cfg.principal if confirmed and cfg.principal else agent)).strip() or agent
    src_kind = "user" if confirmed else "agent"
    new_conf = "user_confirmed" if confirmed else "agent_observed"
    eff_source_type = source_type or ("user_direct" if confirmed else "tool_verified")
    if eff_source_type not in VALID_SOURCE_TYPES:
        raise LedgerError(f"invalid source_type: {eff_source_type!r}")
    if eff_source_type == "untrusted_external":
        raise LedgerError("ERR_TAINT_BLOCKED: untrusted_external cannot issue corrections")
    for candidate_text in (new_val, title, source_text, reason, next_step, due_date, owner):
        if contains_secret(candidate_text):
            raise LedgerError("ERR_SECRET_REJECTED: secret material is not permitted in corrections")

    con = connect_rw(instance_dir)
    try:
        con.execute("BEGIN IMMEDIATE")
        scope_bound: Space | None = None
        if space is not None or project is not None or cfg.scope in ("personal", "work"):
            scope_bound = resolve_space(con, cfg, project_id=project or "general", explicit_space=space)
        fact = _resolve_fact_row(con, cfg, target, space=space, project=project)
        rec = con.execute("SELECT * FROM records WHERE id = ?", (target,)).fetchone()
        if rec is not None and scope_bound is not None and str(rec["space"]) != scope_bound:
            raise LedgerError(
                f"ERR_SCOPE_MISMATCH: record {target!r} belongs to space {rec['space']!r}, not {scope_bound!r}"
            )
        if fact is not None and rec is not None:
            raise LedgerError(f"ambiguous target {target!r}: matches both a fact key and a record id")

        if fact is not None:
            _validate_fact_status(status)
            if fact["status"] == "forgotten":
                raise LedgerError(f"fact {target!r} was forgotten; use remember to store a fresh fact")
            if fact["epistemic"] == "settled" and eff_source_type == "assistant_inferred":
                raise LedgerError("ERR_AUTHORITY_BLOCKED: assistant_inferred cannot overwrite a settled fact")
            if expected_version is not None and int(fact["version"]) != expected_version:
                raise LedgerError(f"version conflict on fact {target!r}: expected {expected_version}, got {fact['version']}")
            fspace = str(fact["space"])
            new_chash = normalize_content_hash(new_val)
            if new_chash and not is_trivial_scalar_value(new_val):
                trow = con.execute(
                    "SELECT 1 FROM content_tombstones WHERE space = ? AND content_sha256 = ? LIMIT 1",
                    (fspace, new_chash),
                ).fetchone()
                if trow is not None:
                    raise LedgerError("ERR_TOMBSTONED_REPLAY: forgotten content cannot be restored via correct()")
            fact_is_live_settled = fact["epistemic"] == "settled" and fact["status"] in ("current", "disputed")
            version = int(fact["version"]) + 1
            src_body = (source_text or f"Corrected {target}: {new_val}. {reason}".strip()).strip()
            src_id = _unique_source_id()
            _insert_source(
                con,
                source_id=src_id,
                kind=src_kind,
                author=src_author,
                title=f"Correction for fact {target}",
                content=src_body,
                location="",
                project_id=fact["project_id"],
                space=fspace,
                now=now,
                source_type=eff_source_type,
                index_fts=fact_is_live_settled,
            )
            con.execute(
                """
                INSERT INTO fact_history (fact_key, version, old_value, new_value, reason, source_id, changed_by, changed_at, space)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (target, version, fact["value"], new_val, reason.strip(), fact["source_id"], agent, now, fspace),
            )
            con.execute(
                """
                UPDATE facts
                SET value = ?, confidence = ?, source_type = ?, source_id = ?, quote = ?,
                    version = ?, updated_at = ?, updated_by = ?, expires_at = ?, content_sha256 = ?
                WHERE space = ? AND key = ?
                """,
                (
                    new_val, new_conf, eff_source_type, src_id, src_body, version, now, agent,
                    ex_iso if expires_at is not None else fact["expires_at"],
                    normalize_content_hash(new_val), fspace, target,
                ),
            )
            # Retire any active temporary overrides on the replaced base fact
            con.execute(
                "UPDATE fact_overrides SET status = 'superseded', updated_at = ?, updated_by = ? WHERE space = ? AND fact_key = ? AND status = 'active'",
                (now, agent, fspace, target),
            )
            if fact_is_live_settled:
                _upsert_fts(
                    con,
                    entity="fact",
                    ref_id=target,
                    space=fspace,
                    project_id=fact["project_id"],
                    kind="fact",
                    title=f"{target} {target.replace('.', ' ').replace('_', ' ')}",
                    body=f"{new_val} {fact['unit']} {src_body}".strip(),
                )
            else:
                _delete_fts(con, "fact", target, fspace)
            payload = {"op": "correct_fact", "space": fspace, "key": target, "version": version}
            cid = _unique_change_id(agent, "corr")
            receipt = {
                "status": "applied",
                "action": "corrected",
                "entity": "fact",
                "space": fspace,
                "id": target,
                "old_value": fact["value"],
                "value": new_val,
                "confidence": new_conf,
                "source_id": src_id,
                "version": version,
            }
            out = _log_write(
                con,
                change_id=cid,
                agent=agent,
                intent=f"Correct fact {target}",
                op="correct_fact",
                target_type="fact",
                target_id=target,
                payload=payload,
                receipt=receipt,
                now=now,
                space=fspace,
            )
            con.commit()
            _retry_pending_ledger_scrub(con)
            _refresh_overview(instance_dir)
            return out

        if rec is not None:
            if rec["status"] == "forgotten":
                raise LedgerError(f"record {target!r} was forgotten")
            if int(rec["standing"]) == 1 and not (confirmed and eff_source_type == "user_direct"):
                raise LedgerError("ERR_STANDING_PROVENANCE: only confirmed user_direct corrections may modify a standing constraint")
            if rec["kind"] in POLICY_KINDS and eff_source_type in ("assistant_inferred", "untrusted_external"):
                raise LedgerError("ERR_AUTHORITY_BLOCKED: inferred or external corrections cannot modify policy records")
            if rec["epistemic"] == "settled" and eff_source_type == "assistant_inferred":
                raise LedgerError("ERR_AUTHORITY_BLOCKED: assistant_inferred cannot overwrite a settled record")
            if expected_version is not None and int(rec["version"]) != expected_version:
                raise LedgerError(f"version conflict on record {target!r}: expected {expected_version}, got {rec['version']}")
            rspace = str(rec["space"])
            new_chash = normalize_content_hash(new_val)
            if new_chash and not is_trivial_scalar_value(new_val):
                trow = con.execute(
                    "SELECT 1 FROM content_tombstones WHERE space = ? AND content_sha256 = ? LIMIT 1",
                    (rspace, new_chash),
                ).fetchone()
                if trow is not None:
                    raise LedgerError("ERR_TOMBSTONED_REPLAY: forgotten content cannot be restored via correct()")
            version = int(rec["version"]) + 1
            rec_status = _validate_writable_status(status) if status is not None else rec["status"]
            nxt = next_step.strip() if next_step is not None else rec["next_step"]
            due = due_date.strip() if due_date is not None else rec["due_date"]
            own = owner.strip() if owner is not None else rec["owner"]
            src_body = (source_text or f"Corrected {target}: {new_val}. {reason}".strip()).strip()
            rec_is_live_settled = rec["epistemic"] == "settled" and rec_status in LIVE_RECORD_STATUSES
            src_id = _unique_source_id()
            _insert_source(
                con,
                source_id=src_id,
                kind=src_kind,
                author=src_author,
                title=f"Correction for {target}",
                content=src_body,
                location="",
                project_id=rec["project_id"],
                space=rspace,
                now=now,
                source_type=eff_source_type,
                index_fts=rec_is_live_settled,
            )
            if title is not None:
                new_title = _one_line(title)
            elif rec["title"] == _one_line(rec["body"]):
                new_title = _one_line(new_val)
            else:
                new_title = rec["title"]

            con.execute(
                """
                INSERT INTO record_history (record_id, version, old_title, old_body, reason, source_id, changed_by, changed_at, space)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (target, version, rec["title"], rec["body"], reason.strip(), rec["source_id"], agent, now, rspace),
            )
            con.execute(
                """
                UPDATE records
                SET title = ?, body = ?, status = ?, confidence = ?, source_type = ?, source_id = ?, next_step = ?,
                    due_date = ?, owner = ?, version = ?, updated_at = ?, updated_by = ?, expires_at = ?, content_sha256 = ?
                WHERE id = ?
                """,
                (
                    new_title, new_val, rec_status, new_conf, eff_source_type, src_id, nxt,
                    due, own, version, now, agent, ex_iso if expires_at is not None else rec["expires_at"],
                    normalize_content_hash(new_val), target,
                ),
            )
            updated_row = con.execute("SELECT * FROM records WHERE id = ?", (target,)).fetchone()
            if updated_row is not None:
                _sync_record_fts(con, row_to_truth_record(updated_row))
            payload = {"op": "correct_record", "space": rspace, "id": target, "version": version}
            cid = _unique_change_id(agent, "corr")
            receipt = {
                "status": "applied",
                "action": "corrected",
                "entity": "record",
                "space": rspace,
                "kind": rec["kind"],
                "id": target,
                "title": new_title,
                "old_body": rec["body"],
                "body": new_val,
                "record_status": rec_status,
                "confidence": new_conf,
                "source_id": src_id,
                "version": version,
            }
            out = _log_write(
                con,
                change_id=cid,
                agent=agent,
                intent=f"Correct record {target}",
                op="correct_record",
                target_type="record",
                target_id=target,
                payload=payload,
                receipt=receipt,
                now=now,
                space=rspace,
            )
            con.commit()
            _retry_pending_ledger_scrub(con)
            _refresh_overview(instance_dir)
            return out

        raise LedgerError(f"no fact or record found with id/key {target!r}")
    except Exception:
        if con.in_transaction:
            con.rollback()
        raise
    finally:
        con.close()


def _persist_truth_record(con: sqlite3.Connection, rec: TruthRecord, *, is_new: bool, agent: str, now: str) -> None:
    if is_new:
        con.execute(
            """
            INSERT INTO records (
                id, kind, title, body, status, confidence, project_id, source_id,
                next_step, due_date, owner, version, created_at, updated_at, updated_by,
                space, subject, slot, epistemic, source_type, applicability, harness, observed_at,
                valid_from, expires_at, inbox_expires_at, supersedes, superseded_by, overrides_target,
                conflicts_with_json, justified_by_json, keys_json, tags_json, standing, triggers_json,
                deictic_anchor, content_sha256
            ) VALUES (
                ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?,
                ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?,
                ?, ?, ?, ?, ?, ?, ?, ?
            )
            """,
            (
                rec.id, rec.kind, rec.title, rec.body, rec.status, rec.confidence, rec.project_id, rec.source_id,
                rec.next_step, rec.due_date, rec.owner, rec.version, rec.created_at or now, rec.updated_at or now,
                rec.updated_by or agent, rec.space, rec.subject, rec.slot, rec.epistemic, rec.source_type,
                rec.applicability, rec.harness, rec.observed_at or now, rec.valid_from, rec.expires_at,
                rec.inbox_expires_at, rec.supersedes, rec.superseded_by, rec.overrides_target,
                json.dumps(rec.conflicts_with), json.dumps(rec.justified_by), json.dumps(rec.keys),
                json.dumps(rec.tags), 1 if rec.standing else 0, json.dumps(rec.triggers),
                rec.deictic_anchor, rec.content_sha256,
            ),
        )
    else:
        con.execute(
            """
            UPDATE records
            SET kind = ?, title = ?, body = ?, status = ?, confidence = ?, project_id = ?,
                next_step = ?, due_date = ?, owner = ?, version = ?, updated_at = ?, updated_by = ?,
                subject = ?, slot = ?, epistemic = ?, source_type = ?, applicability = ?,
                valid_from = ?, expires_at = ?, inbox_expires_at = ?, supersedes = ?, superseded_by = ?,
                overrides_target = ?, conflicts_with_json = ?, justified_by_json = ?, keys_json = ?,
                tags_json = ?, standing = ?, triggers_json = ?, deictic_anchor = ?, content_sha256 = ?
            WHERE id = ?
            """,
            (
                rec.kind, rec.title, rec.body, rec.status, rec.confidence, rec.project_id,
                rec.next_step, rec.due_date, rec.owner, rec.version, rec.updated_at or now,
                rec.updated_by or agent, rec.subject, rec.slot, rec.epistemic, rec.source_type,
                rec.applicability, rec.valid_from, rec.expires_at, rec.inbox_expires_at,
                rec.supersedes, rec.superseded_by, rec.overrides_target,
                json.dumps(rec.conflicts_with), json.dumps(rec.justified_by), json.dumps(rec.keys),
                json.dumps(rec.tags), 1 if rec.standing else 0, json.dumps(rec.triggers),
                rec.deictic_anchor, rec.content_sha256, rec.id,
            ),
        )
    _sync_record_fts(con, rec, is_new=is_new)


def _load_reconcile_candidates(
    con: sqlite3.Connection,
    eff_space: Space,
    pid: str,
    norm_event: MemoryEvent,
    rec_mod,
) -> tuple[list[TruthRecord], set[str], set[str]]:
    """Bounded O(log N) candidate + tombstone pre-fetch for reconcile_event()."""
    tomb_ids: set[str] = set()
    tomb_hashes: set[str] = set()
    content_hash = normalize_content_hash(norm_event.content)

    tid_row = con.execute(
        "SELECT target_id FROM content_tombstones WHERE space = ? AND target_type = 'record' AND lower(target_id) = lower(?) LIMIT 1",
        (eff_space, norm_event.event_id),
    ).fetchone()
    if tid_row and tid_row["target_id"]:
        tomb_ids.add(str(tid_row["target_id"]))
    if content_hash and not is_trivial_scalar_value(norm_event.content):
        th_row = con.execute(
            "SELECT content_sha256 FROM content_tombstones WHERE space = ? AND content_sha256 = ? LIMIT 1",
            (eff_space, content_hash),
        ).fetchone()
        if th_row and th_row["content_sha256"]:
            tomb_hashes.add(str(th_row["content_sha256"]))

    if (
        norm_event.kind in ("chatter", "ephemeral")
        or norm_event.epistemic == "raw"
        or contains_secret(norm_event.content)
        or contains_secret(norm_event.title)
        or contains_secret(norm_event.source_text)
    ):
        return [], tomb_ids, tomb_hashes

    by_id: dict[str, TruthRecord] = {}

    def _add_rows(rows: list[sqlite3.Row]) -> list[TruthRecord]:
        added: list[TruthRecord] = []
        for r in rows:
            rec = row_to_truth_record(r)
            if rec.id not in by_id:
                by_id[rec.id] = rec
                added.append(rec)
        return added

    # 1. Exact / case-insensitive ID collision check
    _add_rows(
        con.execute(
            "SELECT * FROM records WHERE space = ? AND lower(id) = lower(?)",
            (eff_space, norm_event.event_id),
        ).fetchall()
    )

    # 2. Exact active settled content dedup
    if content_hash:
        _add_rows(
            con.execute(
                "SELECT * FROM records WHERE space = ? AND status = 'active' AND epistemic = 'settled' AND content_sha256 = ?",
                (eff_space, content_hash),
            ).fetchall()
        )

    # 3. Active standing rows only when standing cap needs checking (<= 5 rows)
    if norm_event.standing:
        _add_rows(
            con.execute(
                "SELECT * FROM records WHERE space = ? AND standing = 1 AND status = 'active'",
                (eff_space,),
            ).fetchall()
        )

    # 4. Explicit Layer 1 targets (+ walk superseded_by chain to live head)
    for explicit_ref in (norm_event.overrides, norm_event.supersedes):
        if not explicit_ref:
            continue
        cur_ref: str | None = explicit_ref
        hops = 0
        seen_refs: set[str] = set()
        while cur_ref and hops < 64 and cur_ref.lower() not in seen_refs:
            seen_refs.add(cur_ref.lower())
            hops += 1
            found = _add_rows(
                con.execute(
                    "SELECT * FROM records WHERE space = ? AND lower(id) = lower(?)",
                    (eff_space, cur_ref),
                ).fetchall()
            )
            target = found[0] if found else next(
                (r for r in by_id.values() if r.id.lower() == cur_ref.lower()), None
            )
            if target is not None and target.status in ("superseded", "reversed") and target.superseded_by:
                cur_ref = target.superseded_by
            else:
                break

    # 5. Layer 2 dotted slot matches (also supplies assistant_inferred conflict candidates)
    slot, _subject, _tags = rec_mod._classify_slot_subject_tags(norm_event)
    has_settled_slot_match = False
    if slot is not None:
        slot_rows = con.execute(
            """
            SELECT * FROM records
            WHERE space = ? AND project_id = ? AND slot = ?
              AND status IN ('active', 'open', 'waiting', 'disputed')
            """,
            (eff_space, pid, slot),
        ).fetchall()
        _add_rows(slot_rows)
        has_settled_slot_match = any(str(r["epistemic"]) == "settled" for r in slot_rows)

    # 6. Layer 3 FTS5 top-64 pre-filter (only when settled and Layer 1/2 did not match)
    if (
        norm_event.source_type != "assistant_inferred"
        and norm_event.kind != "hypothesis"
        and norm_event.epistemic != "tentative"
        and not norm_event.overrides
        and not norm_event.supersedes
        and not has_settled_slot_match
    ):
        cand_toks: list[str] = []
        seen_toks: set[str] = set()

        def _push_tok(t: str) -> None:
            clean = t.lower().strip()
            if clean and clean not in seen_toks and clean not in rec_mod._STOPWORDS and re.fullmatch(r"[a-z0-9]+", clean):
                seen_toks.add(clean)
                cand_toks.append(clean)

        for tok in sorted(rec_mod._distinctive_tokens(norm_event.content)):
            _push_tok(tok)
        for raw in rec_mod._raw_tokens(norm_event.content):
            if len(raw) >= 2:
                _push_tok(raw)
        if rec_mod._has_transition_cue(norm_event.content) or norm_event.kind == "correction":
            for tok in list(cand_toks):
                for ring_idx in rec_mod._IMPLICIT_TOK_TO_RING.get(tok, ()):
                    for sibling in sorted(rec_mod._IMPLICIT_BRIDGE_RINGS[ring_idx]):
                        _push_tok(sibling)

        if cand_toks:
            fts_terms = [f'"{t}"*' if len(t) >= 4 else f'"{t}"' for t in cand_toks[:24]]
            fts_query = " OR ".join(fts_terms)
            try:
                if pid != "general":
                    fts_rows = con.execute(
                        """
                        SELECT DISTINCT ref_id FROM search_fts
                        WHERE entity = 'record' AND space = ? AND project_id IN (?, 'general')
                          AND search_fts MATCH ?
                        ORDER BY bm25(search_fts)
                        LIMIT 64
                        """,
                        (eff_space, pid, fts_query),
                    ).fetchall()
                else:
                    fts_rows = con.execute(
                        """
                        SELECT DISTINCT ref_id FROM search_fts
                        WHERE entity = 'record' AND space = ?
                          AND search_fts MATCH ?
                        ORDER BY bm25(search_fts)
                        LIMIT 64
                        """,
                        (eff_space, fts_query),
                    ).fetchall()
            except sqlite3.OperationalError:
                fts_rows = []
            missing_ids = [str(r["ref_id"]) for r in fts_rows if str(r["ref_id"]) not in by_id]
            if missing_ids:
                ph = ",".join("?" for _ in missing_ids)
                _add_rows(
                    con.execute(
                        f"SELECT * FROM records WHERE space = ? AND id IN ({ph})",
                        (eff_space, *missing_ids),
                    ).fetchall()
                )

    # 7. Hydrate dispute peers and reverse overrides (up to 2 hops)
    for _ in range(2):
        peer_ids = sorted(
            {
                peer_id
                for rec in by_id.values()
                for peer_id in rec.conflicts_with
                if peer_id and peer_id not in by_id
            }
        )
        added_any = False
        if peer_ids:
            ph = ",".join("?" for _ in peer_ids)
            if _add_rows(
                con.execute(
                    f"SELECT * FROM records WHERE space = ? AND id IN ({ph})",
                    (eff_space, *peer_ids),
                ).fetchall()
            ):
                added_any = True
        target_ids = sorted(by_id.keys())
        if target_ids:
            ph = ",".join("?" for _ in target_ids)
            if _add_rows(
                con.execute(
                    f"SELECT * FROM records WHERE space = ? AND overrides_target IN ({ph})",
                    (eff_space, *target_ids),
                ).fetchall()
            ):
                added_any = True
        if not added_any:
            break

    return list(by_id.values()), tomb_ids, tomb_hashes


def note(instance_dir: str | Path, event: MemoryEvent, *, enforce_content_tombstones: bool = True) -> dict:
    """Commit-barrier + epistemic-quarantine + 4-layer truth reconciliation + space-scoped idempotency cache."""
    from brill_brain import reconcile as rec_mod

    cfg = load_config(instance_dir)
    if not cfg.allow_agent_writes:
        raise LedgerError("writes are disabled in brain.toml (allow_agent_writes = false)")

    has_secondary_secret = any(
        contains_secret(candidate_text)
        for candidate_text in (
            event.source_text,
            event.next_step,
            event.owner,
            event.due_date,
            *event.tags,
            *event.keys,
            *event.triggers,
        )
    )

    now = utc_now()
    con = connect_rw(instance_dir)
    try:
        con.execute("BEGIN IMMEDIATE")

        eff_space = resolve_space(con, cfg, project_id=event.project or "general", explicit_space=event.space)
        scoped_actor = f"{eff_space}:{event.harness or 'unknown'}"

        if event.idempotency_key:
            cached = con.execute(
                "SELECT result_json FROM idempotency_keys WHERE actor = ? AND req_id = ?",
                (scoped_actor, event.idempotency_key),
            ).fetchone()
            if cached is not None:
                res = json.loads(cached["result_json"])
                res["idempotent_replay"] = True
                con.rollback()
                return res

        if has_secondary_secret:
            result = {
                "stored": False,
                "status": "rejected",
                "action": "rejected",
                "space": eff_space,
                "item_ids": [],
                "superseded_ids": [],
                "conflict_ids": [],
                "warnings": ["ERR_SECRET_REJECTED: secret material is not permitted in memory"],
                "idempotent_replay": False,
            }
            # Never cache rejected validation/policy outcomes in idempotency_keys.
            con.rollback()
            return result

        pid = _ensure_project(con, event.project or "general", space=eff_space, now=now)

        try:
            ev_ts = parse_iso_utc(event.timestamp)
        except TruthValidationError:
            ev_ts = None

        norm_event = MemoryEvent(
            event_id=event.event_id,
            timestamp=event.timestamp,
            space=eff_space,
            kind=event.kind,
            content=event.content,
            project=pid,
            subject=event.subject,
            slot=event.slot,
            title=event.title,
            harness=event.harness,
            supersedes=event.supersedes,
            overrides=event.overrides,
            expires_at=event.expires_at,
            valid_from=event.valid_from,
            tags=event.tags,
            keys=event.keys,
            epistemic=event.epistemic,
            source_type=event.source_type,
            applicability=event.applicability,
            standing=event.standing,
            triggers=event.triggers,
            justified_by=event.justified_by,
            idempotency_key=event.idempotency_key,
            source_text=event.source_text,
            author=event.author,
            next_step=event.next_step,
            due_date=event.due_date,
            owner=event.owner,
        )

        existing, tomb_ids, tomb_hashes = _load_reconcile_candidates(
            con, eff_space, pid, norm_event, rec_mod
        )

        decision = rec_mod.reconcile_event(
            norm_event,
            existing,
            tomb_ids,
            tomb_hashes,
            now_ts=ev_ts,
            enforce_content_tombstones=enforce_content_tombstones,
        )

        if decision.new_record is None:
            result = {
                "stored": False,
                "status": decision.action,
                "action": decision.action,
                "space": eff_space,
                "item_ids": [decision.existing_id] if decision.existing_id else [],
                "superseded_ids": [],
                "conflict_ids": [],
                "warnings": list(decision.warnings),
                "idempotent_replay": False,
            }
            # Never cache rejected validation/policy outcomes in idempotency_keys.
            con.rollback()
            return result

        new_rec = decision.new_record
        new_rec.project_id = _ensure_project(con, new_rec.project_id or pid, space=eff_space, now=now)
        src_id = _unique_source_id()
        src_kind = (
            "user" if new_rec.source_type == "user_direct"
            else ("file" if new_rec.source_type == "file_canonical"
                  else ("web" if new_rec.source_type == "untrusted_external" else "agent"))
        )
        src_author = (event.author or (cfg.principal if new_rec.source_type == "user_direct" and cfg.principal else new_rec.harness)).strip() or "assistant"
        _insert_source(
            con,
            source_id=src_id,
            kind=src_kind,
            author=src_author,
            title=f"Source for {new_rec.kind} {new_rec.id}",
            content=(event.source_text or new_rec.body).strip(),
            location="",
            project_id=new_rec.project_id,
            space=eff_space,
            now=new_rec.observed_at or now,
            source_type=new_rec.source_type,
            index_fts=(new_rec.epistemic == "settled" and new_rec.status in LIVE_RECORD_STATUSES),
        )
        new_rec.source_id = src_id
        new_rec.created_at = new_rec.created_at or new_rec.observed_at or now
        new_rec.updated_at = new_rec.updated_at or new_rec.observed_at or now
        new_rec.updated_by = new_rec.updated_by or new_rec.harness

        for upd in decision.updated_existing:
            upd.version = int(upd.version) + 1
            upd.updated_at = new_rec.observed_at or now
            upd.updated_by = new_rec.harness
            _persist_truth_record(con, upd, is_new=False, agent=new_rec.harness, now=now)
            if upd.status in ("superseded", "reversed"):
                con.execute(
                    """
                    INSERT OR REPLACE INTO superseded_tombstones (space, record_id, superseded_by, final_status, superseded_at)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (eff_space, upd.id, new_rec.id, upd.status, new_rec.observed_at or now),
                )

        _persist_truth_record(con, new_rec, is_new=True, agent=new_rec.harness, now=now)

        receipt = {
            "stored": True,
            "status": decision.action,
            "action": decision.action,
            "entity": "record",
            "space": eff_space,
            "id": new_rec.id,
            "item_ids": [new_rec.id],
            "kind": new_rec.kind,
            "record_status": new_rec.status,
            "epistemic": new_rec.epistemic,
            "superseded_ids": list(decision.superseded_ids),
            "override_target": decision.override_target,
            "conflict_ids": list(decision.conflict_ids),
            "warnings": list(decision.warnings),
            "source_id": src_id,
        }
        cid = _unique_change_id(new_rec.harness or "assistant", "note")
        out = _log_write(
            con,
            change_id=cid,
            agent=new_rec.harness or "assistant",
            intent=f"Note {new_rec.kind} {new_rec.id}",
            op="note_record",
            target_type="record",
            target_id=new_rec.id,
            payload={"op": "note_record", "space": eff_space, "id": new_rec.id, "action": decision.action},
            receipt=receipt,
            now=now,
            space=eff_space,
        )
        if event.idempotency_key:
            con.execute(
                "INSERT OR REPLACE INTO idempotency_keys (actor, req_id, created_at, result_json) VALUES (?, ?, ?, ?)",
                (scoped_actor, event.idempotency_key, now, json.dumps(out, sort_keys=True)),
            )
        con.commit()
        _retry_pending_ledger_scrub(con)
        _refresh_overview(instance_dir)
        return out
    except Exception:
        if con.in_transaction:
            con.rollback()
        raise
    finally:
        con.close()


def override_fact(
    instance_dir: str | Path,
    key: str,
    value: str,
    *,
    expires_at: str,
    valid_from: str | None = None,
    unit: str = "",
    space: str | None = None,
    project: str | None = None,
    reason: str = "",
    confirmed: bool = True,
    source_text: str | None = None,
    author: str | None = None,
    agent: str = "assistant",
) -> dict:
    """Attach a non-destructive temporary override to a live settled fact (base resumes at expires_at)."""
    cfg = load_config(instance_dir)
    if not cfg.allow_agent_writes:
        raise LedgerError("writes are disabled in brain.toml (allow_agent_writes = false)")
    fkey = str(key or "").strip()
    fval = str(value or "").strip()
    if not fkey or not fval:
        raise LedgerError("key and value are required")
    for candidate_text in (fval, source_text, reason, unit):
        if contains_secret(candidate_text):
            raise LedgerError("ERR_SECRET_REJECTED: secret material is not permitted in overrides")
    now = utc_now()
    try:
        vf_iso = normalize_iso_utc(valid_from) or now
        ex_iso = normalize_iso_utc(expires_at)
    except TruthValidationError as exc:
        raise LedgerError(str(exc)) from exc
    if not ex_iso or (parse_iso_utc(vf_iso) or 0) >= (parse_iso_utc(ex_iso) or 0):
        raise LedgerError("override requires a finite expires_at strictly after valid_from")

    src_author = (author or (cfg.principal if confirmed and cfg.principal else agent)).strip() or agent
    src_type = "user_direct" if confirmed else "tool_verified"
    src_kind = "user" if confirmed else "agent"

    con = connect_rw(instance_dir)
    try:
        con.execute("BEGIN IMMEDIATE")
        fact = _resolve_fact_row(con, cfg, fkey, space=space, project=project)
        if fact is None or fact["status"] != "current" or fact["epistemic"] != "settled":
            raise LedgerError(f"no live settled base fact found for key {fkey!r}")
        fspace = str(fact["space"])
        ov_chash = normalize_content_hash(fval)
        if ov_chash and not is_trivial_scalar_value(fval):
            trow = con.execute(
                "SELECT 1 FROM content_tombstones WHERE space = ? AND content_sha256 = ? LIMIT 1",
                (fspace, ov_chash),
            ).fetchone()
            if trow is not None:
                raise LedgerError("ERR_TOMBSTONED_REPLAY: forgotten content cannot be re-entered via override")
        ov_id = f"ov-{secrets.token_hex(6)}"
        src_id = _unique_source_id()
        src_body = (source_text or f"Temporary override for {fkey}: {fval}. {reason}".strip()).strip()
        _insert_source(
            con,
            source_id=src_id,
            kind=src_kind,
            author=src_author,
            title=f"Override for fact {fkey}",
            content=src_body,
            location="",
            project_id=fact["project_id"],
            space=fspace,
            now=now,
            source_type=src_type,
        )
        con.execute(
            """
            INSERT INTO fact_overrides (
                id, space, fact_key, value, unit, status, source_type, source_id,
                quote, valid_from, expires_at, created_at, updated_at, updated_by
            ) VALUES (?, ?, ?, ?, ?, 'active', ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (ov_id, fspace, fkey, fval, unit.strip() or fact["unit"], src_type, src_id, src_body, vf_iso, ex_iso, now, now, agent),
        )
        # Keep base fact in search_fts plus add override keywords into fact's searchable text via fact_overrides join at recall time.
        _upsert_fts(
            con,
            entity="fact",
            ref_id=fkey,
            space=fspace,
            project_id=fact["project_id"],
            kind="fact",
            title=f"{fkey} {fkey.replace('.', ' ').replace('_', ' ')}",
            body=f"{fact['value']} {fval} {fact['unit']} {fact['quote']} {src_body}".strip(),
        )
        receipt = {
            "status": "applied",
            "action": "overridden",
            "entity": "fact_override",
            "space": fspace,
            "id": ov_id,
            "fact_key": fkey,
            "value": fval,
            "valid_from": vf_iso,
            "expires_at": ex_iso,
            "source_id": src_id,
        }
        out = _log_write(
            con,
            change_id=_unique_change_id(agent, "ov"),
            agent=agent,
            intent=f"Override fact {fkey}",
            op="override_fact",
            target_type="fact",
            target_id=fkey,
            payload={"op": "override_fact", "space": fspace, "key": fkey, "override_id": ov_id, "expires_at": ex_iso},
            receipt=receipt,
            now=now,
            space=fspace,
        )
        con.commit()
        _refresh_overview(instance_dir)
        return out
    except Exception:
        if con.in_transaction:
            con.rollback()
        raise
    finally:
        con.close()


def settle_inbox(
    instance_dir: str | Path,
    record_id: str,
    *,
    timestamp: str | None = None,
    expires_at: str | None = None,
    actor: str = "human",
) -> dict:
    """Promote a non-expired inbox proposal to settled truth while preserving semantic expires_at."""
    from brill_brain import reconcile as rec_mod

    cfg = load_config(instance_dir)
    if not cfg.allow_agent_writes:
        raise LedgerError("writes are disabled in brain.toml (allow_agent_writes = false)")
    rid = str(record_id or "").strip()
    if not rid:
        raise LedgerError("record_id is required")
    now = normalize_iso_utc(timestamp) or utc_now()
    now_ts = parse_iso_utc(now) or 0.0
    override_exp = normalize_iso_utc(expires_at) if expires_at is not None else None

    con = connect_rw(instance_dir)
    try:
        con.execute("BEGIN IMMEDIATE")
        row = con.execute("SELECT * FROM records WHERE id = ?", (rid,)).fetchone()
        if row is None:
            raise LedgerError(f"inbox record not found: {rid!r}")
        rec = row_to_truth_record(row)
        if rec.status != "inbox":
            raise LedgerError(f"record {rid!r} is {rec.status!r}, not 'inbox'")
        if rec.inbox_expires_at:
            ib_ts = parse_iso_utc(rec.inbox_expires_at)
            if ib_ts is not None and now_ts >= ib_ts:
                raise LedgerError(f"inbox proposal {rid!r} expired at {rec.inbox_expires_at}")
        sem_exp = override_exp if override_exp is not None else rec.expires_at
        if sem_exp:
            se_ts = parse_iso_utc(sem_exp)
            if se_ts is not None and now_ts >= se_ts:
                raise LedgerError(f"proposal {rid!r} semantic expiry already passed ({sem_exp})")

        others = [
            row_to_truth_record(r)
            for r in con.execute("SELECT * FROM records WHERE space = ? AND id != ?", (rec.space, rid)).fetchall()
        ]
        t_rows = con.execute(
            "SELECT target_id, content_sha256 FROM content_tombstones WHERE space = ? AND target_type = 'record'",
            (rec.space,),
        ).fetchall()
        tomb_ids = {str(r["target_id"]) for r in t_rows if r["target_id"]}
        tomb_hashes = {
            str(r["content_sha256"])
            for r in t_rows
            if r["content_sha256"] and str(r["content_sha256"]) not in TRIVIAL_SCALAR_HASHES
        }

        ev = MemoryEvent(
            event_id=rec.id,
            timestamp=now,
            space=rec.space,
            kind=rec.kind,  # type: ignore[arg-type]
            content=rec.body,
            project=rec.project_id,
            subject=rec.subject,
            slot=rec.slot,
            title=rec.title,
            harness=actor,
            supersedes=rec.supersedes,
            overrides=rec.overrides_target,
            expires_at=sem_exp,
            valid_from=rec.valid_from,
            tags=tuple(rec.tags),
            keys=tuple(rec.keys),
            epistemic="settled",
            source_type="user_direct",
            applicability=rec.applicability,
            standing=rec.standing,
            triggers=tuple(rec.triggers),
            justified_by=tuple(rec.justified_by),
        )
        decision = rec_mod.reconcile_event(ev, others, tomb_ids, tomb_hashes, now_ts=now_ts)
        if decision.new_record is None:
            raise LedgerError(f"cannot settle {rid!r}: {decision.action} ({'; '.join(decision.warnings)})")

        settled = decision.new_record
        settled.source_id = rec.source_id
        settled.version = int(rec.version) + 1
        settled.created_at = rec.created_at
        settled.updated_at = now
        settled.updated_by = actor
        settled.inbox_expires_at = None
        settled.confidence = "user_confirmed"
        settled.source_type = rec.source_type  # Preserve original source provenance while marking user_confirmed

        for upd in decision.updated_existing:
            upd.version = int(upd.version) + 1
            upd.updated_at = now
            upd.updated_by = actor
            _persist_truth_record(con, upd, is_new=False, agent=actor, now=now)
            if upd.status in ("superseded", "reversed"):
                con.execute(
                    "INSERT OR REPLACE INTO superseded_tombstones (space, record_id, superseded_by, final_status, superseded_at) VALUES (?, ?, ?, ?, ?)",
                    (rec.space, upd.id, settled.id, upd.status, now),
                )
        _persist_truth_record(con, settled, is_new=False, agent=actor, now=now)

        receipt = {
            "status": "applied",
            "action": "settled",
            "entity": "record",
            "space": rec.space,
            "id": settled.id,
            "record_status": settled.status,
            "expires_at": settled.expires_at,
            "superseded_ids": list(decision.superseded_ids),
            "override_target": decision.override_target,
        }
        out = _log_write(
            con,
            change_id=_unique_change_id(actor, "settle"),
            agent=actor,
            intent=f"Settle inbox {rid}",
            op="settle_inbox",
            target_type="record",
            target_id=rid,
            payload={"op": "settle_inbox", "space": rec.space, "id": rid, "version": settled.version},
            receipt=receipt,
            now=now,
            space=rec.space,
        )
        con.commit()
        _refresh_overview(instance_dir)
        return out
    except Exception:
        if con.in_transaction:
            con.rollback()
        raise
    finally:
        con.close()


def resolve_conflict(
    instance_dir: str | Path,
    left_id: str,
    right_id: str,
    resolution: ConflictResolution,
    *,
    timestamp: str | None = None,
    actor: str = "human",
) -> dict:
    """Atomically resolve a mutually disputed pair via keep_left | keep_right | both_true | delete_both."""
    from brill_brain import reconcile as rec_mod

    cfg = load_config(instance_dir)
    if not cfg.allow_agent_writes:
        raise LedgerError("writes are disabled in brain.toml (allow_agent_writes = false)")
    if resolution not in VALID_CONFLICT_RESOLUTIONS:
        raise LedgerError(f"invalid resolution {resolution!r}")
    try:
        now = normalize_iso_utc(timestamp) or utc_now()
    except TruthValidationError as exc:
        raise LedgerError(str(exc)) from exc

    con = connect_rw(instance_dir)
    try:
        con.execute("BEGIN IMMEDIATE")
        lrow = con.execute("SELECT * FROM records WHERE id = ?", (left_id.strip(),)).fetchone()
        rrow = con.execute("SELECT * FROM records WHERE id = ?", (right_id.strip(),)).fetchone()
        if lrow is None or rrow is None:
            raise LedgerError("both left_id and right_id must exist")
        left = row_to_truth_record(lrow)
        right = row_to_truth_record(rrow)
        if left.space != right.space:
            raise LedgerError("cannot resolve records from different spaces")

        all_disputed = [
            row_to_truth_record(r)
            for r in con.execute(
                "SELECT * FROM records WHERE space = ? AND status = 'disputed'",
                (left.space,),
            ).fetchall()
        ]
        try:
            updated, to_tombstone = rec_mod.resolve_dispute(
                left, right, resolution, now, all_records=all_disputed
            )
        except (ValueError, TruthValidationError) as exc:
            raise LedgerError(str(exc)) from exc

        # Enforce standing cap <= MAX_STANDING_PER_VAULT across ALL records transitioning to active!
        activating_standing = sum(1 for u in updated if u.standing and u.status == "active")
        if activating_standing > 0:
            touched_ids = sorted({u.id for u in updated} | set(to_tombstone))
            marks = ",".join("?" for _ in touched_ids)
            other_standing = int(
                con.execute(
                    f"SELECT count(*) FROM records WHERE space = ? AND standing = 1 AND status = 'active' AND id NOT IN ({marks})",
                    (left.space, *touched_ids),
                ).fetchone()[0]
            )
            if other_standing + activating_standing > MAX_STANDING_PER_VAULT:
                raise LedgerError(
                    f"ERR_STANDING_CAP: resolving dispute would exceed {MAX_STANDING_PER_VAULT} active standing rules"
                )

        for rec in updated:
            rec.version = int(rec.version) + 1
            rec.updated_at = now
            rec.updated_by = actor
            _persist_truth_record(con, rec, is_new=False, agent=actor, now=now)
            if rec.status in ("superseded", "reversed"):
                winner = rec.superseded_by or (left.id if rec.id == right.id else right.id)
                con.execute(
                    "INSERT OR REPLACE INTO superseded_tombstones (space, record_id, superseded_by, final_status, superseded_at) VALUES (?, ?, ?, ?, ?)",
                    (rec.space, rec.id, winner, rec.status, now),
                )

        scrub_gen: str | None = None
        if to_tombstone:
            # Reuse the complete transactional record redactor so tags, next_step, history, sources, and write_log are all scrubbed!
            for tid in to_tombstone:
                trow = lrow if tid == left.id else rrow
                _redact_record_in_tx(con, trow, reason_code="conflict_delete", actor=actor, now=now)
            scrub_gen = mark_pending_physical_scrub_in_tx(con, "pending conflict delete scrub")
            con.execute("INSERT INTO search_fts(search_fts) VALUES('rebuild')")
            con.execute("INSERT INTO search_fts(search_fts) VALUES('optimize')")

        receipt = {
            "status": "applied",
            "action": "resolved",
            "resolution": resolution,
            "space": left.space,
            "left_id": left.id,
            "right_id": right.id,
            "tombstoned_ids": to_tombstone,
        }
        cid = _unique_change_id(actor, "res")
        out = _log_write(
            con,
            change_id=cid,
            agent=actor,
            intent=f"Resolve dispute {left.id} vs {right.id}",
            op="resolve_conflict",
            target_type="record",
            target_id=left.id,
            payload={"op": "resolve_conflict", "left": left.id, "right": right.id, "resolution": resolution},
            receipt=receipt,
            now=now,
            space=left.space,
        )
        con.commit()
        if scrub_gen is not None:
            _finish_ledger_forget_scrub(con, change_id=cid, base_receipt=receipt, out=out, expected_gen=scrub_gen)
        _refresh_overview(instance_dir)
        return out
    except Exception:
        if con.in_transaction:
            con.rollback()
        raise
    finally:
        con.close()


def retract(
    instance_dir: str | Path,
    target: str,
    *,
    space: str | None = None,
    reason: str = "retracted",
    actor: str = "human",
) -> dict:
    """Mark a fact or record retracted (expires to unknown, never resurrects ancestor, drops from search_fts)."""
    cfg = load_config(instance_dir)
    if not cfg.allow_agent_writes:
        raise LedgerError("writes are disabled in brain.toml (allow_agent_writes = false)")
    target = str(target or "").strip()
    if not target:
        raise LedgerError("target is required")
    now = utc_now()
    con = connect_rw(instance_dir)
    try:
        con.execute("BEGIN IMMEDIATE")
        scope_bound: Space | None = None
        if space is not None or cfg.scope in ("personal", "work"):
            scope_bound = resolve_space(con, cfg, project_id="general", explicit_space=space)
        fact = _resolve_fact_row(con, cfg, target, space=space)
        rec = con.execute("SELECT * FROM records WHERE id = ?", (target,)).fetchone()
        if rec is not None and scope_bound is not None and str(rec["space"]) != scope_bound:
            raise LedgerError(
                f"ERR_SCOPE_MISMATCH: record {target!r} belongs to space {rec['space']!r}, not {scope_bound!r}"
            )
        if fact is not None and rec is not None:
            raise LedgerError(f"ambiguous target {target!r}")
        if fact is not None:
            fspace = str(fact["space"])
            ver = int(fact["version"]) + 1
            con.execute(
                "UPDATE facts SET status = 'retracted', version = ?, updated_at = ?, updated_by = ? WHERE space = ? AND key = ?",
                (ver, now, actor, fspace, target),
            )
            _delete_fts(con, "fact", target, fspace)
            receipt = {"status": "applied", "action": "retracted", "entity": "fact", "space": fspace, "id": target, "version": ver}
            out = _log_write(
                con,
                change_id=_unique_change_id(actor, "ret"),
                agent=actor,
                intent="Retract fact",
                op="retract_fact",
                target_type="fact",
                target_id=target,
                payload={"op": "retract_fact", "space": fspace, "key": target, "reason": sanitize_reason_code(reason, "retracted")},
                receipt=receipt,
                now=now,
                space=fspace,
            )
            con.commit()
            _refresh_overview(instance_dir)
            return out
        if rec is not None:
            rspace = str(rec["space"])
            ver = int(rec["version"]) + 1
            con.execute(
                "UPDATE records SET status = 'retracted', version = ?, updated_at = ?, updated_by = ? WHERE id = ?",
                (ver, now, actor, target),
            )
            _delete_fts(con, "record", target, rspace)
            receipt = {"status": "applied", "action": "retracted", "entity": "record", "space": rspace, "id": target, "version": ver}
            out = _log_write(
                con,
                change_id=_unique_change_id(actor, "ret"),
                agent=actor,
                intent="Retract record",
                op="retract_record",
                target_type="record",
                target_id=target,
                payload={"op": "retract_record", "space": rspace, "id": target, "reason": sanitize_reason_code(reason, "retracted")},
                receipt=receipt,
                now=now,
                space=rspace,
            )
            con.commit()
            _refresh_overview(instance_dir)
            return out
        raise LedgerError(f"no fact or record found with id/key {target!r}")
    except Exception:
        if con.in_transaction:
            con.rollback()
        raise
    finally:
        con.close()


def _redact_fact_in_tx(
    con: sqlite3.Connection,
    fact_row: sqlite3.Row,
    *,
    reason_code: str,
    actor: str,
    now: str,
) -> int:
    fspace = str(fact_row["space"])
    fkey = str(fact_row["key"])
    raw_val = str(fact_row["value"] or "")
    primary_chash = "" if is_trivial_scalar_value(raw_val) else (
        str(fact_row["content_sha256"] or "") or normalize_content_hash(raw_val)
    )

    # Collect non-trivial erased content hashes (current, historical, and cascaded overrides) BEFORE blanking!
    hist_rows = con.execute(
        "SELECT old_value, new_value, source_id FROM fact_history WHERE space = ? AND fact_key = ?",
        (fspace, fkey),
    ).fetchall()
    ov_rows = con.execute(
        "SELECT value, source_id FROM fact_overrides WHERE space = ? AND fact_key = ?",
        (fspace, fkey),
    ).fetchall()
    extra_hashes: set[str] = set()
    for hr in hist_rows:
        for val_s in (str(hr["old_value"] or ""), str(hr["new_value"] or "")):
            if val_s and val_s != REDACTED_MARKER and not is_trivial_scalar_value(val_s):
                h = normalize_content_hash(val_s)
                if h and h != primary_chash:
                    extra_hashes.add(h)
    for ovr in ov_rows:
        val_s = str(ovr["value"] or "")
        if val_s and val_s != REDACTED_MARKER and not is_trivial_scalar_value(val_s):
            h = normalize_content_hash(val_s)
            if h and h != primary_chash:
                extra_hashes.add(h)

    con.execute(
        """
        INSERT INTO content_tombstones (space, target_type, target_id, content_sha256, reason_code, actor, forgotten_at)
        VALUES (?, 'fact', ?, ?, ?, ?, ?)
        """,
        (fspace, fkey, primary_chash, reason_code, actor, now),
    )
    for eh in sorted(extra_hashes):
        con.execute(
            """
            INSERT INTO content_tombstones (space, target_type, target_id, content_sha256, reason_code, actor, forgotten_at)
            VALUES (?, 'fact', ?, ?, ?, ?, ?)
            """,
            (fspace, f"__hist__:{fkey}", eh, reason_code, actor, now),
        )

    # Collect EVERY associated source_id (current, history, overrides, AND prior write_log receipts including displaced inbox sources!)
    wl_sources: set[str] = set()
    for wrow in con.execute(
        "SELECT receipt_json FROM write_log WHERE space = ? AND target_type = 'fact' AND target_id = ?",
        (fspace, fkey),
    ).fetchall():
        try:
            robj = json.loads(str(wrow["receipt_json"] or "{}"))
            sid_w = str(robj.get("source_id") or "")
            if sid_w:
                wl_sources.add(sid_w)
        except (ValueError, TypeError):
            pass
    hist_sources = {str(r["source_id"]) for r in hist_rows if r["source_id"]}
    ov_sources = {str(r["source_id"]) for r in ov_rows if r["source_id"]}
    all_sources = {str(fact_row["source_id"]), *hist_sources, *ov_sources, *wl_sources}
    version = int(fact_row["version"]) + 1
    con.execute(
        """
        UPDATE facts
        SET value = ?, unit = '', quote = '', status = 'forgotten', content_sha256 = '',
            expires_at = NULL, inbox_expires_at = NULL, version = ?, updated_at = ?, updated_by = ?
        WHERE space = ? AND key = ?
        """,
        (REDACTED_MARKER, version, now, actor, fspace, fkey),
    )
    con.execute(
        "UPDATE fact_history SET old_value = ?, new_value = ?, reason = ? WHERE space = ? AND fact_key = ?",
        (REDACTED_MARKER, REDACTED_MARKER, REDACTED_MARKER, fspace, fkey),
    )
    con.execute(
        "UPDATE fact_overrides SET value = ?, unit = '', quote = '', status = 'forgotten', updated_at = ?, updated_by = ? WHERE space = ? AND fact_key = ?",
        (REDACTED_MARKER, now, actor, fspace, fkey),
    )
    _redact_sources(con, all_sources, now)
    redacted_fact_json = json.dumps({"status": "redacted", "entity": "fact", "space": fspace, "id": fkey})
    con.execute(
        "UPDATE write_log SET intent = 'redacted', receipt_json = ? WHERE space = ? AND target_type = 'fact' AND target_id = ?",
        (redacted_fact_json, fspace, fkey),
    )
    con.execute(
        "DELETE FROM idempotency_keys WHERE (actor LIKE ? OR actor NOT LIKE '%:%') AND result_json LIKE ?",
        (f"{fspace}:%", f'%"{fkey}"%'),
    )
    _delete_fts(con, "fact", fkey, fspace)
    con.execute(
        "INSERT INTO redactions (target_type, target_id, reason, redacted_by, redacted_at, space) VALUES ('fact', ?, ?, ?, ?, ?)",
        (fkey, reason_code, actor, now, fspace),
    )
    return version


def _redact_record_in_tx(
    con: sqlite3.Connection,
    rec_row: sqlite3.Row,
    *,
    reason_code: str,
    actor: str,
    now: str,
) -> int:
    rspace = str(rec_row["space"])
    rid = str(rec_row["id"])
    chash = str(rec_row["content_sha256"] or "") or normalize_content_hash(str(rec_row["body"]))
    subj_hash = normalize_content_hash(str(rec_row["subject"])) if rec_row["subject"] else None
    hist_rows = con.execute(
        "SELECT old_body, source_id FROM record_history WHERE record_id = ?",
        (rid,),
    ).fetchall()
    extra_hashes: set[str] = set()
    for hr in hist_rows:
        ob = str(hr["old_body"] or "")
        if ob and ob != REDACTED_MARKER:
            h = normalize_content_hash(ob)
            if h and h != chash:
                extra_hashes.add(h)

    con.execute(
        """
        INSERT INTO content_tombstones (space, target_type, target_id, content_sha256, subject_hash, reason_code, actor, forgotten_at)
        VALUES (?, 'record', ?, ?, ?, ?, ?, ?)
        """,
        (rspace, rid, chash, subj_hash, reason_code, actor, now),
    )
    for eh in sorted(extra_hashes):
        con.execute(
            """
            INSERT INTO content_tombstones (space, target_type, target_id, content_sha256, subject_hash, reason_code, actor, forgotten_at)
            VALUES (?, 'record', ?, ?, NULL, ?, ?, ?)
            """,
            (rspace, f"__hist__:{rid}", eh, reason_code, actor, now),
        )

    wl_sources: set[str] = set()
    for wrow in con.execute(
        "SELECT receipt_json FROM write_log WHERE space = ? AND target_type = 'record' AND target_id = ?",
        (rspace, rid),
    ).fetchall():
        try:
            robj = json.loads(str(wrow["receipt_json"] or "{}"))
            sid_w = str(robj.get("source_id") or "")
            if sid_w:
                wl_sources.add(sid_w)
        except (ValueError, TypeError):
            pass
    hist_sources = {str(r["source_id"]) for r in hist_rows if r["source_id"]}
    all_sources = {str(rec_row["source_id"]), *hist_sources, *wl_sources}
    version = int(rec_row["version"]) + 1

    # Detach any surviving disputed peer cleanly while strictly upholding MAX_STANDING_PER_VAULT!
    try:
        peers = json.loads(str(rec_row["conflicts_with_json"] or "[]"))
    except ValueError:
        peers = []
    # Also find any disputed peers in this space that still list rid even if reciprocity was asymmetric
    extra_peers = [
        str(r["id"])
        for r in con.execute(
            "SELECT id, conflicts_with_json FROM records WHERE space = ? AND status = 'disputed' AND id != ?",
            (rspace, rid),
        ).fetchall()
        if rid in (json.loads(str(r["conflicts_with_json"] or "[]")) if str(r["conflicts_with_json"] or "").startswith("[") else [])
    ]
    all_peer_ids = list(dict.fromkeys([*(str(x) for x in peers if x and str(x) != rid), *extra_peers]))
    for pid in all_peer_ids:
        prow = con.execute("SELECT * FROM records WHERE id = ?", (pid,)).fetchone()
        if prow is not None and prow["status"] == "disputed":
            try:
                raw_p_list = [x for x in json.loads(str(prow["conflicts_with_json"] or "[]")) if x != rid]
            except ValueError:
                raw_p_list = []
            # Keep only peers that are still live disputed
            p_list: list[str] = []
            for other_id in raw_p_list:
                orow = con.execute("SELECT status FROM records WHERE id = ?", (other_id,)).fetchone()
                if orow is not None and orow["status"] == "disputed":
                    p_list.append(other_id)
            new_st = "disputed" if p_list else "active"
            new_standing = int(prow["standing"])
            if new_st == "active" and new_standing == 1:
                active_standing = int(
                    con.execute(
                        "SELECT count(*) FROM records WHERE space = ? AND standing = 1 AND status = 'active' AND id != ?",
                        (rspace, pid),
                    ).fetchone()[0]
                )
                if active_standing >= MAX_STANDING_PER_VAULT:
                    # Never block hard user erasure and never exceed MAX_STANDING_PER_VAULT active standing rules!
                    new_standing = 0
            con.execute(
                "UPDATE records SET status = ?, standing = ?, conflicts_with_json = ?, updated_at = ?, updated_by = ? WHERE id = ?",
                (new_st, new_standing, json.dumps(p_list), now, actor, pid),
            )
            upd_prow = con.execute("SELECT * FROM records WHERE id = ?", (pid,)).fetchone()
            if upd_prow is not None:
                _sync_record_fts(con, row_to_truth_record(upd_prow))

    con.execute(
        """
        UPDATE records
        SET title = ?, body = ?, next_step = '', owner = '', due_date = '',
            subject = NULL, slot = NULL, keys_json = '[]', tags_json = '[]',
            triggers_json = '[]', conflicts_with_json = '[]', deictic_anchor = NULL,
            content_sha256 = '', standing = 0, status = 'forgotten',
            version = ?, updated_at = ?, updated_by = ?
        WHERE id = ?
        """,
        (REDACTED_MARKER, REDACTED_MARKER, version, now, actor, rid),
    )
    con.execute(
        "UPDATE record_history SET old_title = ?, old_body = ?, reason = ? WHERE record_id = ?",
        (REDACTED_MARKER, REDACTED_MARKER, REDACTED_MARKER, rid),
    )
    _redact_sources(con, all_sources, now)
    redacted_rec_json = json.dumps({"status": "redacted", "entity": "record", "space": rspace, "id": rid})
    con.execute(
        "UPDATE write_log SET intent = 'redacted', receipt_json = ? WHERE space = ? AND target_type = 'record' AND target_id = ?",
        (redacted_rec_json, rspace, rid),
    )
    con.execute(
        "DELETE FROM idempotency_keys WHERE (actor LIKE ? OR actor NOT LIKE '%:%') AND result_json LIKE ?",
        (f"{rspace}:%", f'%"{rid}"%'),
    )
    _delete_fts(con, "record", rid, rspace)
    con.execute(
        "INSERT INTO redactions (target_type, target_id, reason, redacted_by, redacted_at, space) VALUES ('record', ?, ?, ?, ?, ?)",
        (rid, reason_code, actor, now, rspace),
    )
    return version


def forget(
    instance_dir: str | Path,
    target: str,
    *,
    space: str | None = None,
    project: str | None = None,
    reason: str = "",
    agent: str = "assistant",
) -> dict:
    """Redact and tombstone a fact, record, or session across ALL tables, histories, sources, write_log, and FTS5."""
    cfg = load_config(instance_dir)
    if not cfg.allow_agent_writes:
        raise LedgerError("writes are disabled in brain.toml (allow_agent_writes = false)")
    target = target.strip()
    if not target:
        raise LedgerError("target id or key is required")
    reason_code = sanitize_reason_code(reason, "user_forget")

    # Session forget (exact v1 lock-first semantics preserved + dedicated/shared vault scope guard)
    if ":" in target and not FACT_KEY_RE.match(target):
        from brill_brain.sessions.store import forget_session, session_exists

        if space is not None:
            clean_sp = str(space).strip().lower()
            if clean_sp not in VALID_SPACES:
                raise LedgerError(f"invalid space {space!r}; choose from personal, work, general")
            if cfg.scope in ("personal", "work"):
                if clean_sp != cfg.scope:
                    raise LedgerError(f"ERR_SCOPE_MISMATCH: vault scope is {cfg.scope!r}, got {clean_sp!r}")
            else:
                raise LedgerError(
                    f"ERR_SCOPE_MISMATCH: shared session archives are unscoped; omit space or use a dedicated vault to forget {target!r}"
                )
        sess_space = cfg.scope if cfg.scope in ("personal", "work") else "general"

        sid = target.split("#", 1)[0].strip()
        now = utc_now()
        con = connect_rw(instance_dir)
        try:
            con.execute("BEGIN IMMEDIATE")
            if con.execute("SELECT 1 FROM records WHERE id = ?", (target,)).fetchone() is not None:
                con.rollback()
                raise LedgerError(f"ambiguous target {target!r}: matches a legacy record id with ':'")
            already_redacted = con.execute(
                "SELECT 1 FROM redactions WHERE target_type = 'session' AND target_id = ?",
                (sid,),
            ).fetchone()
            if not already_redacted and not session_exists(instance_dir, sid):
                con.rollback()
                raise LedgerError(f"session not found: {sid!r}")
            con.execute(
                "INSERT INTO redactions (target_type, target_id, reason, redacted_by, redacted_at, space) VALUES ('session', ?, ?, ?, ?, ?)",
                (sid, reason_code, agent, now, sess_space),
            )
            payload = {"op": "forget_session", "id": sid, "now": now}
            cid = _unique_change_id(agent, "fgt")
            base_receipt = {"status": "applied", "action": "forgotten", "entity": "session", "id": sid}
            out = _log_write(
                con,
                change_id=cid,
                agent=agent,
                intent=f"Forget session {sid}",
                op="forget_session",
                target_type="session",
                target_id=sid,
                payload=payload,
                receipt=base_receipt,
                now=now,
                space=sess_space,
            )
            con.commit()
        except Exception:
            if con.in_transaction:
                con.rollback()
            raise
        finally:
            con.close()

        try:
            fres = forget_session(instance_dir, sid)
            phys_ok = bool(fres.get("physical_scrub_complete", False))
            out["archive_purged"] = phys_ok
            out["physical_scrub_complete"] = phys_ok
            if not phys_ok:
                warning = (
                    "session logically deleted and hidden from reads, but physical archive compaction "
                    f"is pending: {fres.get('physical_scrub_detail', 'concurrent reader active')}"
                )
                out["purge_warning"] = warning
                out["physical_scrub_warning"] = warning
                stored_receipt = {
                    **base_receipt,
                    "archive_purged": False,
                    "physical_scrub_complete": False,
                    "purge_warning": warning,
                    "physical_scrub_warning": warning,
                }
                rcon = connect_rw(instance_dir)
                try:
                    rcon.execute("BEGIN IMMEDIATE")
                    rcon.execute(
                        "UPDATE write_log SET receipt_json = ? WHERE change_id = ?",
                        (json.dumps(stored_receipt, sort_keys=True), cid),
                    )
                    rcon.commit()
                finally:
                    rcon.close()
        except sqlite3.OperationalError as exc:
            warning = (
                "session tombstoned in ledger; reads hidden and sessions_query blocked until "
                f"sessions.sqlite3 purge completes ({exc})"
            )
            out["archive_purged"] = False
            out["physical_scrub_complete"] = False
            out["purge_warning"] = warning
            stored_receipt = {
                **base_receipt,
                "archive_purged": False,
                "physical_scrub_complete": False,
                "purge_warning": warning,
            }
            rcon = connect_rw(instance_dir)
            try:
                rcon.execute("BEGIN IMMEDIATE")
                rcon.execute(
                    "UPDATE write_log SET receipt_json = ? WHERE change_id = ?",
                    (json.dumps(stored_receipt, sort_keys=True), cid),
                )
                rcon.commit()
            finally:
                rcon.close()
        return out

    now = utc_now()
    con = connect_rw(instance_dir)
    try:
        con.execute("BEGIN IMMEDIATE")
        scope_bound: Space | None = None
        if space is not None or project is not None or cfg.scope in ("personal", "work"):
            scope_bound = resolve_space(con, cfg, project_id=project or "general", explicit_space=space)
        fact = _resolve_fact_row(con, cfg, target, space=space, project=project)
        rec = con.execute("SELECT * FROM records WHERE id = ?", (target,)).fetchone()
        if rec is not None and scope_bound is not None and str(rec["space"]) != scope_bound:
            raise LedgerError(
                f"ERR_SCOPE_MISMATCH: record {target!r} belongs to space {rec['space']!r}, not {scope_bound!r}"
            )
        if fact is not None and rec is not None:
            raise LedgerError(f"ambiguous target {target!r}: matches both a fact key and a record id")

        if fact is not None:
            fspace = str(fact["space"])
            version = _redact_fact_in_tx(con, fact, reason_code=reason_code, actor=agent, now=now)
            scrub_gen = mark_pending_physical_scrub_in_tx(con, "pending fact physical scrub")
            con.execute("INSERT INTO search_fts(search_fts) VALUES('rebuild')")
            con.execute("INSERT INTO search_fts(search_fts) VALUES('optimize')")
            payload = {"op": "forget_fact", "space": fspace, "key": target, "version": version}
            cid = _unique_change_id(agent, "fgt")
            receipt = {"status": "applied", "action": "forgotten", "entity": "fact", "space": fspace, "id": target, "version": version}
            out = _log_write(
                con,
                change_id=cid,
                agent=agent,
                intent="Forget fact",
                op="forget_fact",
                target_type="fact",
                target_id=target,
                payload=payload,
                receipt=receipt,
                now=now,
                space=fspace,
            )
            con.commit()
            out = _finish_ledger_forget_scrub(con, change_id=cid, base_receipt=receipt, out=out, expected_gen=scrub_gen)
            _refresh_overview(instance_dir)
            return out

        if rec is not None:
            rspace = str(rec["space"])
            version = _redact_record_in_tx(con, rec, reason_code=reason_code, actor=agent, now=now)
            scrub_gen = mark_pending_physical_scrub_in_tx(con, "pending record physical scrub")
            con.execute("INSERT INTO search_fts(search_fts) VALUES('rebuild')")
            con.execute("INSERT INTO search_fts(search_fts) VALUES('optimize')")
            payload = {"op": "forget_record", "space": rspace, "id": target, "version": version}
            cid = _unique_change_id(agent, "fgt")
            receipt = {
                "status": "applied",
                "action": "forgotten",
                "entity": "record",
                "space": rspace,
                "kind": rec["kind"],
                "id": target,
                "version": version,
            }
            out = _log_write(
                con,
                change_id=cid,
                agent=agent,
                intent="Forget record",
                op="forget_record",
                target_type="record",
                target_id=target,
                payload=payload,
                receipt=receipt,
                now=now,
                space=rspace,
            )
            con.commit()
            out = _finish_ledger_forget_scrub(con, change_id=cid, base_receipt=receipt, out=out, expected_gen=scrub_gen)
            _refresh_overview(instance_dir)
            return out

        raise LedgerError(f"no fact, record, or session found with id/key {target!r}")
    except Exception:
        if con.in_transaction:
            con.rollback()
        raise
    finally:
        con.close()


def forget_scoped(
    instance_dir: str | Path,
    *,
    target_id: str | None = None,
    topic: str | None = None,
    space: str | None = None,
    forget_all_in_space: bool = False,
    reason: str = "user_forget",
    actor: str = "human",
    timestamp: str | None = None,
) -> dict:
    """Scoped tombstone-first hard erasure by exact ID/key, bounded-token topic, or explicit full space."""
    from brill_brain import reconcile as rec_mod

    cfg = load_config(instance_dir)
    if not cfg.allow_agent_writes:
        raise LedgerError("writes are disabled in brain.toml (allow_agent_writes = false)")

    # Reject blank supplied selectors strictly (P0 safety invariant)
    if target_id is not None and not str(target_id).strip():
        raise LedgerError("target_id cannot be blank when supplied")
    if topic is not None and not str(topic).strip():
        raise LedgerError("topic cannot be blank when supplied")
    if target_id is None and topic is None and not forget_all_in_space:
        raise LedgerError("provide target_id, topic, or explicit forget_all_in_space=True")

    clean_tid = str(target_id).strip() if target_id is not None else None
    clean_topic = str(topic).strip() if topic is not None else None
    reason_code = sanitize_reason_code(reason, "user_forget")
    try:
        now = normalize_iso_utc(timestamp) or utc_now()
    except TruthValidationError as exc:
        raise LedgerError(str(exc)) from exc

    con = connect_rw(instance_dir)
    try:
        con.execute("BEGIN IMMEDIATE")
        eff_space: Space | None = None
        if space is not None:
            eff_space = resolve_space(con, cfg, project_id="general", explicit_space=space)
        elif cfg.scope in ("personal", "work"):
            eff_space = cfg.scope  # type: ignore[assignment]
        else:
            raise LedgerError("ERR_SCOPE_REQUIRED: specify an explicit space ('personal', 'work', or 'general') for forget_scoped")

        # Load ALL non-forgotten records, facts, and active fact_overrides in the target space
        rec_rows = con.execute(
            "SELECT * FROM records WHERE space = ? AND status != 'forgotten'",
            (eff_space,),
        ).fetchall()
        fact_rows = con.execute(
            "SELECT * FROM facts WHERE space = ? AND status != 'forgotten'",
            (eff_space,),
        ).fetchall()
        ov_rows = con.execute(
            "SELECT * FROM fact_overrides WHERE space = ? AND status != 'forgotten'",
            (eff_space,),
        ).fetchall()

        rec_by_id = {str(r["id"]): r for r in rec_rows}
        fact_by_key = {str(f["key"]): f for f in fact_rows}
        ov_by_id = {str(o["id"]): o for o in ov_rows}
        ov_by_key: dict[str, list[sqlite3.Row]] = {}
        for o in ov_rows:
            ov_by_key.setdefault(str(o["fact_key"]), []).append(o)

        selected_rec_ids: set[str] = set()
        selected_fact_keys: set[str] = set()
        selected_ov_ids: set[str] = set()

        if forget_all_in_space and clean_tid is None and clean_topic is None:
            selected_rec_ids = set(rec_by_id.keys())
            selected_fact_keys = set(fact_by_key.keys())
            selected_ov_ids = set(ov_by_id.keys())
        else:
            rec_cand_ids = set(rec_by_id.keys())
            fact_cand_keys = set(fact_by_key.keys())
            ov_cand_ids = set(ov_by_id.keys())
            if clean_tid is not None:
                rec_cand_ids &= {rid for rid in rec_cand_ids if rid.lower() == clean_tid.lower()}
                fact_cand_keys &= {fk for fk in fact_cand_keys if fk == clean_tid}
                ov_cand_ids &= {oid for oid in ov_cand_ids if oid.lower() == clean_tid.lower()}
            if clean_topic is not None:
                # Gather full searchable surfaces including next_step, source content, and historical values!
                src_text_map: dict[str, str] = {
                    str(sr["id"]): f"{sr['title']} {sr['content']}".strip()
                    for sr in con.execute("SELECT id, title, content FROM sources WHERE redacted_at IS NULL").fetchall()
                }
                rec_extras: dict[str, list[str]] = {}
                for rid in rec_cand_ids:
                    rrow = rec_by_id[rid]
                    ex_list: list[str] = []
                    if rrow["next_step"]:
                        ex_list.append(str(rrow["next_step"]))
                    stxt = src_text_map.get(str(rrow["source_id"]), "")
                    if stxt:
                        ex_list.append(stxt)
                    for hr in con.execute(
                        "SELECT old_title, old_body, source_id FROM record_history WHERE record_id = ?",
                        (rid,),
                    ).fetchall():
                        ex_list.extend([str(hr["old_title"] or ""), str(hr["old_body"] or "")])
                        hstxt = src_text_map.get(str(hr["source_id"]), "")
                        if hstxt:
                            ex_list.append(hstxt)
                    rec_extras[rid] = [x for x in ex_list if x]

                matched_recs = rec_mod.match_records_for_topic_forget(
                    [row_to_truth_record(rec_by_id[rid]) for rid in rec_cand_ids],
                    clean_topic,
                    extra_texts_by_id=rec_extras,
                )
                rec_cand_ids = {r.id for r in matched_recs}

                fact_payloads: list[dict] = []
                for fk in fact_cand_keys:
                    fd = dict(fact_by_key[fk])
                    f_extras: list[str] = []
                    fstxt = src_text_map.get(str(fd.get("source_id") or ""), "")
                    if fstxt:
                        f_extras.append(fstxt)
                    for hr in con.execute(
                        "SELECT old_value, new_value, source_id FROM fact_history WHERE space = ? AND fact_key = ?",
                        (eff_space, fk),
                    ).fetchall():
                        f_extras.extend([str(hr["old_value"] or ""), str(hr["new_value"] or "")])
                        hstxt = src_text_map.get(str(hr["source_id"]), "")
                        if hstxt:
                            f_extras.append(hstxt)
                    fd["extra_texts"] = [x for x in f_extras if x]
                    fact_payloads.append(fd)
                matched_facts = rec_mod.match_facts_for_topic_forget(fact_payloads, clean_topic)
                fact_cand_keys = {str(f["key"]) for f in matched_facts}

                ov_payloads: list[dict] = []
                for oid in ov_cand_ids:
                    orow = ov_by_id[oid]
                    ov_stxt = src_text_map.get(str(orow["source_id"]), "")
                    ov_payloads.append(
                        {
                            "id": str(orow["id"]),
                            "override_id": str(orow["id"]),
                            "is_override": True,
                            "key": str(orow["fact_key"]),
                            "space": str(orow["space"]),
                            "status": str(orow["status"]),
                            "value": str(orow["value"]),
                            "quote": str(orow["quote"]),
                            "unit": str(orow["unit"]),
                            "extra_texts": [ov_stxt] if ov_stxt else [],
                        }
                    )
                matched_ovs = rec_mod.match_facts_for_topic_forget(ov_payloads, clean_topic)
                ov_cand_ids = {str(o["id"]) for o in matched_ovs}
            selected_rec_ids = rec_cand_ids
            selected_fact_keys = fact_cand_keys
            selected_ov_ids = ov_cand_ids

        # Same-space content-hash fan-out for duplicate records ONLY (never cross-key fact or override
        # collateral deletion, and never fanning out trivial scalars like 'true'/'false'/'1').
        victim_hashes: set[str] = set()
        for rid in selected_rec_ids:
            rbody = str(rec_by_id[rid]["body"] or "")
            if not is_trivial_scalar_value(rbody):
                h = str(rec_by_id[rid]["content_sha256"] or "") or normalize_content_hash(rbody)
                if h:
                    victim_hashes.add(h)
        for fk in selected_fact_keys:
            fval_s = str(fact_by_key[fk]["value"] or "")
            if not is_trivial_scalar_value(fval_s):
                h = str(fact_by_key[fk]["content_sha256"] or "") or normalize_content_hash(fval_s)
                if h:
                    victim_hashes.add(h)
        for oid in selected_ov_ids:
            oval_s = str(ov_by_id[oid]["value"] or "")
            if not is_trivial_scalar_value(oval_s):
                h = normalize_content_hash(oval_s)
                if h:
                    victim_hashes.add(h)

        if victim_hashes:
            for rid, rrow in rec_by_id.items():
                rbody = str(rrow["body"] or "")
                if not is_trivial_scalar_value(rbody):
                    h = str(rrow["content_sha256"] or "") or normalize_content_hash(rbody)
                    if h and h in victim_hashes:
                        selected_rec_ids.add(rid)

        removed_ids: list[str] = []
        for fk in sorted(selected_fact_keys):
            _redact_fact_in_tx(con, fact_by_key[fk], reason_code=reason_code, actor=actor, now=now)
            removed_ids.append(fk)
            # Overrides for redacted base facts are already redacted by _redact_fact_in_tx.
            for o in ov_by_key.get(fk, []):
                selected_ov_ids.discard(str(o["id"]))
        for oid in sorted(selected_ov_ids):
            orow = ov_by_id[oid]
            fkey = str(orow["fact_key"])
            oval_s = str(orow["value"] or "")
            chash = "" if is_trivial_scalar_value(oval_s) else normalize_content_hash(oval_s)
            con.execute(
                "INSERT INTO content_tombstones (space, target_type, target_id, content_sha256, reason_code, actor, forgotten_at) VALUES (?, 'fact', ?, ?, ?, ?, ?)",
                (eff_space, oid, chash, reason_code, actor, now),
            )
            con.execute(
                "UPDATE fact_overrides SET value = ?, unit = '', quote = '', status = 'forgotten', updated_at = ?, updated_by = ? WHERE id = ?",
                (REDACTED_MARKER, now, actor, oid),
            )
            _redact_sources(con, {str(orow["source_id"])}, now)
            # Redact matching override write_log and idempotency_keys receipts transactionally (no plaintext survivors!)
            redacted_ov_json = json.dumps({"status": "redacted", "entity": "fact_override", "space": eff_space, "id": oid})
            con.execute(
                """
                UPDATE write_log
                SET intent = 'redacted', receipt_json = ?
                WHERE space = ? AND op = 'override_fact' AND receipt_json LIKE ?
                """,
                (redacted_ov_json, eff_space, f'%"{oid}"%'),
            )
            con.execute(
                "DELETE FROM idempotency_keys WHERE (actor LIKE ? OR actor NOT LIKE '%:%') AND result_json LIKE ?",
                (f"{eff_space}:%", f'%"{oid}"%'),
            )
            con.execute(
                "INSERT INTO redactions (target_type, target_id, reason, redacted_by, redacted_at, space) VALUES ('fact', ?, ?, ?, ?, ?)",
                (oid, reason_code, actor, now, eff_space),
            )
            # Rebuild base fact FTS5 row cleanly without the forgotten override's text!
            frow = fact_by_key.get(fkey)
            if frow is not None and frow["status"] in ("current", "disputed") and frow["epistemic"] == "settled":
                rem_ovs = con.execute(
                    "SELECT value, quote FROM fact_overrides WHERE space = ? AND fact_key = ? AND status = 'active'",
                    (eff_space, fkey),
                ).fetchall()
                ov_extra = " ".join(f"{r['value']} {r['quote']}" for r in rem_ovs).strip()
                _upsert_fts(
                    con,
                    entity="fact",
                    ref_id=fkey,
                    space=eff_space,
                    project_id=str(frow["project_id"]),
                    kind="fact",
                    title=f"{fkey} {fkey.replace('.', ' ').replace('_', ' ')}",
                    body=f"{frow['value']} {frow['unit']} {frow['quote']} {ov_extra}".strip(),
                )
            removed_ids.append(oid)
        for rid in sorted(selected_rec_ids):
            _redact_record_in_tx(con, rec_by_id[rid], reason_code=reason_code, actor=actor, now=now)
            removed_ids.append(rid)

        # On explicit full-space wipe, also redact displaced/migrated sources & stale receipts owned by this space!
        if forget_all_in_space and clean_tid is None and clean_topic is None:
            orphan_src_ids: set[str] = {
                str(r[0])
                for r in con.execute(
                    "SELECT ref_id FROM search_fts WHERE entity = 'source' AND space = ?",
                    (eff_space,),
                ).fetchall()
                if r[0]
            }
            for wrow in con.execute("SELECT receipt_json FROM write_log WHERE space = ?", (eff_space,)).fetchall():
                try:
                    robj = json.loads(str(wrow[0] or "{}"))
                    sid_w = str(robj.get("source_id") or "")
                    if sid_w:
                        orphan_src_ids.add(sid_w)
                except (ValueError, TypeError):
                    pass
            if orphan_src_ids:
                live_orphans = {
                    str(r[0])
                    for r in con.execute(
                        f"SELECT id FROM sources WHERE redacted_at IS NULL AND id IN ({','.join('?' for _ in orphan_src_ids)})",
                        sorted(orphan_src_ids),
                    ).fetchall()
                }
                if live_orphans:
                    _redact_sources(con, live_orphans, now)
                    removed_ids.extend(sorted(live_orphans))
            redacted_sp_json = json.dumps({"status": "redacted", "space": eff_space})
            con.execute(
                "UPDATE write_log SET intent = 'redacted', receipt_json = ? WHERE space = ? AND op != 'forget_scoped'",
                (redacted_sp_json, eff_space),
            )
            con.execute("DELETE FROM idempotency_keys WHERE actor LIKE ?", (f"{eff_space}:%",))

        if not removed_ids:
            con.rollback()
            _retry_pending_ledger_scrub(con)
            pending_detail = has_pending_physical_scrub(con)
            res_empty: dict = {
                "status": "no_match",
                "space": eff_space,
                "removed_ids": [],
                "physical_scrub_complete": (pending_detail is None),
            }
            if pending_detail is not None:
                res_empty["physical_scrub_warning"] = f"physical compaction still pending: {pending_detail}"
            return res_empty

        scrub_gen = mark_pending_physical_scrub_in_tx(con, "pending scoped forget physical scrub")
        con.execute("INSERT INTO search_fts(search_fts) VALUES('rebuild')")
        con.execute("INSERT INTO search_fts(search_fts) VALUES('optimize')")

        cid = _unique_change_id(actor, "fgt")
        receipt = {
            "status": "applied",
            "action": "forgotten",
            "space": eff_space,
            "removed_ids": removed_ids,
            "reason_code": reason_code,
        }
        out = _log_write(
            con,
            change_id=cid,
            agent=actor,
            intent="Scoped forget",
            op="forget_scoped",
            target_type="record",
            target_id=removed_ids[0],
            payload={"op": "forget_scoped", "space": eff_space, "count": len(removed_ids), "reason_code": reason_code},
            receipt=receipt,
            now=now,
            space=eff_space,
        )
        con.commit()
        out = _finish_ledger_forget_scrub(con, change_id=cid, base_receipt=receipt, out=out, expected_gen=scrub_gen)
        _refresh_overview(instance_dir)
        return out
    except Exception:
        if con.in_transaction:
            con.rollback()
        raise
    finally:
        con.close()


def checkpoint(
    instance_dir: str | Path,
    *,
    project: str,
    summary: str,
    next_step: str,
    space: str | None = None,
    title: str | None = None,
    where: str = "",
    action_id: str | None = None,
    action_status: str | None = None,
    agent: str = "assistant",
) -> dict:
    """Atomically record project state and optionally update one validated action in the same project and space."""
    cfg = load_config(instance_dir)
    if not cfg.allow_agent_writes:
        raise LedgerError("writes are disabled in brain.toml (allow_agent_writes = false)")
    pid = sanitize_name(project)
    summ = summary.strip()
    nxt = next_step.strip()
    if not summ or not nxt:
        raise LedgerError("summary and next_step are required")
    for candidate_text in (summ, nxt, title, where):
        if contains_secret(candidate_text):
            raise LedgerError("ERR_SECRET_REJECTED: secret material is not permitted in checkpoints")
    if action_status is not None:
        _validate_writable_status(action_status)

    body_parts = [f"Where it stands:\n{summ}", f"Next step:\n{nxt}"]
    if where.strip():
        body_parts.append(f"Where the work is:\n{where.strip()}")
    body = "\n\n".join(body_parts)
    rec_id = f"rec-cp-{pid}"
    cp_title = _one_line(title or f"Where {pid} stands")
    now = utc_now()

    con = connect_rw(instance_dir)
    try:
        con.execute("BEGIN IMMEDIATE")
        eff_space = resolve_space(con, cfg, project_id=pid, explicit_space=space)
        _ensure_project(con, pid, space=eff_space, now=now)

        act_row = None
        if action_id:
            aid = action_id.strip()
            act_row = con.execute("SELECT * FROM records WHERE id = ?", (aid,)).fetchone()
            if act_row is None:
                raise LedgerError(f"action not found: {aid!r}")
            if act_row["kind"] != "action":
                raise LedgerError(f"{aid!r} is a {act_row['kind']}, not an action")
            if act_row["status"] == "forgotten":
                raise LedgerError(f"action {aid!r} was forgotten")
            if str(act_row["space"]) != eff_space:
                raise LedgerError(
                    f"ERR_SCOPE_MISMATCH: action {aid!r} belongs to space {act_row['space']!r}, not {eff_space!r}"
                )
            if act_row["project_id"] != pid:
                raise LedgerError(
                    f"action {aid!r} belongs to project {act_row['project_id']!r}, not {pid!r}"
                )

        existing = con.execute("SELECT * FROM records WHERE id = ?", (rec_id,)).fetchone()
        if existing is not None and str(existing["space"]) != eff_space:
            raise LedgerError(
                f"ERR_SCOPE_MISMATCH: checkpoint {rec_id!r} belongs to space {existing['space']!r}, not {eff_space!r}"
            )
        if existing is not None and (existing["kind"] != "checkpoint" or existing["project_id"] != pid):
            raise LedgerError(
                f"checkpoint id {rec_id!r} collides with existing {existing['kind']} record in project {existing['project_id']!r}"
            )
        cp_unchanged = (
            existing is not None
            and existing["status"] == "active"
            and existing["title"] == cp_title
            and existing["body"] == body
            and existing["next_step"] == nxt
            and act_row is None
        )
        if cp_unchanged:
            last = con.execute(
                "SELECT seq, change_id FROM write_log WHERE target_type = 'record' AND target_id = ? ORDER BY seq DESC LIMIT 1",
                (rec_id,),
            ).fetchone()
            con.rollback()
            return {
                "status": "applied",
                "action": "unchanged",
                "entity": "record",
                "kind": "checkpoint",
                "space": eff_space,
                "id": rec_id,
                "title": existing["title"],
                "project_id": pid,
                "source_id": existing["source_id"],
                "version": int(existing["version"]),
                "seq": int(last["seq"]) if last else 0,
                "change_id": last["change_id"] if last else "",
                "idempotent_replay": True,
            }

        src_id = _unique_source_id()
        _insert_source(
            con,
            source_id=src_id,
            kind="agent",
            author=agent,
            title=cp_title,
            content=body,
            location=where.strip(),
            project_id=pid,
            space=eff_space,
            now=now,
            source_type="tool_verified",
        )
        if existing is None:
            cp_ver = 1
            con.execute(
                """
                INSERT INTO records (
                    id, kind, title, body, status, confidence, project_id, source_id,
                    next_step, due_date, owner, version, created_at, updated_at, updated_by,
                    space, epistemic, source_type, applicability, harness, observed_at, content_sha256
                ) VALUES (?, 'checkpoint', ?, ?, 'active', 'agent_observed', ?, ?, ?, '', ?, 1, ?, ?, ?, ?, 'settled', 'tool_verified', 'project', ?, ?, ?)
                """,
                (rec_id, cp_title, body, pid, src_id, nxt, agent, now, now, agent, eff_space, agent, now, normalize_content_hash(body)),
            )
            cp_action = "created"
        else:
            cp_ver = int(existing["version"]) + 1
            con.execute(
                """
                INSERT INTO record_history (record_id, version, old_title, old_body, reason, source_id, changed_by, changed_at, space)
                VALUES (?, ?, ?, ?, 'checkpoint update', ?, ?, ?, ?)
                """,
                (rec_id, cp_ver, existing["title"], existing["body"], existing["source_id"], agent, now, eff_space),
            )
            con.execute(
                """
                UPDATE records
                SET title = ?, body = ?, status = 'active', confidence = 'agent_observed', source_id = ?, next_step = ?,
                    version = ?, updated_at = ?, updated_by = ?, space = ?, content_sha256 = ?
                WHERE id = ?
                """,
                (cp_title, body, src_id, nxt, cp_ver, now, agent, eff_space, normalize_content_hash(body), rec_id),
            )
            cp_action = "updated"

        _upsert_fts(con, entity="record", ref_id=rec_id, space=eff_space, project_id=pid, kind="checkpoint", title=cp_title, body=body)

        updated_action = None
        if act_row is not None:
            act_ver = int(act_row["version"]) + 1
            new_st = action_status or act_row["status"]
            act_src_id = _unique_source_id()
            _insert_source(
                con,
                source_id=act_src_id,
                kind="agent",
                author=agent,
                title=f"Action update for {act_row['id']}",
                content=f"{summ}\nNext step: {nxt}",
                location=where.strip(),
                project_id=pid,
                space=eff_space,
                now=now,
                source_type="tool_verified",
            )
            con.execute(
                """
                INSERT INTO record_history (record_id, version, old_title, old_body, reason, source_id, changed_by, changed_at, space)
                VALUES (?, ?, ?, ?, 'updated via checkpoint', ?, ?, ?, ?)
                """,
                (act_row["id"], act_ver, act_row["title"], act_row["body"], act_row["source_id"], agent, now, eff_space),
            )
            con.execute(
                """
                UPDATE records
                SET body = ?, status = ?, confidence = 'agent_observed', next_step = ?, source_id = ?, version = ?,
                    updated_at = ?, updated_by = ?, content_sha256 = ?
                WHERE id = ?
                """,
                (summ, new_st, nxt, act_src_id, act_ver, now, agent, normalize_content_hash(summ), act_row["id"]),
            )
            _upsert_fts(
                con,
                entity="record",
                ref_id=act_row["id"],
                space=eff_space,
                project_id=pid,
                kind="action",
                title=act_row["title"],
                body=f"{summ} {nxt}".strip(),
            )
            updated_action = {
                "id": act_row["id"],
                "record_status": new_st,
                "next_step": nxt,
                "version": act_ver,
            }

        receipt = {
            "status": "applied",
            "action": cp_action,
            "entity": "record",
            "kind": "checkpoint",
            "space": eff_space,
            "id": rec_id,
            "title": cp_title,
            "project_id": pid,
            "source_id": src_id,
            "version": cp_ver,
        }
        if updated_action is not None:
            receipt["updated_action"] = updated_action

        out = _log_write(
            con,
            change_id=_unique_change_id(agent, "cp"),
            agent=agent,
            intent=f"Checkpoint project {pid}",
            op="checkpoint",
            target_type="record",
            target_id=rec_id,
            payload={"op": "checkpoint", "space": eff_space, "project": pid, "version": cp_ver, "action_id": action_id or ""},
            receipt=receipt,
            now=now,
            space=eff_space,
        )
        con.commit()
        _retry_pending_ledger_scrub(con)
        _refresh_overview(instance_dir)
        return out
    except Exception:
        if con.in_transaction:
            con.rollback()
        raise
    finally:
        con.close()
