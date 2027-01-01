"""The truth side: vendored brill-brain, read and written in-process.

One brain is one folder (brain.toml, brain.sqlite3, ROUTER.md, OVERVIEW.md, and
sessions.sqlite3 beside it). All reads and writes go through the vendored
brill-brain engine with two-stage verifiable-silence recall, native conflict
detection, temporary overrides, standing safety rules, and durable physical
forgetting.

Upgrading from 0.2.0: a plugin-managed brain built by the old agent-si engine
(detected by a `claims` table without `write_log`) is backed up to `.v02.bak`
files and migrated cleanly into brill-brain v2 on open. External brains pointed
at via `brain_dir` are never auto-mutated.
"""
from __future__ import annotations

import hashlib
import json
import logging
import re
import shutil
import sqlite3
import tempfile
import threading
import tomllib
from dataclasses import dataclass
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

logger = logging.getLogger(__name__)

from . import _vendor  # noqa: F401  (vendor/ on sys.path)
from . import remember as evidence
from brill_brain import config as bb_config
from brill_brain import doctor as bb_doctor
from brill_brain import human_md as bb_human_md
from brill_brain import ledger as bb_ledger
from brill_brain import preview as bb_preview
from brill_brain import search as bb_search
from brill_brain import store as bb_store
from brill_brain import truth as bb_truth
from brill_brain import wording as bb_wording

AGENT = "hermes"
BRAIN_NAME = "brain"
DEMO_NAME = "demo"
PAGE_CHARS = 3000

_FACT_KEY_RE = evidence.FACT_KEY_RE
_PROJECT_ID_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")
_RECORD_PREFIXES = ("rec-", "act-", "dec-", "chk-", "evt-", "clm-")
_NATIVE_KINDS = frozenset({"fact", "decision", "preference", "constraint", "note", "action", "episode"})
_FACT_VALUE_TAG_PREFIX = "fact_value:"
_GENERIC_ANCHORS = frozenset({"note", "notes", "summary", "update", "rule", "general", "personal", "work", "quick", "important"})


@dataclass(frozen=True)
class Principal:
    display_name: str
    person_id: str


def _parse_local_day(day: str, zone: str, *, end: bool) -> float:
    parsed = date.fromisoformat(day)
    tz = ZoneInfo(zone or "UTC")
    if end:
        dt = datetime(parsed.year, parsed.month, parsed.day, 23, 59, 59, 999999, tzinfo=tz)
    else:
        dt = datetime(parsed.year, parsed.month, parsed.day, 0, 0, 0, tzinfo=tz)
    return dt.timestamp()


def _iso_to_ts(raw: str | None) -> float | None:
    text = str(raw or "").strip()
    if not text:
        return None
    try:
        if len(text) == 10:
            return datetime.fromisoformat(text + "T00:00:00+00:00").timestamp()
        dt = datetime.fromisoformat(text.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.timestamp()
    except ValueError:
        return None


def _local_day(raw: str | None, zone: str) -> str:
    ts = _iso_to_ts(raw)
    if ts is None:
        return ""
    try:
        tz = ZoneInfo(zone or "UTC")
    except Exception:
        tz = timezone.utc
    return datetime.fromtimestamp(ts, tz=tz).strftime("%Y-%m-%d")


def _note_anchor_keys(title: str) -> tuple[str, ...]:
    """Derive a dotted `anchor.leaf` recall key from a note title without creating extra projects."""
    words = [
        w
        for w in bb_wording.words(title)
        if len(w) >= 2
        and w not in bb_wording.FAINT
        and w not in bb_wording.ASKING
        and w not in _GENERIC_ANCHORS
    ]
    if len(words) < 2:
        return ()
    anchor = re.sub(r"[^a-z0-9]+", "_", words[0]).strip("_")
    leaf = "_".join(re.sub(r"[^a-z0-9]+", "_", w).strip("_") for w in words[1:4] if w)
    if not anchor or not leaf:
        return ()
    return (f"{anchor}.{leaf}",)


def _extract_fact_value(row: dict[str, Any]) -> str:
    slot = str(row.get("slot") or "").strip()
    title = str(row.get("title") or "").strip()
    if slot and title.startswith(f"{slot}: "):
        return title[len(slot) + 2 :].strip()
    raw_tags = row.get("tags_json") or row.get("tags") or []
    if isinstance(raw_tags, str):
        try:
            raw_tags = json.loads(raw_tags)
        except ValueError:
            raw_tags = []
    if isinstance(raw_tags, list):
        for tag in raw_tags:
            if isinstance(tag, str) and tag.startswith(_FACT_VALUE_TAG_PREFIX):
                return tag[len(_FACT_VALUE_TAG_PREFIX):]
    body = str(row.get("body") or "").strip()
    return body[: evidence.MAX_VALUE_CHARS]


def _page_text(text: str, offset: int, limit: int = PAGE_CHARS) -> tuple[str, dict[str, Any]]:
    raw = str(text or "")
    total = len(raw)
    start = max(0, min(int(offset), total))
    chunk = raw[start : start + limit]
    next_off = start + len(chunk) if start + len(chunk) < total else None
    return chunk, {"offset": start, "returned": len(chunk), "total": total, "next_offset": next_off}


def _record_kind_and_tags(kind: str, *, standing: bool = False, extra_tags: tuple[str, ...] = ()) -> tuple[str, tuple[str, ...]]:
    tags = list(extra_tags)
    if standing:
        return "constraint", tuple(dict.fromkeys(tags))
    clean = str(kind or "note").strip().casefold()
    if clean in _NATIVE_KINDS:
        return clean, tuple(dict.fromkeys(tags))
    if clean and clean != "note":
        tags.append(f"kind:{clean}")
    return "note", tuple(dict.fromkeys(tags))


def _safe_project_for_space(project: str | None, space: str) -> str:
    """Remap cross-boundary legacy project names ('work' in a personal vault) to 'general'."""
    p = str(project or "").strip().lower() or "general"
    if space == "personal" and p == "work":
        return "general"
    if space == "work" and p == "personal":
        return "general"
    return p


class Brain:
    def __init__(self, instance_dir: Path):
        self.dir = Path(instance_dir)
        self._write_lock = threading.Lock()

    # -- existence, detection, and creation ---------------------------------------------------------

    @property
    def exists(self) -> bool:
        return (self.dir / "brain.toml").is_file() and (self.dir / "brain.sqlite3").is_file()

    def is_legacy_v02(self) -> bool:
        """True when this folder holds a legacy 0.2.0 agent-si SQLite database (claims without write_log)."""
        db = self.dir / "brain.sqlite3"
        if not db.is_file():
            return False
        try:
            con = sqlite3.connect(f"{db.resolve().as_uri()}?mode=ro", uri=True, timeout=5.0)
            try:
                tables = {r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
            finally:
                con.close()
            return "claims" in tables and "write_log" not in tables
        except sqlite3.Error:
            return False

    @classmethod
    def create(
        cls,
        parent: Path,
        name: str,
        *,
        principal: str | None,
        timezone: str = "UTC",
        record_sessions: bool = True,
        scope: str = "personal",
    ) -> tuple["Brain", dict]:
        target = Path(parent) / name
        outcome = bb_store.init_instance(
            target,
            name=name,
            principal=str(principal or "").strip(),
            timezone_name=timezone or "UTC",
            record_sessions=record_sessions,
            scope=scope,
            exist_ok=True,
        )
        bb_human_md.write_overview_md(target)
        return cls(target), outcome

    def migrate_from_v02(self) -> dict[str, Any]:
        """Back up a plugin-managed 0.2.0 agent-si database and migrate its active records and fact claims
        into brill-brain v2. Always saves `.v02.bak` copies before replacing files."""
        with self._write_lock:
            if not self.is_legacy_v02():
                return {"status": "skipped", "reason": "not a legacy v0.2 database"}
            old_db = self.dir / "brain.sqlite3"
            old_toml = self.dir / "brain.toml"
            old_sess = self.dir / "sessions.sqlite3"

            # Read metadata from old brain.toml
            principal_name = ""
            tz_name = "UTC"
            brain_name = self.dir.name or BRAIN_NAME
            record_sessions = True
            try:
                parsed = tomllib.loads(old_toml.read_text(encoding="utf-8"))
                inst = parsed.get("instance") or {}
                if isinstance(inst, dict):
                    brain_name = str(inst.get("name") or brain_name)
                    tz_name = str(inst.get("timezone") or tz_name)
                prin = parsed.get("principal") or {}
                if isinstance(prin, dict):
                    principal_name = str(prin.get("display_name") or prin.get("name") or "")
                sess = parsed.get("sessions") or {}
                if isinstance(sess, dict) and "record" in sess:
                    record_sessions = bool(sess.get("record"))
            except Exception:
                pass

            # Read active rows from old SQLite database
            sources_by_id: dict[str, dict[str, Any]] = {}
            old_records: list[dict[str, Any]] = []
            old_claims_by_key: dict[str, list[dict[str, Any]]] = {}
            con = sqlite3.connect(f"{old_db.resolve().as_uri()}?mode=ro", uri=True, timeout=5.0)
            con.row_factory = sqlite3.Row
            try:
                tables = {r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
                if "sources" in tables:
                    for row in con.execute("SELECT * FROM sources").fetchall():
                        d = dict(row)
                        sources_by_id[str(d.get("id") or "")] = d
                if "records" in tables:
                    cols = {r[1] for r in con.execute("PRAGMA table_info(records)").fetchall()}
                    where = "WHERE status = 'active'" if "status" in cols else ""
                    for row in con.execute(f"SELECT * FROM records {where}").fetchall():
                        old_records.append(dict(row))
                if "claims" in tables:
                    cols = {r[1] for r in con.execute("PRAGMA table_info(claims)").fetchall()}
                    where = "WHERE status = 'active'" if "status" in cols else ""
                    for row in con.execute(f"SELECT * FROM claims {where} ORDER BY rowid ASC").fetchall():
                        d = dict(row)
                        k = str(d.get("key") or "").strip()
                        if k:
                            old_claims_by_key.setdefault(k, []).append(d)
            finally:
                con.close()

            # Build migrated brill-brain v2 in a staging sibling directory first
            stage_parent = Path(tempfile.mkdtemp(prefix=".agent-si-migrate-", dir=str(self.dir.parent)))
            stage_dir = stage_parent / brain_name
            migrated_records = 0
            migrated_claims = 0
            skipped_records: list[dict[str, str]] = []
            skipped_claims: list[dict[str, str]] = []
            used_ids: set[str] = set()

            def _safe_migrated_id(raw_id: str, prefix: str, fallback_seed: str) -> str:
                cand = raw_id.strip()
                if not cand or not re.fullmatch(r"[A-Za-z0-9._:-]{1,120}", cand):
                    cand = f"{prefix}-{evidence.slug(cand or fallback_seed, 48)}-{evidence.digest(cand or fallback_seed, size=8)}"
                base = cand
                n = 2
                while cand.lower() in used_ids:
                    cand = f"{base}-{n}"
                    n += 1
                used_ids.add(cand.lower())
                return cand

            try:
                bb_store.init_instance(
                    stage_dir,
                    name=brain_name,
                    principal=principal_name,
                    timezone_name=tz_name,
                    record_sessions=record_sessions,
                    scope="personal",
                )
                now_iso = bb_store.utc_now()
                for rec in old_records:
                    rid = str(rec.get("id") or "").strip()
                    body = str(rec.get("body") or rec.get("summary") or "").strip()
                    title = str(rec.get("title") or rid or "Migrated note").strip()[:120]
                    if not body:
                        continue
                    safe_rid = _safe_migrated_id(rid, "rec-mig", body)
                    src = sources_by_id.get(str(rec.get("source_id") or ""))
                    src_text = str((src or {}).get("content") or body)
                    obs = str(rec.get("updated_at") or rec.get("created_at") or now_iso)
                    if len(obs) == 10:
                        obs = f"{obs}T00:00:00Z"
                    rkind, rtags = _record_kind_and_tags(str(rec.get("kind") or "note"), extra_tags=("migrated_v02",))
                    ev = bb_truth.MemoryEvent(
                        event_id=safe_rid,
                        timestamp=obs,
                        space="personal",
                        kind=rkind,  # type: ignore[arg-type]
                        project=_safe_project_for_space(rec.get("project_id"), "personal"),
                        title=title,
                        content=body,
                        source_text=src_text,
                        author=principal_name or "user",
                        harness=AGENT,
                        epistemic="settled",
                        source_type="user_direct",
                        tags=rtags,
                    )
                    try:
                        res = bb_ledger.note(stage_dir, ev)
                        act = str(res.get("action") or res.get("status") or "")
                        if act.startswith("reject") or act.startswith("drop"):
                            skipped_records.append({"id": rid or safe_rid, "reason": "; ".join(res.get("warnings") or []) or act})
                        else:
                            migrated_records += 1
                    except Exception as exc:
                        skipped_records.append({"id": rid or safe_rid, "reason": f"{type(exc).__name__}: {exc}"})

                for key, claims in old_claims_by_key.items():
                    if not _FACT_KEY_RE.fullmatch(key):
                        continue
                    seen_vals: dict[str, dict[str, Any]] = {}
                    for clm in claims:
                        val = str(clm.get("value_raw") or clm.get("value") or "").strip()
                        if val and val.casefold() not in seen_vals:
                            seen_vals[val.casefold()] = clm
                    distinct = list(seen_vals.values())
                    base_ts = now_iso
                    for idx, clm in enumerate(distinct):
                        val = str(clm.get("value_raw") or clm.get("value") or "").strip()
                        quote = str(clm.get("quote") or val).strip()
                        src = sources_by_id.get(str(clm.get("source_id") or ""))
                        src_text = str((src or {}).get("content") or quote)
                        as_of = str(clm.get("as_of") or "")
                        if idx == 0 and as_of and len(as_of) == 10:
                            base_ts = f"{as_of}T00:00:00Z"
                        raw_cid = str(clm.get("id") or "")
                        safe_cid = _safe_migrated_id(raw_cid, "rec-mig-clm", f"{key}:{val}")
                        ev = bb_truth.MemoryEvent(
                            event_id=safe_cid,
                            timestamp=base_ts,
                            space="personal",
                            kind="fact",
                            project="general",
                            slot=key,
                            title=f"{key}: {val}",
                            content=f"{val}. {quote}" if quote and val.casefold() not in quote.casefold() else (quote or val),
                            source_text=src_text,
                            author=principal_name or "user",
                            harness=AGENT,
                            epistemic="settled",
                            source_type="user_direct",
                            tags=("migrated_v02",),
                        )
                        try:
                            res = bb_ledger.note(stage_dir, ev)
                            act = str(res.get("action") or res.get("status") or "")
                            if act.startswith("reject") or act.startswith("drop"):
                                skipped_claims.append({"key": key, "id": raw_cid or safe_cid, "reason": "; ".join(res.get("warnings") or []) or act})
                            else:
                                migrated_claims += 1
                        except Exception as exc:
                            skipped_claims.append({"key": key, "id": raw_cid or safe_cid, "reason": f"{type(exc).__name__}: {exc}"})

                bb_human_md.write_overview_md(stage_dir)

                # Back up old files before swapping
                for old_path in (old_db, old_toml, old_sess):
                    if old_path.is_file():
                        bak = old_path.with_name(old_path.name + ".v02.bak")
                        if not bak.exists():
                            shutil.copy2(old_path, bak)
                # Remove stale WAL/SHM from legacy DB and legacy sessions.sqlite3 (will re-sync cleanly)
                for stale in (
                    self.dir / "brain.sqlite3-wal",
                    self.dir / "brain.sqlite3-shm",
                    self.dir / "sessions.sqlite3",
                    self.dir / "sessions.sqlite3-wal",
                    self.dir / "sessions.sqlite3-shm",
                ):
                    stale.unlink(missing_ok=True)
                for item in stage_dir.iterdir():
                    dest = self.dir / item.name
                    if dest.exists():
                        if dest.is_dir():
                            shutil.rmtree(dest)
                        else:
                            dest.unlink()
                    shutil.move(str(item), str(dest))
            finally:
                shutil.rmtree(stage_parent, ignore_errors=True)

            if skipped_records or skipped_claims:
                logger.warning(
                    "agent-si v0.2 migration skipped %d record(s) and %d claim(s); originals preserved in .v02.bak",
                    len(skipped_records),
                    len(skipped_claims),
                )
            return {
                "status": "migrated",
                "records_migrated": migrated_records,
                "claims_migrated": migrated_claims,
                "skipped_records": skipped_records,
                "skipped_claims": skipped_claims,
            }

    def config(self) -> bb_config.BrainConfig:
        return bb_config.load_config(self.dir)

    @property
    def space(self) -> str:
        try:
            sc = self.config().scope
        except Exception:
            return "personal"
        if sc in ("personal", "work"):
            return sc
        return "general"

    def principal(self) -> Principal | None:
        try:
            name = str(self.config().principal or "").strip()
        except Exception:
            return None
        if not name:
            return None
        return Principal(display_name=name, person_id=evidence.person_id(name))

    def timezone(self) -> str:
        try:
            return self.config().timezone or "UTC"
        except Exception:
            return "UTC"

    def sessions_setting(self) -> tuple[bool, dict[str, str]]:
        try:
            sessions = self.config().sessions
        except Exception:
            return True, {}
        return bool(sessions.record), dict(sessions.antigravity_profiles)

    def writable(self) -> tuple[bool, str]:
        try:
            cfg = self.config()
        except Exception as exc:
            return False, f"brain.toml could not be read: {exc}"
        if not cfg.allow_agent_writes:
            return False, "brain.toml sets allow_agent_writes = false; reads work, brain_remember is disabled."
        ok, detail = bb_store.check_writable(self.dir)
        return (True, "") if ok else (False, detail)

    # -- reads --------------------------------------------------------------------------------------

    def recall(
        self,
        query: str,
        *,
        mode: str = "auto_turn",
        max_tokens: int = 400,
        max_items: int | None = 5,
    ) -> dict[str, Any]:
        return bb_search.recall(
            self.dir,
            query,
            mode=mode,  # type: ignore[arg-type]
            scope=self.space,
            max_tokens=max_tokens,
            max_items=max_items,
        )

    def preview(
        self,
        query: str,
        *,
        mode: str = "auto_turn",
        max_tokens: int = 400,
        max_items: int | None = 5,
    ) -> dict[str, Any]:
        return bb_preview.preview_instance(
            self.dir,
            query,
            mode=mode,  # type: ignore[arg-type]
            scope=self.space,
            max_tokens=max_tokens,
            max_items=max_items,
        )

    def _slot_records(self, key: str) -> list[dict[str, Any]]:
        """All active/disputed slot-keyed records for a dotted fact key, joined with source details."""
        con = bb_store.connect_ro(self.dir)
        try:
            rows = con.execute(
                """
                SELECT r.*, s.content AS source_content, s.author AS source_author,
                       s.kind AS source_kind, s.created_at AS source_created_at
                FROM records r
                LEFT JOIN sources s ON s.id = r.source_id
                WHERE r.slot = ? AND r.space = ? AND r.status IN ('active', 'disputed')
                  AND r.epistemic = 'settled'
                ORDER BY r.observed_at ASC, r.rowid ASC
                """,
                (key, self.space),
            ).fetchall()
            return [dict(r) for r in rows]
        finally:
            con.close()

    def _all_slot_records(self, key: str) -> list[dict[str, Any]]:
        """Every slot-keyed record for a dotted fact key across ALL lifecycle states (including superseded/reversed)."""
        con = bb_store.connect_ro(self.dir)
        try:
            rows = con.execute(
                """
                SELECT id, status FROM records
                WHERE slot = ? AND space = ?
                ORDER BY rowid ASC
                """,
                (key, self.space),
            ).fetchall()
            return [dict(r) for r in rows]
        finally:
            con.close()

    def _has_any_fact_row(self, key: str) -> bool:
        """True if `facts` holds a row for `(space, key)` in ANY status (including retracted)."""
        con = bb_store.connect_ro(self.dir)
        try:
            row = con.execute(
                "SELECT 1 FROM facts WHERE space = ? AND key = ? LIMIT 1",
                (self.space, key),
            ).fetchone()
            return row is not None
        finally:
            con.close()

    def _disputed_slots(self) -> dict[str, list[dict[str, Any]]]:
        """Group all currently disputed slot records by slot key."""
        con = bb_store.connect_ro(self.dir)
        try:
            rows = con.execute(
                """
                SELECT r.id, r.slot, r.title, r.body, r.tags_json, r.observed_at, r.source_id,
                       s.author AS source_author, s.created_at AS source_created_at
                FROM records r
                LEFT JOIN sources s ON s.id = r.source_id
                WHERE r.space = ? AND r.status = 'disputed' AND r.epistemic = 'settled'
                ORDER BY COALESCE(r.slot, r.title), r.rowid ASC
                """,
                (self.space,),
            ).fetchall()
        finally:
            con.close()
        grouped: dict[str, list[dict[str, Any]]] = {}
        for r in rows:
            d = dict(r)
            slot = str(d.get("slot") or d.get("title") or d.get("id"))
            grouped.setdefault(slot, []).append(d)
        return grouped

    def _fact_counts(self) -> tuple[int, int]:
        """(current_fact_count, disputed_fact_key_count) across both facts table and slot-keyed fact records."""
        con = bb_store.connect_ro(self.dir)
        try:
            fact_keys = {
                r[0]
                for r in con.execute(
                    "SELECT key FROM facts WHERE space = ? AND status = 'current'",
                    (self.space,),
                ).fetchall()
            }
            active_slots = {
                r[0]
                for r in con.execute(
                    "SELECT DISTINCT slot FROM records WHERE space = ? AND slot IS NOT NULL AND status = 'active' AND epistemic = 'settled'",
                    (self.space,),
                ).fetchall()
                if r[0]
            }
            disputed_slots = {
                r[0]
                for r in con.execute(
                    "SELECT DISTINCT slot FROM records WHERE space = ? AND slot IS NOT NULL AND status = 'disputed' AND epistemic = 'settled'",
                    (self.space,),
                ).fetchall()
                if r[0]
            }
        finally:
            con.close()
        current_keys = (fact_keys | active_slots) - disputed_slots
        return len(current_keys), len(disputed_slots)

    def brief(self) -> str:
        """Compact summary for the system prompt: counts plus any disputed facts that need a person."""
        try:
            b = bb_search.brief(self.dir)
            current_n, disputed_n = self._fact_counts()
            counts = b.get("counts") or {}
            lines = [
                f"Brain: {b.get('name', self.dir.name)} ({self.space} vault, {self.timezone()})",
                f"Facts: {current_n} current, {disputed_n} disputed | Records: {counts.get('records', 0)} active",
            ]
            disputed = self._disputed_slots()
            for slot, items in list(disputed.items())[:8]:
                vals = [_extract_fact_value(it) for it in items]
                lines.append(f"Disputed {slot}: {' vs '.join(vals)}. Ask a person; never pick one.")
            return "\n".join(lines)
        except Exception:
            return ""

    def search(self, query: str, limit: int = 10, *, since: str = "", until: str = "") -> dict[str, Any]:
        """Diagnostic search over the brain's rows with optional local YYYY-MM-DD date filtering."""
        query = re.sub(r"\s+", " ", str(query or "")).strip()[:200]
        limit = max(1, min(int(limit), 25))
        if not query and not (since or until):
            return {"query": "", "hits": [], "warnings": []}

        zone = self.timezone()
        since_ts = _parse_local_day(since, zone, end=False) if since else None
        until_ts = _parse_local_day(until, zone, end=True) if until else None

        if not query:
            # Date-only listing over active/disputed records and facts
            con = bb_store.connect_ro(self.dir)
            try:
                rows = con.execute(
                    """
                    SELECT id, kind, title, body, status, slot, updated_at, source_id
                    FROM records
                    WHERE space = ? AND status IN ('active', 'disputed') AND epistemic = 'settled'
                    ORDER BY updated_at DESC LIMIT 100
                    """,
                    (self.space,),
                ).fetchall()
            finally:
                con.close()
            hits = []
            for r in rows:
                ts = _iso_to_ts(r["updated_at"])
                if since_ts is not None and (ts is None or ts < since_ts):
                    continue
                if until_ts is not None and (ts is None or ts > until_ts):
                    continue
                hits.append({
                    "entity": "fact" if r["slot"] else "record",
                    "id": r["slot"] or r["id"],
                    "record_id": r["id"],
                    "kind": r["kind"],
                    "title": r["title"],
                    "status": r["status"],
                    "date": _local_day(r["updated_at"], zone),
                    "snippet": str(r["body"] or "")[:200],
                    "source_id": r["source_id"],
                })
                if len(hits) >= limit:
                    break
            return {"query": "", "hits": hits, "warnings": []}

        raw = bb_search.search(
            self.dir,
            query,
            entities=["fact", "record"],
            space=self.space,
            limit=max(limit * 3, 25),
        )
        out_hits: list[dict[str, Any]] = []
        seen: set[str] = set()
        for hit in raw.get("hits") or []:
            updated = hit.get("updated_at") or hit.get("created_at") or ""
            ts = _iso_to_ts(updated)
            if since_ts is not None and (ts is None or ts < since_ts):
                continue
            if until_ts is not None and (ts is None or ts > until_ts):
                continue
            ent = str(hit.get("entity") or "record")
            hid = str(hit.get("id") or "")
            # Collapse disputed slot pairs cleanly or keep individual record IDs
            dedup_key = f"{ent}:{hid}"
            if dedup_key in seen:
                continue
            seen.add(dedup_key)
            out_hits.append({
                "entity": ent,
                "id": hid,
                "kind": hit.get("kind") or ent,
                "title": hit.get("title") or hid,
                "status": hit.get("status") or ("current" if ent == "fact" else "active"),
                "date": _local_day(updated, zone),
                "snippet": str(hit.get("snippet") or "")[:240],
                "source_id": hit.get("source_id") or "",
            })
            if len(out_hits) >= limit:
                break
        return {"query": query, "hits": out_hits, "warnings": []}

    def _format_fact_get(self, key: str) -> dict[str, Any]:
        """Unified fact lookup across brill-brain facts table and slot-keyed records."""
        zone = self.timezone()
        slot_rows = self._slot_records(key)
        table_res = bb_search.fact_get(self.dir, key, space=self.space, detail=True)
        table_facts = list(table_res.get("facts") or [])

        if not slot_rows and not table_facts:
            return {"error": f"no fact {key!r} in this brain", "code": "unknown_key"}

        values: list[dict[str, Any]] = []
        for f in table_facts:
            values.append({
                "value": f.get("value"),
                "raw": f.get("value"),
                "status": "override" if f.get("is_override") else "current",
                "quote": f.get("quote") or "",
                "source": {
                    "id": f.get("source_id"),
                    "author": f.get("source_author") or "",
                    "kind": "user_note" if f.get("source_kind") == "user" else (f.get("source_kind") or "user_note"),
                    "date": _local_day(f.get("updated_at"), zone),
                    "content": f.get("source_content") or f.get("quote") or "",
                },
            })
        for r in slot_rows:
            val = _extract_fact_value(r)
            author = str(r.get("source_author") or r.get("updated_by") or "")
            values.append({
                "id": r.get("id"),
                "value": val,
                "raw": val,
                "status": r.get("status") or "active",
                "quote": r.get("body") or "",
                "expires_at": r.get("expires_at"),
                "source": {
                    "id": r.get("source_id"),
                    "author": author,
                    "author_person_id": evidence.person_id(author) if author else None,
                    "kind": "user_note" if r.get("source_kind") in (None, "", "user") else r.get("source_kind"),
                    "date": _local_day(r.get("source_created_at") or r.get("observed_at"), zone),
                    "content": r.get("source_content") or r.get("body") or "",
                },
            })

        any_disputed = any(v.get("status") == "disputed" for v in values) or len({str(v.get("value") or "").casefold() for v in values}) > 1
        primary = values[-1]
        status = "disputed" if any_disputed else ("override" if primary.get("status") == "override" else "current")
        fact_entry = {
            "key": key,
            "space": self.space,
            "status": status,
            "value": primary.get("value") if not any_disputed else None,
            "source": primary.get("source"),
            "claims": {"values": values},
        }
        if any_disputed:
            fact_entry["note"] = "Sources disagree on this fact. Tell the user both values and ask which is right."
        return {"entity": "fact", "key": key, "facts": [fact_entry]}

    def get(self, ident: str, offset: int = 0) -> dict[str, Any]:
        ident = str(ident or "").strip()
        if not ident:
            return {"error": "id is required"}

        if _FACT_KEY_RE.fullmatch(ident):
            return self._format_fact_get(ident)

        if ident.startswith("src-"):
            res = bb_search.get_item(self.dir, "source", ident, space=self.space)
            if not res.get("found"):
                return {"error": f"no source {ident!r} in this brain", "code": "not_found"}
            item = dict(res["item"])
            chunk, page_meta = _page_text(item.get("content") or "", offset)
            item["content"] = chunk
            author = str(item.get("author") or "")
            item["author_person_id"] = evidence.person_id(author) if author else None
            if item.get("kind") == "user":
                item["kind"] = "user_note"
            return {"entity": "source", "id": ident, "row": item, "pages": {"content": page_meta}}

        if ident.startswith(_RECORD_PREFIXES):
            res = bb_search.get_item(self.dir, "record", ident, space=self.space)
            if not res.get("found"):
                return {"error": f"no record {ident!r} in this brain", "code": "not_found"}
            item = dict(res["item"])
            chunk, page_meta = _page_text(item.get("body") or "", offset)
            item["body"] = chunk
            source_obj: dict[str, Any] | None = None
            sid = item.get("source_id")
            if sid:
                sres = bb_search.get_item(self.dir, "source", sid, space=self.space)
                if sres.get("found") and isinstance(sres.get("item"), dict):
                    srow = dict(sres["item"])
                    author = str(srow.get("author") or "")
                    source_obj = {
                        "id": srow.get("id"),
                        "kind": "user_note" if srow.get("kind") in (None, "", "user") else srow.get("kind"),
                        "author": author,
                        "author_person_id": evidence.person_id(author) if author else None,
                        "date": _local_day(srow.get("created_at"), self.timezone()),
                        "content": srow.get("content") or "",
                    }
            out: dict[str, Any] = {
                "entity": "record",
                "id": ident,
                "row": item,
                "pages": {"body": page_meta},
            }
            if source_obj is not None:
                out["source"] = source_obj
            return out

        if _PROJECT_ID_RE.fullmatch(ident):
            res = bb_search.get_item(self.dir, "project", ident, space=self.space)
            if res.get("found"):
                return {"entity": "project", "id": ident, "row": dict(res["item"])}

        return {
            "error": (
                f"{ident!r} is not a brain id. Ids start with rec-, src-, act-, dec-, or a session id like "
                "hermes:<id>, a fact key is dotted (vendor.compliance.instance), and a project id is lower-case."
            )
        }

    def counts(self) -> dict[str, int]:
        try:
            b = bb_search.brief(self.dir)
            c = b.get("counts") or {}
            cur_f, disp_f = self._fact_counts()
            return {
                "facts": cur_f,
                "disputed": disp_f,
                "records": int(c.get("records", 0)),
                "projects": int(c.get("projects", 0)),
            }
        except Exception:
            return {}

    def problems(self) -> list[str]:
        if self.is_legacy_v02():
            return ["legacy agent-si v0.2 database (needs migration to brill-brain v2)"]
        try:
            integrity = bb_store.verify_integrity(self.dir)
            issues: list[str] = []
            if not integrity.get("ok"):
                issues.append(f"SQLite integrity check failed: {integrity.get('integrity')}")
            if integrity.get("pending_physical_scrub"):
                issues.append(f"pending physical scrub: {integrity['pending_physical_scrub']}")
            doc = bb_doctor.run_doctor(self.dir, smoke=False)
            for chk in doc.get("checks") or []:
                if chk.get("status") == "fail":
                    issues.append(f"{chk.get('name')}: {chk.get('detail')}")
            return issues
        except Exception as exc:
            return [f"{type(exc).__name__}: {exc}"]

    # -- writes -------------------------------------------------------------------------------------

    def remember_note(
        self,
        *,
        record_id: str,
        title: str,
        fact: str,
        quote: str,
        message: str,
        kind: str = "note",
        standing: bool = False,
        triggers: tuple[str, ...] = (),
        expires_at: str | None = None,
        author: str | None = None,
        session_id: str = "",
        today: date | None = None,
    ) -> dict[str, Any]:
        """Store a verified note (or standing safety rule) citing the user's verbatim message."""
        body = fact.strip()
        if evidence.normalise(quote) not in evidence.normalise(body):
            body = f'{body} The user\'s words: "{quote.strip()}"'
        rkind, rtags = _record_kind_and_tags(kind, standing=standing)
        if standing and not triggers:
            return {
                "status": "refused",
                "step": "record",
                "error": "ERR_STANDING_TRIGGERS_REQUIRED: standing safety rules require at least one explicit trigger phrase",
            }
        exp_iso = evidence.normalize_expires_at(expires_at)
        now_iso = bb_store.utc_now()
        ev = bb_truth.MemoryEvent(
            event_id=record_id,
            timestamp=now_iso,
            space=self.space,  # type: ignore[arg-type]
            kind=rkind,  # type: ignore[arg-type]
            project="general",
            title=title[: evidence.MAX_TITLE_CHARS],
            content=body,
            source_text=message,
            author=author or "The user",
            harness=AGENT,
            epistemic="settled",
            source_type="user_direct",
            applicability="global" if standing else "project",
            standing=bool(standing),
            triggers=triggers if standing else (),
            keys=() if standing else _note_anchor_keys(title),
            expires_at=exp_iso,
            tags=rtags,
            idempotency_key=f"hermes:{record_id}",
        )
        with self._write_lock:
            res = bb_ledger.note(self.dir, ev)
            bb_human_md.write_overview_md(self.dir)
        action = str(res.get("action") or res.get("status") or "")
        if action.startswith("reject"):
            warnings = res.get("warnings") or []
            return {
                "status": "refused",
                "step": "record",
                "error": "; ".join(warnings) or action,
            }
        return {
            "status": "remembered",
            "record_id": res.get("id") or record_id,
            "source_id": res.get("source_id") or "",
            "title": title,
            "kind": rkind,
            "standing": bool(standing),
            "expires_at": exp_iso,
            "idempotent": bool(res.get("idempotent_replay") or action == "dedup"),
            "note": (
                "Kept as a standing safety rule that auto-loads whenever its triggers match."
                if standing
                else "Kept as a sourced note that cites the user's message; brain_get shows both. "
                "For a tracked fact, pass key and value."
            ),
        }

    def remember_fact(
        self,
        *,
        key: str,
        value: str,
        fact: str,
        quote: str,
        message: str,
        title: str = "",
        correct: bool = False,
        expires_at: str | None = None,
        author: str | None = None,
        session_id: str = "",
        today: date | None = None,
    ) -> dict[str, Any]:
        """Store a tracked fact on a dotted key.

        - Default (`correct=False`): if a different value already exists for `key`,
          both values are preserved as a native `brill-brain` dispute (suppressed in
          `auto_turn`, both shown in `explicit_recall` and `brain_get`).
        - Explicit correction (`correct=True`): supersedes the old value cleanly.
        - Temporary override (`expires_at` set): overrides the base value until expiry,
          then automatically reverts.
        """
        exp_iso = evidence.normalize_expires_at(expires_at)
        cid = evidence.claim_id(session_id, key, value, quote)
        now_iso = bb_store.utc_now()
        body = fact.strip()
        if evidence.normalise(value) not in evidence.normalise(body):
            body = f"{value}. {body}"
        if evidence.normalise(quote) not in evidence.normalise(body):
            body = f'{body} The user\'s words: "{quote.strip()}"'
        fact_title = f"{key}: {value}"
        val_tag = f"{_FACT_VALUE_TAG_PREFIX}{value}"

        with self._write_lock:
            existing_slots = self._slot_records(key)
            existing_table = list(bb_search.fact_get(self.dir, key, space=self.space, detail=True).get("facts") or [])

            # 1) Temporary override on a facts-table entry or slot-keyed entry
            if exp_iso:
                if existing_table and not existing_slots:
                    res = bb_ledger.override_fact(
                        self.dir,
                        key,
                        value,
                        expires_at=exp_iso,
                        space=self.space,
                        reason=fact[:200],
                        confirmed=True,
                        source_text=message,
                        author=author or "The user",
                        agent=AGENT,
                    )
                    bb_human_md.write_overview_md(self.dir)
                    return {
                        "status": "remembered",
                        "fact_key": key,
                        "value": value,
                        "claim_id": cid,
                        "source_id": res.get("source_id") or "",
                        "fact_status": "override",
                        "expires_at": exp_iso,
                        "note": f"Temporary override stored for {key} until {exp_iso}; the base value restores automatically on expiry.",
                    }
                base = next((r for r in existing_slots if r.get("status") == "active" and not r.get("expires_at")), None)
                ev = bb_truth.MemoryEvent(
                    event_id=cid,
                    timestamp=now_iso,
                    space=self.space,  # type: ignore[arg-type]
                    kind="fact",
                    project="general",
                    slot=key,
                    title=fact_title,
                    content=body,
                    source_text=message,
                    author=author or "The user",
                    harness=AGENT,
                    epistemic="settled",
                    source_type="user_direct",
                    overrides=base["id"] if base is not None else None,
                    expires_at=exp_iso,
                    tags=(val_tag,),
                    idempotency_key=f"hermes:{cid}",
                )
                res = bb_ledger.note(self.dir, ev)
                bb_human_md.write_overview_md(self.dir)
                action = str(res.get("action") or res.get("status") or "")
                if action.startswith("reject"):
                    return {"status": "refused", "step": "claim", "error": "; ".join(res.get("warnings") or []) or action}
                return {
                    "status": "remembered",
                    "fact_key": key,
                    "value": value,
                    "claim_id": res.get("id") or cid,
                    "source_id": res.get("source_id") or "",
                    "fact_status": "override" if base is not None else "current",
                    "expires_at": exp_iso,
                    "note": f"Temporary override stored for {key} until {exp_iso}; the base value restores automatically on expiry.",
                }

            # 2) Explicit correction (`correct=True`)
            if correct:
                if existing_table and not existing_slots:
                    res = bb_ledger.correct(
                        self.dir,
                        key,
                        value,
                        space=self.space,
                        reason=fact[:200],
                        confirmed=True,
                        source_text=message,
                        author=author or "The user",
                        agent=AGENT,
                    )
                    bb_human_md.write_overview_md(self.dir)
                    return {
                        "status": "remembered",
                        "fact_key": key,
                        "value": value,
                        "claim_id": cid,
                        "source_id": res.get("source_id") or "",
                        "fact_status": "current",
                        "note": f"{key} updated to {value}. Prior value preserved in history.",
                    }
                # If a legacy facts row also existed alongside slots, retract it cleanly (never swallow errors!)
                if existing_table:
                    bb_ledger.retract(
                        self.dir,
                        key,
                        space=self.space,
                        reason="superseded_by_correction",
                        actor=AGENT,
                    )
                ev = bb_truth.MemoryEvent(
                    event_id=cid,
                    timestamp=now_iso,
                    space=self.space,  # type: ignore[arg-type]
                    kind="correction" if existing_slots else "fact",
                    project="general",
                    slot=key,
                    title=fact_title,
                    content=body,
                    source_text=message,
                    author=author or "The user",
                    harness=AGENT,
                    epistemic="settled",
                    source_type="user_direct",
                    tags=(val_tag,),
                    idempotency_key=f"hermes:{cid}",
                )
                res = bb_ledger.note(self.dir, ev)
                bb_human_md.write_overview_md(self.dir)
                action = str(res.get("action") or res.get("status") or "")
                if action.startswith("reject"):
                    return {"status": "refused", "step": "claim", "error": "; ".join(res.get("warnings") or []) or action}
                return {
                    "status": "remembered",
                    "fact_key": key,
                    "value": value,
                    "claim_id": res.get("id") or cid,
                    "source_id": res.get("source_id") or "",
                    "fact_status": "current",
                    "note": f"{key} updated to {value}. Prior value superseded.",
                }

            # 3) Default anti-hallucination mode (`correct=False`): dispute on conflict, never silent overwrite
            for row in existing_slots:
                if _extract_fact_value(row).casefold() == value.casefold():
                    after = self._format_fact_get(key)
                    item = (after.get("facts") or [{}])[0]
                    vals = ((item.get("claims") or {}).get("values") or [])
                    out: dict[str, Any] = {
                        "status": "remembered",
                        "fact_key": key,
                        "value": value,
                        "claim_id": row["id"],
                        "source_id": row.get("source_id") or "",
                        "fact_status": item.get("status") or "current",
                        "idempotent": True,
                    }
                    if out["fact_status"] == "disputed":
                        out["values"] = [
                            {"value": v.get("value"), "source": (v.get("source") or {}).get("id"), "date": (v.get("source") or {}).get("date")}
                            for v in vals
                        ]
                        out["note"] = (
                            f"{key} has sources that disagree. The brain keeps every claim and marks the fact "
                            "disputed; tell the user and ask which is right instead of picking one."
                        )
                    else:
                        out["note"] = "The claim cites the user's message. brain_get on the key shows the value with its source and date."
                    return out

            # If an external brill-brain `facts` row exists (with or without stray slots), reconcile cleanly
            if existing_table:
                cur_val = str(existing_table[0].get("value") or "")
                if not existing_slots and cur_val.casefold() == value.casefold():
                    return {
                        "status": "remembered",
                        "fact_key": key,
                        "value": value,
                        "claim_id": cid,
                        "source_id": existing_table[0].get("source_id") or "",
                        "fact_status": "current",
                        "idempotent": True,
                        "note": "The claim cites the user's message. brain_get on the key shows the value with its source and date.",
                    }
                # Carry the facts-table claim into a slot record BEFORE retracting the facts-table row so
                # a rejected note() never leaves the original fact silently deleted!
                orig = existing_table[0]
                orig_ts = str(orig.get("updated_at") or now_iso)
                orig_cid = f"rec-fact-{evidence.digest(key, cur_val, str(orig.get('source_id') or ''), size=12)}"
                has_orig = any(_extract_fact_value(r).casefold() == cur_val.casefold() for r in existing_slots)
                if not has_orig:
                    orig_ev = bb_truth.MemoryEvent(
                        event_id=orig_cid,
                        timestamp=orig_ts,
                        space=self.space,  # type: ignore[arg-type]
                        kind="fact",
                        project=_safe_project_for_space(orig.get("project_id"), self.space),
                        slot=key,
                        title=f"{key}: {cur_val}",
                        content=str(orig.get("quote") or cur_val),
                        source_text=str(orig.get("source_content") or orig.get("quote") or cur_val),
                        author=str(orig.get("source_author") or "The user"),
                        harness=AGENT,
                        epistemic="settled",
                        source_type="user_direct",
                        tags=(f"{_FACT_VALUE_TAG_PREFIX}{cur_val}",),
                        idempotency_key=f"hermes:{orig_cid}",
                    )
                    mig_res = bb_ledger.note(self.dir, orig_ev)
                    mig_act = str(mig_res.get("action") or mig_res.get("status") or "")
                    if not mig_res.get("stored") and mig_act != "dedup":
                        return {
                            "status": "refused",
                            "step": "fact",
                            "error": "; ".join(mig_res.get("warnings") or []) or mig_act or "failed to migrate existing fact",
                        }
                bb_ledger.retract(
                    self.dir,
                    key,
                    space=self.space,
                    reason="moved_to_disputed_slot",
                    actor=AGENT,
                )
                existing_slots = self._slot_records(key)

            # Match primary observed_at when a different value already exists on `key` -> native brill-brain dispute!
            event_ts = str(existing_slots[0]["observed_at"]) if existing_slots else now_iso
            ev = bb_truth.MemoryEvent(
                event_id=cid,
                timestamp=event_ts,
                space=self.space,  # type: ignore[arg-type]
                kind="fact",
                project="general",
                slot=key,
                title=fact_title,
                content=body,
                source_text=message,
                author=author or "The user",
                harness=AGENT,
                epistemic="settled",
                source_type="user_direct",
                tags=(val_tag,),
                idempotency_key=f"hermes:{cid}",
            )
            res = bb_ledger.note(self.dir, ev)
            bb_human_md.write_overview_md(self.dir)

        action = str(res.get("action") or res.get("status") or "")
        if action.startswith("reject"):
            return {"status": "refused", "step": "claim", "error": "; ".join(res.get("warnings") or []) or action}

        after = self._format_fact_get(key)
        item = (after.get("facts") or [{}])[0]
        fact_status = item.get("status") or "current"
        values = ((item.get("claims") or {}).get("values") or []) if isinstance(item, dict) else []
        out = {
            "status": "remembered",
            "fact_key": key,
            "value": value,
            "claim_id": res.get("id") or cid,
            "source_id": res.get("source_id") or "",
            "fact_status": fact_status,
        }
        if fact_status == "disputed" or len(values) > 1:
            out["values"] = [
                {
                    "value": v.get("value"),
                    "source": (v.get("source") or {}).get("id"),
                    "date": (v.get("source") or {}).get("date"),
                }
                for v in values
            ]
            out["note"] = (
                f"{key} now has sources that disagree. The brain keeps every claim and marks the fact "
                "disputed; tell the user and ask which is right instead of picking one."
            )
        else:
            out["note"] = "The claim cites the user's message. brain_get on the key shows the value with its source and date."
        return out

    def forget(self, target: str) -> dict[str, Any]:
        """Durably forget a record ID, dotted fact key, or past session ID with physical scrub."""
        clean = str(target or "").strip()
        if not clean:
            return {"error": "target is required"}
        with self._write_lock:
            # Dotted fact key: forget facts-table row (in ANY status, including retracted) AND every
            # slot record across ALL lifecycle states (active, disputed, superseded, reversed, inbox).
            if _FACT_KEY_RE.fullmatch(clean):
                slot_rows = self._all_slot_records(clean)
                has_fact = self._has_any_fact_row(clean)
                if not slot_rows and not has_fact:
                    return {"error": f"no fact {clean!r} found in this brain"}
                forgotten_ids: list[str] = []
                phys_ok = True
                if has_fact:
                    res = bb_ledger.forget(self.dir, clean, space=self.space, reason="user_forget", agent=AGENT)
                    forgotten_ids.append(clean)
                    phys_ok = phys_ok and bool(res.get("physical_scrub_complete", True))
                for row in slot_rows:
                    res = bb_ledger.forget(self.dir, row["id"], space=self.space, reason="user_forget", agent=AGENT)
                    forgotten_ids.append(row["id"])
                    phys_ok = phys_ok and bool(res.get("physical_scrub_complete", True))
                bb_human_md.write_overview_md(self.dir)
                return {
                    "status": "forgotten",
                    "target": clean,
                    "forgotten_ids": forgotten_ids,
                    "physical_scrub_complete": phys_ok,
                }

            try:
                cfg_scope = self.config().scope
                sp = self.space if cfg_scope in ("personal", "work") else None
                res = bb_ledger.forget(self.dir, clean, space=sp, reason="user_forget", agent=AGENT)
            except Exception as exc:
                return {"error": str(exc)}
            bb_human_md.write_overview_md(self.dir)
            return {
                "status": "forgotten",
                "target": res.get("id") or clean,
                "entity": res.get("entity") or "record",
                "physical_scrub_complete": bool(res.get("physical_scrub_complete", True)),
                **(
                    {"physical_scrub_warning": res["physical_scrub_warning"]}
                    if res.get("physical_scrub_warning")
                    else {}
                ),
            }


# -- Synthetic Example Co demo (zero external files, zero real data) --------------------------------


def build_demo(parent: Path, demo_dir: Path | None = None, extras_dir: Path | None = None) -> tuple[Brain, list[dict]]:
    """Build the synthetic Example Co demo brain from scratch.

    Every name, host, date, and value is invented. Includes:
    - A disputed fact (`vendor.compliance.instance`: eu vs us)
    - A standing safety rule (auto-fires on external email/spreadsheet triggers)
    - A sourced email note (Robin's 2 September renewal quote)
    - A preference (concise UTC bullet summaries)
    """
    parent = Path(parent)
    target = parent / DEMO_NAME
    if target.exists():
        shutil.rmtree(target)
    parent.mkdir(parents=True, exist_ok=True)
    brain, init_res = Brain.create(parent, DEMO_NAME, principal="Alex Example", timezone="UTC", scope="personal")
    receipts: list[dict] = [{"status": "applied", "step": "init", "path": init_res.get("instance_dir")}]

    r1 = brain.remember_fact(
        key="vendor.compliance.instance",
        value="eu",
        fact="Example Co compliance workspace is hosted on the EU regional instance.",
        quote="Example Co compliance workspace runs on the EU regional instance",
        message="Setup note from Alex: Example Co compliance workspace runs on the EU regional instance.",
        author="Alex Example",
        session_id="demo-setup-1",
    )
    receipts.append({**r1, "status": "applied" if r1.get("status") == "remembered" else "failed"})

    r2 = brain.remember_fact(
        key="vendor.compliance.instance",
        value="us",
        fact="Robin stated the Example Co compliance workspace is hosted on the US regional instance.",
        quote="our Example Co compliance workspace is actually on the US regional instance",
        message="Email from Robin (2 September): FYI our Example Co compliance workspace is actually on the US regional instance.",
        author="Robin Example",
        session_id="demo-mail-2",
    )
    receipts.append({**r2, "status": "applied" if r2.get("status") == "remembered" else "failed"})

    r3 = brain.remember_note(
        record_id="rec-demo-robin-renewal-20260902",
        title="Robin renewal quote email (2 September)",
        fact="Robin sent the annual renewal quote of $18,400 on 2 September and is waiting for Alex to reply before Friday.",
        quote="sending over the annual renewal quote of $18,400 and waiting on your reply",
        message="Email from Robin on 2 September: Hi Alex, sending over the annual renewal quote of $18,400 and waiting on your reply before Friday.",
        kind="note",
        author="Robin Example",
        session_id="demo-mail-2",
    )
    receipts.append({**r3, "status": "applied" if r3.get("status") == "remembered" else "failed"})

    r4 = brain.remember_note(
        record_id="rec-demo-standing-finance-rule",
        title="Never send customer billing spreadsheets externally",
        fact="Never email customer billing spreadsheets outside Example Co without finance sign-off.",
        quote="Never email customer billing spreadsheets outside Example Co without finance sign-off",
        message="Standing rule from Alex: Never email customer billing spreadsheets outside Example Co without finance sign-off.",
        kind="constraint",
        standing=True,
        triggers=("email", "spreadsheet", "billing", "customer"),
        author="Alex Example",
        session_id="demo-setup-1",
    )
    receipts.append({**r4, "status": "applied" if r4.get("status") == "remembered" else "failed"})

    r5 = brain.remember_note(
        record_id="rec-demo-alex-summary-pref",
        title="Summary format preference",
        fact="Alex prefers short bullet summaries with UTC timestamps.",
        quote="Keep summaries to short bullets with UTC timestamps",
        message="Keep summaries to short bullets with UTC timestamps please.",
        kind="preference",
        author="Alex Example",
        session_id="demo-setup-1",
    )
    receipts.append({**r5, "status": "applied" if r5.get("status") == "remembered" else "failed"})

    return brain, receipts
