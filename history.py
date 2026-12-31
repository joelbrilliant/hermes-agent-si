"""The history side: vendored brill-brain's five-harness session archive.

One SQLite file (`sessions.sqlite3`) beside the brain holds what was said in past
Hermes, Claude Code, Codex, Grok, and Antigravity sessions on this machine, word
for word, with secret scrubbing and durable ledger-synced tombstones.

Reads respect local YYYY-MM-DD day filters, live-session exclusion, `#n` message
jumping, 3,000-character pagination, and strict all-terms matching for silent
per-turn prefetch.
"""
from __future__ import annotations

import re
import sqlite3
import threading
from dataclasses import dataclass, replace
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Mapping
from zoneinfo import ZoneInfo

from . import _vendor  # noqa: F401  (vendor/ on sys.path)
from brill_brain import ledger as bb_ledger
from brill_brain import wording as bb_wording
from brill_brain.config import load_config
from brill_brain.sessions import adapters as bb_adapters
from brill_brain.sessions import store as bb_sstore

SESSIONS_BESIDE = 3
SESSIONS_ALONE = 5
LEAD_EXCERPTS = 1
MAX_EXCERPTS = 3
LEAD_CHARS = 160
EXCERPT_CHARS = 280
TITLE_CHARS = 80
PAGE_CHARS = 3000
PERIOD_NOTE = "No session in those dates had the words; these are that period's sessions, newest first."

_HARNESSES = frozenset({"hermes", "claude", "codex", "grok", "antigravity"})
_PLACE_RE = re.compile(r"^(hermes|claude|codex|grok|antigravity):([^#\s]+)(?:#(\d+))?$")


@dataclass(frozen=True)
class SyncSummary:
    sessions: dict[str, int]
    sessions_indexed: int
    messages_indexed: int
    skipped_secrets: int


def roots_for(
    hermes_home: Path,
    *,
    profiles: Mapping[str, str] | None = None,
    claude: Path | None = None,
    codex: Path | None = None,
    grok: Path | None = None,
    antigravity: Path | None = None,
) -> bb_adapters.SessionRoots:
    """Session roots bound to the exact Hermes home this provider was started for."""
    roots = bb_adapters.SessionRoots.default(antigravity_profiles=profiles or {})
    return replace(
        roots,
        hermes_db=Path(hermes_home) / "state.db",
        claude_root=claude if claude is not None else roots.claude_root,
        codex_root=codex if codex is not None else roots.codex_root,
        grok_root=grok if grok is not None else roots.grok_root,
        antigravity_root=antigravity if antigravity is not None else roots.antigravity_root,
    )


def record_path(brain_dir: Path) -> Path:
    return bb_sstore.sessions_db_path(brain_dir)


def parse_place(ident: str) -> tuple[str, str, int | None] | None:
    m = _PLACE_RE.fullmatch(str(ident or "").strip())
    if not m:
        return None
    harness, sid, msg_str = m.group(1), m.group(2), m.group(3)
    at = int(msg_str) if msg_str is not None else None
    if at is not None and at < 1:
        return None
    return harness, sid, at


def day_bounds(since: str | None, until: str | None, zone: str) -> tuple[float | None, float | None]:
    """Inclusive local YYYY-MM-DD bounds converted to [start_ts, after_ts) UTC epochs."""
    tz = ZoneInfo(zone or "UTC")
    first: float | None = None
    after: float | None = None
    if since:
        d = date.fromisoformat(since)
        first = datetime(d.year, d.month, d.day, 0, 0, 0, tzinfo=tz).timestamp()
    if until:
        d = date.fromisoformat(until)
        # Exclusive upper bound: start of the next local day
        next_day = date.fromordinal(d.toordinal() + 1)
        after = datetime(next_day.year, next_day.month, next_day.day, 0, 0, 0, tzinfo=tz).timestamp()
    if first is not None and after is not None and first >= after:
        raise ValueError("since must not be after until")
    return first, after


def valid_days(since: str = "", until: str = "") -> bool:
    try:
        day_bounds(since or None, until or None, "UTC")
    except ValueError:
        return False
    return True


def _clock(ts: float | None, zone: str) -> str:
    if not ts or ts <= 0:
        return ""
    try:
        tz = ZoneInfo(zone or "UTC")
    except Exception:
        tz = timezone.utc
    return datetime.fromtimestamp(float(ts), tz=tz).strftime("%Y-%m-%d %H:%M")


def _local_day(ts: float | None, zone: str) -> str | None:
    if not ts or ts <= 0:
        return None
    try:
        tz = ZoneInfo(zone or "UTC")
    except Exception:
        tz = timezone.utc
    return datetime.fromtimestamp(float(ts), tz=tz).strftime("%Y-%m-%d")


def _clip(text: str, limit: int) -> str:
    clean = re.sub(r"\s+", " ", str(text or "")).strip()
    if len(clean) <= limit:
        return clean
    return clean[: max(1, limit - 1)].rstrip() + "…"


class History:
    def __init__(self, brain_dir: Path, roots: bb_adapters.SessionRoots, *, zone: str = "UTC", enabled: bool = True):
        self.brain_dir = Path(brain_dir)
        self.db = record_path(self.brain_dir)
        self.roots = roots
        self.zone = zone or "UTC"
        self.enabled = enabled
        self._lock = threading.Lock()

    @staticmethod
    def is_session(ident: str) -> bool:
        return parse_place(ident) is not None

    def refresh(self, *, wait: bool = True) -> SyncSummary | None:
        if not self.enabled or not self._lock.acquire(blocking=wait):
            return None
        try:
            self.brain_dir.mkdir(parents=True, exist_ok=True)
            res = bb_sstore.sync_sessions(self.brain_dir, roots=self.roots, force=True)
            totals = res.get("totals") or {}
            by_h = dict(totals.get("by_harness") or {})
            return SyncSummary(
                sessions=by_h,
                sessions_indexed=int(res.get("sessions_indexed") or 0),
                messages_indexed=int(res.get("messages_indexed") or 0),
                skipped_secrets=int(res.get("skipped_secrets") or 0),
            )
        finally:
            self._lock.release()

    def find(
        self,
        query: str,
        *,
        limit: int,
        deep: bool,
        since: str = "",
        until: str = "",
        asking: tuple[str, str] | None = None,
        all_terms_first: bool = False,
        require_all: bool = False,
    ) -> tuple[list[dict[str, Any]], str]:
        """Search past sessions with date filtering, live-session exclusion, and durable tombstones."""
        first, after = day_bounds(since or None, until or None, self.zone)
        if not self.enabled or not self.db.is_file():
            return [], ""
        limit = max(1, min(int(limit), 25))
        max_excerpts = MAX_EXCERPTS if deep else LEAD_EXCERPTS
        excerpt_chars = EXCERPT_CHARS if deep else LEAD_CHARS
        asking_ref = f"{asking[0]}:{asking[1]}" if asking and asking[0] and asking[1] else ""

        try:
            suppressed = bb_sstore._ledger_forgotten_sessions(self.brain_dir)
        except Exception:
            return [], "The session record couldn't verify tombstones; past sessions are left out."

        groups = bb_wording.query_groups(query, max_groups=6)
        if not groups:
            raw_terms = [w for w in bb_wording.words(query) if len(w) >= 2][:6]
            groups = [((w,), ()) for w in raw_terms]

        # Strict prefetch mode requires at least 2 distinctive non-stopword groups and ALL of them in one message
        if require_all and len(groups) < 2:
            return [], ""

        con = bb_sstore._connect_ro(self.brain_dir)
        if con is None:
            return [], ""

        try:
            def _expr(req_all: bool, *, literal_only: bool = False) -> str:
                clauses = []
                for lit, syns in groups:
                    pool = lit if literal_only else (*lit, *syns)
                    terms = [f'"{t.replace(chr(34), "")}"' for t in pool if t]
                    if terms:
                        clauses.append("(" + " OR ".join(terms) + ")" if len(terms) > 1 else terms[0])
                return (" AND " if req_all else " OR ").join(clauses)

            grouped: dict[str, dict[str, Any]] = {}
            note = ""

            if groups:
                passes: list[tuple[bool, bool]] = [(True, True), (True, False)]
                if not require_all and len(groups) > 1:
                    passes.append((False, False))
                fetch_cap = max(limit * 10, 40)

                for req_all, lit_only in passes:
                    # If all_terms_first is set and we already got hits from an AND pass, stop before OR!
                    if all_terms_first and not req_all and grouped:
                        break
                    expr = _expr(req_all, literal_only=lit_only)
                    if not expr:
                        continue
                    sql = [
                        """
                        SELECT m.session_fk, m.seq, m.role, m.content AS raw_content,
                               m.timestamp AS msg_ts,
                               bm25(messages_fts) AS rank,
                               s.title, s.harness, s.updated_at
                        FROM messages_fts mf
                        JOIN messages m ON m.session_fk = mf.session_fk AND m.seq = mf.seq
                        JOIN sessions s ON s.id = mf.session_fk
                        WHERE messages_fts MATCH ?
                        """
                    ]
                    params: list[Any] = [expr]
                    if asking_ref:
                        sql.append("AND s.id != ?")
                        params.append(asking_ref)
                    if first is not None:
                        sql.append("AND COALESCE(NULLIF(m.timestamp, 0), s.updated_at) >= ?")
                        params.append(first)
                    if after is not None:
                        sql.append("AND COALESCE(NULLIF(m.timestamp, 0), s.updated_at) < ?")
                        params.append(after)
                    sql.append("ORDER BY rank LIMIT ?")
                    params.append(fetch_cap)
                    try:
                        rows = con.execute("\n".join(sql), params).fetchall()
                    except sqlite3.OperationalError:
                        rows = []
                    for r in rows:
                        sid = str(r["session_fk"])
                        if sid in suppressed:
                            continue
                        raw_text = str(r["raw_content"] or "")
                        combined = f"{r['title'] or ''} {raw_text}"
                        lit_hits = sum(1 for lit, _syns in groups if bb_sstore._match_terms_in(combined, lit))
                        syn_hits = sum(
                            1
                            for lit, syns in groups
                            if not bb_sstore._match_terms_in(combined, lit) and bb_sstore._match_terms_in(combined, syns)
                        )
                        matched_groups = lit_hits + syn_hits
                        if require_all and matched_groups < len(groups):
                            continue
                        bm25_pos = max(0.0, -float(r["rank"]))
                        updated_ts = float(r["updated_at"] or 0.0)
                        score_key = (
                            1 if matched_groups >= len(groups) else 0,
                            matched_groups,
                            lit_hits,
                            bm25_pos,
                            updated_ts,
                        )
                        seq = int(r["seq"])
                        excerpt_obj: dict[str, Any] = {
                            "n": seq,
                            "role": str(r["role"]),
                            "text": _clip(raw_text, excerpt_chars),
                        }
                        at = _clock(r["msg_ts"], self.zone)
                        if at:
                            excerpt_obj["at"] = at

                        entry = grouped.get(sid)
                        msg_rank = (1 if matched_groups >= len(groups) else 0, matched_groups, lit_hits, -seq)
                        if entry is None:
                            entry = {
                                "id": f"{sid}#{seq}",
                                "title": _clip(r["title"] or sid, TITLE_CHARS),
                                "date": _local_day(updated_ts, self.zone),
                                "excerpts": [excerpt_obj],
                                "_score_key": score_key,
                                "_best_msg_rank": msg_rank,
                                "_seen_seq": {seq},
                            }
                            grouped[sid] = entry
                        else:
                            if score_key > entry["_score_key"]:
                                entry["_score_key"] = score_key
                            if msg_rank > entry["_best_msg_rank"]:
                                entry["_best_msg_rank"] = msg_rank
                                entry["id"] = f"{sid}#{seq}"
                            if seq not in entry["_seen_seq"] and len(entry["excerpts"]) < max_excerpts:
                                entry["_seen_seq"].add(seq)
                                entry["excerpts"].append(excerpt_obj)

            # Period listing fallback when dates were given and no words matched (or query was omitted)
            if not grouped and (since or until):
                sql = ["SELECT id, title, updated_at FROM sessions WHERE 1=1"]
                params = []
                if asking_ref:
                    sql.append("AND id != ?")
                    params.append(asking_ref)
                if first is not None:
                    sql.append("AND updated_at >= ?")
                    params.append(first)
                if after is not None:
                    sql.append("AND updated_at < ?")
                    params.append(after)
                sql.append("ORDER BY updated_at DESC LIMIT ?")
                params.append(limit + len(suppressed) + 4)
                sess_rows = con.execute("\n".join(sql), params).fetchall()
                results: list[dict[str, Any]] = []
                for sr in sess_rows:
                    sid = str(sr["id"])
                    if sid in suppressed:
                        continue
                    first_msg = con.execute(
                        "SELECT seq, role, content, timestamp FROM messages WHERE session_fk = ? ORDER BY seq ASC LIMIT 1",
                        (sid,),
                    ).fetchone()
                    excerpts = []
                    place = sid
                    if first_msg is not None:
                        seq = int(first_msg["seq"])
                        place = f"{sid}#{seq}"
                        ex: dict[str, Any] = {
                            "n": seq,
                            "role": str(first_msg["role"]),
                            "text": _clip(first_msg["content"], excerpt_chars),
                        }
                        at = _clock(first_msg["timestamp"], self.zone)
                        if at:
                            ex["at"] = at
                        excerpts.append(ex)
                    results.append({
                        "id": place,
                        "title": _clip(sr["title"] or sid, TITLE_CHARS),
                        "date": _local_day(float(sr["updated_at"] or 0.0), self.zone),
                        "excerpts": excerpts,
                    })
                    if len(results) >= limit:
                        break
                if results and groups:
                    note = PERIOD_NOTE
                return results, note

            ranked = sorted(grouped.values(), key=lambda e: e["_score_key"], reverse=True)[:limit]
            return [{k: v for k, v in e.items() if not k.startswith("_")} for e in ranked], note
        except (sqlite3.Error, OSError):
            return [], "The session record couldn't be read; past sessions are left out of this answer."
        finally:
            con.close()

    def read(self, ident: str, offset: int = 0) -> dict[str, Any]:
        """Read one 3,000-char page of a past session, optionally jumping straight to `#n`."""
        place = parse_place(ident)
        if place is None:
            return {"error": f"{ident!r} is not a session id; one reads like hermes:<session id> or hermes:<session id>#12"}
        harness, session_id, at = place
        ref = f"{harness}:{session_id}"
        try:
            if ref in bb_sstore._ledger_forgotten_sessions(self.brain_dir):
                return {"error": f"no session {ref} in the record"}
        except Exception as exc:
            return {"error": f"the session record could not verify tombstones: {type(exc).__name__}"}

        con = bb_sstore._connect_ro(self.brain_dir)
        if con is None:
            return {"error": f"no session {ref} in the record"}
        try:
            sess = con.execute("SELECT * FROM sessions WHERE id = ?", (ref,)).fetchone()
            if sess is None:
                return {"error": f"no session {ref} in the record"}
            msgs = con.execute(
                "SELECT seq, role, content, timestamp FROM messages WHERE session_fk = ? ORDER BY seq ASC",
                (ref,),
            ).fetchall()
        except (sqlite3.Error, OSError) as exc:
            return {"error": f"the session could not be read: {type(exc).__name__}"}
        finally:
            con.close()

        total_msgs = len(msgs)
        if at is not None and (at < 1 or at > total_msgs):
            return {
                "error": f"{ref} has no message {at}; it holds {total_msgs}. Open {ref} from its start, "
                "or use a number a search showed."
            }

        blocks: list[str] = []
        at_offset = 0
        running = 0
        for m in msgs:
            seq = int(m["seq"])
            if at is not None and seq == at:
                at_offset = running
            clk = _clock(m["timestamp"], self.zone)
            header = f"[{seq}] {m['role']} {clk}".rstrip()
            block = f"{header}\n{m['content']}"
            blocks.append(block)
            running += len(block) + 2

        full_text = "\n\n".join(blocks)
        start = max(0, int(offset)) if offset else at_offset
        total_chars = len(full_text)
        start = min(start, total_chars)
        chunk = full_text[start : start + PAGE_CHARS]
        next_off = start + len(chunk) if start + len(chunk) < total_chars else None

        row = {
            "id": ref,
            "tool": str(sess["harness"]),
            "title": _clip(sess["title"] or ref, TITLE_CHARS),
            "cwd": str(sess["cwd"] or ""),
            "started_at": _clock(sess["started_at"], self.zone),
            "updated_at": _clock(sess["updated_at"], self.zone),
            "messages": total_msgs,
            "content": chunk,
        }
        pages = {
            "content": {
                "offset": start,
                "returned": len(chunk),
                "total": total_chars,
                "next_offset": next_off,
            }
        }
        return {"entity": "session", "id": ref, "row": row, "pages": pages, "truncated": False}

    def forget(self, ident: str) -> dict[str, Any]:
        """Durably forget one past session (ledger tombstone + physical FTS5/VACUUM scrub)."""
        place = parse_place(ident)
        if place is None:
            return {"error": f"{ident!r} is not a session id; one reads like hermes:<session id>"}
        harness, session_id, _ = place
        ref = f"{harness}:{session_id}"
        if not self.db.is_file():
            return {"error": "there is no record of past sessions here yet"}
        # Count messages before removal for the status reply
        msg_count = 0
        con = bb_sstore._connect_ro(self.brain_dir)
        if con is not None:
            try:
                row = con.execute("SELECT message_count FROM sessions WHERE id = ?", (ref,)).fetchone()
                if row is not None:
                    msg_count = int(row["message_count"] or 0)
            finally:
                con.close()
        with self._lock:
            try:
                cfg = load_config(self.brain_dir)
                sp = cfg.scope if cfg.scope in ("personal", "work") else None
                res = bb_ledger.forget(self.brain_dir, ref, space=sp, reason="user_forget", agent="hermes")
            except Exception as exc:
                return {"error": str(exc)}
        return {
            "status": "forgotten",
            "session": ref,
            "messages_removed": msg_count,
            "physical_scrub_complete": bool(res.get("physical_scrub_complete", True)),
        }

    def status(self) -> dict[str, Any]:
        try:
            st = bb_sstore.sessions_status(self.brain_dir)
            return {
                "exists": self.db.is_file(),
                "sessions": dict(st.get("by_harness") or {}),
                "messages": int(st.get("messages") or 0),
                "forgotten": int(st.get("forgotten") or 0),
            }
        except (sqlite3.Error, OSError):
            return {"exists": False, "sessions": {}, "messages": 0, "forgotten": 0}
