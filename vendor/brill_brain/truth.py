"""Pure truth models, validators, slot-vs-topic classification, secret/deictic checks,
and out-of-SQL two-case temporal & justified_by evaluation for brill-brain v0.2.

Zero SQLite writes and zero third-party dependencies. Shared contract imported by
reconcile.py, ledger.py, gate.py, search.py, human_md.py, and vaults.py.
"""
from __future__ import annotations

import hashlib
import json
import re
import sqlite3
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Literal

Space = Literal["personal", "work", "general"]
VaultScope = Literal["personal", "work"]
QueryScope = Literal["personal", "work", "both", "unbound"]
RecordKind = Literal[
    "note",
    "preference",
    "decision",
    "checkpoint",
    "action",
    "fact",
    "constraint",
    "task",
    "hypothesis",
    "episode",
    "correction",
    "chatter",
]
RecordStatus = Literal[
    "active",
    "open",
    "waiting",
    "done",
    "parked",
    "inbox",
    "disputed",
    "superseded",
    "reversed",
    "expired",
    "retracted",
    "cancelled",
    "forgotten",
]
EpistemicState = Literal["settled", "tentative", "raw"]
SourceType = Literal[
    "user_direct",
    "tool_verified",
    "file_canonical",
    "assistant_inferred",
    "untrusted_external",
]
Applicability = Literal["global", "project", "task", "turn"]
ConflictResolution = Literal["keep_left", "keep_right", "both_true", "delete_both"]

VALID_SPACES = frozenset({"personal", "work", "general"})
VALID_VAULT_SCOPES = frozenset({"personal", "work"})
VALID_QUERY_SCOPES = frozenset({"personal", "work", "both", "unbound"})
VALID_EVENT_KINDS = frozenset({
    "note",
    "preference",
    "decision",
    "checkpoint",
    "action",
    "fact",
    "constraint",
    "task",
    "hypothesis",
    "episode",
    "correction",
    "chatter",
})
STORABLE_RECORD_KINDS = frozenset({
    "note",
    "preference",
    "decision",
    "checkpoint",
    "action",
    "fact",
    "constraint",
    "task",
    "hypothesis",
    "episode",
})
# Orthogonal epistemic barrier: raw chatter is always dropped; settled episodes are persisted for explicit_recall.
EPHEMERAL_KINDS = frozenset({"chatter"})
POLICY_KINDS = frozenset({"constraint", "preference", "decision"})
VALID_EPISTEMIC = frozenset({"settled", "tentative", "raw"})
VALID_SOURCE_TYPES = frozenset({
    "user_direct",
    "tool_verified",
    "file_canonical",
    "assistant_inferred",
    "untrusted_external",
})
VALID_APPLICABILITY = frozenset({"global", "project", "task", "turn"})
VALID_CONFLICT_RESOLUTIONS = frozenset({"keep_left", "keep_right", "both_true", "delete_both"})
INACTIVE_STATUSES = frozenset({"superseded", "reversed", "retracted", "forgotten", "expired", "cancelled"})
LIVE_RECORD_STATUSES = frozenset({"active", "open", "waiting", "done", "parked", "disputed"})

AUTHORITY_RANK: dict[str, int] = {
    "untrusted_external": 0,
    "assistant_inferred": 1,
    "file_canonical": 2,
    "tool_verified": 3,
    "user_direct": 4,
}

MAX_STANDING_PER_VAULT = 5
MAX_STANDING_TOKENS = 100
MAX_SUPPORT_DEPTH = 8
MAX_RECORD_ID_BYTES = 128

# Single-valued attribute slot requires at least one dot separating <entity>.<attribute>.
SLOT_KEY_RE = re.compile(r"^[a-z0-9][a-z0-9_-]*(?:\.[a-z0-9][a-z0-9_-]*)+$")
SAFE_RECORD_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,127}$")
REASON_CODE_RE = re.compile(r"^[a-z0-9_]{1,40}$")
CONTROL_CHAR_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")

# Secret patterns (constructed without literal PEM or live token strings to keep hygiene_check clean).
_PEM_RE = re.compile("-----" + "BEGIN (?:[A-Z0-9 ]+ )?PRIVATE KEY" + "-----")
_SECRET_RES = (
    _PEM_RE,
    re.compile(r"\bsk-(?:proj-|ant-|live-|test-)?[A-Za-z0-9_-]{20,}\b"),
    re.compile(r"\b(?:sk|rk)_(?:live|test)_[A-Za-z0-9]{16,}\b"),
    re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}\b"),
    re.compile(r"\bgithub_pat_[A-Za-z0-9_]{20,}\b"),
    re.compile(r"\bnpm_[A-Za-z0-9]{20,}\b"),
    re.compile(r"\bxai-[A-Za-z0-9_-]{20,}\b"),
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    re.compile(r"(?i)[\"']?aws_secret_access_key[\"']?\s*[:=]\s*['\"]?[A-Za-z0-9/+=]{20,}['\"]?"),
    re.compile(r"\bAIza[0-9A-Za-z_-]{35}\b"),
    re.compile(r"\bBearer\s+[A-Za-z0-9._-]{24,}\b"),
    re.compile(r"\bxox[baprs]-[A-Za-z0-9-]{16,}\b"),
    re.compile(r"\beyJ[A-Za-z0-9_-]{10,}\.eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\b"),
    re.compile(r"(?i)\b(?:postgres(?:ql)?|mysql|mariadb|mongodb|redis|rediss|amqps?)(?:\+[a-z0-9._-]+)?://[^/\s:@]*:[^/\s@]+@"),
)

_TRIVIAL_SCALAR_VALUES = frozenset({
    "true", "false", "yes", "no", "y", "n", "on", "off",
    "enabled", "disabled", "active", "inactive", "open", "closed",
    "none", "null", "nil", "n/a", "na", "default", "ok", "auto",
    "required", "optional", "allowed", "denied", "pass", "fail",
    "low", "medium", "high", "prod", "production", "staging", "dev", "local",
    "0", "1",
})


def is_trivial_scalar_value(text: str | None) -> bool:
    """True ONLY for explicit generic boolean/flag/status scalars whose value hash must not poison unrelated keys."""
    norm = " ".join(str(text or "").strip().lower().split())
    if not norm:
        return True
    return norm in _TRIVIAL_SCALAR_VALUES

_SHORT_DEICTIC_RES = (
    re.compile(r"\b(?:today|tonight|right now|at the moment|for today|this morning|this afternoon)\b", re.I),
    re.compile(r"\b(?:tomorrow|yesterday)\b", re.I),
)
_WEEK_DEICTIC_RES = (
    re.compile(r"\b(?:currently blocked|blocked pending|blocked on|waiting on|until further notice)\b", re.I),
    re.compile(r"\b(?:next week|last week|next month|next (?:monday|tuesday|wednesday|thursday|friday|saturday|sunday))\b", re.I),
)


class TruthValidationError(ValueError):
    """Raised when an event, timestamp, ID, or enum fails strict validation."""


def estimate_tokens(text: str) -> int:
    """Deterministic UTF-8 token estimator matching the benchmark contract: ceil(utf8_bytes / 4)."""
    if not text:
        return 0
    return (len(text.encode("utf-8")) + 3) // 4


def parse_iso_utc(raw: str | datetime | None) -> float | None:
    """Parse an ISO-8601 UTC timestamp strictly into epoch seconds, or None if empty."""
    if raw is None:
        return None
    if isinstance(raw, datetime):
        dt = raw if raw.tzinfo is not None else raw.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc).timestamp()
    s = str(raw).strip()
    if not s:
        return None
    if CONTROL_CHAR_RE.search(s):
        raise TruthValidationError(f"invalid control characters in timestamp: {raw!r}")
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(s)
    except ValueError as exc:
        raise TruthValidationError(f"invalid ISO-8601 timestamp: {raw!r}") from exc
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc).timestamp()


def format_iso_utc(ts: float) -> str:
    return datetime.fromtimestamp(ts, tz=timezone.utc).replace(microsecond=0).strftime("%Y-%m-%dT%H:%M:%SZ")


def normalize_iso_utc(raw: str | datetime | None) -> str | None:
    ts = parse_iso_utc(raw)
    return format_iso_utc(ts) if ts is not None else None


def normalize_slug(raw: str | None) -> str | None:
    if raw is None:
        return None
    s = str(raw).strip().lower()
    if not s:
        return None
    s = re.sub(r"\s+", "-", s)
    return s


def is_single_valued_slot(subject: str | None) -> bool:
    """True ONLY for dotted <entity>.<attribute> keys (e.g. 'pilot.sponsor_name').

    Undotted topic labels (e.g. 'pilot-sponsor', 'handoff-label') return False so
    complementary sibling facts sharing a topic never silently overwrite each other.
    """
    slug = normalize_slug(subject)
    if not slug or "." not in slug:
        return False
    return bool(SLOT_KEY_RE.match(slug))


def normalize_content_hash(text: str) -> str:
    norm = " ".join(str(text or "").strip().lower().split())
    return hashlib.sha256(norm.encode("utf-8")).hexdigest() if norm else ""


TRIVIAL_SCALAR_HASHES: frozenset[str] = frozenset(
    normalize_content_hash(v) for v in _TRIVIAL_SCALAR_VALUES
)


def contains_secret(text: str | None) -> bool:
    if not text:
        return False
    s = str(text)
    return any(pat.search(s) for pat in _SECRET_RES)


def detect_deictic_phrases(text: str | None) -> tuple[list[str], str | None]:
    """Return (matched_phrases, ttl_bucket) where ttl_bucket is 'short' (+2d), 'week' (+7d), or None."""
    if not text:
        return [], None
    s = str(text)
    hits: list[str] = []
    bucket: str | None = None
    for pat in _SHORT_DEICTIC_RES:
        m = pat.search(s)
        if m:
            hits.append(m.group(0).lower())
            bucket = "short"
    for pat in _WEEK_DEICTIC_RES:
        m = pat.search(s)
        if m:
            hits.append(m.group(0).lower())
            if bucket is None:
                bucket = "week"
    return hits, bucket


ALLOWED_REASON_CODES = frozenset({
    "user_forget",
    "conflict_delete",
    "retracted",
    "human_edit",
    "expired",
    "policy_cleanup",
    "scope_wipe",
    "doctor_cleanup",
    "privacy_erasure",
    "duplicate_cleanup",
})


def sanitize_reason_code(reason: str | None, default: str = "user_forget") -> str:
    """Restrict durable tombstone/redaction reasons strictly to a finite allowlist of content-free codes."""
    fallback = default if default in ALLOWED_REASON_CODES else "user_forget"
    if not reason:
        return fallback
    raw = str(reason).strip().lower()
    if raw in ALLOWED_REASON_CODES:
        return raw
    return fallback


def validate_record_id(record_id: str, *, allow_checkpoint_prefix: bool = False) -> str:
    if not isinstance(record_id, str):
        raise TruthValidationError("record id must be a string")
    if record_id != record_id.strip():
        raise TruthValidationError(f"record id cannot have leading/trailing whitespace: {record_id!r}")
    if not record_id:
        raise TruthValidationError("record id cannot be empty")
    if len(record_id.encode("utf-8")) > MAX_RECORD_ID_BYTES:
        raise TruthValidationError(f"record id exceeds {MAX_RECORD_ID_BYTES} UTF-8 bytes")
    if CONTROL_CHAR_RE.search(record_id):
        raise TruthValidationError("record id contains control characters")
    if "/" in record_id or "\\" in record_id or ".." in record_id:
        raise TruthValidationError(f"invalid path characters in record id: {record_id!r}")
    if ":" in record_id:
        raise TruthValidationError(f"invalid record id {record_id!r}: ':' is reserved for session IDs")
    if "." in record_id:
        raise TruthValidationError(f"invalid record id {record_id!r}: '.' is reserved for dotted fact keys")
    if not allow_checkpoint_prefix and record_id.lower().startswith("rec-cp-"):
        raise TruthValidationError(f"invalid record id {record_id!r}: 'rec-cp-' prefix is reserved for project checkpoints")
    if not SAFE_RECORD_ID_RE.match(record_id):
        raise TruthValidationError(f"invalid record id {record_id!r}: use letters, digits, hyphens, or underscores only")
    return record_id


def validate_strict_enum(value: str, allowed: frozenset[str], field_name: str) -> str:
    if not isinstance(value, str) or value != value.strip() or value not in allowed:
        raise TruthValidationError(f"invalid {field_name}: {value!r}; expected one of {sorted(allowed)}")
    return value


def validate_standing_triggers(triggers: Sequence[str] | None) -> list[str]:
    """Validate and normalise standing constraint triggers.

    Rejects empty trigger lists and triggers made solely of 1-character or asking stopwords
    so a caller cannot silently save a dead standing safety constraint.
    """
    from brill_brain import wording

    clean = list(dict.fromkeys(str(t).strip().lower() for t in (triggers or ()) if str(t).strip()))
    meaningful = [
        t
        for t in clean
        if any(len(w) >= 2 and w not in wording.ASKING for w in wording.words(t))
    ]
    if not meaningful:
        raise TruthValidationError(
            'ERR_STANDING_TRIGGERS_REQUIRED: standing constraints require at least one meaningful '
            '--triggers phrase (for example: --triggers "force-push,database migrations")'
        )
    return meaningful


@dataclass(frozen=True)
class MemoryEvent:
    event_id: str
    timestamp: str
    space: Space
    kind: RecordKind
    content: str
    project: str = "general"
    subject: str | None = None
    slot: str | None = None
    title: str | None = None
    harness: str = "unknown"
    supersedes: str | None = None
    overrides: str | None = None
    expires_at: str | None = None
    valid_from: str | None = None
    tags: tuple[str, ...] = ()
    keys: tuple[str, ...] = ()
    epistemic: EpistemicState = "settled"
    source_type: SourceType = "user_direct"
    applicability: Applicability = "project"
    standing: bool = False
    triggers: tuple[str, ...] = ()
    justified_by: tuple[str, ...] = ()
    idempotency_key: str | None = None
    source_text: str | None = None
    author: str | None = None
    next_step: str = ""
    due_date: str = ""
    owner: str = ""


@dataclass
class TruthRecord:
    id: str
    space: Space
    kind: str
    title: str
    body: str
    status: RecordStatus
    confidence: str
    project_id: str
    source_id: str
    epistemic: EpistemicState
    source_type: SourceType
    applicability: Applicability
    harness: str
    observed_at: str
    valid_from: str | None = None
    expires_at: str | None = None
    inbox_expires_at: str | None = None
    subject: str | None = None
    slot: str | None = None
    supersedes: str | None = None
    superseded_by: str | None = None
    overrides_target: str | None = None
    conflicts_with: list[str] = field(default_factory=list)
    justified_by: list[str] = field(default_factory=list)
    keys: list[str] = field(default_factory=list)
    tags: list[str] = field(default_factory=list)
    standing: bool = False
    triggers: list[str] = field(default_factory=list)
    deictic_anchor: str | None = None
    content_sha256: str = ""
    next_step: str = ""
    due_date: str = ""
    owner: str = ""
    version: int = 1
    created_at: str = ""
    updated_at: str = ""
    updated_by: str = ""


@dataclass(frozen=True)
class FactView:
    space: Space
    key: str
    value: str
    unit: str
    confidence: str
    epistemic: EpistemicState
    source_type: SourceType
    project_id: str
    source_id: str
    quote: str
    version: int
    updated_at: str
    updated_by: str
    valid_from: str | None
    expires_at: str | None
    is_override: bool = False
    override_id: str | None = None
    base_value: str | None = None


@dataclass(frozen=True)
class TruthSnapshot:
    records: list[TruthRecord]
    tombstoned_ids: frozenset[str]
    tombstoned_hashes: frozenset[str]
    permanently_superseded_ids: frozenset[str]


@dataclass(frozen=True)
class EvaluatedTruth:
    eligible: list[TruthRecord]
    masked_base_ids: frozenset[str]
    active_override_ids: frozenset[str]
    not_loaded_counts: dict[str, int]


def _json_list(raw: object) -> list[str]:
    if not raw:
        return []
    if isinstance(raw, list):
        return [str(x) for x in raw if x is not None and str(x).strip()]
    try:
        parsed = json.loads(str(raw))
        if isinstance(parsed, list):
            return [str(x) for x in parsed if x is not None and str(x).strip()]
    except (ValueError, TypeError):
        pass
    return []


def row_to_truth_record(row: sqlite3.Row) -> TruthRecord:
    keys = set(row.keys())
    return TruthRecord(
        id=str(row["id"]),
        space=str(row["space"] if "space" in keys else "general"),  # type: ignore[arg-type]
        kind=str(row["kind"]),
        title=str(row["title"]),
        body=str(row["body"]),
        status=str(row["status"]),  # type: ignore[arg-type]
        confidence=str(row["confidence"]),
        project_id=str(row["project_id"]),
        source_id=str(row["source_id"]),
        epistemic=str(row["epistemic"] if "epistemic" in keys else "settled"),  # type: ignore[arg-type]
        source_type=str(row["source_type"] if "source_type" in keys else "tool_verified"),  # type: ignore[arg-type]
        applicability=str(row["applicability"] if "applicability" in keys else "project"),  # type: ignore[arg-type]
        harness=str(row["harness"] if "harness" in keys else "unknown"),
        observed_at=str((row["observed_at"] if "observed_at" in keys else "") or row["created_at"]),
        valid_from=row["valid_from"] if "valid_from" in keys else None,
        expires_at=row["expires_at"] if "expires_at" in keys else None,
        inbox_expires_at=row["inbox_expires_at"] if "inbox_expires_at" in keys else None,
        subject=row["subject"] if "subject" in keys else None,
        slot=row["slot"] if "slot" in keys else None,
        supersedes=row["supersedes"] if "supersedes" in keys else None,
        superseded_by=row["superseded_by"] if "superseded_by" in keys else None,
        overrides_target=row["overrides_target"] if "overrides_target" in keys else None,
        conflicts_with=_json_list(row["conflicts_with_json"] if "conflicts_with_json" in keys else "[]"),
        justified_by=_json_list(row["justified_by_json"] if "justified_by_json" in keys else "[]"),
        keys=_json_list(row["keys_json"] if "keys_json" in keys else "[]"),
        tags=_json_list(row["tags_json"] if "tags_json" in keys else "[]"),
        standing=bool(row["standing"]) if "standing" in keys else False,
        triggers=_json_list(row["triggers_json"] if "triggers_json" in keys else "[]"),
        deictic_anchor=row["deictic_anchor"] if "deictic_anchor" in keys else None,
        content_sha256=str(row["content_sha256"] if "content_sha256" in keys else ""),
        next_step=str(row["next_step"]),
        due_date=str(row["due_date"]),
        owner=str(row["owner"]),
        version=int(row["version"]),
        created_at=str(row["created_at"]),
        updated_at=str(row["updated_at"]),
        updated_by=str(row["updated_by"]),
    )


def load_truth_snapshot(con: sqlite3.Connection, *, space: Space | None = None) -> TruthSnapshot:
    """Hydrate records, tombstones, and irreversible supersessions in at most 3 fast read-only queries."""
    if space is not None:
        rec_rows = con.execute("SELECT * FROM records WHERE space = ?", (space,)).fetchall()
    else:
        rec_rows = con.execute("SELECT * FROM records").fetchall()
    records = [row_to_truth_record(r) for r in rec_rows]

    tomb_ids: set[str] = set()
    tomb_hashes: set[str] = set()
    try:
        if space is not None:
            t_rows = con.execute(
                "SELECT target_id, content_sha256 FROM content_tombstones WHERE space = ? AND target_type = 'record'",
                (space,),
            ).fetchall()
        else:
            t_rows = con.execute(
                "SELECT target_id, content_sha256 FROM content_tombstones WHERE target_type = 'record'"
            ).fetchall()
        for r in t_rows:
            if r["target_id"]:
                tomb_ids.add(str(r["target_id"]))
            if r["content_sha256"] and str(r["content_sha256"]) not in TRIVIAL_SCALAR_HASHES:
                tomb_hashes.add(str(r["content_sha256"]))
    except sqlite3.OperationalError:
        pass

    sup_ids: set[str] = set()
    try:
        if space is not None:
            s_rows = con.execute(
                "SELECT record_id FROM superseded_tombstones WHERE space = ?",
                (space,),
            ).fetchall()
        else:
            s_rows = con.execute("SELECT record_id FROM superseded_tombstones").fetchall()
        for r in s_rows:
            if r["record_id"]:
                sup_ids.add(str(r["record_id"]))
    except sqlite3.OperationalError:
        pass

    # Also collect any predecessor explicitly superseded by a live/settled/expired permanent successor
    for rec in records:
        if (
            rec.supersedes
            and rec.overrides_target is None
            and rec.epistemic == "settled"
            and rec.status not in ("inbox", "retracted", "forgotten")
        ):
            sup_ids.add(rec.supersedes)

    return TruthSnapshot(
        records=records,
        tombstoned_ids=frozenset(tomb_ids),
        tombstoned_hashes=frozenset(tomb_hashes),
        permanently_superseded_ids=frozenset(sup_ids),
    )


def evaluate_effective_truth(
    snapshot: TruthSnapshot,
    *,
    now_ts: float,
    include_tentative: bool = False,
    include_closed: bool = False,
) -> EvaluatedTruth:
    """Out-of-SQL two-case temporal, quarantine, tombstone, and depth-8 justified_by evaluator."""
    counts: dict[str, int] = {}

    def _bump(key: str) -> None:
        counts[key] = counts.get(key, 0) + 1

    by_id: dict[str, TruthRecord] = {r.id: r for r in snapshot.records}
    tomb_ids_lower = {tid.lower() for tid in snapshot.tombstoned_ids}
    sup_ids_lower = {sid.lower() for sid in snapshot.permanently_superseded_ids}

    def _is_basic_valid(rec: TruthRecord, *, record_counts: bool) -> bool:
        if rec.id.lower() in tomb_ids_lower or (rec.content_sha256 and rec.content_sha256 in snapshot.tombstoned_hashes):
            if record_counts:
                _bump("forgotten")
            return False
        if rec.id.lower() in sup_ids_lower or rec.status in ("superseded", "reversed"):
            if record_counts:
                _bump("superseded")
            return False
        if rec.status == "forgotten":
            if record_counts:
                _bump("forgotten")
            return False
        if rec.status in ("retracted", "cancelled"):
            if record_counts:
                _bump("retracted")
            return False
        if rec.status == "expired":
            if record_counts:
                _bump("expired")
            return False
        if rec.status == "inbox":
            if record_counts:
                _bump("inbox")
            return False
        if not include_closed and rec.status in ("done", "parked"):
            if record_counts:
                _bump("closed")
            return False
        if rec.epistemic == "tentative" and not include_tentative:
            if record_counts:
                _bump("tentative")
            return False
        try:
            vf = parse_iso_utc(rec.valid_from) if rec.valid_from else None
            ex = parse_iso_utc(rec.expires_at) if rec.expires_at else None
        except TruthValidationError:
            if record_counts:
                _bump("invalid_timestamp")
            return False
        if vf is not None and now_ts < vf:
            if record_counts:
                _bump("not_yet_valid")
            return False
        if ex is not None and now_ts >= ex:
            if record_counts:
                _bump("expired")
            return False
        return True

    # Pass 1: base validity without counting overrides yet
    basic_valid: dict[str, TruthRecord] = {}
    for rec in snapshot.records:
        if _is_basic_valid(rec, record_counts=True):
            basic_valid[rec.id] = rec

    # Pass 2: bounded depth-8 cycle-safe justified_by support walk.
    # Bound recursion during descent (`remaining >= 0`) and memoise cycle-free results by
    # `(record_id, remaining)` so arbitrarily deep chains (e.g. 1,100+ rows) never hit RecursionError
    # and evaluation stays 100% row-order independent.
    depth_memo: dict[tuple[str, int], bool] = {}

    def _is_supported(rid: str, remaining: int, visiting: frozenset[str]) -> tuple[bool, bool]:
        """Return (is_supported, hit_active_cycle)."""
        if rid in visiting:
            return False, True
        key = (rid, remaining)
        if key in depth_memo:
            return depth_memo[key], False
        rec = basic_valid.get(rid)
        if rec is None:
            depth_memo[key] = False
            return False, False
        if not rec.justified_by:
            depth_memo[key] = True
            return True, False
        if remaining <= 0:
            depth_memo[key] = False
            return False, False
        next_vis = visiting | {rid}
        saw_cycle = False
        for parent_id in rec.justified_by:
            parent = basic_valid.get(parent_id)
            if parent is None or parent.status == "disputed":
                depth_memo[key] = False
                return False, False
            ok, cyc = _is_supported(parent_id, remaining - 1, next_vis)
            if not ok:
                if cyc:
                    saw_cycle = True
                else:
                    depth_memo[key] = False
                return False, saw_cycle
        depth_memo[key] = True
        return True, False

    supported: dict[str, TruthRecord] = {}
    for rid, rec in basic_valid.items():
        ok, _ = _is_supported(rid, MAX_SUPPORT_DEPTH, frozenset())
        if ok:
            supported[rid] = rec
        else:
            _bump("support_invalidated")

    # Pass 3: two-case temporary overrides (overlay valid ONLY if its base is also live & settled & supported)
    masked_bases: set[str] = set()
    active_overrides: set[str] = set()
    final_records: list[TruthRecord] = []

    # First identify valid overlays and which bases they shadow
    valid_overlays: dict[str, TruthRecord] = {}
    for rid, rec in supported.items():
        if rec.overrides_target:
            base = supported.get(rec.overrides_target)
            if base is None or base.epistemic != "settled" or base.status == "disputed":
                _bump("orphaned_override")
                continue
            valid_overlays[rid] = rec
            active_overrides.add(rid)
            masked_bases.add(base.id)

    for rid, rec in supported.items():
        if rec.overrides_target and rid not in valid_overlays:
            continue
        if rid in masked_bases:
            _bump("overridden_base")
            continue
        final_records.append(rec)

    return EvaluatedTruth(
        eligible=final_records,
        masked_base_ids=frozenset(masked_bases),
        active_override_ids=frozenset(active_overrides),
        not_loaded_counts=counts,
    )


def evaluate_fact_truth(
    fact_row: sqlite3.Row,
    overrides: list[sqlite3.Row],
    *,
    now_ts: float,
    include_tentative: bool = False,
) -> FactView | None:
    """Evaluate a keyed fact row plus any non-destructive fact_overrides at `now_ts`."""
    keys = set(fact_row.keys())
    status = str(fact_row["status"])
    if status != "current" and status != "disputed":
        return None
    epistemic = str(fact_row["epistemic"] if "epistemic" in keys else "settled")
    if epistemic == "tentative" and not include_tentative:
        return None
    valid_from = fact_row["valid_from"] if "valid_from" in keys else None
    expires_at = fact_row["expires_at"] if "expires_at" in keys else None
    try:
        vf = parse_iso_utc(valid_from) if valid_from else None
        ex = parse_iso_utc(expires_at) if expires_at else None
    except TruthValidationError:
        return None
    if vf is not None and now_ts < vf:
        return None
    if ex is not None and now_ts >= ex:
        return None

    # Find newest active temporary override valid at now_ts
    active_ov: sqlite3.Row | None = None
    best_ts = -1.0
    for ov in overrides:
        if str(ov["status"]) != "active":
            continue
        try:
            ov_vf = parse_iso_utc(ov["valid_from"])
            ov_ex = parse_iso_utc(ov["expires_at"])
        except TruthValidationError:
            continue
        if ov_vf is None or ov_ex is None:
            continue
        if ov_vf <= now_ts < ov_ex:
            cts = parse_iso_utc(ov["updated_at"]) or ov_vf
            if cts >= best_ts:
                best_ts = cts
                active_ov = ov

    space = str(fact_row["space"] if "space" in keys else "general")
    source_type = str(fact_row["source_type"] if "source_type" in keys else "tool_verified")
    if active_ov is not None:
        ov_src_type = str(active_ov["source_type"])
        ov_conf = "user_confirmed" if ov_src_type == "user_direct" else "agent_observed"
        return FactView(
            space=space,  # type: ignore[arg-type]
            key=str(fact_row["key"]),
            value=str(active_ov["value"]),
            unit=str(active_ov["unit"] or fact_row["unit"]),
            confidence=ov_conf,
            epistemic=epistemic,  # type: ignore[arg-type]
            source_type=ov_src_type,  # type: ignore[arg-type]
            project_id=str(fact_row["project_id"]),
            source_id=str(active_ov["source_id"]),
            quote=str(active_ov["quote"]),
            version=int(fact_row["version"]),
            updated_at=str(active_ov["updated_at"]),
            updated_by=str(active_ov["updated_by"]),
            valid_from=str(active_ov["valid_from"]),
            expires_at=str(active_ov["expires_at"]),
            is_override=True,
            override_id=str(active_ov["id"]),
            base_value=str(fact_row["value"]),
        )

    return FactView(
        space=space,  # type: ignore[arg-type]
        key=str(fact_row["key"]),
        value=str(fact_row["value"]),
        unit=str(fact_row["unit"]),
        confidence=str(fact_row["confidence"]),
        epistemic=epistemic,  # type: ignore[arg-type]
        source_type=source_type,  # type: ignore[arg-type]
        project_id=str(fact_row["project_id"]),
        source_id=str(fact_row["source_id"]),
        quote=str(fact_row["quote"]),
        version=int(fact_row["version"]),
        updated_at=str(fact_row["updated_at"]),
        updated_by=str(fact_row["updated_by"]),
        valid_from=valid_from,
        expires_at=expires_at,
        is_override=False,
        override_id=None,
        base_value=None,
    )
