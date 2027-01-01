"""Commit barrier, epistemic quarantine, and 4-layer truth reconciliation.

Pure functions over MemoryEvent + TruthRecord. Zero SQLite I/O.

- Drop chatter and raw events; persist settled episodes for explicit recall.
- Layer-3 overlap ignores value literals and transition verbs and supersedes
  qualifying contradictory clusters.
- Layer 2 fires only on dotted single-valued slots; undotted topic tags stay
  multi-fact and never silently overwrite siblings.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
import re

from brill_brain.truth import (
    AUTHORITY_RANK,
    EPHEMERAL_KINDS,
    INACTIVE_STATUSES,
    MAX_STANDING_PER_VAULT,
    POLICY_KINDS,
    VALID_APPLICABILITY,
    VALID_CONFLICT_RESOLUTIONS,
    VALID_EPISTEMIC,
    VALID_EVENT_KINDS,
    VALID_SOURCE_TYPES,
    VALID_SPACES,
    ConflictResolution,
    MemoryEvent,
    TruthRecord,
    TruthValidationError,
    contains_secret,
    detect_deictic_phrases,
    format_iso_utc,
    is_single_valued_slot,
    normalize_content_hash,
    normalize_iso_utc,
    normalize_slug,
    parse_iso_utc,
    validate_record_id,
    validate_standing_triggers,
    validate_strict_enum,
)

_SETTLED_LIVE_STATUSES = frozenset({"active", "disputed"})
_LAYER3_KIND_FAMILY = frozenset({
    "fact",
    "decision",
    "note",
    "preference",
    "constraint",
    "episode",
})
_NON_TASK_BELIEF_KINDS = frozenset({"fact", "decision", "preference", "constraint", "note"})

_STOPWORDS: frozenset[str] = frozenset({
    "a", "about", "above", "after", "again", "against", "all", "also", "am", "an",
    "and", "any", "are", "as", "at", "be", "because", "been", "before", "being",
    "below", "between", "both", "but", "by", "can", "cannot", "could", "did", "do",
    "does", "doing", "down", "during", "each", "few", "for", "from", "further",
    "get", "got", "had", "has", "have", "having", "he", "hello", "her", "here",
    "hers", "herself", "hey", "hi", "him", "himself", "his", "how", "i", "if",
    "in", "into", "is", "it", "its", "itself", "just", "let", "me", "more", "most",
    "my", "myself", "no", "nor", "not", "of", "off", "ok", "okay", "on", "once",
    "only", "or", "other", "our", "ours", "ourselves", "out", "over", "own",
    "please", "same", "she", "should", "so", "some", "still", "such", "than",
    "thank", "thanks", "that", "the", "their", "theirs", "them", "themselves",
    "then", "there", "these", "they", "this", "those", "through", "to", "too",
    "under", "until", "up", "us", "very", "was", "we", "were", "what", "when",
    "where", "which", "while", "who", "whom", "why", "will", "with", "would",
    "yes", "yet", "you", "your", "yours", "yourself",
})

# Transition verbs / cues stripped from the Layer-3 overlap denominator.
_TRANSITION_TOKENS: frozenset[str] = frozenset({
    "move", "moved", "moves", "moving",
    "switch", "switched", "switches", "switching",
    "change", "changed", "changes", "changing",
    "migrate", "migrated", "migrates", "migrating",
    "replace", "replaced", "replaces", "replacing",
    "update", "updated", "updates", "updating",
    "now", "instead", "temporary", "temporarily",
    "actually", "correction", "corrected", "correct",
    "reversed", "retracted", "cancelled", "canceled",
    "dropped", "override", "freeze", "final",
})

# Venue / location / generic value nouns excluded from the overlap denominator.
_VALUE_NOUNS: frozenset[str] = frozenset({
    "venue", "location", "hall", "pier", "loft", "quay", "room", "site",
    "place", "gate", "office", "desk", "building", "campus", "floor",
    "address", "name", "code", "id",
})

_TOKEN_RE = re.compile(r"[A-Za-z0-9]+")
_NUMBER_RE = re.compile(r"\b\d+(?:\.\d+)?\b")
_SENTENCE_SPLIT_RE = re.compile(r"[.!?]+")
_CAP_WORD_RE = re.compile(r"\b[A-Z][A-Za-z0-9_-]*\b")
_FROM_TO_RE = re.compile(r"\bfrom\s+(.+?)\s+to\s+(.+?)(?:[.!?,;:]|$)", re.IGNORECASE)
_OLD_CUE_RES: tuple[re.Pattern[str], ...] = (
    re.compile(r"\binstead of\s+(.+?)(?:[.!?,;:]|$)", re.IGNORECASE),
    re.compile(r"\bno longer\s+(.+?)(?:[.!?,;:]|$)", re.IGNORECASE),
    re.compile(r"\bdropped\s+(.+?)(?:[.!?,;:]|$)", re.IGNORECASE),
    re.compile(r"\breplaced\s+(.+?)(?:[.!?,;:]|$)", re.IGNORECASE),
    re.compile(r"\bmigrated off\s+(.+?)(?:[.!?,;:]|$)", re.IGNORECASE),
    re.compile(r"\bswitched off\s+(.+?)(?:[.!?,;:]|$)", re.IGNORECASE),
    re.compile(r"\bnot\s+(.+?)(?:\s+anymore|[.!?,;:]|$)", re.IGNORECASE),
)
_TRANSITION_RE = re.compile(
    r"\b("
    r"switched|migrated|moved|changed|updated|replaced|actually|correction|corrected|"
    r"now uses|now runs|now at|now in|now on|from now on|reversed|retracted|"
    r"cancelled|canceled|temporary|temporarily|override|freeze|instead of|"
    r"no longer|dropped|migrated off|switched off|moved again"
    r")\b",
    re.IGNORECASE,
)
_NEGATION_RE = re.compile(
    r"\b(never|not|no longer|don't|do not|avoid|disable|stop|ban)\b",
    re.IGNORECASE,
)
_CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")

_IMPLICIT_BRIDGE_RINGS: tuple[frozenset[str], ...] = (
    frozenset({"venue", "location", "hall", "pier", "loft", "quay", "room", "site", "place"}),
    frozenset({"database", "db", "postgres", "postgresql", "mysql", "sqlite", "mariadb", "storage"}),
    frozenset({"billing", "payment", "payments", "processor", "gateway"}),
    frozenset({"webhook", "webhooks", "outbox", "queue", "broker", "delivery"}),
    frozenset({"deploy", "deployment", "release", "ship", "rollout", "region", "cluster"}),
    frozenset({"owner", "lead", "maintainer", "manager", "oncall", "contact"}),
)
_IMPLICIT_TOK_TO_RING: dict[str, tuple[int, ...]] = {}
for _ri, _rg in enumerate(_IMPLICIT_BRIDGE_RINGS):
    for _t in _rg:
        _IMPLICIT_TOK_TO_RING[_t] = _IMPLICIT_TOK_TO_RING.get(_t, ()) + (_ri,)


@dataclass
class ReconcileDecision:
    action: str
    new_record: TruthRecord | None = None
    updated_existing: list[TruthRecord] = field(default_factory=list)
    superseded_ids: list[str] = field(default_factory=list)
    override_target: str | None = None
    conflict_ids: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    existing_id: str | None = None


def _clone(rec: TruthRecord) -> TruthRecord:
    return deepcopy(rec)


def _ts(value: str | None) -> float:
    try:
        parsed = parse_iso_utc(value)
    except TruthValidationError:
        return 0.0
    return parsed if parsed is not None else 0.0


def _auth(source_type: str) -> int:
    return AUTHORITY_RANK.get(source_type, 0)


def _plus_days_iso(iso_ts: str, days: int) -> str:
    stamp = _ts(iso_ts)
    dt = datetime.fromtimestamp(stamp, tz=timezone.utc) + timedelta(days=days)
    return format_iso_utc(dt.timestamp())


def _min_iso(a: str | None, b: str) -> str:
    if a is None:
        return b
    return a if _ts(a) <= _ts(b) else b


def _one_line(text: str, max_len: int = 96) -> str:
    s = " ".join(str(text or "").split())
    return s if len(s) <= max_len else s[: max_len - 3].rstrip() + "..."


def _record_hash(rec: TruthRecord) -> str:
    if rec.content_sha256:
        return rec.content_sha256
    return normalize_content_hash(rec.body)


def _is_expired(rec: TruthRecord, now_ts: float | None) -> bool:
    if now_ts is None or not rec.expires_at:
        return False
    exp = _ts(rec.expires_at)
    return exp > 0.0 and now_ts >= exp


def _is_settled_live(rec: TruthRecord, now_ts: float | None = None) -> bool:
    if rec.status not in _SETTLED_LIVE_STATUSES:
        return False
    if rec.epistemic != "settled":
        return False
    if rec.kind in EPHEMERAL_KINDS or rec.kind == "hypothesis":
        return False
    if rec.status in INACTIVE_STATUSES:
        return False
    if _is_expired(rec, now_ts):
        return False
    return True


def _project_id(raw: str | None) -> str:
    slug = normalize_slug(raw)
    return slug or "general"


def _project_omitted(event: MemoryEvent) -> bool:
    raw = (event.project or "").strip()
    return (not raw) or raw.lower() == "general"


def _classify_slot_subject_tags(
    event: MemoryEvent,
) -> tuple[str | None, str | None, list[str]]:
    """Dotted slot vs undotted topic tag. Undotted subjects never become slots."""
    tags: list[str] = []
    seen: set[str] = set()
    for raw in event.tags:
        slug = normalize_slug(raw)
        if slug and slug not in seen:
            tags.append(slug)
            seen.add(slug)

    subject = normalize_slug(event.subject)
    slot: str | None = None
    if event.slot and is_single_valued_slot(event.slot):
        slot = normalize_slug(event.slot)
    elif event.subject and is_single_valued_slot(event.subject):
        slot = normalize_slug(event.subject)
        if subject is None:
            subject = slot
    else:
        slot = None
        if subject and subject not in seen:
            tags.append(subject)
            seen.add(subject)
    return slot, subject, tags


def _stem(tok: str) -> str:
    w = tok.lower()
    if w.endswith("'s") and len(w) > 3:
        w = w[:-2]
    irregular = {
        "meets": "meet",
        "meeting": "meet",
        "meetings": "meet",
        "moved": "move",
        "moves": "move",
        "moving": "move",
        "uses": "use",
        "used": "use",
        "using": "use",
    }
    if w in irregular:
        return irregular[w]
    if len(w) <= 3 or w.isdigit():
        return w
    if w.endswith("ies") and len(w) >= 5:
        return w[:-3] + "y"
    if w.endswith("s") and not w.endswith(("ss", "us", "is", "os")) and len(w) >= 4:
        return w[:-1]
    return w


def _raw_tokens(text: str) -> list[str]:
    return [m.group(0) for m in _TOKEN_RE.finditer(text or "")]


def _distinctive_tokens(text: str) -> set[str]:
    out: set[str] = set()
    for raw in _raw_tokens(text):
        low = raw.lower()
        if low in _STOPWORDS:
            continue
        stemmed = _stem(low)
        if stemmed and stemmed not in _STOPWORDS:
            out.add(stemmed)
    return out


def _proper_noun_tokens(text: str) -> set[str]:
    """Capitalized value literals, excluding sentence-initial common nouns."""
    found: set[str] = set()
    if not text:
        return found
    for sentence in _SENTENCE_SPLIT_RE.split(text):
        words = _raw_tokens(sentence)
        if not words:
            continue
        i = 0
        while i < len(words):
            word = words[i]
            is_cap = bool(_CAP_WORD_RE.fullmatch(word)) and not word.isdigit()
            if not is_cap:
                i += 1
                continue
            j = i + 1
            while j < len(words) and (
                (_CAP_WORD_RE.fullmatch(words[j]) and not words[j].isdigit())
                or words[j].isdigit()
            ):
                j += 1
            span = words[i:j]
            sentence_initial = i == 0
            multi = len(span) >= 2
            if multi or not sentence_initial:
                for item in span:
                    if item.isdigit():
                        found.add(item)
                    else:
                        found.add(_stem(item.lower()))
                        found.add(item.lower())
            i = j if j > i else i + 1
    return found


def _value_tokens(text: str) -> set[str]:
    values = set(_proper_noun_tokens(text))
    for num in _NUMBER_RE.findall(text or ""):
        values.add(num)
        values.add(num.lower())
    for raw in _raw_tokens(text):
        low = raw.lower()
        stemmed = _stem(low)
        if low in _TRANSITION_TOKENS or stemmed in _TRANSITION_TOKENS:
            values.add(low)
            values.add(stemmed)
        if low in _VALUE_NOUNS or stemmed in _VALUE_NOUNS:
            values.add(low)
            values.add(stemmed)
        if raw.isdigit():
            values.add(raw)
    return values


def _subject_tokens(text: str, extra_exclude: set[str] | None = None) -> set[str]:
    toks = _distinctive_tokens(text)
    toks -= _value_tokens(text)
    toks -= _TRANSITION_TOKENS
    toks -= _VALUE_NOUNS
    if extra_exclude:
        toks -= extra_exclude
        toks -= {_stem(t) for t in extra_exclude}
    return {t for t in toks if t and t not in _STOPWORDS}


def _topic_exclude_tokens(*parts: str | None) -> set[str]:
    out: set[str] = set()
    for part in parts:
        if not part:
            continue
        slug = normalize_slug(part) or ""
        if "." in slug:
            continue
        out |= _distinctive_tokens(part.replace("-", " ").replace("_", " "))
        out |= _distinctive_tokens(slug.replace("-", " ").replace("_", " "))
    return out


def _undotted_topic_tokens(rec_subject: str | None, rec_tags: list[str], rec_slot: str | None) -> set[str]:
    parts: list[str | None] = []
    if rec_subject and not is_single_valued_slot(rec_subject):
        parts.append(rec_subject)
    if rec_slot is None:
        for tag in rec_tags:
            if tag and not is_single_valued_slot(tag):
                parts.append(tag)
    return _topic_exclude_tokens(*parts)


def _overlap_coefficient(
    left: set[str],
    right: set[str],
    min_required: int,
    *,
    allow_ring_bridge: bool = False,
) -> float:
    if not left or not right:
        return 0.0
    denom = min(len(left), len(right))
    if denom < min_required:
        return 0.0
    exact = left & right
    score = float(len(exact))
    if allow_ring_bridge:
        rem_a = left - exact
        rem_b = right - exact
        b_rings: set[int] = set()
        for tok in rem_b:
            for ring in _IMPLICIT_TOK_TO_RING.get(tok, ()):
                b_rings.add(ring)
        if b_rings:
            bridged = sum(
                1 for tok in rem_a if any(r in b_rings for r in _IMPLICIT_TOK_TO_RING.get(tok, ()))
            )
            score += 0.75 * min(bridged, len(rem_b))
    return min(1.0, score / float(denom))


def _cue_tokens(fragment: str) -> set[str]:
    return {t for t in _distinctive_tokens(fragment) if t not in _STOPWORDS}


def _from_old_hit(content: str, old_content: str) -> bool:
    match = _FROM_TO_RE.search(content or "")
    if not match:
        return False
    old_tokens = _cue_tokens(match.group(1))
    if not old_tokens:
        return False
    return bool(old_tokens & _distinctive_tokens(old_content))


def _old_cue_hit(content: str, old_content: str) -> bool:
    candidate = _distinctive_tokens(old_content)
    for pat in _OLD_CUE_RES:
        match = pat.search(content or "")
        if not match:
            continue
        cue_tokens = _cue_tokens(match.group(1))
        if cue_tokens and (cue_tokens & candidate):
            return True
    return False


def _has_transition_cue(content: str) -> bool:
    text = content or ""
    if _FROM_TO_RE.search(text) or _TRANSITION_RE.search(text):
        return True
    return any(pat.search(text) for pat in _OLD_CUE_RES)


def _value_or_polarity_delta(new_content: str, old_content: str) -> bool:
    new_nums = set(_NUMBER_RE.findall(new_content or ""))
    old_nums = set(_NUMBER_RE.findall(old_content or ""))
    if new_nums != old_nums and (new_nums or old_nums):
        return True
    new_props = _proper_noun_tokens(new_content)
    old_props = _proper_noun_tokens(old_content)
    if new_props != old_props and (new_props or old_props):
        return True
    return bool(_NEGATION_RE.search(new_content or "")) != bool(_NEGATION_RE.search(old_content or ""))


def _project_mentioned(project: str | None, content: str) -> bool:
    if not project or project == "general":
        return False
    hay = (content or "").lower()
    slug = project.lower()
    if re.search(rf"(?<![a-z0-9_-]){re.escape(slug)}(?![a-z0-9_-])", hay):
        return True
    spaced = slug.replace("-", " ").replace("_", " ").replace(".", " ")
    return bool(spaced) and bool(re.search(rf"(?<![a-z0-9]){re.escape(spaced)}(?![a-z0-9])", hay))


def _kinds_compatible_for_implicit(old_kind: str, event_kind: str) -> bool:
    if event_kind == "correction":
        return True
    if old_kind == event_kind:
        return True
    if old_kind in _LAYER3_KIND_FAMILY and event_kind in _LAYER3_KIND_FAMILY:
        if old_kind in _NON_TASK_BELIEF_KINDS and event_kind in _NON_TASK_BELIEF_KINDS:
            return True
        if old_kind == "episode" or event_kind == "episode":
            return old_kind in _LAYER3_KIND_FAMILY and event_kind in _LAYER3_KIND_FAMILY
        return True
    return False


def _layer3_scope_ok(old: TruthRecord, new_rec: TruthRecord, content: str) -> bool:
    if old.space != new_rec.space:
        return False
    if old.project_id == new_rec.project_id:
        return True
    if old.project_id in ("", "general") and new_rec.project_id not in ("", "general"):
        return _project_mentioned(new_rec.project_id, content)
    if new_rec.project_id in ("", "general") and old.project_id not in ("", "general"):
        return _project_mentioned(old.project_id, content)
    return False


def _inherit_kind(event: MemoryEvent, predecessor: TruthRecord | None) -> str:
    if event.kind != "correction":
        return event.kind
    if predecessor is not None and predecessor.kind and predecessor.kind != "correction":
        return predecessor.kind
    return "fact"


def _inherit_address(new_rec: TruthRecord, target: TruthRecord | None, event: MemoryEvent) -> None:
    if target is None:
        return
    if event.subject is None and target.subject is not None:
        new_rec.subject = target.subject
    if event.slot is None and new_rec.slot is None and target.slot is not None:
        new_rec.slot = target.slot
    if _project_omitted(event) and target.project_id:
        new_rec.project_id = target.project_id
    if not new_rec.tags and target.tags:
        new_rec.tags = list(target.tags)
    if not new_rec.keys and target.keys:
        new_rec.keys = list(target.keys)


def _build_record(
    event: MemoryEvent,
    *,
    status: str,
    epistemic: str,
    standing: bool,
    slot: str | None,
    subject: str | None,
    tags: list[str],
    kind: str | None = None,
    expires_at: str | None = None,
    inbox_expires_at: str | None = None,
    deictic_anchor: str | None = None,
    valid_from: str | None = None,
    observed_at: str | None = None,
) -> TruthRecord:
    rec_kind = kind if kind is not None else event.kind
    if rec_kind == "correction":
        rec_kind = "fact"
    obs = observed_at or event.timestamp
    title = (event.title or "").strip() or _one_line(event.content)
    confidence = "user_confirmed" if event.source_type == "user_direct" else "agent_observed"
    keys = [k for k in (normalize_slug(x) or x for x in event.keys) if k]
    return TruthRecord(
        id=event.event_id,
        space=event.space,
        kind=rec_kind,
        title=title,
        body=event.content,
        status=status,  # type: ignore[arg-type]
        confidence=confidence,
        project_id=_project_id(event.project),
        source_id=event.event_id,
        epistemic=epistemic,  # type: ignore[arg-type]
        source_type=event.source_type,
        applicability=event.applicability,
        harness=event.harness,
        observed_at=obs,
        valid_from=valid_from or obs,
        expires_at=expires_at,
        inbox_expires_at=inbox_expires_at,
        subject=subject,
        slot=slot,
        supersedes=event.supersedes,
        superseded_by=None,
        overrides_target=None,
        conflicts_with=[],
        justified_by=list(event.justified_by),
        keys=keys,
        tags=list(tags),
        standing=standing,
        triggers=list(dict.fromkeys(str(t).strip().lower() for t in (event.triggers or ()) if str(t).strip())),
        deictic_anchor=deictic_anchor,
        content_sha256=normalize_content_hash(event.content),
        next_step=event.next_step,
        due_date=event.due_date,
        owner=event.owner,
        version=1,
        created_at=obs,
        updated_at=obs,
        updated_by=event.author or event.harness or "unknown",
    )


def _index_records(
    existing_records: list[TruthRecord],
) -> tuple[dict[str, TruthRecord], dict[str, TruthRecord]]:
    by_id = {rec.id: rec for rec in existing_records}
    by_lower = {rec.id.lower(): rec for rec in existing_records}
    return by_id, by_lower


def _lookup(by_id: dict[str, TruthRecord], by_lower: dict[str, TruthRecord], rid: str | None) -> TruthRecord | None:
    if not rid:
        return None
    return by_id.get(rid) or by_lower.get(rid.lower())


def _walk_to_live_head(
    start: TruthRecord,
    by_id: dict[str, TruthRecord],
    by_lower: dict[str, TruthRecord],
) -> TruthRecord | None:
    seen: set[str] = set()
    cur: TruthRecord | None = start
    while cur is not None:
        key = cur.id.lower()
        if key in seen:
            return None
        seen.add(key)
        if cur.status in _SETTLED_LIVE_STATUSES:
            return cur
        nxt = cur.superseded_by
        if not nxt:
            return None
        cur = _lookup(by_id, by_lower, nxt)
    return None


def _supersede_status(old: TruthRecord, event_kind: str) -> str:
    if old.kind == "decision" and event_kind in ("decision", "correction"):
        return "reversed"
    return "superseded"


def _mark_superseded(old: TruthRecord, new_id: str, timestamp: str, event_kind: str) -> TruthRecord:
    cloned = _clone(old)
    cloned.status = _supersede_status(old, event_kind)  # type: ignore[assignment]
    cloned.superseded_by = new_id
    cloned.updated_at = timestamp
    cloned.conflicts_with = []
    cloned.version = int(cloned.version or 1) + 1
    return cloned


def _same_slot(left: TruthRecord, right: TruthRecord) -> bool:
    if left.slot and right.slot:
        return left.project_id == right.project_id and left.slot == right.slot
    return left.project_id == right.project_id and left.subject == right.subject and left.slot == right.slot


def _affected_by_supersede(
    old: TruthRecord,
    by_id: dict[str, TruthRecord],
    by_lower: dict[str, TruthRecord],
    existing_records: list[TruthRecord],
    new_id: str,
    now_ts: float | None,
) -> list[TruthRecord]:
    affected = [old]
    seen = {old.id, new_id, old.id.lower(), new_id.lower()}
    for peer_id in list(old.conflicts_with):
        if peer_id in seen or peer_id.lower() in seen:
            continue
        peer = _lookup(by_id, by_lower, peer_id)
        if peer is not None and peer.status == "disputed" and _same_slot(peer, old):
            affected.append(peer)
            seen.add(peer.id)
            seen.add(peer.id.lower())
    for rec in existing_records:
        if rec.id in seen or rec.id.lower() in seen:
            continue
        if rec.overrides_target and rec.overrides_target.lower() == old.id.lower():
            if rec.status in _SETTLED_LIVE_STATUSES and not _is_expired(rec, now_ts):
                affected.append(rec)
                seen.add(rec.id)
                seen.add(rec.id.lower())
    return affected


def _apply_supersede(
    old: TruthRecord,
    new_rec: TruthRecord,
    by_id: dict[str, TruthRecord],
    by_lower: dict[str, TruthRecord],
    existing_records: list[TruthRecord],
    event: MemoryEvent,
    now_ts: float | None,
) -> tuple[list[TruthRecord], list[str]]:
    affected = _affected_by_supersede(old, by_id, by_lower, existing_records, new_rec.id, now_ts)
    updated = [_mark_superseded(rec, new_rec.id, event.timestamp, event.kind) for rec in affected]
    superseded_ids = [rec.id for rec in updated]
    new_rec.supersedes = old.id
    return updated, superseded_ids


def _mark_disputed_pair(old: TruthRecord, new_rec: TruthRecord) -> TruthRecord:
    cloned = _clone(old)
    cloned.status = "disputed"
    if new_rec.id not in cloned.conflicts_with:
        cloned.conflicts_with = list(cloned.conflicts_with) + [new_rec.id]
    new_rec.status = "disputed"
    if cloned.id not in new_rec.conflicts_with:
        new_rec.conflicts_with = list(new_rec.conflicts_with) + [cloned.id]
    return cloned


def _active_standing_ids(records: list[TruthRecord], now_ts: float | None) -> set[str]:
    return {
        rec.id
        for rec in records
        if rec.status == "active" and rec.standing and not _is_expired(rec, now_ts)
    }


def _check_projected_standing_cap(
    event: MemoryEvent,
    existing_records: list[TruthRecord],
    retired_ids: set[str],
    now_ts: float | None,
) -> bool:
    if not event.standing:
        return True
    active_standing = _active_standing_ids(existing_records, now_ts)
    retired_lower = {rid.lower() for rid in retired_ids}
    remaining = {rid for rid in active_standing if rid.lower() not in retired_lower}
    projected = len(remaining) + 1
    return projected <= MAX_STANDING_PER_VAULT


def _check_taint_and_authority_for_targets(
    event: MemoryEvent,
    targets: list[TruthRecord],
    effective_kind: str,
) -> str | None:
    for target in targets:
        if event.source_type == "untrusted_external":
            if (
                effective_kind in POLICY_KINDS
                or target.kind in POLICY_KINDS
                or target.standing
                or event.standing
            ):
                return "untrusted_external_policy_blocked"
            if _auth(event.source_type) < _auth(target.source_type):
                return "untrusted_external_authority_blocked"
        elif _auth(event.source_type) < _auth(target.source_type) and (
            target.standing or target.kind in POLICY_KINDS
        ):
            return "insufficient_authority_for_policy_target"
    return None


def _slot_matches(
    new_rec: TruthRecord,
    existing: list[TruthRecord],
    now_ts: float | None,
) -> list[TruthRecord]:
    matches = [
        rec
        for rec in existing
        if rec.space == new_rec.space
        and rec.project_id == new_rec.project_id
        and rec.slot == new_rec.slot
        and rec.slot is not None
        and _is_settled_live(rec, now_ts)
    ]
    matches.sort(key=lambda r: (_ts(r.observed_at), r.id), reverse=True)
    return matches


def _nonexpiring_base(matches: list[TruthRecord]) -> TruthRecord | None:
    bases = [
        rec
        for rec in matches
        if rec.status == "active" and rec.expires_at is None and rec.overrides_target is None
    ]
    if not bases:
        return None
    bases.sort(key=lambda r: (_ts(r.observed_at), r.id), reverse=True)
    return bases[0]


_TEMP_EXCEPTION_RE = re.compile(
    r"\b(?:temporar(?:y|ily)|for now|for this\s+[a-z]+|during this\s+[a-z]+|"
    r"just for\s+(?:this|now|today|tonight)|this\s+(?:week|month|quarter|sprint|trip|recital|session|season)|"
    r"only\s+(?:for|until|during)\s+(?:this|the\s+next|today|tonight|friday|monday|tuesday|wednesday|thursday|saturday|sunday))\b",
    re.I,
)
_PERM_REPLACE_RE = re.compile(
    r"\b(?:permanently|switched\s+to|migrated\s+to|moved\s+to|replaced\s+permanently|going\s+forward)\b",
    re.I,
)


def _is_temporary_exception(content: str, expires_at: str | None) -> bool:
    if not expires_at:
        return False
    if _PERM_REPLACE_RE.search(content or ""):
        return False
    return bool(_TEMP_EXCEPTION_RE.search(content or ""))


def _accept(
    new_rec: TruthRecord,
    *,
    updated: list[TruthRecord] | None = None,
    superseded_ids: list[str] | None = None,
    override_target: str | None = None,
    warnings: list[str] | None = None,
) -> ReconcileDecision:
    return ReconcileDecision(
        action="accept_active",
        new_record=new_rec,
        updated_existing=updated or [],
        superseded_ids=superseded_ids or [],
        override_target=override_target,
        warnings=list(warnings or []),
    )


def _invalid(warnings: list[str]) -> ReconcileDecision:
    return ReconcileDecision(action="reject_invalid", warnings=warnings)


def _identical_payload(
    existing: TruthRecord,
    event: MemoryEvent,
    *,
    slot: str | None,
    subject: str | None,
    content_hash: str,
    expires_at: str | None,
) -> bool:
    existing_exp = None
    if existing.expires_at:
        try:
            existing_exp = normalize_iso_utc(existing.expires_at)
        except TruthValidationError:
            existing_exp = existing.expires_at
    return (
        existing.space == event.space
        and existing.project_id == _project_id(event.project)
        and existing.slot == slot
        and existing.subject == subject
        and _record_hash(existing) == content_hash
        and existing_exp == expires_at
    )


def _layer3_candidate(
    event: MemoryEvent,
    new_rec: TruthRecord,
    old: TruthRecord,
) -> tuple[bool, float, bool, bool, bool]:
    if new_rec.slot and old.slot and new_rec.slot != old.slot:
        return False, 0.0, False, False, False
    if (
        new_rec.subject is not None
        and old.subject is not None
        and new_rec.subject != old.subject
        and (new_rec.slot or old.slot or is_single_valued_slot(new_rec.subject) or is_single_valued_slot(old.subject))
    ):
        return False, 0.0, False, False, False
    if not _kinds_compatible_for_implicit(old.kind, event.kind):
        return False, 0.0, False, False, False

    from_hit = _from_old_hit(event.content, old.body)
    old_cue = _old_cue_hit(event.content, old.body)
    transition = _has_transition_cue(event.content) or old_cue
    delta = _value_or_polarity_delta(new_rec.body, old.body)

    topic_excl = set()
    topic_excl |= _topic_exclude_tokens(new_rec.project_id, old.project_id)
    topic_excl |= _undotted_topic_tokens(new_rec.subject, new_rec.tags, new_rec.slot)
    topic_excl |= _undotted_topic_tokens(old.subject, old.tags, old.slot)

    new_subj = _subject_tokens(new_rec.body)
    old_subj = _subject_tokens(old.body)
    min_required = 1 if (from_hit or old_cue) else 2
    overlap = _overlap_coefficient(
        new_subj,
        old_subj,
        min_required,
        allow_ring_bridge=(transition or event.kind == "correction"),
    )

    new_evidence = new_subj - topic_excl
    old_evidence = old_subj - topic_excl
    shared_non_topic = bool(new_evidence & old_evidence) or from_hit or old_cue

    leftover_new = new_evidence - old_evidence
    leftover_old = old_evidence - new_evidence
    complementary = bool(leftover_new) and bool(leftover_old) and not (
        transition or event.kind == "correction" or from_hit or old_cue
    )

    matched = False
    if complementary:
        matched = False
    elif (from_hit or old_cue) and overlap >= 0.30 and shared_non_topic:
        matched = True
    elif event.kind == "correction" and overlap >= 0.40 and shared_non_topic:
        matched = True
    elif overlap >= 0.55 and (transition or delta) and shared_non_topic:
        matched = True
    return matched, overlap, from_hit or old_cue, transition, delta


def _validate_event_barrier(event: MemoryEvent) -> tuple[ReconcileDecision | None, str, str | None, str | None]:
    try:
        validate_record_id(event.event_id)
        validate_strict_enum(event.space, VALID_SPACES, "space")
        validate_strict_enum(event.kind, VALID_EVENT_KINDS, "kind")
        validate_strict_enum(event.epistemic, VALID_EPISTEMIC, "epistemic")
        validate_strict_enum(event.source_type, VALID_SOURCE_TYPES, "source_type")
        validate_strict_enum(event.applicability, VALID_APPLICABILITY, "applicability")
    except TruthValidationError as exc:
        return _invalid([str(exc)]), "", None, None

    for field_name, value in (
        ("content", event.content),
        ("title", event.title),
        ("source_text", event.source_text),
    ):
        if value and _CONTROL_RE.search(value):
            return _invalid([f"invalid control characters in {field_name}"]), "", None, None

    try:
        obs_iso = normalize_iso_utc(event.timestamp)
        if not obs_iso:
            return _invalid(["timestamp is required"]), "", None, None
        vf_iso = normalize_iso_utc(event.valid_from) if event.valid_from else obs_iso
        exp_iso = normalize_iso_utc(event.expires_at) if event.expires_at else None
    except TruthValidationError as exc:
        return _invalid([str(exc)]), "", None, None

    if vf_iso and exp_iso and _ts(vf_iso) >= _ts(exp_iso):
        return _invalid(["valid_from must be earlier than expires_at"]), "", None, None
    return None, obs_iso, vf_iso, exp_iso


def reconcile_event(
    event: MemoryEvent,
    existing_records: list[TruthRecord],
    tombstoned_ids: set[str],
    tombstoned_hashes: set[str],
    *,
    now_ts: float | None = None,
    enforce_content_tombstones: bool = True,
) -> ReconcileDecision:
    invalid, obs_iso, vf_iso, exp_iso = _validate_event_barrier(event)
    if invalid is not None:
        return invalid

    if event.kind in EPHEMERAL_KINDS or event.kind == "chatter" or event.epistemic == "raw":
        return ReconcileDecision(action="skip_ephemeral")

    if contains_secret(event.content) or contains_secret(event.title) or contains_secret(event.source_text):
        return ReconcileDecision(action="reject_secret", warnings=["secret_pattern_detected"])

    if event.source_type == "untrusted_external" and (
        event.kind in POLICY_KINDS or event.kind == "correction" or event.standing
    ):
        return ReconcileDecision(action="reject_taint", warnings=["untrusted_external_policy_blocked"])

    if event.standing and (event.kind != "constraint" or event.source_type != "user_direct"):
        return ReconcileDecision(
            action="reject_standing_cap",
            warnings=["standing_requires_human_constraint"],
        )
    validated_trigs: list[str] = []
    if event.standing:
        try:
            validated_trigs = validate_standing_triggers(event.triggers)
        except TruthValidationError as exc:
            return ReconcileDecision(
                action="reject_standing_triggers",
                warnings=[str(exc)],
            )
    else:
        validated_trigs = list(dict.fromkeys(str(t).strip().lower() for t in (event.triggers or ()) if str(t).strip()))

    content_hash = normalize_content_hash(event.content)
    tomb_ids_lower = {tid.lower() for tid in tombstoned_ids}
    if event.event_id.lower() in tomb_ids_lower:
        return ReconcileDecision(action="reject_tombstoned", warnings=["tombstoned_replay_blocked"])
    if enforce_content_tombstones and content_hash and content_hash in tombstoned_hashes:
        return ReconcileDecision(action="reject_tombstoned", warnings=["tombstoned_replay_blocked"])

    slot, subject, tags = _classify_slot_subject_tags(event)

    by_id, by_lower = _index_records(existing_records)
    existing_same_id = _lookup(by_id, by_lower, event.event_id)
    if existing_same_id is not None:
        if existing_same_id.id != event.event_id:
            return ReconcileDecision(action="reject_id_conflict", warnings=["event_id_case_conflict"])
        if _identical_payload(
            existing_same_id,
            event,
            slot=slot,
            subject=subject,
            content_hash=content_hash,
            expires_at=exp_iso,
        ):
            return ReconcileDecision(
                action="dedup",
                existing_id=existing_same_id.id,
                warnings=["existing_id_deduped"],
            )
        return ReconcileDecision(action="reject_id_conflict", warnings=["event_id_already_exists"])

    warnings: list[str] = []
    deictic_anchor: str | None = None
    deictic_hits, deictic_bucket = detect_deictic_phrases(event.content)
    if event.title:
        title_hits, title_bucket = detect_deictic_phrases(event.title)
        if title_hits:
            deictic_hits = list(deictic_hits) + title_hits
            if deictic_bucket is None:
                deictic_bucket = title_bucket
            elif title_bucket == "short":
                deictic_bucket = "short"

    candidate_ttls: list[str] = []
    if exp_iso:
        candidate_ttls.append(exp_iso)
    if event.applicability == "turn":
        candidate_ttls.append(_plus_days_iso(obs_iso, 1))
        warnings.append("turn_scope_ttl_applied")
    if deictic_hits:
        deictic_anchor = obs_iso[:10]
        warnings.append("deictic_time_anchored")
        if deictic_bucket == "short":
            candidate_ttls.append(_plus_days_iso(obs_iso, 2))
        else:
            candidate_ttls.append(_plus_days_iso(obs_iso, 7))
        warnings.append("transient_default_ttl_applied")
    if event.applicability == "task" and event.kind == "task":
        candidate_ttls.append(_plus_days_iso(obs_iso, 14))

    effective_expires: str | None = None
    for ttl in candidate_ttls:
        effective_expires = _min_iso(effective_expires, ttl)

    clock = now_ts if now_ts is not None else _ts(obs_iso)

    if event.source_type == "assistant_inferred":
        inbox_deadline = _plus_days_iso(obs_iso, 7)
        new_rec = _build_record(
            event,
            status="inbox",
            epistemic="tentative",
            standing=False,
            slot=slot,
            subject=subject,
            tags=tags,
            expires_at=effective_expires,
            inbox_expires_at=inbox_deadline,
            deictic_anchor=deictic_anchor,
            valid_from=vf_iso,
            observed_at=obs_iso,
        )
        if new_rec.slot is not None:
            for rec in existing_records:
                if not _is_settled_live(rec, clock):
                    continue
                if (
                    rec.space == new_rec.space
                    and rec.project_id == new_rec.project_id
                    and rec.slot == new_rec.slot
                    and _record_hash(rec) != new_rec.content_sha256
                    and rec.id not in new_rec.conflicts_with
                ):
                    new_rec.conflicts_with.append(rec.id)
        return ReconcileDecision(
            action="quarantine_inbox",
            new_record=new_rec,
            conflict_ids=list(new_rec.conflicts_with),
            warnings=warnings,
        )

    if event.kind == "hypothesis" or event.epistemic == "tentative":
        new_rec = _build_record(
            event,
            status="active",
            epistemic="tentative",
            standing=False,
            slot=slot,
            subject=subject,
            tags=tags,
            expires_at=effective_expires,
            deictic_anchor=deictic_anchor,
            valid_from=vf_iso,
            observed_at=obs_iso,
        )
        return ReconcileDecision(action="quarantine_tentative", new_record=new_rec, warnings=warnings)

    for rec in existing_records:
        if rec.status != "active" or rec.epistemic != "settled" or rec.space != event.space:
            continue
        rec_exp = None
        if rec.expires_at:
            try:
                rec_exp = normalize_iso_utc(rec.expires_at)
            except TruthValidationError:
                rec_exp = rec.expires_at
        if (
            rec.project_id == _project_id(event.project)
            and rec.slot == slot
            and rec.subject == subject
            and _record_hash(rec) == content_hash
            and rec_exp == effective_expires
            and bool(rec.standing) == bool(event.standing)
            and list(dict.fromkeys(str(t).strip().lower() for t in (rec.triggers or ()) if str(t).strip())) == validated_trigs
        ):
            return ReconcileDecision(action="dedup", existing_id=rec.id, warnings=warnings)

    new_rec = _build_record(
        event,
        status="active",
        epistemic="settled",
        standing=bool(event.standing),
        slot=slot,
        subject=subject,
        tags=tags,
        kind=_inherit_kind(event, None),
        expires_at=effective_expires,
        deictic_anchor=deictic_anchor,
        valid_from=vf_iso,
        observed_at=obs_iso,
    )

    # --- Layer 1: explicit overrides / supersedes ---
    if event.overrides:
        base = _lookup(by_id, by_lower, event.overrides)
        if base is None or not _is_settled_live(base, clock):
            return ReconcileDecision(
                action="reject_invalid_override",
                warnings=warnings + ["override_target_missing_expired_or_unsettled"],
            )
        if not effective_expires:
            return ReconcileDecision(
                action="reject_invalid_override",
                warnings=warnings + ["override_requires_finite_expiry"],
            )
        if new_rec.slot is not None and base.slot is not None and new_rec.slot != base.slot:
            return ReconcileDecision(
                action="reject_invalid_override",
                warnings=warnings + ["override_slot_mismatch"],
            )
        if (
            not _project_omitted(event)
            and new_rec.project_id
            and base.project_id
            and new_rec.project_id != base.project_id
        ):
            return ReconcileDecision(
                action="reject_invalid_override",
                warnings=warnings + ["override_project_mismatch"],
            )
        eff_kind = _inherit_kind(event, base)
        taint_err = _check_taint_and_authority_for_targets(event, [base], eff_kind)
        if taint_err:
            return ReconcileDecision(action="reject_taint", warnings=warnings + [taint_err])
        if not _check_projected_standing_cap(event, existing_records, set(), clock):
            return ReconcileDecision(
                action="reject_standing_cap",
                warnings=warnings + ["standing_cap_exceeded"],
            )
        new_rec.kind = eff_kind
        new_rec.overrides_target = base.id
        new_rec.supersedes = None
        _inherit_address(new_rec, base, event)
        return _accept(new_rec, override_target=base.id, warnings=warnings)

    if event.supersedes:
        old = _lookup(by_id, by_lower, event.supersedes)
        if old is None:
            return ReconcileDecision(
                action="reject_missing_target",
                warnings=warnings + ["supersedes_target_missing"],
            )
        target = old
        if old.status in ("superseded", "reversed"):
            head = _walk_to_live_head(old, by_id, by_lower)
            if head is None:
                return ReconcileDecision(
                    action="reject_stale_head",
                    warnings=warnings + ["supersedes_head_missing"],
                )
            target = head
        is_confirming_tentative = (
            target.epistemic == "tentative" or target.status == "inbox"
        ) and event.epistemic == "settled" and _auth(event.source_type) >= _auth("user_direct")
        if is_confirming_tentative:
            if _is_expired(target, clock):
                return ReconcileDecision(
                    action="reject_stale_head",
                    warnings=warnings + ["supersedes_target_not_live"],
                )
        elif target.status not in _SETTLED_LIVE_STATUSES or not _is_settled_live(target, clock):
            return ReconcileDecision(
                action="reject_stale_head",
                warnings=warnings + ["supersedes_target_not_live"],
            )
        if _ts(obs_iso) < _ts(target.observed_at):
            return ReconcileDecision(
                action="reject_stale_head",
                warnings=warnings + ["stale_head_rejected"],
            )
        # Inherit effective kind BEFORE taint / standing checks.
        eff_kind = _inherit_kind(event, target)
        _inherit_address(new_rec, target, event)

        # Temporary exception with finite expires_at on a non-expiring settled base -> non-destructive override!
        if (
            not is_confirming_tentative
            and target.status == "active"
            and target.expires_at is None
            and target.overrides_target is None
            and _is_temporary_exception(event.content, effective_expires)
        ):
            taint_err = _check_taint_and_authority_for_targets(event, [target], eff_kind)
            if taint_err:
                return ReconcileDecision(action="reject_taint", warnings=warnings + [taint_err])
            if not _check_projected_standing_cap(event, existing_records, set(), clock):
                return ReconcileDecision(
                    action="reject_standing_cap",
                    warnings=warnings + ["standing_cap_exceeded"],
                )
            new_rec.kind = eff_kind
            new_rec.overrides_target = target.id
            new_rec.supersedes = None
            return _accept(new_rec, override_target=target.id, warnings=warnings)

        affected = _affected_by_supersede(target, by_id, by_lower, existing_records, new_rec.id, clock)
        taint_err = _check_taint_and_authority_for_targets(event, affected, eff_kind)
        if taint_err:
            return ReconcileDecision(action="reject_taint", warnings=warnings + [taint_err])
        if not _check_projected_standing_cap(event, existing_records, {r.id for r in affected}, clock):
            return ReconcileDecision(
                action="reject_standing_cap",
                warnings=warnings + ["standing_cap_exceeded"],
            )
        new_rec.kind = eff_kind
        updated, superseded_ids = _apply_supersede(
            target, new_rec, by_id, by_lower, existing_records, event, clock
        )
        return _accept(new_rec, updated=updated, superseded_ids=superseded_ids, warnings=warnings)

    # --- Layer 2: canonical single-valued dotted slot only ---
    layer2_matched = False
    if new_rec.slot is not None:
        matches = _slot_matches(new_rec, existing_records, clock)
        if matches:
            layer2_matched = True
            primary = matches[0]
            eff_kind = _inherit_kind(event, primary)

            if new_rec.expires_at and (event.kind != "correction" or _is_temporary_exception(event.content, new_rec.expires_at)):
                base = _nonexpiring_base(matches)
                if base is not None:
                    taint_err = _check_taint_and_authority_for_targets(event, [base], eff_kind)
                    if taint_err:
                        return ReconcileDecision(action="reject_taint", warnings=warnings + [taint_err])
                    if not _check_projected_standing_cap(event, existing_records, set(), clock):
                        return ReconcileDecision(
                            action="reject_standing_cap",
                            warnings=warnings + ["standing_cap_exceeded"],
                        )
                    new_rec.overrides_target = base.id
                    new_rec.kind = _inherit_kind(event, base)
                    _inherit_address(new_rec, base, event)
                    return _accept(new_rec, override_target=base.id, warnings=warnings)

            all_affected: list[TruthRecord] = []
            seen_aff: set[str] = set()
            for match in matches:
                for item in _affected_by_supersede(
                    match, by_id, by_lower, existing_records, new_rec.id, clock
                ):
                    if item.id not in seen_aff:
                        all_affected.append(item)
                        seen_aff.add(item.id)
            taint_err = _check_taint_and_authority_for_targets(event, all_affected, eff_kind)
            if taint_err:
                return ReconcileDecision(action="reject_taint", warnings=warnings + [taint_err])

            new_ts = _ts(obs_iso)
            old_ts = _ts(primary.observed_at)
            new_auth = _auth(event.source_type)
            old_auth = _auth(primary.source_type)
            # Out-of-order late arrival MUST never overwrite a newer observed_at at equal or lower authority!
            if new_ts < old_ts and new_auth <= old_auth:
                return ReconcileDecision(action="reject_stale_head", warnings=warnings + ["stale_slot_write"])

            should_supersede = (
                event.kind == "correction"
                or (new_ts > old_ts and new_auth >= old_auth)
                or (new_auth > old_auth)
            )
            if should_supersede:
                if not _check_projected_standing_cap(event, existing_records, seen_aff, clock):
                    return ReconcileDecision(
                        action="reject_standing_cap",
                        warnings=warnings + ["standing_cap_exceeded"],
                    )
                new_rec.kind = eff_kind
                _inherit_address(new_rec, primary, event)
                updated: list[TruthRecord] = []
                superseded_ids: list[str] = []
                already: set[str] = {new_rec.id}
                for old in matches:
                    if old.id in already:
                        continue
                    m_upd, m_ids = _apply_supersede(
                        old, new_rec, by_id, by_lower, existing_records, event, clock
                    )
                    for item in m_upd:
                        if item.id not in already:
                            updated.append(item)
                            already.add(item.id)
                    for sid in m_ids:
                        if sid not in superseded_ids:
                            superseded_ids.append(sid)
                new_rec.supersedes = primary.id
                return _accept(new_rec, updated=updated, superseded_ids=superseded_ids, warnings=warnings)

            new_rec.kind = eff_kind
            updated = []
            conflict_ids: list[str] = []
            for old in matches:
                cloned = _mark_disputed_pair(old, new_rec)
                updated.append(cloned)
                conflict_ids.append(cloned.id)
            conflict_ids.append(new_rec.id)
            return ReconcileDecision(
                action="dispute",
                new_record=new_rec,
                updated_existing=updated,
                conflict_ids=conflict_ids,
                warnings=warnings,
            )

    # --- Layer 3: slotless / drifted-slot implicit contradiction ---
    if not layer2_matched:
        scored: list[tuple[float, int, float, str, TruthRecord, bool, bool, bool]] = []
        for old in existing_records:
            if old.id == new_rec.id or not _is_settled_live(old, clock):
                continue
            if not _layer3_scope_ok(old, new_rec, event.content):
                continue
            matched, overlap, from_hit, transition, delta = _layer3_candidate(event, new_rec, old)
            if not matched:
                continue
            scored.append(
                (overlap, 1 if from_hit else 0, _ts(old.observed_at), old.id, old, from_hit, transition, delta)
            )

        if scored:
            scored.sort(key=lambda row: (row[0], row[1], row[2], row[3]), reverse=True)
            cluster = [row[4] for row in scored]
            best_old = cluster[0]
            from_hit = any(row[5] for row in scored)
            transition = any(row[6] for row in scored)
            delta = any(row[7] for row in scored)
            eff_kind = _inherit_kind(event, best_old)

            all_affected = []
            seen_aff = set()
            for peer in cluster:
                for item in _affected_by_supersede(
                    peer, by_id, by_lower, existing_records, new_rec.id, clock
                ):
                    if item.id not in seen_aff:
                        all_affected.append(item)
                        seen_aff.add(item.id)
            taint_err = _check_taint_and_authority_for_targets(event, all_affected, eff_kind)
            if taint_err:
                return ReconcileDecision(action="reject_taint", warnings=warnings + [taint_err])

            new_rec.kind = eff_kind
            if new_rec.expires_at and event.kind != "correction":
                base = _nonexpiring_base(cluster)
                if base is not None:
                    if not _check_projected_standing_cap(event, existing_records, set(), clock):
                        return ReconcileDecision(
                            action="reject_standing_cap",
                            warnings=warnings + ["standing_cap_exceeded"],
                        )
                    new_rec.overrides_target = base.id
                    _inherit_address(new_rec, base, event)
                    return _accept(new_rec, override_target=base.id, warnings=warnings)

            new_ts = _ts(obs_iso)
            newest_old_ts = max(_ts(peer.observed_at) for peer in cluster)
            min_old_auth = min(_auth(peer.source_type) for peer in cluster)
            max_old_auth = max(_auth(peer.source_type) for peer in cluster)
            new_auth = _auth(event.source_type)
            can_supersede = (
                event.kind == "correction"
                or (new_ts > newest_old_ts and new_auth >= max_old_auth and (from_hit or transition or delta))
                or (new_auth > max_old_auth and (from_hit or transition or delta))
            )
            if new_ts < newest_old_ts and event.kind != "correction" and new_auth <= min_old_auth:
                return ReconcileDecision(
                    action="reject_stale_head",
                    warnings=warnings + ["stale_implicit_write"],
                )
            if can_supersede:
                if not _check_projected_standing_cap(event, existing_records, seen_aff, clock):
                    return ReconcileDecision(
                        action="reject_standing_cap",
                        warnings=warnings + ["standing_cap_exceeded"],
                    )
                _inherit_address(new_rec, best_old, event)
                updated = []
                superseded_ids = []
                already = {new_rec.id}
                for peer in cluster:
                    m_upd, m_ids = _apply_supersede(
                        peer, new_rec, by_id, by_lower, existing_records, event, clock
                    )
                    for item in m_upd:
                        if item.id not in already:
                            updated.append(item)
                            already.add(item.id)
                    for sid in m_ids:
                        if sid not in superseded_ids:
                            superseded_ids.append(sid)
                new_rec.supersedes = best_old.id
                return _accept(new_rec, updated=updated, superseded_ids=superseded_ids, warnings=warnings)

            updated = []
            conflict_ids = []
            for peer in cluster:
                cloned = _mark_disputed_pair(peer, new_rec)
                updated.append(cloned)
                conflict_ids.append(cloned.id)
            conflict_ids.append(new_rec.id)
            return ReconcileDecision(
                action="dispute",
                new_record=new_rec,
                updated_existing=updated,
                conflict_ids=conflict_ids,
                warnings=warnings,
            )

    if not _check_projected_standing_cap(event, existing_records, set(), clock):
        return ReconcileDecision(
            action="reject_standing_cap",
            warnings=warnings + ["standing_cap_exceeded"],
        )

    return _accept(new_rec, warnings=warnings)


def _dedup_preserve(items: list[str]) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for item in items:
        if item and item not in seen:
            out.append(item)
            seen.add(item)
    return out


def resolve_dispute(
    left: TruthRecord,
    right: TruthRecord,
    resolution: ConflictResolution,
    timestamp: str,
    *,
    all_records: list[TruthRecord] | None = None,
) -> tuple[list[TruthRecord], list[str]]:
    try:
        ts_val = parse_iso_utc(timestamp)
    except TruthValidationError as exc:
        raise TruthValidationError(f"invalid dispute timestamp: {timestamp!r}") from exc
    if ts_val is None:
        raise TruthValidationError("dispute timestamp is required")
    ts = format_iso_utc(ts_val)
    if resolution not in VALID_CONFLICT_RESOLUTIONS:
        raise TruthValidationError(f"invalid conflict resolution: {resolution!r}")
    if (
        left.id == right.id
        or left.status != "disputed"
        or right.status != "disputed"
        or right.id not in left.conflicts_with
        or left.id not in right.conflicts_with
    ):
        raise TruthValidationError("both records must be live mutually disputed peers")

    live_disputed_map: dict[str, TruthRecord] = {}
    if all_records is not None:
        for rec in all_records:
            if (
                rec.id not in (left.id, right.id)
                and rec.space == left.space
                and rec.status == "disputed"
            ):
                live_disputed_map[rec.id] = rec

    left_conflicts_set = set(left.conflicts_with)
    right_conflicts_set = set(right.conflicts_with)
    related_peers: list[TruthRecord] = [
        peer
        for peer in live_disputed_map.values()
        if (
            left.id in peer.conflicts_with
            or right.id in peer.conflicts_with
            or peer.id in left_conflicts_set
            or peer.id in right_conflicts_set
        )
    ]

    left_c = _clone(left)
    right_c = _clone(right)

    if resolution in ("keep_left", "keep_right"):
        winner_orig, loser_orig = (left, right) if resolution == "keep_left" else (right, left)
        winner_c, loser_c = (left_c, right_c) if resolution == "keep_left" else (right_c, left_c)
        winner_conflicts_set = set(winner_orig.conflicts_with)

        loser_c.status = "superseded"
        loser_c.superseded_by = winner_c.id
        loser_c.conflicts_with = []
        loser_c.updated_at = ts

        mutated_peers: list[TruthRecord] = []
        peers_listing_winner: list[str] = []
        for peer in related_peers:
            conflicted_with_winner = (
                winner_orig.id in peer.conflicts_with or peer.id in winner_conflicts_set
            )
            new_conflicts: list[str] = []
            for pid in peer.conflicts_with:
                if pid == peer.id or pid == loser_orig.id:
                    continue
                if pid == winner_orig.id:
                    if conflicted_with_winner:
                        new_conflicts.append(pid)
                elif pid in live_disputed_map:
                    new_conflicts.append(pid)
            if conflicted_with_winner and winner_orig.id not in new_conflicts:
                new_conflicts.append(winner_orig.id)
            new_conflicts = _dedup_preserve(new_conflicts)
            if winner_orig.id in new_conflicts:
                peers_listing_winner.append(peer.id)
            new_status = "disputed" if new_conflicts else "active"
            if new_conflicts != list(peer.conflicts_with) or new_status != peer.status:
                peer_c = _clone(peer)
                peer_c.conflicts_with = new_conflicts
                peer_c.status = new_status
                peer_c.updated_at = ts
                mutated_peers.append(peer_c)

        remaining_for_winner = [
            pid
            for pid in winner_orig.conflicts_with
            if pid != winner_orig.id
            and pid != loser_orig.id
            and (all_records is None or pid in live_disputed_map)
        ]
        for pid in peers_listing_winner:
            if pid not in remaining_for_winner:
                remaining_for_winner.append(pid)
        remaining_for_winner = _dedup_preserve(remaining_for_winner)

        winner_c.conflicts_with = remaining_for_winner
        winner_c.status = "disputed" if remaining_for_winner else "active"
        winner_c.updated_at = ts
        return [left_c, right_c, *mutated_peers], []

    if resolution == "both_true":
        rem_left = [
            pid
            for pid in left.conflicts_with
            if pid != left.id
            and pid != right.id
            and (all_records is None or pid in live_disputed_map)
        ]
        rem_right = [
            pid
            for pid in right.conflicts_with
            if pid != right.id
            and pid != left.id
            and (all_records is None or pid in live_disputed_map)
        ]
        for peer in related_peers:
            if left.id in peer.conflicts_with and peer.id not in rem_left:
                rem_left.append(peer.id)
            if right.id in peer.conflicts_with and peer.id not in rem_right:
                rem_right.append(peer.id)
        left_c.conflicts_with = _dedup_preserve(rem_left)
        left_c.status = "disputed" if left_c.conflicts_with else "active"
        left_c.updated_at = ts
        right_c.conflicts_with = _dedup_preserve(rem_right)
        right_c.status = "disputed" if right_c.conflicts_with else "active"
        right_c.updated_at = ts
        return [left_c, right_c], []

    if resolution == "delete_both":
        mutated_peers = []
        for peer in related_peers:
            new_conflicts = _dedup_preserve(
                [
                    pid
                    for pid in peer.conflicts_with
                    if pid not in (peer.id, left.id, right.id) and pid in live_disputed_map
                ]
            )
            new_status = "disputed" if new_conflicts else "active"
            if new_conflicts != list(peer.conflicts_with) or new_status != peer.status:
                peer_c = _clone(peer)
                peer_c.conflicts_with = new_conflicts
                peer_c.status = new_status
                peer_c.updated_at = ts
                mutated_peers.append(peer_c)
        return mutated_peers, [left.id, right.id]

    raise TruthValidationError(f"unknown conflict resolution: {resolution!r}")


def _bounded_phrase_in(phrase: str, text: str) -> bool:
    if not phrase or not text:
        return False
    return bool(re.search(rf"(?<![a-z0-9_]){re.escape(phrase)}(?![a-z0-9_])", text.lower()))


def _selector_words(text: str) -> list[str]:
    """Keep every alphanumeric token, including single-character identifiers."""
    return [raw.lower() for raw in _TOKEN_RE.findall(text or "")]


_SHORT_STOPWORDS = frozenset({"a", "an", "the", "in", "on", "of", "to", "for", "by", "at", "or", "is", "as"})


def _ordered_tokens_in(tokens: list[str], text: str) -> bool:
    if not tokens or not text:
        return False
    pattern = r"(?<![a-z0-9_])" + r"[\s._/-]+".join(re.escape(t) for t in tokens) + r"(?![a-z0-9_])"
    return bool(re.search(pattern, text.lower()))


def _topic_hit_surface(
    *,
    needle: str,
    needle_lower: str,
    needle_slug: str | None,
    selector_tokens: list[str],
    record_id: str | None,
    project: str | None,
    subject: str | None,
    slot: str | None,
    keys: list[str],
    tags: list[str],
    texts: list[str],
) -> bool:
    if record_id and record_id == needle:
        return True
    if needle_slug and project and normalize_slug(project) == needle_slug:
        return True
    for field in (subject, slot):
        if not field or not needle_slug:
            continue
        slug = normalize_slug(field) or ""
        segments = set(slug.split("."))
        if slug == needle_slug or slug.startswith(needle_slug + ".") or needle_slug in segments:
            return True
    if any(
        (k or "").lower() == needle_lower or (needle_slug and normalize_slug(k) == needle_slug)
        for k in (*keys, *tags)
    ):
        return True
    for text in texts:
        if _bounded_phrase_in(needle_lower, text or ""):
            return True
    if selector_tokens:
        # Compound identifiers containing short tokens (e.g. "Platform A") MUST match in order as a bounded phrase,
        # never via unordered set matching where an unrelated article ("A staging service on Platform B") triggers!
        has_short_or_stop = len(selector_tokens) >= 2 and any(
            len(tok) <= 2 or tok in _SHORT_STOPWORDS for tok in selector_tokens
        )
        if has_short_or_stop:
            for surf in (project or "", subject or "", slot or "", *keys, *tags, *texts):
                if _ordered_tokens_in(selector_tokens, surf):
                    return True
            return False
        surface_text = " ".join(
            [project or "", subject or "", slot or "", *keys, *tags, *texts]
        )
        surface_tokens = set(_selector_words(surface_text))
        if all(tok in surface_tokens for tok in selector_tokens):
            return True
    return False


def match_records_for_topic_forget(
    records: list[TruthRecord],
    topic: str,
    *,
    extra_texts_by_id: dict[str, list[str]] | None = None,
) -> list[TruthRecord]:
    needle = (topic or "").strip()
    if not needle:
        return []
    needle_lower = needle.lower()
    needle_slug = normalize_slug(needle)
    selector_tokens = _selector_words(needle)

    matched: list[TruthRecord] = []
    seen: set[str] = set()
    for rec in records:
        if rec.status == "forgotten":
            continue
        texts: list[str] = [rec.title or "", rec.body or ""]
        next_step = getattr(rec, "next_step", None)
        if next_step:
            texts.append(str(next_step))
        if extra_texts_by_id:
            extra = extra_texts_by_id.get(rec.id)
            if extra:
                if isinstance(extra, str):
                    texts.append(extra)
                elif isinstance(extra, (list, tuple, set)):
                    texts.extend(str(x) for x in extra if x)
                else:
                    texts.append(str(extra))
        hit = _topic_hit_surface(
            needle=needle,
            needle_lower=needle_lower,
            needle_slug=needle_slug,
            selector_tokens=selector_tokens,
            record_id=rec.id,
            project=rec.project_id,
            subject=rec.subject,
            slot=rec.slot,
            keys=list(rec.keys),
            tags=list(rec.tags),
            texts=texts,
        )
        if hit and rec.id not in seen:
            matched.append(rec)
            seen.add(rec.id)
    return matched


def match_facts_for_topic_forget(facts: list[dict], topic: str) -> list[dict]:
    needle = (topic or "").strip()
    if not needle:
        return []
    needle_lower = needle.lower()
    needle_slug = normalize_slug(needle)
    selector_tokens = _selector_words(needle)

    matched: list[dict] = []
    seen: set[str] = set()
    for idx, fact in enumerate(facts):
        status = str(fact.get("status") or "")
        if status == "forgotten":
            continue
        raw_id = str(fact.get("id") or "")
        ov_id = str(fact.get("override_id") or "")
        is_override = bool(ov_id or fact.get("is_override") or raw_id.startswith("ov-"))
        resolved_ov_id = ov_id or raw_id

        key = str(fact.get("key") or fact.get("fact_key") or raw_id or "")
        project = str(fact.get("project_id") or fact.get("project") or "")
        subject = str(fact.get("subject") or fact.get("key") or fact.get("fact_key") or "")
        slot = str(fact.get("slot") or "")
        tags_raw = fact.get("tags") or []
        keys_raw = fact.get("keys") or []
        tags = [str(x) for x in tags_raw] if isinstance(tags_raw, (list, tuple)) else []
        keys = [str(x) for x in keys_raw] if isinstance(keys_raw, (list, tuple)) else []

        extra_ov = fact.get("override_texts") or []
        if isinstance(extra_ov, str):
            extra_ov_list = [extra_ov]
        elif isinstance(extra_ov, (list, tuple, set)):
            extra_ov_list = [str(x) for x in extra_ov if x]
        else:
            extra_ov_list = []

        extra_raw = fact.get("extra_texts") or []
        if isinstance(extra_raw, str):
            extra_texts_list = [extra_raw]
        elif isinstance(extra_raw, (list, tuple, set)):
            extra_texts_list = [str(x) for x in extra_raw if x]
        else:
            extra_texts_list = []

        texts = [
            str(fact.get("value") or ""),
            str(fact.get("quote") or ""),
            str(fact.get("unit") or ""),
            str(fact.get("title") or ""),
            str(fact.get("body") or ""),
            *extra_ov_list,
            *extra_texts_list,
            key,
        ]
        hit = _topic_hit_surface(
            needle=needle,
            needle_lower=needle_lower,
            needle_slug=needle_slug,
            selector_tokens=selector_tokens,
            record_id=(resolved_ov_id if is_override and resolved_ov_id else (key or None)),
            project=project or None,
            subject=subject or None,
            slot=slot or None,
            keys=keys,
            tags=tags,
            texts=texts,
        )
        space_val = str(fact.get("space", ""))
        if is_override:
            ident = (
                f"ov:{space_val}:{resolved_ov_id}"
                if resolved_ov_id
                else f"ov:{space_val}:{key}:{idx}"
            )
        else:
            ident = f"{space_val}:{key}"
        if hit and ident not in seen:
            matched.append(fact)
            seen.add(ident)
    return matched
