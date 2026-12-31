"""Evidence and validation rules for brain_remember.

Every memory kept from chat must quote at least five consecutive words the user
actually typed in the current conversation. When an owner name is set, the
attribution rule also refuses facts that put words or a decision in the owner's
mouth without quoting those words.
"""
from __future__ import annotations

import hashlib
import re
from datetime import date, datetime

MIN_QUOTE_WORDS = 5
MAX_QUOTE_CHARS = 600
MAX_FACT_CHARS = 2000
MAX_TITLE_CHARS = 120
MAX_VALUE_CHARS = 200
MAX_KEY_CHARS = 120
KINDS = (
    "note",
    "fact",
    "decision",
    "preference",
    "constraint",
    "process",
    "learning",
    "gotcha",
    "reference",
    "question",
    "action",
    "episode",
)
FACT_KEY_RE = re.compile(r"^[a-z][a-z0-9_]*(\.[a-z][a-z0-9_]*)+$")

_SPACE = re.compile(r"\s+")
_QUOTES = str.maketrans({"‘": "'", "’": "'", "“": '"', "”": '"', "\u00a0": " "})
_QUOTED_SPAN = re.compile(r'"[^"]*"|\'[^\']*\'')
_ATTRIBUTION_VERBS = (
    "said",
    "stated",
    "claimed",
    "decided",
    "agreed",
    "approved",
    "confirmed",
    "told",
    "asked",
    "promised",
    "chose",
    "ordered",
    "instructed",
    "insisted",
    "rejected",
    "refused",
    "declined",
    "committed",
    "wants",
    "wanted",
    "thinks",
    "thought",
    "believes",
    "believed",
    "prefers",
    "preferred",
    "signed off",
)
_ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}(?:[T ]\d{2}:\d{2}(?::\d{2})?(?:Z|[+-]\d{2}:\d{2})?)?$")


def normalise(text: str) -> str:
    """Whitespace collapsed, curly quotes straightened, case folded."""
    return _SPACE.sub(" ", str(text or "").translate(_QUOTES)).strip().casefold()


def find_quote(quote: str, messages: list[str]) -> str | None:
    """The most recent message that contains the quote, or None."""
    needle = normalise(quote)
    if not needle:
        return None
    for message in reversed(messages):
        if needle in normalise(message):
            return message
    return None


def quote_problem(quote: str) -> str | None:
    words = normalise(quote).split()
    if len(words) < MIN_QUOTE_WORDS:
        return f"quote at least {MIN_QUOTE_WORDS} consecutive words of the user's own message (got {len(words)})"
    if len(quote) > MAX_QUOTE_CHARS:
        return f"the quote is longer than {MAX_QUOTE_CHARS} characters; quote the sentence that carries the fact"
    return None


def key_problem(key: str) -> str | None:
    if len(key) > MAX_KEY_CHARS or not FACT_KEY_RE.fullmatch(key):
        return (
            "a fact key is two or more lower-case dotted parts of letters, digits and underscores, such as "
            "office.brisbane.lease_move_date"
        )
    return None


def expiry_problem(expires_at: str | None) -> str | None:
    """Validate an optional ISO-8601 expiry date/timestamp."""
    raw = str(expires_at or "").strip()
    if not raw:
        return None
    if not _ISO_DATE_RE.fullmatch(raw):
        return "expires_at must be an ISO date or UTC timestamp like 2027-02-01 or 2027-02-01T12:00:00Z"
    try:
        if len(raw) == 10:
            date.fromisoformat(raw)
        else:
            datetime.fromisoformat(raw.replace("Z", "+00:00"))
    except ValueError:
        return "expires_at is not a valid calendar date or timestamp"
    return None


def normalize_expires_at(expires_at: str | None) -> str | None:
    raw = str(expires_at or "").strip()
    if not raw:
        return None
    if len(raw) == 10:
        return f"{raw}T23:59:59Z"
    return raw


def normalize_triggers(raw: object) -> tuple[str, ...]:
    if raw is None:
        return ()
    if isinstance(raw, str):
        parts = re.split(r"[,;\n]+", raw)
    elif isinstance(raw, (list, tuple, set)):
        parts = [str(x) for x in raw]
    else:
        parts = [str(raw)]
    out: list[str] = []
    seen: set[str] = set()
    for part in parts:
        cleaned = _SPACE.sub(" ", part).strip().casefold()
        if len(cleaned) >= 2 and cleaned not in seen:
            seen.add(cleaned)
            out.append(cleaned)
    return tuple(out[:12])


def attribution_problem(fact: str, quote: str, principal_name: str | None) -> str | None:
    """Refuse facts that put words or a decision in the owner's mouth without quoting those words."""
    owner = _SPACE.sub(" ", str(principal_name or "")).strip()
    if not owner:
        return None
    candidates: list[str] = [owner.casefold()]
    first = owner.split()[0].casefold()
    if len(first) >= 2 and first not in candidates:
        candidates.append(first)
    # Remove explicit quoted spans from the fact before checking for unquoted attribution.
    unquoted = _QUOTED_SPAN.sub(" ", str(fact or "").translate(_QUOTES))
    unquoted_norm = normalise(unquoted)
    quote_norm = normalise(quote)
    names_pat = "|".join(re.escape(c) for c in sorted(candidates, key=len, reverse=True))
    verbs_pat = "|".join(re.escape(v) for v in _ATTRIBUTION_VERBS)
    pattern = re.compile(rf"\b(?:{names_pat})\b(?:\s+[a-z0-9'_-]+){{0,2}}\s+\b({verbs_pat})\b")
    for match in pattern.finditer(unquoted_norm):
        verb = match.group(1)
        if not re.search(rf"\b{re.escape(verb)}\b", quote_norm):
            return (
                f"fact attributes words or a decision to {owner} without quoting those words. "
                "Reword neutrally (what is true, not who decided or said it), or quote the user's exact words."
            )
    return None


def slug(text: str, limit: int = 60) -> str:
    out = re.sub(r"[^a-z0-9]+", "-", str(text or "").casefold()).strip("-")
    return out[:limit].strip("-") or "note"


def digest(*parts: str, size: int = 6) -> str:
    return hashlib.sha256("\x1f".join(parts).encode("utf-8")).hexdigest()[:size]


def source_id(session_id: str, message: str) -> str:
    return f"src-hermes-{digest(session_id, message, size=12)}"


def record_id(title: str, today: date, session_id: str, quote: str) -> str:
    return f"rec-{slug(title, 50)}-{today.strftime('%Y%m%d')}-{digest(session_id, quote)}"


def claim_id(session_id: str, key: str, value: str, quote: str) -> str:
    return f"rec-fact-{digest(session_id, key, value, quote, size=12)}"


def person_id(display_name: str) -> str:
    return f"per-{slug(display_name, 50)}"
