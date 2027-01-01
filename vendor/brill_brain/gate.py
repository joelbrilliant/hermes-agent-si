"""Stage-2 precision admission gate, cached in-vault IDF, three-surface candidate indexing,
dual-mode admission, and atomic UTF-8 budget packing for brill-brain v0.2.

Pure Python stdlib, read-only SQLite access, zero helper LLMs, zero vector stores.
"""
from __future__ import annotations

import json
import math
import re
import sqlite3
import threading
import time
from collections import Counter, OrderedDict, defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from brill_brain import truth, wording
from brill_brain.config import ConfigError, load_config
from brill_brain.store import connect_ro

RecallMode = Literal["auto_turn", "explicit_recall"]

MAX_STANDING_TOKENS = truth.MAX_STANDING_TOKENS
AUTO_TURN_MAX_TOKENS = 250
EXPLICIT_RECALL_MAX_TOKENS = 600
DEFAULT_AUTO_TURN_ITEMS = 3
DEFAULT_EXPLICIT_RECALL_ITEMS = 5
IDF_CACHE_MAX_ENTRIES = 64

# Collapsed human-facing not_loaded buckets shared with preview.py.
PREVIEW_NOT_LOADED_BUCKETS: tuple[str, ...] = (
    "expired",
    "superseded",
    "inbox",
    "tentative",
    "disputed",
    "forgotten",
    "out_of_scope",
    "below_gate",
    "budget",
)

_NOT_LOADED_BUCKET_MAP: dict[str, str] = {
    "expired": "expired",
    "not_yet_valid": "expired",
    "invalid_timestamp": "expired",
    "superseded": "superseded",
    "overridden_base": "superseded",
    "temporarily_overridden": "superseded",
    "orphaned_override": "superseded",
    "support_invalidated": "superseded",
    "closed": "superseded",
    "inbox": "inbox",
    "tentative": "tentative",
    "disputed": "disputed",
    "forgotten": "forgotten",
    "retracted": "forgotten",
    "redacted": "forgotten",
    "out_of_scope": "out_of_scope",
    "unbound_scope": "out_of_scope",
    "below_gate": "below_gate",
    "utility_task": "below_gate",
    "flood_guard": "below_gate",
    "focus_mismatch": "below_gate",
    "episode_suppressed": "below_gate",
    "budget": "budget",
}

# Generic boilerplate space/project names that must never act as standalone entity anchors.
_GENERIC_PROJECT_NAMES = frozenset({"", "general", "personal", "work", "default", "misc", "other"})
_PERSONAL_SLOT_PREFIXES = frozenset({"user", "person", "me", "self", "pref", "prefs", "personal", "profile"})

# Whole-token identifier extractor (enforces boundaries so c1 never matches c10).
_WHOLE_IDENT_RE = re.compile(r"(?<![A-Za-z0-9_.-])[A-Za-z0-9][A-Za-z0-9_.-]*(?![A-Za-z0-9_.-])")
_CODE_OR_VERSION_RE = re.compile(
    r"^(?:\d+(?:\.\d+)*|[A-Z]{1,4}[-_]\d+[A-Za-z0-9-]*|v\d+(?:\.\d+)+|--[a-z0-9-]+)$"
)
_PURE_NUM_RE = re.compile(r"^\d+(?:[.,:/-]\d+)*$")
_FIRST_PERSON_RE = re.compile(r"\b(?:i|i'm|i've|i'd|i'll|my|me|mine|myself)\b", re.I)

# Extra contraction guard in case raw tokens reach gate helpers directly.
_EXTRA_CONTRACTIONS = frozenset({
    "cant", "wont", "dont", "doesnt", "didnt", "isnt", "arent", "wasnt", "werent",
    "havent", "hasnt", "hadnt", "shouldnt", "wouldnt", "couldnt", "mustnt", "lets",
    "im", "ive", "ill", "id", "youre", "youve", "youll", "youd", "were", "weve",
    "well", "wed", "theyre", "theyve", "theyll", "theyd", "hes", "shes", "its",
    "whats", "whos", "wheres", "whens", "whys", "hows", "thats", "theres", "heres",
})

# Substantive memory cues that override utility-task detection.
# Bare pronouns (my/our/we) alone do NOT override.
_MEMORY_CUE_RE = re.compile(
    r"\b(?:"
    r"remember|recall|saved|stored|did we|do we|have we|were we|should we|"
    r"we decided|we agreed|we approved|we set|we chose|we picked|we use|"
    r"prefer|preference|preferences|decided|decision|decisions|approved|"
    r"policy|policies|constraint|constraints|rule|rules|status of|"
    r"what do we know|tell me about|backout|rollback|must still work|still support|"
    r"oldest\b.{0,30}\b(?:still work|support|compatible|compatibility)"
    r")\b",
    re.I,
)

_ENTITY_INSPECT_RE = re.compile(
    r"\b(?:what do we know about|tell me about|status of|overview of|summary of|catch me up on|notes on)\b",
    re.I,
)

# Mechanical transforms, formatting, counting, sorting, generic generation, greetings.
_HARD_UTILITY_RES = (
    re.compile(r"^\s*(?:hi|hey|hello|thanks|thank you|ok|okay|cheers|bye|goodbye|good (?:morning|afternoon|evening))[!.?,\s]*$", re.I),
    re.compile(r"\b(?:alphabeti[sz]e|sort\b.{0,40}\balphabetically|in alphabetical order)\b", re.I),
    re.compile(r"\bcount\s+(?:the\s+)?(?:words|characters|chars|letters|lines|tokens|items|vowels)\b", re.I),
    re.compile(r"\breverse\s+(?:this|the|that|these|a)\s+(?:string|text|word|sentence|list|array|order)\b", re.I),
    re.compile(r"\btranslate\b.{1,80}\b(?:into|to)\s+[A-Za-z]+", re.I),
    re.compile(r"\bconvert\b.{1,60}\b(?:to|into)\s+(?:a\s+|an\s+)?(?:markdown|json|yaml|csv|xml|html|plain text|text|lowercase|uppercase|celsius|fahrenheit|km|miles|kg|lbs|utc|hex|binary)\b", re.I),
    re.compile(r"\bcompare\s+(?:the\s+)?(?:[\w-]+\s+and\s+[\w-]+\s+)?(?:logos?|strings?|two\s+(?:strings?|lists?|numbers?|texts?)|emblems?|icons?)\b", re.I),
    re.compile(r"\b(?:write|compose|generate|create)\s+(?:a|an|me\s+a|me\s+an)\s+(?:(?:python|javascript|typescript|rust|go|sql|bash|shell|perl|ruby)\s+)?(?:haiku|poem|limerick|sonnet|joke|riddle|regex|regular expression|generic\s+\w+)\b", re.I),
    re.compile(r"\b(?:rename\s+(?:this|the)\s+variable|fix\s+(?:this|the)\s+typo|base64\s+(?:encode|decode)|url[- ]?encode|minify|prettify)\b", re.I),
    re.compile(
        r"\b(?:format|reformat|pretty[- ]?print|beautify|validate|indent|reindent|lint|parse|escape|unescape|serialize|deseriali[sz]e|compact)\s+"
        r"(?:(?:this|the|that|my|these)\s+)?(?:following\s+)?"
        r"(?:json|yaml|yml|xml|csv|tsv|sql|html|css|toml|markdown|code|snippet|payload|object|blob)\b",
        re.I,
    ),
    re.compile(
        r"\b(?:is\s+this|check\s+if\s+this)\s+(?:json|yaml|yml|xml|csv|tsv|sql|html|css|toml)\s+(?:is\s+)?valid\b",
        re.I,
    ),
)

# Textbook how-to / coding / general-knowledge explainers (overridden by explicit vault anchors or memory cues).
_TEXTBOOK_UTILITY_RES = (
    re.compile(
        r"^\s*how\s+(?:do\s+i|to|can\s+i)\s+"
        r"(?:write|implement|parse|sort|convert|format|animate|build|create|center|centre|"
        r"reverse|filter|debounce|retry|configure|style|debug|install|compile|escape|split|join|merge|rebase|query|serialize|validate)\b",
        re.I,
    ),
    re.compile(r"^\s*explain\s+(?:how|what|why|the\s+difference)\b", re.I),
    re.compile(r"^\s*what\s+(?:is|are)\s+(?:a|an|the\s+difference\s+between)\b", re.I),
    re.compile(r"^\s*how\s+does\s+(?:a|an)\s+[a-z0-9_-]+\b", re.I),
    re.compile(
        r"^\s*how\s+do\s+i\s+(?:check|find|list|inspect|measure)\b.{1,50}\b(?:in|on)\s+(?:zsh|bash|macos|linux|shell|terminal|git)\b",
        re.I,
    ),
    re.compile(
        r"^\s*why\s+did\s+my\s+git\s+(?:rebase|merge|push|pull|checkout|cherry-pick)\b",
        re.I,
    ),
    re.compile(
        r"\b(?:write|give\s+me|show\s+me)\s+(?:a|an)\s+"
        r"(?:python|javascript|typescript|rust|go|sql|css|html|bash|shell|docker|dockerfile|http|json|yaml)\s+"
        r"(?:function|script|decorator|snippet|query|grid|example|sample|loop|class|template|one-liner|regex|regular expression|pattern)\b",
        re.I,
    ),
)

# Query-side only dev vocabulary for detecting generic coding tutorials (NEVER used to strip stored records!).
_QUERY_DEV_WORDS = frozenset({
    "python", "javascript", "typescript", "rust", "golang", "java", "css", "html", "sql",
    "json", "yaml", "xml", "http", "https", "rest", "graphql", "docker", "dockerfile",
    "git", "regex", "decorator", "retry", "requests", "status", "code", "codes",
    "grid", "flexbox", "spinner", "animate", "animation", "algorithm", "binary",
    "search", "array", "string", "dict", "list", "function", "async", "await",
    "thread", "mutex", "pointer", "borrow", "checker", "query", "join", "index",
    "branch", "rebase", "merge", "commit", "layer", "layers", "cache", "caching",
})

# Universal wh-focus patterns (100% domain-agnostic English syntax).
_WHERE_RE = re.compile(r"\bwhere(?:'s|\s+(?:is|are|was|were|do|does|did|should|can|could|will|would|to))\b", re.I)
_WHEN_RE = re.compile(
    r"(?:(?:^|[?!.;]\s*)|\b(?:know|tell\s+me|remind\s+me|check|remember|ask)\s+)"
    r"when(?:'s|\s+(?:is|are|was|were|do|does|did|should|can|could|will|would|to))\b",
    re.I,
)
_WHO_ROLE_RE = re.compile(
    r"\bwho(?:'s|\s+(?:is|are|was|were|will\s+be|acts\s+as|serves\s+as))\s+"
    r"(?:the\s+|a\s+|an\s+|our\s+|my\s+)?([A-Za-z0-9][A-Za-z0-9\s_-]{0,48}?)"
    r"(?:\s+(?:for|of|on|in|to|at|with|regarding|about|when|if)\b|[?.!,]|$)",
    re.I,
)
_WHO_AUTH_VERB_RE = re.compile(
    r"\bwho(?:'s|\s+(?:is|are|was|were|may|can|should))\s+"
    r"(?:authorised|authorized|allowed|permitted|supposed|assigned|responsible|eligible|able)\s+"
    r"(?:to|for)\s+([a-z]{2,24})\b",
    re.I,
)
_WHO_DOES_GERUND_RE = re.compile(
    r"\bwho\s+(?:does|did|handles|runs|performs)\s+(?:the\s+|our\s+|my\s+)?([a-z]{3,24}ing)\b",
    re.I,
)
_WHO_VERB_RE = re.compile(
    r"\bwho\s+(?:owns|approves|reviews|leads|manages|maintains|runs|handles|sponsors|authors|signs|"
    r"made|makes|built|builds|crafted|crafts|sews|stitches|operates|tends|keeps|carries|drives|flies|pilots|plays)\b",
    re.I,
)
_WHAT_WHICH_DIRECT_RE = re.compile(
    r"\b(?:what|which)\s+([A-Za-z0-9][A-Za-z0-9\s_-]{0,56}?)\s+"
    r"(?:did|do|does|is|are|was|were|should|would|could|can|will|must|has|have|had)\b",
    re.I,
)
_WHAT_COPULA_NP_RE = re.compile(
    r"\b(?:what(?:'s|\s+(?:is|are|was|were))|which\s+(?:is|are))\s+"
    r"(?:the\s+|our\s+|my\s+|a\s+|an\s+)?([A-Za-z0-9][A-Za-z0-9\s_-]{0,64}?)"
    r"(?:\s+(?:for|of|if|when|in|on|to|at|from|with|about|called|named)\b|[?.!,]|$)",
    re.I,
)
_WHAT_MEAS_VERB_RE = re.compile(
    r"\bwhat\s+(?:do|does|did|will|would)\b.{1,56}?\b(weigh|cost|measure|hold)\b",
    re.I,
)
_WHAT_MEAS_VERB_MAP: dict[str, str] = {
    "weigh": "weight",
    "cost": "cost",
    "measure": "size",
    "hold": "capacity",
}
_GENERIC_MODIFIER_WORDS = frozenset({
    "approved", "confirmed", "current", "active", "chosen", "preferred", "usual",
    "standard", "default", "official", "new", "old", "latest", "main", "primary",
    "total", "final", "valid", "live", "saved", "stored", "known", "open", "pending",
    "exact", "actual", "normal", "regular", "routine", "expected", "required",
})
_ANY_NUMBER_RE = re.compile(r"\b\d+(?:\.\d+)?\b")
_TELL_GIVE_NP_RE = re.compile(
    r"\b(?:tell\s+me|give\s+me|show\s+me|name|state)\s+"
    r"(?:the\s+|our\s+|my\s+)?([A-Za-z0-9][A-Za-z0-9\s_-]{0,48}?)\s+(?:of|for)\b",
    re.I,
)
_WHAT_AS_THE_NP_RE = re.compile(
    r"\b(?:what|which)\b.{0,32}?\b(?:as|for|to|of)\s+(?:the\s+|our\s+|my\s+)?([A-Za-z0-9][A-Za-z0-9\s_-]{0,64}?)(?:[?.!,]|$)",
    re.I,
)
_WHICH_HEAD_RE = re.compile(r"\bwhich\s+(?:of\s+the\s+)?([A-Za-z][A-Za-z0-9_-]{2,32})\b", re.I)
_HOW_ADJ_RE = re.compile(
    r"\bhow\s+(heavy|wide|broad|long|tall|high|deep|thick|fast|old|much|many)\b",
    re.I,
)
_HOW_ADJ_TO_HEAD: dict[str, str] = {
    "heavy": "weight",
    "wide": "width",
    "broad": "width",
    "long": "length",
    "tall": "height",
    "high": "height",
    "deep": "depth",
    "thick": "thickness",
    "much": "cost",
    "many": "count",
}
_MEASUREMENT_HEAD_NOUNS = frozenset({
    "weight", "mass", "width", "length", "height", "depth", "thickness",
    "capacity", "volume", "cost", "price", "fee", "rate", "budget", "diameter",
})
_MEASUREMENT_RE = re.compile(
    r"\b\d+(?:\.\d+)?\s*(?:mm|cm|m|km|in|inch|inches|ft|feet|yd|mi|miles|"
    r"mg|g|kg|oz|ounces?|lb|lbs|pounds?|ml|l|litres?|liters?|gal|gallons?|"
    r"%|florins?|usd|aud|eur|gbp|nok|hz|khz|mhz|ghz|w|kw|v|mb|gb|tb|ms|sec|min|hr|hours?)\b"
    r"|(?:[$€£]\s*\d+(?:\.\d+)?)",
    re.I,
)
_ALIAS_DEF_RE = re.compile(
    r"\b([A-Za-z][A-Za-z0-9_-]{1,24})\s+"
    r"(?:is\s+(?:short|a\s+nickname|an?\s+alias|an?\s+abbreviation)\s+for|stands\s+for|goes\s+by|aka)\s+"
    r"([A-Z][A-Za-z'-]+(?:\s+[A-Z][A-Za-z'-]+){0,2})",
)

# Universal spatial / location evidence vs clearly non-spatial cosmetic/attribute leaves.
_SPATIAL_TERMS = frozenset({
    "where", "location", "address", "venue", "place", "site", "spot", "point",
    "pickup", "pick", "collect", "collection", "dropoff", "drop", "desk", "seat",
    "room", "hall", "building", "floor", "office", "shop", "store", "warehouse",
    "depot", "station", "gate", "pier", "quay", "bay", "dock", "lobby", "reception",
    "entrance", "door", "street", "road", "avenue", "lane", "park", "square",
    "start", "starts", "starting", "meet", "meets", "meeting", "held", "hosted",
    "located", "region", "zone", "cluster", "endpoint", "url", "host", "server",
    "target", "branch", "repo", "directory", "folder", "path", "shelf", "drawer",
    "locker", "box", "bin", "booth", "counter", "wing", "level", "suite", "studio",
    "clinic", "airport", "terminal", "platform", "wharf", "plaza", "court", "center",
    "centre", "corner", "alley", "campus", "block", "unit", "yard", "garage",
    "filed", "file", "filing", "under", "stored", "archived", "saved", "kept",
    "stowed", "stashed", "hang", "hangs", "hung", "ramp", "chute", "alcove", "hatch",
})
_SPATIAL_PREP_PROPER_RE = re.compile(
    r"\b(?:at|in|on|under|from|via|near|inside|outside|behind|beside|opposite|to)\s+"
    r"(?:the\s+)?(?:[A-Z][A-Za-z0-9_-]*|\d+[A-Za-z]?\b|https?://|/)",
)
_SPATIAL_PREP_LOWER_RE = re.compile(
    r"\b(?:behind|beneath|underneath|beside|inside|outside|opposite|alongside|through)\s+"
    r"(?:the\s+|a\s+|an\s+|my\s+|our\s+)?[a-zA-Z0-9]",
    re.I,
)
_NON_SPATIAL_ATTR_LEAVES = frozenset({
    "finish", "color", "colour", "material", "texture", "size", "width", "height",
    "weight", "price", "cost", "fee", "rate", "budget", "format", "version",
    "runtime", "style", "font", "spelling", "tone", "voice", "count", "limit",
    "cap", "quota", "deadline", "cadence", "frequency", "author", "owner",
    "approver", "lead", "sponsor", "email", "phone", "timezone", "diet",
    "dietary", "allergy", "allergen", "password", "pin", "code", "checksum",
    "template", "label", "name", "title", "description", "summary", "status",
})
_ROLE_WORDS = frozenset({
    "approver", "reviewer", "author", "writer", "creator", "implementer",
    "owner", "lead", "leader", "manager", "director", "head", "chief",
    "sponsor", "champion", "backup", "secondary", "primary", "deputy",
    "delegate", "contact", "coordinator", "maintainer", "admin",
    "administrator", "operator", "editor", "publisher", "signoff", "signer",
    "custodian", "steward", "architect", "advisor", "mentor", "chair",
    "host", "organiser", "organizer", "cover",
})
_SCHEDULE_QUERY_WORDS = frozenset({
    "time", "times", "schedule", "availability", "available", "book", "booking",
    "slot", "slots", "when", "day", "days", "hour", "hours", "calendar",
})
_SCHEDULE_CLAIM_RE = re.compile(
    r"\b(?:monday|mondays|tuesday|tuesdays|wednesday|wednesdays|thursday|thursdays|"
    r"friday|fridays|saturday|saturdays|sunday|sundays|weekday|weekdays|weekend|weekends|"
    r"morning|mornings|afternoon|afternoons|evening|evenings|"
    r"\d{1,2}:\d{2}|\d{1,2}\s*(?:am|pm))\b",
    re.I,
)
_CONCRETE_TEMPORAL_TERMS = frozenset({
    "when", "date", "dates", "deadline", "deadlines", "due", "schedule",
    "scheduled", "cadence", "frequency", "timeline", "eta", "window",
    "morning", "mornings", "afternoon", "afternoons", "evening", "evenings",
    "weekday", "weekdays", "weekend", "weekends", "midnight", "noon",
    "monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday",
    "january", "february", "march", "april", "june", "july",
    "august", "september", "october", "november", "december",
    "expiry", "expires", "cutoff", "calendar",
})
_PERIOD_MODIFIER_TERMS = frozenset({
    "time", "times", "timing", "hour", "hours", "minute", "minutes",
    "day", "days", "week", "weeks", "fortnight", "month", "months",
    "quarter", "quarterly", "year", "yearly", "annual", "annually",
    "daily", "weekly", "biweekly", "monthly", "nightly", "hourly",
})
_TEMPORAL_TERMS = _CONCRETE_TEMPORAL_TERMS | _PERIOD_MODIFIER_TERMS
_TEMPORAL_HEAD_NOUNS = frozenset({
    "date", "deadline", "due", "schedule", "cadence", "frequency", "timeline", "eta", "expiry", "cutoff",
})
_TEMPORAL_EXPR_RE = re.compile(
    r"(?:\b20\d{2}-\d{2}(?:-\d{2})?\b"
    r"|\b\d{1,2}/\d{1,2}/\d{2,4}\b"
    r"|\bQ[1-4]\s*20\d{2}\b"
    r"|\b(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\s+\d{1,2}\b"
    r"|\b\d{1,2}\s+(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\b"
    r"|\b(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\s+\d{4}\b"
    r"|\b(?:every|each)\s+(?:day|week|month|year|quarter|morning|afternoon|evening|weekday|weekend|monday|tuesday|wednesday|thursday|friday|saturday|sunday)\b)",
    re.I,
)
_NON_TEMPORAL_ATTR_LEAVES = frozenset({
    "author", "owner", "approver", "reviewer", "lead", "leader", "sponsor",
    "manager", "writer", "creator", "maintainer", "admin", "contact",
    "color", "colour", "finish", "material", "texture", "size", "width",
    "height", "weight", "price", "cost", "fee", "rate", "budget", "format",
    "checksum", "hash", "version", "runtime", "style", "font", "spelling",
    "tone", "voice", "email", "phone", "address", "location", "venue",
    "region", "url", "endpoint", "password", "pin", "code", "diet",
    "dietary", "allergy", "allergen", "name", "title", "label", "limit",
    "cap", "quota", "count",
})
_STRICT_CONCRETE_ATTR_NOUNS = frozenset({
    "date", "deadline", "due", "schedule", "cadence", "frequency", "timeline", "expiry", "eta", "cutoff",
    "budget", "price", "cost", "fee", "rate", "salary", "revenue", "quota", "cap", "limit", "ceiling", "count",
    "format", "font", "spelling", "tone", "voice", "template", "encoding", "schema",
    "checksum", "hash", "digest", "signature", "token", "code", "pin", "password",
    "owner", "approver", "reviewer", "author", "writer", "lead", "leader", "manager", "sponsor",
    "maintainer", "admin", "contact", "coordinator", "backup", "delegate", "custodian",
    "version", "runtime", "interpreter", "engine", "model", "tier", "license", "licence",
    "target", "region", "zone", "cluster", "endpoint", "url", "host", "server", "port", "branch", "repo", "path", "directory",
    "location", "address", "venue", "room", "floor", "desk", "seat", "gate", "terminal", "pickup", "dropoff",
    "color", "colour", "finish", "material", "size", "width", "height", "weight", "mass", "dimension", "dimensions",
    "capacity", "volume", "length", "depth", "diameter", "thickness", "name", "names",
    "email", "phone", "timezone", "diet", "dietary", "allergy", "allergen",
    "lane", "channel", "queue", "bucket", "namespace", "environment", "env",
    "priority", "severity", "sla", "slo", "retention", "ttl", "timeout",
})
_POLICY_UMBRELLA_NOUNS = frozenset({
    "policy", "policies", "rule", "rules", "guideline", "guidelines",
    "protocol", "procedure", "standard", "requirement", "constraint",
})
_NON_POLICY_ATTR_LEAVES = frozenset({
    "author", "owner", "approver", "reviewer", "lead", "sponsor", "manager",
    "color", "colour", "finish", "material", "size", "weight", "address",
    "location", "venue", "email", "phone", "checksum", "hash", "date", "deadline",
})
_NON_ENTITY_PROPER_WORDS = frozenset({
    "monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday",
    "mon", "tue", "tues", "wed", "thu", "thur", "thurs", "fri", "sat", "sun",
    "january", "february", "march", "april", "may", "june", "july",
    "august", "september", "october", "november", "december",
    "jan", "feb", "mar", "apr", "jun", "jul", "aug", "sep", "sept", "oct", "nov", "dec",
    "utc", "gmt", "est", "edt", "cst", "cdt", "mst", "mdt", "pst", "pdt",
    "aest", "aedt", "bst", "cet", "cest", "ist", "jst", "nzst", "nzdt", "iana", "posix",
    "english", "australian", "british", "american", "french", "spanish",
    "german", "japanese", "chinese", "italian", "portuguese", "korean",
    "markdown", "csv", "tsv", "toml", "ini", "pdf", "svg", "png", "jpg", "jpeg", "webp",
    "utf", "ascii", "iso", "rfc", "tls", "ssl", "ssh", "dns", "tcp", "udp",
    "jwt", "oauth", "oidc", "saml", "rbac", "soc", "hipaa", "gdpr", "pii",
    "cli", "sdk", "ide", "prs", "orm", "llm", "llms", "apis", "urls", "uri",
    "cron", "bash", "zsh", "linux", "macos", "windows", "android",
    "aws", "gcp", "azure", "sqlite", "postgres", "postgresql", "mysql", "redis",
    "nginx", "kubernetes", "k8s", "react", "vue", "node", "npm", "pip",
    "pytest", "mypy", "ruff", "eslint", "prettier", "webpack", "vite",
    "mr", "mrs", "ms", "dr", "prof", "inc", "ltd", "llc", "corp", "pty", "co", "plc", "gmbh",
    "dept", "team", "group", "project", "phase", "stage", "tier", "part", "step",
    "type", "model", "plan", "level", "class", "mode", "form", "edition", "series",
    "version", "release", "sprint", "quarter", "week", "day", "month", "year",
    "north", "south", "east", "west", "q1", "q2", "q3", "q4",
})
_PLURAL_LIST_CUE_RE = re.compile(r"\b(?:all|every|list|both|details|which\s+ones|what\s+are\s+all)\b", re.I)
_MULTI_CLAUSE_RE = re.compile(
    r"(?:\?\s+\S|"
    r"\b(?:who|what|which|when|where|how)\b.{1,80}\band\s+(?:who|what|which|when|where|how)\b|"
    r"\b(?:give|list|show|include|tell)\b.{0,40}\band\b)",
    re.I,
)
_WHO_LEADERSHIP_IDIOM_RE = re.compile(
    r"\b(?:in\s+charge|responsible|handles|handling|runs|running|leads|leading|owns|owning|manages|managing)\b",
    re.I,
)


def _as_str_tuple(raw: Any) -> tuple[str, ...]:
    if not raw:
        return ()
    if isinstance(raw, str):
        s = raw.strip()
        return (s,) if s else ()
    out: list[str] = []
    for item in raw:
        if item is not None:
            s = str(item).strip()
            if s:
                out.append(s)
    return tuple(out)


def _split_ident(text: str) -> list[str]:
    """Split an identifier or label on dots, underscores, hyphens, spaces, and camelCase."""
    if not text:
        return []
    spaced = wording.camel_split(str(text))
    raw_parts = re.split(r"[._\-\s/]+", spaced)
    out: list[str] = []
    seen: set[str] = set()
    for part in raw_parts:
        folded = wording.fold(part)
        if len(folded) >= 2 and folded not in seen:
            seen.add(folded)
            out.append(folded)
        m_alnum = re.fullmatch(r"([a-z]{2,})(\d+)", folded)
        if m_alnum:
            stem = m_alnum.group(1)
            if len(stem) >= 2 and stem not in seen:
                seen.add(stem)
                out.append(stem)
    return out


def collapse_not_loaded(raw_counts: dict[str, int] | None) -> dict[str, int]:
    """Collapse internal rejection counters onto the 9 canonical human buckets."""
    out = {bucket: 0 for bucket in PREVIEW_NOT_LOADED_BUCKETS}
    if not raw_counts:
        return out
    for key, val in raw_counts.items():
        if not val:
            continue
        bucket = _NOT_LOADED_BUCKET_MAP.get(str(key), "below_gate")
        out[bucket] += int(val)
    return out


@dataclass
class CandidateItem:
    id: str
    entity: Literal["fact", "record"]
    space: str
    project_id: str
    kind: str
    title: str
    text: str
    subject: str | None = None
    slot: str | None = None
    status: str = "active"
    epistemic: str = "settled"
    source_type: str = "tool_verified"
    confidence: str = "agent_observed"
    updated_at: str = ""
    expires_at: str | None = None
    is_override: bool = False
    overrides_target: str | None = None
    standing: bool = False
    triggers: tuple[str, ...] = ()
    keys: tuple[str, ...] = ()
    tags: tuple[str, ...] = ()
    conflicts_with: tuple[str, ...] = ()
    raw_body: str = ""
    pass_hit: str = "expanded_or"
    bm25_pos: float = 0.0

    def __post_init__(self) -> None:
        self.triggers = _as_str_tuple(self.triggers)
        self.keys = _as_str_tuple(self.keys)
        self.tags = _as_str_tuple(self.tags)
        self.conflicts_with = _as_str_tuple(self.conflicts_with)


@dataclass
class AdmittedItem:
    candidate: CandidateItem
    score: float
    path: str
    match_reason: str
    reason_code: str
    matched_groups: tuple[int, ...] = ()
    covered_pred_groups: tuple[int, ...] = ()
    focus_matched: bool = False
    anchored: bool = False
    is_standing: bool = False
    is_override: bool = False
    is_disputed: bool = False
    pred_coverage: float = 0.0
    exact_slot_or_addr: bool = False
    matched_pred_idf: float = 0.0
    contradicts_focus: bool = False
    subdomain_tokens: frozenset[str] = field(default_factory=frozenset)
    dispute_peers: tuple[CandidateItem, ...] = ()
    is_personal_self: bool = False
    explicit_anchored: bool = False


@dataclass
class PackedResult:
    packed: list[AdmittedItem]
    items: list[dict]
    injected_text: str
    tokens_injected: int
    not_loaded: dict[str, int]


@dataclass
class VaultRecallResult:
    abstained: bool
    abstain_reason: str
    items: list[dict]
    admitted: list[AdmittedItem]
    injected_text: str
    tokens_injected: int
    not_loaded: dict[str, int]
    latency_ms: float

    def to_dict(
        self,
        *,
        query: str,
        mode: str,
        scope: str,
        as_of: str,
    ) -> dict:
        return {
            "query": query,
            "mode": mode,
            "scope": scope,
            "as_of": as_of,
            "abstained": self.abstained,
            "abstain_reason": self.abstain_reason,
            "items": list(self.items),
            "injected_text": self.injected_text,
            "tokens_injected": self.tokens_injected,
            "not_loaded": dict(self.not_loaded),
            "latency_ms": round(self.latency_ms, 3),
        }


@dataclass(frozen=True)
class WhFocus:
    focus_type: Literal["none", "where", "who", "when", "what"]
    focus_tokens: frozenset[str]
    focus_forms: frozenset[str]
    head_token: str | None = None
    is_multi_aspect: bool = False


@dataclass(frozen=True)
class QueryGroup:
    index: int
    term: str
    lit: tuple[str, ...]
    syns: tuple[str, ...]
    is_cap: bool = False
    is_value_like: bool = False
    is_faint: bool = False


@dataclass(frozen=True)
class QueryAnalysis:
    raw: str
    folded: str
    groups: tuple[QueryGroup, ...]
    whole_idents: frozenset[str]
    has_memory_cue: bool
    is_entity_inspect: bool
    has_first_person: bool
    is_plural_list: bool
    utility_kind: Literal["none", "hard", "textbook"]
    wh_focus: WhFocus
    query_dev_ratio: float
    named_entities: frozenset[str] = frozenset()


@dataclass(frozen=True)
class CandidateSurfaces:
    entity_anchors: frozenset[str]
    slot_attribute: frozenset[str]
    slot_leaf_forms: frozenset[str]
    explicit_dotted_leaf: str | None
    explicit_dotted_leaf_tokens: frozenset[str]
    predicate_tokens: frozenset[str]
    predicate_forms: frozenset[str]
    value_tokens: frozenset[str]
    full_folded_text: str
    exact_addresses: frozenset[str]
    exact_phrases: frozenset[str]
    is_personal_self_slot: bool
    has_spatial: bool
    has_schedule_expr: bool
    subdomain_tokens: frozenset[str]
    has_temporal: bool = False
    has_concrete_temporal: bool = False
    has_measurement: bool = False


@dataclass(frozen=True)
class _VaultStats:
    schema_version: int
    fts_has_space: bool
    has_space_col: bool
    has_v2_tables: bool
    v2_space: str | None
    v1_proj_space: str | None
    has_standing: bool
    has_fact_overrides: bool
    has_rec_overrides: bool
    has_tombstones: bool
    has_superseded_tombstones: bool
    has_redacted_sources: bool
    prev_transition_ts: float
    next_transition_ts: float
    n_docs: int
    df: dict[str, int]
    key_prefixes: frozenset[str]
    key_leaf_props: frozenset[str]
    project_tokens: frozenset[str]
    project_titles: dict[str, str]
    project_doc_counts: dict[str, int]
    body_only_cap_values: frozenset[str]
    exact_address_refs: dict[str, tuple[tuple[str, str, str], ...]]
    slot_leaf_refs: dict[str, tuple[tuple[str, str, str], ...]]
    acronym_phrases: dict[str, tuple[str, ...]]
    spaces_present: frozenset[str]
    fts_vocab: frozenset[str]
    alias_map: dict[str, tuple[str, ...]] = field(default_factory=dict)
    surfaces_cache: dict[tuple[str, str, str, str, bool], CandidateSurfaces] = field(default_factory=dict)

    def idf(self, term: str) -> float:
        t = wording.fold(term)
        if not t:
            return 0.0
        if " " in t:
            parts = [p for p in t.split() if len(p) >= 2 and p not in wording.ASKING]
            if not parts:
                return 1.0
            return max(self.idf(p) for p in parts)
        n_eff = max(self.n_docs, 20)
        d = self.df.get(t, self.df.get(wording.singular(t), 0))
        if (
            self.n_docs >= 30
            and d / max(1, self.n_docs) > 0.35
            and t not in self.project_tokens
            and t not in self.key_prefixes
        ):
            return 0.15
        return math.log(1.0 + (n_eff - d + 0.5) / (d + 0.5))

    def is_flood_generic(self, term: str) -> bool:
        t = wording.fold(term)
        if not t or " " in t:
            return False
        if t in self.project_tokens or t in self.key_prefixes:
            return False
        if self.n_docs < 30:
            return False
        d = self.df.get(t, self.df.get(wording.singular(t), 0))
        return (d / max(1, self.n_docs)) > 0.35


_IDF_CACHE_LOCK = threading.Lock()
_IDF_CACHE: OrderedDict[tuple, _VaultStats] = OrderedDict()


def clear_idf_cache() -> None:
    """Clear process-local vault IDF cache (primarily for tests)."""
    with _IDF_CACHE_LOCK:
        _IDF_CACHE.clear()


def _db_identity(con: sqlite3.Connection) -> str:
    try:
        rows = con.execute("PRAGMA database_list").fetchall()
        for row in rows:
            if str(row[1]) == "main":
                file_path = str(row[2] or "")
                return file_path if file_path else f":memory:{id(con)}"
    except sqlite3.Error:
        pass
    return f":conn:{id(con)}"


def _table_columns(con: sqlite3.Connection, table: str) -> set[str]:
    try:
        return {str(r[1]) for r in con.execute(f"PRAGMA table_info({table})").fetchall()}
    except sqlite3.Error:
        return set()


def _has_table(con: sqlite3.Connection, table: str) -> bool:
    try:
        row = con.execute(
            "SELECT 1 FROM sqlite_master WHERE type IN ('table', 'view') AND name = ? LIMIT 1",
            (table,),
        ).fetchone()
        return row is not None
    except sqlite3.Error:
        return False


def _resolve_space_filter(
    con: sqlite3.Connection,
    *,
    scope: str,
    space_filter: str | None,
    has_space_col: bool,
) -> tuple[str | None, str | None]:
    """Return (v2_space_filter, v1_project_space_filter) respecting trust boundaries."""
    if space_filter in ("personal", "work", "general"):
        if has_space_col:
            return space_filter, None
        return (None, space_filter) if space_filter in ("personal", "work") else (None, None)
    if scope == "general":
        return ("general", None) if has_space_col else (None, None)
    if scope in ("personal", "work"):
        if has_space_col:
            # Check if this DB holds rows for the opposite space (shared ledger vs dedicated vault).
            other = "work" if scope == "personal" else "personal"
            try:
                has_scope = (
                    con.execute("SELECT 1 FROM records WHERE space = ? LIMIT 1", (scope,)).fetchone() is not None
                    or con.execute("SELECT 1 FROM facts WHERE space = ? LIMIT 1", (scope,)).fetchone() is not None
                )
                has_other = (
                    con.execute("SELECT 1 FROM records WHERE space = ? LIMIT 1", (other,)).fetchone() is not None
                    or con.execute("SELECT 1 FROM facts WHERE space = ? LIMIT 1", (other,)).fetchone() is not None
                )
                if has_scope or has_other:
                    return scope, None
            except sqlite3.Error:
                return scope, None
            # Dedicated single-space vault where rows still carry default 'general'.
            return None, None
        return None, scope
    return None, None


def _get_vault_stats(
    con: sqlite3.Connection,
    *,
    scope: str,
    space_filter: str | None,
    as_of_iso: str,
    now_ts: float,
    include_tentative: bool,
) -> _VaultStats:
    del as_of_iso
    db_id = _db_identity(con)
    try:
        schema_ver = int(con.execute("PRAGMA user_version").fetchone()[0])
    except sqlite3.Error:
        schema_ver = 1

    # Single cheap SQLite roundtrip for write-seq cache invalidation + empty-table fast-path flags.
    # Temporal transitions (valid_from / expires_at) are enforced in O(1) via [prev_transition_ts, next_transition_ts).
    try:
        if schema_ver >= 2:
            row = con.execute(
                """
                SELECT
                    (SELECT coalesce(max(seq), 0) FROM write_log),
                    (SELECT count(*) FROM facts),
                    (SELECT count(*) FROM records),
                    (SELECT count(*) FROM records WHERE standing = 1 AND status = 'active'),
                    (SELECT count(*) FROM fact_overrides WHERE status = 'active'),
                    (SELECT count(*) FROM records WHERE overrides_target IS NOT NULL),
                    (SELECT count(*) FROM content_tombstones),
                    (SELECT count(*) FROM superseded_tombstones),
                    (SELECT count(*) FROM sources WHERE redacted_at IS NOT NULL)
                """
            ).fetchone()
            sig = tuple(int(x) for x in row)
        else:
            row = con.execute(
                """
                SELECT
                    (SELECT coalesce(max(seq), 0) FROM write_log),
                    (SELECT count(*) FROM facts),
                    (SELECT count(*) FROM records),
                    (SELECT count(*) FROM sources WHERE redacted_at IS NOT NULL)
                """
            ).fetchone()
            sig = (int(row[0]), int(row[1]), int(row[2]), 0, 0, 0, 0, 0, int(row[3]))
    except sqlite3.Error:
        sig = (0, 0, 0, 0, 0, 0, 0, 0, 1)

    cache_key = (db_id, scope, space_filter or "*", sig, bool(include_tentative))
    with _IDF_CACHE_LOCK:
        cached = _IDF_CACHE.get(cache_key)
        if cached is not None and cached.prev_transition_ts <= now_ts < cached.next_transition_ts:
            _IDF_CACHE.move_to_end(cache_key)
            return cached

    stats = _build_vault_stats(
        con,
        schema_ver=schema_ver,
        scope=scope,
        space_filter=space_filter,
        now_ts=now_ts,
        include_tentative=include_tentative,
        has_standing=sig[3] > 0,
        has_fact_overrides=sig[4] > 0,
        has_rec_overrides=sig[5] > 0,
        has_tombstones=sig[6] > 0,
        has_superseded_tombstones=sig[7] > 0,
        has_redacted_sources=sig[8] > 0,
    )
    with _IDF_CACHE_LOCK:
        _IDF_CACHE[cache_key] = stats
        _IDF_CACHE.move_to_end(cache_key)
        while len(_IDF_CACHE) > IDF_CACHE_MAX_ENTRIES:
            _IDF_CACHE.popitem(last=False)
    return stats


def _extract_cap_mid_words(text: str) -> set[str]:
    """Extract mid-sentence capitalized tokens that look like proper-noun values."""
    if not text:
        return set()
    out: set[str] = set()
    # Skip sentence-initial words by splitting on sentence boundaries.
    for sent in re.split(r"[.!?\n]+", text):
        toks = wording.tokens(sent)
        for idx, tok in enumerate(toks):
            if idx == 0:
                continue
            if tok.raw and tok.raw[0].isupper() and len(tok.word) >= 2 and tok.word not in wording.ASKING:
                out.add(tok.word)
    return out


def _build_vault_stats(
    con: sqlite3.Connection,
    *,
    schema_ver: int,
    scope: str,
    space_filter: str | None,
    now_ts: float,
    include_tentative: bool,
    has_standing: bool = True,
    has_fact_overrides: bool = True,
    has_rec_overrides: bool = True,
    has_tombstones: bool = True,
    has_superseded_tombstones: bool = True,
    has_redacted_sources: bool = True,
) -> _VaultStats:
    rec_cols = _table_columns(con, "records")
    fact_cols = _table_columns(con, "facts")
    fts_cols = _table_columns(con, "search_fts")
    has_space_col = "space" in rec_cols and "space" in fact_cols
    fts_has_space = "space" in fts_cols
    has_v2_tables = schema_ver >= 2 and _has_table(con, "fact_overrides") and _has_table(con, "content_tombstones")
    v2_space, v1_proj_space = _resolve_space_filter(
        con,
        scope=scope,
        space_filter=space_filter,
        has_space_col=has_space_col,
    )
    space_filter = v2_space

    df: Counter[str] = Counter()
    key_prefixes: set[str] = set()
    key_leaf_props: set[str] = set()
    project_tokens: set[str] = set()
    project_titles: dict[str, str] = {}
    project_doc_counts: Counter[str] = Counter()
    structural_tokens: set[str] = set()
    cap_value_candidates: set[str] = set()
    exact_refs_map: dict[str, list[tuple[str, str, str]]] = defaultdict(list)
    leaf_refs_map: dict[str, list[tuple[str, str, str]]] = defaultdict(list)
    acronym_map: dict[str, list[str]] = defaultdict(list)
    alias_raw_map: dict[str, list[str]] = defaultdict(list)
    spaces_present: set[str] = set()
    fts_vocab: set[str] = set()
    prev_transition_ts = float("-inf")
    next_transition_ts = float("inf")

    def _index_aliases_from_text(text: str) -> None:
        if not text:
            return
        for m in _ALIAS_DEF_RE.finditer(text):
            short_k = wording.fold(m.group(1).strip())
            full_v = wording.fold(m.group(2).strip())
            if not short_k or not full_v or short_k == full_v or short_k in wording.ASKING:
                continue
            bucket = alias_raw_map[short_k]
            if full_v not in bucket and len(bucket) < 4:
                bucket.append(full_v)
            first_w = full_v.split()[0]
            if len(first_w) >= 3 and first_w not in bucket and len(bucket) < 6:
                bucket.append(first_w)

    def _record_transition(ts_val: float | None) -> None:
        nonlocal prev_transition_ts, next_transition_ts
        if ts_val is None:
            return
        if ts_val <= now_ts:
            if ts_val > prev_transition_ts:
                prev_transition_ts = ts_val
        else:
            if ts_val < next_transition_ts:
                next_transition_ts = ts_val

    def _index_acronym_title(title: str) -> None:
        ws = [
            w for w in wording.words(title)
            if w not in {"the", "of", "and", "for", "to", "in", "on", "at", "a", "an"}
        ]
        if len(ws) < 2:
            return
        for n in range(2, min(6, len(ws) + 1)):
            for i in range(0, len(ws) - n + 1):
                initials = "".join(w[0] for w in ws[i : i + n])
                if initials in wording.COMMON_ACRONYMS:
                    continue
                span = " ".join(ws[i : i + n])
                bucket = acronym_map[initials]
                if span not in bucket and len(bucket) < 4:
                    bucket.append(span)

    def _register_ident_structure(ident: str, ref: tuple[str, str, str]) -> None:
        slug = wording.fold(ident.strip())
        if not slug:
            return
        if ref not in exact_refs_map[slug]:
            exact_refs_map[slug].append(ref)
        if "." in slug:
            prefix, leaf = slug.rsplit(".", 1)
            first_seg = slug.split(".", 1)[0]
            if first_seg not in _PERSONAL_SLOT_PREFIXES:
                for ptok in (first_seg, *_split_ident(prefix)):
                    if ptok not in _GENERIC_PROJECT_NAMES and ptok not in _PERSONAL_SLOT_PREFIXES:
                        key_prefixes.add(ptok)
                        structural_tokens.add(ptok)
            for ltok in (leaf, *_split_ident(leaf)):
                key_leaf_props.add(ltok)
                structural_tokens.add(ltok)
                if ref not in leaf_refs_map[ltok]:
                    leaf_refs_map[ltok].append(ref)
                if len(ltok) >= 4 and any(ch.isalpha() for ch in ltok) and any(ch.isdigit() for ch in ltok):
                    if ref not in exact_refs_map[ltok]:
                        exact_refs_map[ltok].append(ref)
        else:
            # Undotted subject/key contributes all its tokens to slot_attribute / leaf_props.
            for ltok in (slug, *_split_ident(slug)):
                key_leaf_props.add(ltok)
                structural_tokens.add(ltok)
                if ref not in leaf_refs_map[ltok]:
                    leaf_refs_map[ltok].append(ref)

    # 1. Projects
    try:
        if has_space_col and space_filter:
            proj_rows = con.execute(
                "SELECT id, title, space FROM projects WHERE status = 'active' AND space IN (?, 'general')",
                (space_filter,),
            ).fetchall()
        else:
            proj_rows = con.execute("SELECT id, title FROM projects WHERE status = 'active'").fetchall()
    except sqlite3.Error:
        proj_rows = []
    for prow in proj_rows:
        pid = str(prow["id"] or "").strip()
        ptitle = str(prow["title"] or "").strip()
        project_titles[pid] = ptitle
        _index_acronym_title(ptitle)
        pid_f = wording.fold(pid)
        if pid_f and pid_f not in _GENERIC_PROJECT_NAMES:
            for tok in (pid_f, *_split_ident(pid), *_split_ident(ptitle)):
                if tok not in _GENERIC_PROJECT_NAMES and tok not in wording.ASKING:
                    project_tokens.add(tok)
                    structural_tokens.add(tok)

    n_docs = 0

    tomb_space_ids: set[tuple[str, str]] = set()
    tomb_space_hashes: set[tuple[str, str]] = set()
    sup_space_rec_ids: set[tuple[str, str]] = set()
    redacted_source_ids: set[str] = set()
    if has_v2_tables:
        if has_tombstones:
            try:
                if space_filter:
                    trows = con.execute(
                        "SELECT space, target_id, content_sha256 FROM content_tombstones WHERE space = ?",
                        (space_filter,),
                    ).fetchall()
                else:
                    trows = con.execute(
                        "SELECT space, target_id, content_sha256 FROM content_tombstones"
                    ).fetchall()
                for tr in trows:
                    tsp = str(tr[0])
                    if tr[1]:
                        tomb_space_ids.add((tsp, str(tr[1]).lower()))
                    if tr[2] and str(tr[2]) not in truth.TRIVIAL_SCALAR_HASHES:
                        tomb_space_hashes.add((tsp, str(tr[2])))
            except sqlite3.Error:
                pass
        if has_superseded_tombstones:
            try:
                if space_filter:
                    srows = con.execute(
                        "SELECT space, record_id FROM superseded_tombstones WHERE space = ?",
                        (space_filter,),
                    ).fetchall()
                else:
                    srows = con.execute(
                        "SELECT space, record_id FROM superseded_tombstones"
                    ).fetchall()
                for sr in srows:
                    if sr[1]:
                        sup_space_rec_ids.add((str(sr[0]), str(sr[1])))
            except sqlite3.Error:
                pass
        if has_redacted_sources:
            try:
                for rr in con.execute(
                    "SELECT id FROM sources WHERE redacted_at IS NOT NULL"
                ).fetchall():
                    redacted_source_ids.add(str(rr[0]))
            except sqlite3.Error:
                pass

    # 2. Eligible facts
    fact_select_cols = ["key", "value", "status", "project_id", "quote"]
    if has_space_col:
        fact_select_cols.append("space")
    for opt in ("epistemic", "valid_from", "expires_at", "content_sha256", "source_id"):
        if opt in fact_cols:
            fact_select_cols.append(opt)
    fact_sql = f"SELECT {', '.join(fact_select_cols)} FROM facts WHERE status IN ('current', 'disputed')"
    fact_params: list[Any] = []
    if has_space_col and space_filter:
        fact_sql += " AND space = ?"
        fact_params.append(space_filter)
    try:
        frows = con.execute(fact_sql, fact_params).fetchall()
    except sqlite3.Error:
        frows = []

    for frow in frows:
        fspace = str(frow["space"]) if has_space_col else "general"
        if has_space_col:
            spaces_present.add(fspace)
        if "epistemic" in fact_cols and str(frow["epistemic"]) == "tentative" and not include_tentative:
            continue
        if "source_id" in fact_cols and frow["source_id"] and str(frow["source_id"]) in redacted_source_ids:
            continue
        fkey = str(frow["key"])
        fval = str(frow["value"] or "")
        if tomb_space_ids and (fspace, fkey.lower()) in tomb_space_ids:
            continue
        if "valid_from" in fact_cols:
            try:
                vf = truth.parse_iso_utc(frow["valid_from"]) if frow["valid_from"] else None
                ex = truth.parse_iso_utc(frow["expires_at"]) if frow["expires_at"] else None
            except truth.TruthValidationError:
                continue
            _record_transition(vf)
            _record_transition(ex)
            if vf is not None and now_ts < vf:
                continue
            if ex is not None and now_ts >= ex:
                continue
        n_docs += 1
        fquote = str(frow["quote"] or "")
        ref = ("fact", fspace, fkey)
        _register_ident_structure(fkey, ref)
        pid_f = wording.fold(str(frow["project_id"] or ""))
        if pid_f and pid_f not in _GENERIC_PROJECT_NAMES:
            project_doc_counts[pid_f] += 1
            for tok in _split_ident(pid_f):
                if tok not in _GENERIC_PROJECT_NAMES:
                    structural_tokens.add(tok)
        # Capitalized tokens inside fact values are answer-value candidates.
        for tok in wording.tokens(fval):
            if tok.raw and tok.raw[0].isupper() and len(tok.word) >= 2 and tok.word not in wording.ASKING:
                cap_value_candidates.add(tok.word)
        doc_toks: set[str] = set()
        for piece in (fkey, fval, fquote):
            if piece:
                fts_vocab.update(wording.words(piece))
        for w in (*_split_ident(fkey), *wording.words(wording.camel_split(fval)), *wording.words(wording.camel_split(fquote))):
            if len(w) >= 2:
                doc_toks.add(w)
                doc_toks.add(wording.singular(w))
                fts_vocab.add(w)
        for t in doc_toks:
            df[t] += 1

    has_active_fact_overrides = False
    if has_v2_tables and has_fact_overrides:
        try:
            ov_sql = "SELECT value, quote, valid_from, expires_at FROM fact_overrides WHERE status = 'active'"
            ov_params: list[Any] = []
            if space_filter:
                ov_sql += " AND space = ?"
                ov_params.append(space_filter)
            for ovr in con.execute(ov_sql, ov_params).fetchall():
                try:
                    ov_vf = truth.parse_iso_utc(ovr[2]) if ovr[2] else None
                    ov_ex = truth.parse_iso_utc(ovr[3]) if ovr[3] else None
                except truth.TruthValidationError:
                    continue
                _record_transition(ov_vf)
                _record_transition(ov_ex)
                if ov_vf is not None and now_ts < ov_vf:
                    continue
                if ov_ex is not None and now_ts >= ov_ex:
                    continue
                has_active_fact_overrides = True
                for piece in (ovr[0], ovr[1]):
                    if piece:
                        fts_vocab.update(wording.words(str(piece)))
                        fts_vocab.update(wording.words(wording.camel_split(str(piece))))
        except sqlite3.Error:
            pass

    # 3. Eligible records
    rec_select_cols = ["id", "kind", "title", "body", "status", "project_id"]
    for opt in (
        "space",
        "epistemic",
        "subject",
        "slot",
        "keys_json",
        "tags_json",
        "valid_from",
        "expires_at",
        "content_sha256",
        "source_id",
        "supersedes",
        "overrides_target",
    ):
        if opt in rec_cols:
            rec_select_cols.append(opt)
    rec_sql = (
        f"SELECT {', '.join(rec_select_cols)} FROM records "
        "WHERE status IN ('active', 'open', 'waiting', 'disputed')"
    )
    rec_params: list[Any] = []
    if has_space_col and space_filter:
        rec_sql += " AND space = ?"
        rec_params.append(space_filter)
    try:
        rrows = con.execute(rec_sql, rec_params).fetchall()
    except sqlite3.Error:
        rrows = []

    if "supersedes" in rec_cols:
        for rrow in rrows:
            rspace = str(rrow["space"]) if has_space_col else "general"
            sup_target = str(rrow["supersedes"] or "").strip()
            ov_target = str(rrow["overrides_target"] or "").strip() if "overrides_target" in rec_cols else ""
            ep = str(rrow["epistemic"] or "settled") if "epistemic" in rec_cols else "settled"
            if sup_target and not ov_target and ep == "settled":
                sup_space_rec_ids.add((rspace, sup_target))

    for rrow in rrows:
        rspace = str(rrow["space"]) if has_space_col else "general"
        if has_space_col:
            spaces_present.add(rspace)
        if "epistemic" in rec_cols and str(rrow["epistemic"]) == "tentative" and not include_tentative:
            continue
        if "source_id" in rec_cols and rrow["source_id"] and str(rrow["source_id"]) in redacted_source_ids:
            continue
        rid = str(rrow["id"])
        title = str(rrow["title"] or "")
        body = str(rrow["body"] or "")
        if (rspace, rid) in sup_space_rec_ids:
            continue
        if tomb_space_ids or tomb_space_hashes:
            r_chash = (
                str(rrow["content_sha256"] or "")
                if "content_sha256" in rec_cols
                else ""
            ) or truth.normalize_content_hash(body)
            r_body_hash = truth.normalize_content_hash(body)
            if (
                (rspace, rid.lower()) in tomb_space_ids
                or (r_chash and (rspace, r_chash) in tomb_space_hashes)
                or (r_body_hash and (rspace, r_body_hash) in tomb_space_hashes)
            ):
                continue
        if "valid_from" in rec_cols:
            try:
                vf = truth.parse_iso_utc(rrow["valid_from"]) if rrow["valid_from"] else None
                ex = truth.parse_iso_utc(rrow["expires_at"]) if rrow["expires_at"] else None
            except truth.TruthValidationError:
                continue
            _record_transition(vf)
            _record_transition(ex)
            if vf is not None and now_ts < vf:
                continue
            if ex is not None and now_ts >= ex:
                continue
        n_docs += 1
        ref = ("record", rspace, rid)
        exact_refs_map[wording.fold(rid)].append(ref)
        _index_acronym_title(title)
        _index_aliases_from_text(body)

        subj = rrow["subject"] if "subject" in rec_cols else None
        slot = rrow["slot"] if "slot" in rec_cols else None
        if slot:
            _register_ident_structure(str(slot), ref)
        if subj and str(subj) != str(slot or ""):
            _register_ident_structure(str(subj), ref)
        if "keys_json" in rec_cols and rrow["keys_json"]:
            try:
                klist = json.loads(str(rrow["keys_json"]))
                if isinstance(klist, list):
                    for k in klist:
                        if k:
                            _register_ident_structure(str(k), ref)
            except ValueError:
                pass
        if "tags_json" in rec_cols and rrow["tags_json"]:
            try:
                tlist = json.loads(str(rrow["tags_json"]))
                if isinstance(tlist, list):
                    for tg in tlist:
                        for ttok in _split_ident(str(tg)):
                            structural_tokens.add(ttok)
            except ValueError:
                pass

        pid_f = wording.fold(str(rrow["project_id"] or ""))
        if pid_f and pid_f not in _GENERIC_PROJECT_NAMES:
            project_doc_counts[pid_f] += 1
            for tok in _split_ident(pid_f):
                if tok not in _GENERIC_PROJECT_NAMES:
                    project_tokens.add(tok)
                    structural_tokens.add(tok)

        # If title is distinct from body (not a verbatim prefix of body), treat title tokens as structural.
        body_fold = wording.fold(body)
        title_fold = wording.fold(title)
        if title_fold and not body_fold.startswith(title_fold[:40]):
            for tw in wording.words(wording.camel_split(title)):
                if len(tw) >= 2:
                    structural_tokens.add(tw)

        cap_value_candidates.update(_extract_cap_mid_words(body))

        doc_toks = set()
        for piece in (title, body, str(subj or ""), str(slot or "")):
            if piece:
                fts_vocab.update(wording.words(piece))
            for w in wording.words(wording.camel_split(piece)):
                if len(w) >= 2:
                    doc_toks.add(w)
                    doc_toks.add(wording.singular(w))
                    fts_vocab.add(w)
        for t in doc_toks:
            df[t] += 1
        fts_vocab.update(structural_tokens)

    body_only_cap_values = frozenset(cap_value_candidates - structural_tokens)

    return _VaultStats(
        schema_version=schema_ver,
        fts_has_space=fts_has_space,
        has_space_col=has_space_col,
        has_v2_tables=has_v2_tables,
        v2_space=v2_space,
        v1_proj_space=v1_proj_space,
        has_standing=has_standing,
        has_fact_overrides=has_active_fact_overrides,
        has_rec_overrides=has_rec_overrides,
        has_tombstones=has_tombstones,
        has_superseded_tombstones=has_superseded_tombstones,
        has_redacted_sources=has_redacted_sources,
        prev_transition_ts=prev_transition_ts,
        next_transition_ts=next_transition_ts,
        n_docs=n_docs,
        df=dict(df),
        key_prefixes=frozenset(key_prefixes),
        key_leaf_props=frozenset(key_leaf_props),
        project_tokens=frozenset(project_tokens),
        project_titles=project_titles,
        project_doc_counts=dict(project_doc_counts),
        body_only_cap_values=body_only_cap_values,
        exact_address_refs={k: tuple(dict.fromkeys(v)) for k, v in exact_refs_map.items()},
        slot_leaf_refs={k: tuple(dict.fromkeys(v)) for k, v in leaf_refs_map.items()},
        acronym_phrases={k: tuple(v) for k, v in acronym_map.items()},
        spaces_present=frozenset(spaces_present),
        fts_vocab=frozenset(fts_vocab),
        alias_map={k: tuple(v) for k, v in alias_raw_map.items()},
    )


def is_utility_task(query: str) -> tuple[bool, Literal["none", "hard", "textbook"]]:
    """Detect mechanical transforms, generic creative tasks, greetings, and textbook how-to prompts."""
    q = str(query or "").strip()
    if not q:
        return True, "hard"
    if _MEMORY_CUE_RE.search(q):
        return False, "none"
    for pat in _HARD_UTILITY_RES:
        if pat.search(q):
            return True, "hard"
    for pat in _TEXTBOOK_UTILITY_RES:
        if pat.search(q):
            return True, "textbook"
    return False, "none"


def _expand_focus_forms(tokens_in: set[str]) -> frozenset[str]:
    out: set[str] = set()
    for t in tokens_in:
        out.add(t)
        out.update(wording.forms(t))
        out.update(wording.synonyms(t))
    return frozenset(out)


def extract_wh_focus(
    query: str,
    *,
    anchor_tokens: frozenset[str] = frozenset(),
) -> WhFocus:
    """Universal grammatical wh-focus extractor (Where / Who / What-Which)."""
    q = wording.plain_quotes(str(query or "").strip())
    if not q:
        return WhFocus("none", frozenset(), frozenset())

    is_multi_clause = bool(_MULTI_CLAUSE_RE.search(q))
    has_where = bool(_WHERE_RE.search(q))
    has_who = bool(
        _WHO_AUTH_VERB_RE.search(q)
        or _WHO_DOES_GERUND_RE.search(q)
        or _WHO_ROLE_RE.search(q)
        or _WHO_VERB_RE.search(q)
    )
    has_when = bool(_WHEN_RE.search(q))

    # Multi-question compound queries (e.g. "Who is X and where is Y?") must stay multi-aspect
    # so neither half gets rejected as a focus mismatch against the other half.
    if is_multi_clause and sum(1 for flag in (has_where, has_who, has_when) if flag) >= 2:
        return WhFocus("none", frozenset(), frozenset(), head_token=None, is_multi_aspect=True)

    # 1. Where ... -> spatial focus
    if has_where:
        return WhFocus("where", frozenset({"where"}), frozenset(_SPATIAL_TERMS), head_token="where", is_multi_aspect=is_multi_clause)

    # 1b. When ... -> temporal focus
    if has_when:
        return WhFocus("when", frozenset({"when"}), frozenset(_TEMPORAL_TERMS), head_token="when", is_multi_aspect=is_multi_clause)

    # 2. Who ... -> role / action focus
    if has_who and _WHO_LEADERSHIP_IDIOM_RE.search(q):
        ftoks = {"lead", "owner", "manager"}
        return WhFocus("who", frozenset(ftoks), _expand_focus_forms(ftoks), head_token="lead", is_multi_aspect=is_multi_clause)
    m_who_auth = _WHO_AUTH_VERB_RE.search(q)
    if m_who_auth:
        verb = wording.fold(m_who_auth.group(1))
        ftoks = {verb}
        return WhFocus("who", frozenset(ftoks), _expand_focus_forms(ftoks), head_token=verb, is_multi_aspect=is_multi_clause)
    m_who_ger = _WHO_DOES_GERUND_RE.search(q)
    if m_who_ger:
        ger = wording.fold(m_who_ger.group(1))
        ftoks = {ger}
        return WhFocus("who", frozenset(ftoks), _expand_focus_forms(ftoks), head_token=ger, is_multi_aspect=is_multi_clause)
    m_who = _WHO_ROLE_RE.search(q)
    if m_who:
        np_words = [
            w for w in wording.words(wording.camel_split(m_who.group(1)))
            if len(w) >= 2 and w not in wording.ASKING and w not in wording.FAINT and w not in _EXTRA_CONTRACTIONS
        ]
        non_anchor = [w for w in np_words if w not in anchor_tokens]
        picked = non_anchor if non_anchor else np_words
        if picked:
            head = wording.singular(picked[-1])
            ftoks = {head, picked[-1]}
            if len(picked) >= 2 and picked[-2] in _ROLE_WORDS:
                ftoks.add(picked[-2])
            return WhFocus("who", frozenset(ftoks), _expand_focus_forms(ftoks), head_token=head, is_multi_aspect=is_multi_clause)
    m_who_v = _WHO_VERB_RE.search(q)
    if m_who_v:
        verb = wording.fold(m_who_v.group(0).split()[-1])
        ftoks = {verb}
        return WhFocus("who", frozenset(ftoks), _expand_focus_forms(ftoks), head_token=verb, is_multi_aspect=is_multi_clause)

    # 2b. How <adj> / What does X weigh|cost|measure|hold ... -> quantitative measurement focus
    m_how = _HOW_ADJ_RE.search(q)
    if m_how:
        adj = wording.fold(m_how.group(1))
        if adj == "long":
            ftoks = {"length", "long", "duration"}
            return WhFocus(
                "what",
                frozenset(ftoks),
                _expand_focus_forms(ftoks) | _TEMPORAL_TERMS,
                head_token="long",
                is_multi_aspect=is_multi_clause,
            )
        mapped = _HOW_ADJ_TO_HEAD.get(adj)
        if mapped:
            ftoks = {mapped, adj}
            return WhFocus("what", frozenset(ftoks), _expand_focus_forms(ftoks), head_token=mapped, is_multi_aspect=is_multi_clause)
    m_wmv = _WHAT_MEAS_VERB_RE.search(q)
    if m_wmv:
        mv = wording.fold(m_wmv.group(1))
        mapped = _WHAT_MEAS_VERB_MAP.get(mv)
        if mapped:
            ftoks = {mapped, mv}
            return WhFocus("what", frozenset(ftoks), _expand_focus_forms(ftoks), head_token=mapped, is_multi_aspect=is_multi_clause)

    # 3. What / Which / Tell-me-the <NP> ... -> asked attribute / policy focus
    np_span = ""
    for pat in (_WHAT_WHICH_DIRECT_RE, _WHAT_COPULA_NP_RE, _TELL_GIVE_NP_RE, _WHAT_AS_THE_NP_RE, _WHICH_HEAD_RE):
        m = pat.search(q)
        if m:
            cand_span = m.group(1).strip()
            cand_words = [
                w for w in wording.words(wording.camel_split(cand_span))
                if len(w) >= 2 and w not in wording.ASKING and w not in wording.FAINT and w not in _EXTRA_CONTRACTIONS
            ]
            if cand_words:
                np_span = cand_span
                break

    if np_span:
        is_multi = is_multi_clause or bool(re.search(r"\b(?:and|or)\b", np_span, re.I))
        raw_words = [
            w for w in wording.words(wording.camel_split(np_span))
            if len(w) >= 2 and w not in wording.ASKING and w not in wording.FAINT and w not in _EXTRA_CONTRACTIONS
        ]
        non_anchor = [w for w in raw_words if w not in anchor_tokens]
        picked = non_anchor if non_anchor else raw_words
        if picked:
            if is_multi:
                ftoks = set(picked[-4:])
            else:
                ftoks = set(picked[-2:])
            head = wording.singular(picked[-1])
            ftoks.add(head)
            return WhFocus(
                "what",
                frozenset(ftoks),
                _expand_focus_forms(ftoks),
                head_token=head,
                is_multi_aspect=is_multi,
            )

    if is_multi_clause:
        return WhFocus("none", frozenset(), frozenset(), head_token=None, is_multi_aspect=True)

    return WhFocus("none", frozenset(), frozenset())


def _extract_query_named_entities(raw: str) -> frozenset[str]:
    """Detect explicit proper-noun entities, CamelCase identifiers, and non-common acronyms in a query."""
    if not raw:
        return frozenset()
    entities: set[str] = set()
    for sent in re.split(r"(?:[.!?\n]+|:\s+)", raw[:500]):
        s_clean = sent.strip()
        if not s_clean:
            continue
        toks = wording.tokens(s_clean)
        if not toks:
            continue
        alpha_toks = [t for t in toks if t.raw and t.raw[0].isalpha() and not t.asking]
        is_all_caps_sent = s_clean.isupper()
        is_title_case_sent = (
            len(alpha_toks) >= 3
            and all(t.raw[0].isupper() for t in alpha_toks)
        )
        for idx, tok in enumerate(toks):
            if tok.asking or len(tok.word) < 2:
                continue
            w = tok.word
            if (
                w in wording.ASKING
                or w in wording.FAINT
                or w in _EXTRA_CONTRACTIONS
                or w in wording.COMMON_ACRONYMS
                or w in _QUERY_DEV_WORDS
                or w in _NON_ENTITY_PROPER_WORDS
                or _PURE_NUM_RE.match(w)
            ):
                continue
            r = tok.raw
            if not r or not r[0].isalpha():
                continue
            is_camel = any(ch.isupper() for ch in r[1:]) and any(ch.islower() for ch in r)
            is_acronym = (not is_all_caps_sent) and len(r) >= 3 and r.isupper() and r.isalpha()
            is_mid_cap = (
                idx > 0
                and not is_all_caps_sent
                and not is_title_case_sent
                and r[0].isupper()
                and not r.isupper()
            )
            is_init_possessive_cap = (
                idx == 0
                and not is_all_caps_sent
                and not is_title_case_sent
                and r[0].isupper()
                and not r.isupper()
                and (idx + 1 < len(toks) and toks[idx + 1].word == "s" and toks[idx + 1].asking)
            )
            if is_camel or is_acronym or is_mid_cap or is_init_possessive_cap:
                entities.add(w)
    return frozenset(entities)


def analyze_query(query: str, stats: _VaultStats) -> QueryAnalysis:
    """Decompose query into clean wording groups, utility intent, wh-focus, and identifiers."""
    raw = str(query or "").strip()
    folded = wording.fold(raw)
    has_memory_cue = bool(_MEMORY_CUE_RE.search(raw))
    is_entity_inspect = bool(_ENTITY_INSPECT_RE.search(raw))
    has_first_person = bool(_FIRST_PERSON_RE.search(raw))
    is_plural_list = bool(_PLURAL_LIST_CUE_RE.search(raw))

    raw_tokens = wording.tokens(raw[:500])
    cap_words = {
        tok.word for tok in raw_tokens
        if tok.raw and tok.raw[0].isupper() and len(tok.word) >= 2
    }
    raw_idents: set[str] = set()
    for raw_m in _WHOLE_IDENT_RE.findall(raw[:500]):
        m = raw_m.rstrip(".")
        if len(m) >= 2:
            fm = wording.fold(m)
            raw_idents.add(fm)
            if _CODE_OR_VERSION_RE.match(m):
                compact = re.sub(r"[^a-z0-9]", "", fm)
                if len(compact) >= 4 and any(ch.isalpha() for ch in compact) and any(ch.isdigit() for ch in compact):
                    raw_idents.add(compact)
    whole_idents = frozenset(raw_idents)

    # Vocabulary-grounded adjacent compound-word joining (e.g. "ear muffs" -> "earmuffs", "time zone" -> "timezone")
    # Never consume structured multi-word vault prefixes/projects (e.g. "model_api" / "model-api") into a single blob!
    joined_compounds: list[tuple[str, str, str]] = []
    joined_consumed: set[str] = set()
    for idx_t in range(len(raw_tokens) - 1):
        t1, t2 = raw_tokens[idx_t], raw_tokens[idx_t + 1]
        if t1.asking or t2.asking or len(t1.word) < 2 or len(t2.word) < 2:
            continue
        if (
            f"{t1.word}_{t2.word}" in stats.key_prefixes
            or f"{t1.word}-{t2.word}" in stats.project_tokens
            or f"{t1.word}_{t2.word}" in stats.project_tokens
        ):
            continue
        joined = t1.word + t2.word
        joined_sing = wording.singular(joined)
        if joined in stats.fts_vocab or joined_sing in stats.fts_vocab or joined in wording._SYNONYMS or joined_sing in ("timezone",):
            cand_j = joined if joined in stats.fts_vocab else joined_sing
            joined_compounds.append((cand_j, t1.word, t2.word))
            joined_consumed.add(t1.word)
            joined_consumed.add(t2.word)

    # Extract wording groups, adding scoped acronym and in-vault alias expansions from VaultStats.
    raw_groups = wording.query_groups(raw)
    if not raw_groups:
        fallback_words = [
            w for w in wording.words(raw)
            if len(w) >= 2 and w not in wording.ASKING and w not in _EXTRA_CONTRACTIONS
        ][:6]
        raw_groups = [((w,), ()) for w in fallback_words]

    raw_acronyms = {
        tok.word for tok in raw_tokens
        if 2 <= len(tok.raw) <= 5 and tok.raw.isupper() and tok.raw.isalpha() and tok.word not in wording.COMMON_ACRONYMS
    }

    q_groups: list[QueryGroup] = []
    seen_terms: set[str] = set()
    # Emit joined compound groups first so split compounds ("ear muffs", "time zone") unify cleanly
    for cand_j, w1, w2 in joined_compounds:
        if cand_j in seen_terms:
            continue
        seen_terms.add(cand_j)
        lit_j = tuple(dict.fromkeys([cand_j, *wording.forms(cand_j), f"{w1} {w2}"]))
        syn_j = tuple(dict.fromkeys(wording.synonyms(cand_j)))
        q_groups.append(
            QueryGroup(
                index=len(q_groups),
                term=cand_j,
                lit=lit_j,
                syns=syn_j[:12],
                is_cap=False,
                is_value_like=False,
                is_faint=False,
            )
        )

    for lit, syns in raw_groups:
        primary = lit[0] if lit else ""
        if not primary or primary in _EXTRA_CONTRACTIONS or primary in wording.ASKING:
            continue
        if primary in joined_consumed:
            continue
        if primary in seen_terms:
            continue
        seen_terms.add(primary)

        lit_list = list(lit)
        extra_syns = list(syns)
        for lterm in lit:
            if lterm in raw_acronyms and lterm in stats.acronym_phrases:
                for ph in stats.acronym_phrases[lterm]:
                    if ph not in lit_list and ph not in extra_syns:
                        extra_syns.append(ph)
            if lterm in stats.alias_map:
                for target_alias in stats.alias_map[lterm]:
                    if target_alias not in lit_list:
                        lit_list.append(target_alias)

        is_cap = primary in cap_words
        is_val = bool(
            _PURE_NUM_RE.match(primary)
            or (is_cap and primary in stats.body_only_cap_values and primary not in stats.key_leaf_props)
        )
        # Also detect code/version tokens from raw query (e.g. LK-72, v2.1).
        if not is_val:
            for tok in raw_tokens:
                if tok.word == primary and _CODE_OR_VERSION_RE.match(tok.raw):
                    is_val = True
                    break

        is_faint = primary in wording.FAINT
        q_groups.append(
            QueryGroup(
                index=len(q_groups),
                term=primary,
                lit=tuple(lit_list),
                syns=tuple(extra_syns[:12]),
                is_cap=is_cap,
                is_value_like=is_val,
                is_faint=is_faint,
            )
        )

    # Known vault anchors appearing in query (used to isolate asked attributes in wh-focus).
    vault_anchor_pool = stats.project_tokens | stats.key_prefixes
    wh_focus = extract_wh_focus(raw, anchor_tokens=vault_anchor_pool)

    # Detect utility intent + high dev-tutorial keyword ratio.
    _is_util, util_kind = is_utility_task(raw)
    content_terms = [g.term for g in q_groups if not g.is_faint]
    dev_hits = sum(1 for t in content_terms if t in _QUERY_DEV_WORDS)
    dev_ratio = (dev_hits / len(content_terms)) if content_terms else 0.0
    if (
        util_kind == "none"
        and not has_memory_cue
        and len(content_terms) >= 3
        and dev_ratio >= 0.65
        and not any(t in vault_anchor_pool for t in content_terms)
    ):
        util_kind = "textbook"

    return QueryAnalysis(
        raw=raw,
        folded=folded,
        groups=tuple(q_groups),
        whole_idents=whole_idents,
        has_memory_cue=has_memory_cue,
        is_entity_inspect=is_entity_inspect,
        has_first_person=has_first_person,
        is_plural_list=is_plural_list,
        utility_kind=util_kind,
        wh_focus=wh_focus,
        query_dev_ratio=dev_ratio,
        named_entities=_extract_query_named_entities(raw),
    )


def build_candidate_surfaces(
    cand: CandidateItem,
    stats: _VaultStats,
) -> CandidateSurfaces:
    """Split a candidate into three orthogonal surfaces: entity_anchors, slot_attribute, predicate_tokens."""
    entity_anchors: set[str] = set()
    slot_attribute: set[str] = set()
    exact_addresses: set[str] = {wording.fold(cand.id)}
    if cand.is_override and cand.overrides_target:
        exact_addresses.add(wording.fold(cand.overrides_target))
    exact_phrases: set[str] = set()
    is_personal_self_slot = False
    explicit_dotted_leaf: str | None = None
    explicit_dotted_leaf_tokens: set[str] = set()

    # 1. Project anchor tokens
    pid_f = wording.fold(cand.project_id)
    if pid_f and pid_f not in _GENERIC_PROJECT_NAMES:
        entity_anchors.add(pid_f)
        for tok in _split_ident(cand.project_id):
            if tok not in _GENERIC_PROJECT_NAMES and tok not in wording.ASKING:
                entity_anchors.add(tok)
        ptitle = stats.project_titles.get(cand.project_id, "")
        if ptitle:
            for tok in _split_ident(ptitle):
                if tok not in _GENERIC_PROJECT_NAMES and tok not in wording.ASKING:
                    entity_anchors.add(tok)

    # 2. Structured identifiers (fact key, slot, subject, keys)
    idents: list[tuple[str, bool]] = []
    if cand.entity == "fact":
        idents.append((cand.id, True))
    if cand.slot:
        idents.append((cand.slot, True))
    if cand.subject and cand.subject != cand.slot:
        idents.append((cand.subject, "." in cand.subject))
    for k in cand.keys:
        idents.append((k, "." in k))

    for raw_ident, is_primary in idents:
        slug = wording.fold(raw_ident.strip())
        if not slug:
            continue
        exact_addresses.add(slug)
        spaced_ident = wording.phrase(" ".join(_split_ident(slug)))
        if spaced_ident and " " in spaced_ident:
            exact_phrases.add(spaced_ident)

        if "." in slug:
            prefix, leaf = slug.rsplit(".", 1)
            first_seg = slug.split(".", 1)[0]
            if first_seg in _PERSONAL_SLOT_PREFIXES:
                is_personal_self_slot = True
            else:
                if first_seg not in _GENERIC_PROJECT_NAMES:
                    entity_anchors.add(first_seg)
                pfx_parts = [
                    ptok
                    for ptok in _split_ident(prefix)
                    if ptok not in _GENERIC_PROJECT_NAMES and ptok not in _PERSONAL_SLOT_PREFIXES
                ]
                for ptok in pfx_parts:
                    entity_anchors.add(ptok)
                if len(pfx_parts) >= 2:
                    entity_anchors.add("".join(pfx_parts))
                    entity_anchors.add(" ".join(pfx_parts))
            leaf_toks = _split_ident(leaf)
            slot_attribute.add(leaf)
            slot_attribute.update(leaf_toks)
            for ltok in (leaf, *leaf_toks):
                if len(ltok) >= 4 and any(ch.isalpha() for ch in ltok) and any(ch.isdigit() for ch in ltok):
                    exact_addresses.add(ltok)
            if is_primary and explicit_dotted_leaf is None:
                explicit_dotted_leaf = leaf
                explicit_dotted_leaf_tokens.update(leaf_toks)
            leaf_phrase = wording.phrase(" ".join(leaf_toks))
            if leaf_phrase and " " in leaf_phrase:
                exact_phrases.add(leaf_phrase)
        else:
            # Undotted subject/key belongs entirely to slot_attribute + predicate_tokens.
            undotted_toks = _split_ident(slug)
            slot_attribute.add(slug)
            slot_attribute.update(undotted_toks)
            if spaced_ident and " " in spaced_ident:
                exact_phrases.add(spaced_ident)

    slot_leaf_forms: set[str] = set()
    for st in slot_attribute:
        slot_leaf_forms.add(st)
        slot_leaf_forms.update(wording.forms(st))

    # 3. Predicate tokens (slot_attribute + tags + non-anchor, non-value title/body tokens).
    # NEVER strip ordinary English words via dev stoplists!
    predicate_tokens: set[str] = set(slot_attribute)
    value_tokens: set[str] = set()

    for tg in cand.tags:
        for ttok in _split_ident(tg):
            if ttok not in wording.ASKING and ttok not in entity_anchors:
                predicate_tokens.add(ttok)

    # Identify mid-sentence capitalized value literals on this candidate.
    mid_caps = _extract_cap_mid_words(cand.text)
    if cand.entity == "fact":
        # For keyed facts, raw value tokens that are numbers/codes/body-only-caps belong to value_tokens.
        for tok in wording.tokens(cand.text):
            if _PURE_NUM_RE.match(tok.word) or _CODE_OR_VERSION_RE.match(tok.raw):
                value_tokens.add(tok.word)
            elif tok.raw and tok.raw[0].isupper() and tok.word in stats.body_only_cap_values:
                value_tokens.add(tok.word)
    else:
        for w in mid_caps:
            if w in stats.body_only_cap_values and w not in slot_attribute:
                value_tokens.add(w)

    title_non_anchor: set[str] = set()
    for src_text, is_title in ((cand.title, True), (cand.text, False)):
        if not src_text:
            continue
        for tok in wording.tokens(wording.camel_split(src_text)):
            w = tok.word
            if len(w) < 2 or w in wording.ASKING or w in wording.FAINT or w in _EXTRA_CONTRACTIONS:
                continue
            if _PURE_NUM_RE.match(w) or _CODE_OR_VERSION_RE.match(tok.raw):
                value_tokens.add(w)
                continue
            if w in entity_anchors and w not in slot_attribute:
                continue
            if w in value_tokens and w not in slot_attribute:
                continue
            predicate_tokens.add(w)
            if is_title:
                title_non_anchor.add(w)

    predicate_forms: set[str] = set()
    for pt in predicate_tokens:
        predicate_forms.add(pt)
        predicate_forms.update(wording.forms(pt))

    full_parts = [
        cand.id if cand.entity == "fact" else "",
        cand.slot or "",
        cand.subject or "",
        " ".join(cand.keys),
        " ".join(cand.tags),
        cand.title,
        cand.text,
    ]
    full_folded_text = f" {wording.phrase(wording.camel_split(' '.join(p for p in full_parts if p)))} "

    # Spatial evidence detector for universal Where-question checks.
    has_spatial = bool(
        (slot_leaf_forms & _SPATIAL_TERMS)
        or (predicate_forms & _SPATIAL_TERMS)
        or _SPATIAL_PREP_PROPER_RE.search(cand.text or "")
        or _SPATIAL_PREP_PROPER_RE.search(cand.title or "")
        or _SPATIAL_PREP_LOWER_RE.search(cand.text or "")
        or _SPATIAL_PREP_LOWER_RE.search(cand.title or "")
    )
    has_measurement = bool(
        _MEASUREMENT_RE.search(cand.text or "")
        or _MEASUREMENT_RE.search(cand.title or "")
    )
    has_schedule_expr = bool(_SCHEDULE_CLAIM_RE.search(cand.text or "") or _SCHEDULE_CLAIM_RE.search(cand.title or ""))
    has_concrete_temporal = bool(
        has_schedule_expr
        or (slot_leaf_forms & _CONCRETE_TEMPORAL_TERMS)
        or (predicate_forms & _CONCRETE_TEMPORAL_TERMS)
        or _TEMPORAL_EXPR_RE.search(cand.text or "")
        or _TEMPORAL_EXPR_RE.search(cand.title or "")
    )
    has_non_temporal_dotted_leaf = bool(
        (explicit_dotted_leaf_tokens & _NON_TEMPORAL_ATTR_LEAVES)
        and not (explicit_dotted_leaf_tokens & _TEMPORAL_TERMS)
    )
    has_temporal = bool(
        has_concrete_temporal
        or (
            not has_non_temporal_dotted_leaf
            and ((slot_leaf_forms & _TEMPORAL_TERMS) or (predicate_forms & _TEMPORAL_TERMS))
        )
    )

    # Sub-domain tokens (distinctive slot leaf + short title tokens) for contrastive sibling pruning.
    subdomain_tokens: set[str] = set(explicit_dotted_leaf_tokens)
    for t in title_non_anchor:
        if len(t) >= 3 and t not in _GENERIC_PROJECT_NAMES and t not in _PERSONAL_SLOT_PREFIXES:
            subdomain_tokens.add(t)

    return CandidateSurfaces(
        entity_anchors=frozenset(entity_anchors),
        slot_attribute=frozenset(slot_attribute),
        slot_leaf_forms=frozenset(slot_leaf_forms),
        explicit_dotted_leaf=explicit_dotted_leaf,
        explicit_dotted_leaf_tokens=frozenset(explicit_dotted_leaf_tokens),
        predicate_tokens=frozenset(predicate_tokens),
        predicate_forms=frozenset(predicate_forms),
        value_tokens=frozenset(value_tokens),
        full_folded_text=full_folded_text,
        exact_addresses=frozenset(exact_addresses),
        exact_phrases=frozenset(exact_phrases),
        is_personal_self_slot=is_personal_self_slot,
        has_spatial=has_spatial,
        has_schedule_expr=has_schedule_expr,
        subdomain_tokens=frozenset(subdomain_tokens),
        has_temporal=has_temporal,
        has_concrete_temporal=has_concrete_temporal,
        has_measurement=has_measurement,
    )


def _fts_quote(term: str) -> str:
    clean = term.replace('"', "").strip()
    return f'"{clean}"' if clean else ""


def _build_fts_expr(
    groups: tuple[QueryGroup, ...],
    *,
    require_all: bool,
    literal_only: bool = False,
    vocab: frozenset[str] | None = None,
) -> str:
    clauses: list[str] = []
    for g in groups:
        if g.is_faint and len(groups) > 1:
            continue
        pool = g.lit if literal_only else (*g.lit, *g.syns)
        terms: list[str] = []
        for t in pool:
            if not t:
                continue
            if vocab is not None:
                # Prune terms absent from this vault's live vocabulary (mathematically 0 FTS hits!).
                if " " in t:
                    if not all(w in vocab for w in t.split()):
                        continue
                elif t not in vocab:
                    continue
            qt = _fts_quote(t)
            if qt:
                terms.append(qt)
        if not terms:
            if require_all:
                return ""
            continue
        clauses.append("(" + " OR ".join(terms) + ")" if len(terms) > 1 else terms[0])
    if not clauses:
        return ""
    return (" AND " if require_all else " OR ").join(clauses)


_SPECIFIC_QUESTION_RE = re.compile(
    r"(?:\?\s*$|^\s*(?:what|who|whom|whose|where|when|why|how|which|does|do|did|is|are|was|were|can|could|will|would|should|has|have|had)\b)",
    re.I,
)


def _is_specific_question(query: str) -> bool:
    """True when query asks a specific question (eligible for optional answerability verification)."""
    q = str(query or "").strip()
    if not q or _ENTITY_INSPECT_RE.search(q):
        return False
    return bool(_SPECIFIC_QUESTION_RE.search(q))


def _candidate_doc_text(cand: CandidateItem) -> str:
    """Format candidate memory with structured project/subject context for optional semantic verification."""
    body = (cand.text or "").strip()
    if len(body) > 900:
        body = body[:900].rsplit(" ", 1)[0].rstrip() + " ..."
    low = body.lower()
    parts: list[str] = []
    proj = (cand.project_id or "").strip()
    if proj and proj.lower() not in _GENERIC_PROJECT_NAMES and proj.lower().replace("-", " ") not in low:
        parts.append(proj.replace("-", " ").replace("_", " "))
    subj = (cand.subject or cand.slot or "").strip()
    if subj:
        clean_subj = subj.replace(".", " ").replace("-", " ").replace("_", " ").strip()
        if clean_subj and clean_subj.lower() not in low:
            parts.append(clean_subj)
    if parts:
        return f"{' - '.join(parts)}: {body}"
    return body


def _hydrate_and_evaluate_refs(
    con: sqlite3.Connection,
    discovered: dict[tuple[str, str, str], tuple[str, float]],
    stats: _VaultStats,
    *,
    v2_space: str | None,
    v1_proj_space: str | None,
    now_ts: float,
    include_tentative: bool,
    not_loaded: dict[str, int],
) -> tuple[list[CandidateItem], dict[tuple[str, str, str], CandidateItem]]:
    """Shared batched hydrate + dependency closure + cross-entity tombstone + truth.py evaluator."""
    if not discovered:
        return [], {}

    # 5. Batched hydrate + dependency closure (ZERO N+1!)
    fact_keys = sorted({ref_id for ent, _sp, ref_id in discovered if ent == "fact"})
    record_ids = sorted({ref_id for ent, _sp, ref_id in discovered if ent == "record"})

    # 5A. Hydrate facts + active fact_overrides (strictly keyed by (space, fact_key)!)
    fact_rows: list[sqlite3.Row] = []
    overrides_by_space_key: dict[tuple[str, str], list[sqlite3.Row]] = defaultdict(list)
    if fact_keys:
        marks = ",".join("?" for _ in fact_keys)
        if stats.has_space_col and v2_space:
            fact_rows = con.execute(
                f"SELECT * FROM facts WHERE key IN ({marks}) AND space = ?",
                (*fact_keys, v2_space),
            ).fetchall()
        elif v1_proj_space:
            fact_rows = con.execute(
                f"SELECT * FROM facts WHERE key IN ({marks}) AND project_id = ?",
                (*fact_keys, v1_proj_space),
            ).fetchall()
        else:
            fact_rows = con.execute(f"SELECT * FROM facts WHERE key IN ({marks})", fact_keys).fetchall()

        if stats.has_space_col and fact_rows:
            fact_rows = [
                fr for fr in fact_rows
                if ("fact", str(fr["space"]), str(fr["key"])) in discovered
            ]

        if stats.has_v2_tables and stats.has_fact_overrides and fact_rows:
            if v2_space:
                ov_rows = con.execute(
                    f"SELECT * FROM fact_overrides WHERE fact_key IN ({marks}) AND space = ? AND status = 'active'",
                    (*fact_keys, v2_space),
                ).fetchall()
            else:
                ov_rows = con.execute(
                    f"SELECT * FROM fact_overrides WHERE fact_key IN ({marks}) AND status = 'active'",
                    fact_keys,
                ).fetchall()
            for ov in ov_rows:
                ov_space = str(ov["space"]) if "space" in ov.keys() else "general"
                overrides_by_space_key[(ov_space, str(ov["fact_key"]))].append(ov)

    # 5B. Hydrate records + fixed-point dependency closure (overlays, bases, justified_by parents, conflicts_with peers)
    rec_rows_by_id: dict[str, sqlite3.Row] = {}
    if record_ids:
        pending_ids: set[str] = set(record_ids)
        fetched_ids: set[str] = set()
        overlay_checked_ids: set[str] = set()
        depth = 0

        def _collect_record_deps(row: sqlite3.Row, out_ids: set[str]) -> None:
            if not stats.has_v2_tables:
                return
            ov_t = row["overrides_target"]
            if ov_t:
                out_ids.add(str(ov_t))
            jb_raw = row["justified_by_json"]
            if jb_raw and jb_raw != "[]":
                try:
                    for pid in json.loads(str(jb_raw)):
                        if pid:
                            out_ids.add(str(pid))
                except ValueError:
                    pass
            cw_raw = row["conflicts_with_json"]
            if cw_raw and cw_raw != "[]":
                try:
                    for cid in json.loads(str(cw_raw)):
                        if cid:
                            out_ids.add(str(cid))
                except ValueError:
                    pass

        while depth <= truth.MAX_SUPPORT_DEPTH + 2:
            batch = sorted(pending_ids - fetched_ids)
            unchecked_ov = (
                sorted(set(rec_rows_by_id.keys()) - overlay_checked_ids)
                if (stats.has_v2_tables and stats.has_rec_overrides)
                else []
            )
            if not batch and not unchecked_ov:
                break

            next_ids: set[str] = set()
            if batch:
                fetched_ids.update(batch)
                marks = ",".join("?" for _ in batch)
                if stats.has_space_col and v2_space:
                    rows = con.execute(
                        f"SELECT * FROM records WHERE id IN ({marks}) AND space = ?",
                        (*batch, v2_space),
                    ).fetchall()
                elif v1_proj_space:
                    rows = con.execute(
                        f"SELECT * FROM records WHERE id IN ({marks}) AND project_id = ?",
                        (*batch, v1_proj_space),
                    ).fetchall()
                else:
                    rows = con.execute(f"SELECT * FROM records WHERE id IN ({marks})", batch).fetchall()

                for r in rows:
                    rid = str(r["id"])
                    rec_rows_by_id[rid] = r
                    _collect_record_deps(r, next_ids)

            # Reverse-discover active overlays targeting ANY newly-hydrated record (fixed-point batched query!)
            if stats.has_v2_tables and stats.has_rec_overrides:
                ov_targets = sorted(set(rec_rows_by_id.keys()) - overlay_checked_ids)
                if ov_targets:
                    overlay_checked_ids.update(ov_targets)
                    ov_marks = ",".join("?" for _ in ov_targets)
                    if stats.has_space_col and v2_space:
                        ov_rec_rows = con.execute(
                            f"SELECT * FROM records WHERE overrides_target IN ({ov_marks}) AND space = ?",
                            (*ov_targets, v2_space),
                        ).fetchall()
                    elif v1_proj_space:
                        ov_rec_rows = con.execute(
                            f"SELECT * FROM records WHERE overrides_target IN ({ov_marks}) AND project_id = ?",
                            (*ov_targets, v1_proj_space),
                        ).fetchall()
                    else:
                        ov_rec_rows = con.execute(
                            f"SELECT * FROM records WHERE overrides_target IN ({ov_marks})",
                            ov_targets,
                        ).fetchall()
                    for ovr in ov_rec_rows:
                        orid = str(ovr["id"])
                        target_id = str(ovr["overrides_target"])
                        ospace = str(ovr["space"]) if stats.has_space_col else "general"
                        target_row = rec_rows_by_id.get(target_id)
                        if stats.has_space_col and target_row is not None and str(target_row["space"]) != ospace:
                            continue
                        if ("record", ospace, orid) not in discovered and ("record", ospace, target_id) in discovered:
                            p_pass, p_bm25 = discovered[("record", ospace, target_id)]
                            discovered[("record", ospace, orid)] = (p_pass, p_bm25)
                        if orid not in rec_rows_by_id:
                            rec_rows_by_id[orid] = ovr
                            fetched_ids.add(orid)
                            _collect_record_deps(ovr, next_ids)

            pending_ids = next_ids - fetched_ids
            depth += 1

    # 5C. Check redacted sources in one batch IN (...) query
    source_ids: set[str] = set()
    for frow in fact_rows:
        source_ids.add(str(frow["source_id"]))
    for ovs in overrides_by_space_key.values():
        for ov in ovs:
            source_ids.add(str(ov["source_id"]))
    for rrow in rec_rows_by_id.values():
        source_ids.add(str(rrow["source_id"]))

    redacted_sources: set[str] = set()
    if source_ids and stats.has_redacted_sources:
        slist = sorted(source_ids)
        marks = ",".join("?" for _ in slist)
        for srow in con.execute(
            f"SELECT id FROM sources WHERE id IN ({marks}) AND redacted_at IS NOT NULL",
            slist,
        ).fetchall():
            redacted_sources.add(str(srow[0]))

    # 5D. Check tombstones & irreversible supersessions in batch, strictly keyed by space
    # and enforced across ALL entity types (fact and record) within the same space.
    tomb_space_ids: set[tuple[str, str]] = set()
    tomb_space_hashes: set[tuple[str, str]] = set()
    sup_rec_ids_by_space: dict[str, set[str]] = defaultdict(set)
    if stats.has_v2_tables and (stats.has_tombstones or stats.has_superseded_tombstones):
        if stats.has_tombstones and (rec_rows_by_id or fact_rows):
            all_ids_lower = sorted({
                *(rid.lower() for rid in rec_rows_by_id.keys()),
                *(str(fr["key"]).lower() for fr in fact_rows),
                *(str(ov["id"]).lower() for ovs in overrides_by_space_key.values() for ov in ovs),
            })
            all_hashes: set[str] = set()
            for r in rec_rows_by_id.values():
                rkeys = r.keys()
                rh = str(r["content_sha256"] or "") if "content_sha256" in rkeys else ""
                if not rh:
                    rh = truth.normalize_content_hash(str(r["body"] or ""))
                if rh:
                    all_hashes.add(rh)
                rth = truth.normalize_content_hash(str(r["title"] or ""))
                if rth:
                    all_hashes.add(rth)
            for fr in fact_rows:
                fkeys_cols = fr.keys()
                fh = str(fr["content_sha256"] or "") if "content_sha256" in fkeys_cols else ""
                if fh:
                    all_hashes.add(fh)
                fvh = truth.normalize_content_hash(str(fr["value"] or ""))
                if fvh:
                    all_hashes.add(fvh)
            for ovs in overrides_by_space_key.values():
                for ov in ovs:
                    ovh = truth.normalize_content_hash(str(ov["value"] or ""))
                    if ovh:
                        all_hashes.add(ovh)

            if all_ids_lower:
                id_marks = ",".join("?" for _ in all_ids_lower)
                if v2_space:
                    trows = con.execute(
                        f"SELECT space, target_id, content_sha256 FROM content_tombstones WHERE space = ? AND lower(target_id) IN ({id_marks})",
                        (v2_space, *all_ids_lower),
                    ).fetchall()
                else:
                    trows = con.execute(
                        f"SELECT space, target_id, content_sha256 FROM content_tombstones WHERE lower(target_id) IN ({id_marks})",
                        all_ids_lower,
                    ).fetchall()
                for tr in trows:
                    tspace = str(tr[0])
                    if tr[1]:
                        tomb_space_ids.add((tspace, str(tr[1]).lower()))
                    if tr[2] and str(tr[2]) not in truth.TRIVIAL_SCALAR_HASHES:
                        tomb_space_hashes.add((tspace, str(tr[2])))

            if all_hashes:
                hlist = sorted(h for h in all_hashes if h not in truth.TRIVIAL_SCALAR_HASHES)
                if hlist:
                    hmarks = ",".join("?" for _ in hlist)
                    if v2_space:
                        hrows = con.execute(
                            f"SELECT space, target_id, content_sha256 FROM content_tombstones WHERE space = ? AND content_sha256 IN ({hmarks})",
                            (v2_space, *hlist),
                        ).fetchall()
                    else:
                        hrows = con.execute(
                            f"SELECT space, target_id, content_sha256 FROM content_tombstones WHERE content_sha256 IN ({hmarks})",
                            hlist,
                        ).fetchall()
                    for tr in hrows:
                        tspace = str(tr[0])
                        if tr[1]:
                            tomb_space_ids.add((tspace, str(tr[1]).lower()))
                        if tr[2] and str(tr[2]) not in truth.TRIVIAL_SCALAR_HASHES:
                            tomb_space_hashes.add((tspace, str(tr[2])))

        if rec_rows_by_id and stats.has_superseded_tombstones:
            rids = sorted(rec_rows_by_id.keys())
            marks = ",".join("?" for _ in rids)
            if v2_space:
                srows = con.execute(
                    f"SELECT space, record_id FROM superseded_tombstones WHERE space = ? AND record_id IN ({marks})",
                    (v2_space, *rids),
                ).fetchall()
            else:
                srows = con.execute(
                    f"SELECT space, record_id FROM superseded_tombstones WHERE record_id IN ({marks})",
                    rids,
                ).fetchall()
            for sr in srows:
                if sr[1]:
                    sup_rec_ids_by_space[str(sr[0])].add(str(sr[1]))

    # 6. Out-of-SQL truth evaluation
    eligible_candidates: list[CandidateItem] = []
    eligible_by_ref: dict[tuple[str, str, str], CandidateItem] = {}

    # 6A. Evaluate facts (key/override-ID tombstones only on read so forgetting one key never hides
    # an unrelated surviving fact or override that happens to share the same value string).
    for frow in fact_rows:
        fkeys_set = set(frow.keys())
        fspace = str(frow["space"]) if "space" in fkeys_set else "general"
        fkey = str(frow["key"])
        if (fspace, fkey.lower()) in tomb_space_ids:
            not_loaded["forgotten"] += 1
            continue
        fstatus = str(frow["status"])
        if fstatus not in ("current", "disputed"):
            not_loaded[fstatus] += 1
            continue
        if "epistemic" in fkeys_set and str(frow["epistemic"]) == "tentative" and not include_tentative:
            not_loaded["tentative"] += 1
            continue
        live_ovs = [
            ov for ov in overrides_by_space_key.get((fspace, fkey), [])
            if (fspace, str(ov["id"]).lower()) not in tomb_space_ids
        ]
        fview = truth.evaluate_fact_truth(
            frow,
            live_ovs,
            now_ts=now_ts,
            include_tentative=include_tentative,
        )
        if fview is None:
            # Classify temporal rejection accurately
            try:
                vf = truth.parse_iso_utc(frow["valid_from"]) if ("valid_from" in fkeys_set and frow["valid_from"]) else None
                ex = truth.parse_iso_utc(frow["expires_at"]) if ("expires_at" in fkeys_set and frow["expires_at"]) else None
            except truth.TruthValidationError:
                not_loaded["invalid_timestamp"] += 1
                continue
            if vf is not None and now_ts < vf:
                not_loaded["not_yet_valid"] += 1
            elif ex is not None and now_ts >= ex:
                not_loaded["expired"] += 1
            else:
                not_loaded["below_gate"] += 1
            continue

        if fview.source_id in redacted_sources:
            not_loaded["redacted"] += 1
            continue

        # Render concise fact claim text
        val_str = f"{fview.value} {fview.unit}".strip() if fview.unit else fview.value
        quote_s = fview.quote.strip()
        if quote_s and fview.value.lower() in quote_s.lower():
            claim_text = quote_s
        else:
            claim_text = f"{fview.key}: {val_str}"

        pass_hit, bm25_pos = discovered.get(("fact", fspace, fkey), ("expanded_or", 0.0))
        cand = CandidateItem(
            id=fview.key,
            entity="fact",
            space=fview.space,
            project_id=fview.project_id,
            kind="fact",
            title=fview.key,
            text=claim_text,
            subject=fview.key,
            slot=fview.key if truth.is_single_valued_slot(fview.key) else None,
            status=fstatus,
            epistemic=fview.epistemic,
            source_type=fview.source_type,
            confidence=fview.confidence,
            updated_at=fview.updated_at,
            expires_at=fview.expires_at,
            is_override=fview.is_override,
            standing=False,
            triggers=(),
            keys=(fview.key,),
            tags=(),
            conflicts_with=(),
            pass_hit=pass_hit,
            bm25_pos=bm25_pos,
        )
        eligible_candidates.append(cand)
        eligible_by_ref[("fact", fview.space, fkey)] = cand

    # 6B. Evaluate records via truth.evaluate_effective_truth, isolated per space
    if rec_rows_by_id:
        recs_by_space: dict[str, list[truth.TruthRecord]] = defaultdict(list)
        for r in rec_rows_by_id.values():
            tr = truth.row_to_truth_record(r)
            if not tr.content_sha256 and tr.body:
                tr.content_sha256 = truth.normalize_content_hash(tr.body)
            recs_by_space[tr.space].append(tr)

        for rspace, space_recs in recs_by_space.items():
            space_sup = set(sup_rec_ids_by_space.get(rspace, ()))
            for tr in space_recs:
                if (
                    tr.supersedes
                    and tr.overrides_target is None
                    and tr.epistemic == "settled"
                    and tr.status not in ("inbox", "retracted", "forgotten")
                ):
                    space_sup.add(tr.supersedes)
            space_tomb_ids = frozenset(tid for sp, tid in tomb_space_ids if sp == rspace)
            space_tomb_hashes = frozenset(th for sp, th in tomb_space_hashes if sp == rspace)
            snap = truth.TruthSnapshot(
                records=space_recs,
                tombstoned_ids=space_tomb_ids,
                tombstoned_hashes=space_tomb_hashes,
                permanently_superseded_ids=frozenset(space_sup),
            )
            ev = truth.evaluate_effective_truth(snap, now_ts=now_ts, include_tentative=include_tentative)
            for k, v in ev.not_loaded_counts.items():
                not_loaded[k] += v

            for rec in ev.eligible:
                if rec.source_id in redacted_sources:
                    not_loaded["redacted"] += 1
                    continue
                body_s = rec.body.strip()
                title_s = rec.title.strip()
                if title_s:
                    title_hash = truth.normalize_content_hash(title_s)
                    if title_hash and title_hash in space_tomb_hashes:
                        title_s = ""
                        if not body_s:
                            not_loaded["forgotten"] += 1
                            continue
                if title_s and body_s:
                    t_fold = wording.fold(title_s)
                    b_fold = wording.fold(body_s)
                    if t_fold and t_fold[:24] not in b_fold[:160]:
                        claim_text = f"{title_s}: {body_s}"
                    else:
                        claim_text = body_s
                else:
                    claim_text = body_s if body_s else title_s
                pass_hit, bm25_pos = discovered.get(("record", rec.space, rec.id), ("expanded_or", 0.0))
                cand = CandidateItem(
                    id=rec.id,
                    entity="record",
                    space=rec.space,
                    project_id=rec.project_id,
                    kind=rec.kind,
                    title=title_s,
                    text=claim_text,
                    subject=rec.subject,
                    slot=rec.slot,
                    status=rec.status,
                    epistemic=rec.epistemic,
                    source_type=rec.source_type,
                    confidence=rec.confidence,
                    updated_at=rec.updated_at,
                    expires_at=rec.expires_at,
                    is_override=(rec.id in ev.active_override_ids),
                    overrides_target=rec.overrides_target,
                    standing=rec.standing,
                    triggers=tuple(rec.triggers),
                    keys=tuple(rec.keys),
                    tags=tuple(rec.tags),
                    conflicts_with=tuple(rec.conflicts_with),
                    raw_body=body_s,
                    pass_hit=pass_hit,
                    bm25_pos=bm25_pos,
                )
                eligible_candidates.append(cand)
                eligible_by_ref[("record", rec.space, rec.id)] = cand

    return eligible_candidates, eligible_by_ref


def _validate_semantic_hook_params(hook: Any) -> tuple[float, float, int]:
    """Validate numeric hook parameters strictly (reject bools, NaN, Inf, non-int top_k)."""
    raw_veto = getattr(hook, "tau_veto", -0.5)
    raw_rescue = getattr(hook, "tau_rescue", 3.5)
    raw_top_k = getattr(hook, "top_k", 8)
    if isinstance(raw_veto, bool) or isinstance(raw_rescue, bool) or isinstance(raw_top_k, bool):
        raise ValueError("semantic hook tau_veto, tau_rescue, and top_k must not be booleans")
    if not isinstance(raw_top_k, int):
        raise ValueError("semantic hook top_k must be an integer")
    try:
        tau_veto = float(raw_veto)
        tau_rescue = float(raw_rescue)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"semantic hook thresholds must be finite numbers: {exc}") from exc
    if not math.isfinite(tau_veto) or not math.isfinite(tau_rescue):
        raise ValueError("semantic hook tau_veto and tau_rescue must be finite numbers")
    if raw_top_k < 1:
        raise ValueError("semantic hook top_k must be >= 1")
    return tau_veto, tau_rescue, int(raw_top_k)


def _require_finite_score(raw_score: Any) -> float:
    """Validate verifier score strictly (reject bools, NaN, Inf, non-numbers)."""
    if isinstance(raw_score, bool):
        raise ValueError("semantic verifier score must not be a boolean")
    try:
        val = float(raw_score)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"semantic verifier score must be a finite number: {exc}") from exc
    if not math.isfinite(val):
        raise ValueError("semantic verifier score must be a finite number")
    return val


def _has_valid_reciprocal_peers(
    cand: CandidateItem,
    by_ref: dict[tuple[str, str, str], CandidateItem],
) -> bool:
    """True when a non-disputed item or a disputed item with ALL reciprocal peers live in by_ref."""
    if cand.status != "disputed":
        return True
    if not cand.conflicts_with:
        return False
    for pid in cand.conflicts_with:
        peer = by_ref.get(("record", cand.space, pid))
        if peer is None or peer.status != "disputed" or cand.id not in peer.conflicts_with:
            return False
    return True


def _discover_semantic_fallback_candidates(
    con: sqlite3.Connection,
    query: str,
    stats: _VaultStats,
    semantic_hook: Any,
    *,
    v2_space: str | None,
    v1_proj_space: str | None,
    now_ts: float,
    include_tentative: bool,
    max_scan: int = 2500,
) -> tuple[list[CandidateItem], dict[tuple[str, str, str], CandidateItem]]:
    """Truth-verified Stage-1.5 dense fallback: EVERY candidate passes _hydrate_and_evaluate_refs first."""
    all_refs: dict[tuple[str, str, str], tuple[str, float]] = {}
    try:
        if stats.has_space_col:
            if v2_space:
                for r in con.execute(
                    "SELECT id, space FROM records WHERE space = ? AND status IN ('active','open','waiting','disputed') AND epistemic = 'settled' ORDER BY updated_at DESC LIMIT ?",
                    (v2_space, max_scan),
                ).fetchall():
                    all_refs[("record", str(r[1]), str(r[0]))] = ("expanded_or", 0.0)
                for r in con.execute(
                    "SELECT key, space FROM facts WHERE space = ? AND status IN ('current','disputed') AND epistemic = 'settled' ORDER BY updated_at DESC LIMIT ?",
                    (v2_space, max_scan),
                ).fetchall():
                    all_refs[("fact", str(r[1]), str(r[0]))] = ("expanded_or", 0.0)
            else:
                for r in con.execute(
                    "SELECT id, space FROM records WHERE status IN ('active','open','waiting','disputed') AND epistemic = 'settled' ORDER BY updated_at DESC LIMIT ?",
                    (max_scan,),
                ).fetchall():
                    all_refs[("record", str(r[1]), str(r[0]))] = ("expanded_or", 0.0)
                for r in con.execute(
                    "SELECT key, space FROM facts WHERE status IN ('current','disputed') AND epistemic = 'settled' ORDER BY updated_at DESC LIMIT ?",
                    (max_scan,),
                ).fetchall():
                    all_refs[("fact", str(r[1]), str(r[0]))] = ("expanded_or", 0.0)
        elif v1_proj_space:
            for r in con.execute(
                "SELECT id FROM records WHERE project_id = ? AND status IN ('active','open','waiting','disputed') ORDER BY updated_at DESC LIMIT ?",
                (v1_proj_space, max_scan),
            ).fetchall():
                all_refs[("record", "general", str(r[0]))] = ("expanded_or", 0.0)
            for r in con.execute(
                "SELECT key FROM facts WHERE project_id = ? AND status IN ('current','disputed') ORDER BY updated_at DESC LIMIT ?",
                (v1_proj_space, max_scan),
            ).fetchall():
                all_refs[("fact", "general", str(r[0]))] = ("expanded_or", 0.0)
        else:
            for r in con.execute(
                "SELECT id FROM records WHERE status IN ('active','open','waiting','disputed') ORDER BY updated_at DESC LIMIT ?",
                (max_scan,),
            ).fetchall():
                all_refs[("record", "general", str(r[0]))] = ("expanded_or", 0.0)
            for r in con.execute(
                "SELECT key FROM facts WHERE status IN ('current','disputed') ORDER BY updated_at DESC LIMIT ?",
                (max_scan,),
            ).fetchall():
                all_refs[("fact", "general", str(r[0]))] = ("expanded_or", 0.0)
    except sqlite3.Error:
        return [], {}

    if not all_refs:
        return [], {}

    discard_counts: dict[str, int] = defaultdict(int)
    truth_verified, by_ref = _hydrate_and_evaluate_refs(
        con,
        all_refs,
        stats,
        v2_space=v2_space,
        v1_proj_space=v1_proj_space,
        now_ts=now_ts,
        include_tentative=include_tentative,
        not_loaded=discard_counts,
    )
    if not truth_verified:
        return [], {}

    # Exclude orphaned disputed claims BEFORE they can ever reach embedders or verifiers!
    truth_verified = [c for c in truth_verified if _has_valid_reciprocal_peers(c, by_ref)]
    if not truth_verified:
        return [], {}

    _, _, top_k = _validate_semantic_hook_params(semantic_hook)
    if semantic_hook.has_embedder() and len(truth_verified) > top_k:
        ref_map: dict[str, CandidateItem] = {}
        rank_input: list[tuple[str, str]] = []
        for cand in truth_verified:
            rkey = f"{cand.entity}:{cand.space}:{cand.id}"
            ref_map[rkey] = cand
            rank_input.append((rkey, _candidate_doc_text(cand)))
        try:
            seq_row = con.execute("SELECT coalesce(max(seq), 0) FROM write_log").fetchone()
            write_seq = int(seq_row[0]) if seq_row else 0
        except sqlite3.Error:
            write_seq = 0
        vault_key = f"{_db_identity(con)}:{v2_space or v1_proj_space or 'all'}"
        top_keys = semantic_hook.rank_candidates(vault_key, write_seq, query, rank_input, top_k)
        ranked = [ref_map[k] for k in top_keys if k in ref_map]
        return ranked, by_ref

    return truth_verified[:top_k], by_ref


_PREF_QUERY_TERMS = frozenset({"preference", "preferences", "pref", "prefs"})
_PREF_SCOPE_FILLER = frozenset({
    "personal", "general", "user", "default", "own", "current",
    "list", "show", "get", "check", "print", "view", "display", "saved", "stored",
})
_SELF_REF_RE = re.compile(r"\b(?:i|me|my|mine|we|our|ours)\b", re.I)
_PREF_SUBJECT_ALIASES: dict[str, frozenset[str]] = {
    "communication": frozenset({
        "reply", "replies", "response", "responses", "answer", "answers",
        "concise", "brief", "short", "verbose", "tone", "style", "message",
        "messages", "writing", "write", "format", "formatted", "email", "slack",
        "communicate", "communication", "comms", "direct", "plain",
    }),
    "comms": frozenset({
        "reply", "replies", "response", "responses", "concise", "brief",
        "short", "tone", "style", "message", "messages", "writing", "email", "slack",
    }),
    "writing": frozenset({
        "reply", "replies", "response", "responses", "concise", "brief",
        "short", "tone", "style", "prose", "markdown", "format", "write", "writing",
    }),
    "style": frozenset({
        "reply", "replies", "response", "responses", "concise", "brief",
        "short", "tone", "style", "format", "formatted", "writing",
    }),
    "coding": frozenset({
        "code", "coding", "typescript", "javascript", "python", "pnpm", "npm",
        "bun", "vitest", "jest", "lint", "test", "tests", "commit", "commits",
        "pr", "prs", "git", "editor", "ide", "shell", "terminal", "strict",
        "framework", "stack", "tabs", "spaces", "indentation",
    }),
    "code": frozenset({
        "code", "coding", "typescript", "javascript", "python", "pnpm", "npm",
        "bun", "vitest", "jest", "commit", "commits", "pr", "prs", "strict",
        "style", "tabs", "spaces", "indentation",
    }),
    "workflow": frozenset({
        "commit", "commits", "pr", "prs", "git", "command", "commands",
        "runnable", "terminal", "test", "tests", "workflow", "deploy",
    }),
    "diet": frozenset({
        "diet", "dietary", "vegetarian", "vegan", "pescatarian", "allergy",
        "allergies", "allergic", "peanut", "peanuts", "nut", "nuts", "gluten",
        "dairy", "halal", "kosher", "food", "meal", "meals", "eat",
    }),
    "dietary": frozenset({
        "diet", "dietary", "vegetarian", "vegan", "pescatarian", "allergy",
        "allergies", "allergic", "peanut", "peanuts", "nut", "nuts", "gluten",
        "dairy", "halal", "kosher", "food", "meal", "meals", "eat",
    }),
    "food": frozenset({
        "diet", "dietary", "vegetarian", "vegan", "pescatarian", "allergy",
        "allergies", "allergic", "peanut", "peanuts", "nut", "nuts", "gluten",
        "dairy", "halal", "kosher", "food", "meal", "meals", "eat",
    }),
}


def _is_preference_inventory_query(q_analysis: QueryAnalysis) -> bool:
    """True when an explicit_recall query asks about the user's saved preferences."""
    if q_analysis.utility_kind == "hard" and not q_analysis.has_memory_cue:
        return False
    has_pref_term = any(
        (not g.is_faint) and (g.term in _PREF_QUERY_TERMS or bool(set(g.lit) & _PREF_QUERY_TERMS))
        for g in q_analysis.groups
    )
    if not has_pref_term:
        return False
    return bool(
        _SELF_REF_RE.search(q_analysis.raw)
        or q_analysis.wh_focus.focus_type in ("what", "which", "how")
    )


def _stage1_discover_and_hydrate(
    con: sqlite3.Connection,
    q_analysis: QueryAnalysis,
    stats: _VaultStats,
    *,
    mode: RecallMode = "explicit_recall",
    v2_space: str | None,
    v1_proj_space: str | None,
    project: str | None,
    now_ts: float,
    include_tentative: bool,
    max_items: int,
) -> tuple[list[CandidateItem], dict[tuple[str, str, str], CandidateItem], dict[str, int]]:
    """Stage-1 high-recall discovery + batched dependency-closed hydrate + out-of-SQL truth evaluation."""
    not_loaded: dict[str, int] = defaultdict(int)
    fetch_cap = min(60, max(32, 6 * max_items))

    # Track best pass_hit & bm25_pos per (entity, space, ref_id)
    pass_priority = {"exact": 5, "standing": 4, "literal_and": 3, "expanded_and": 2, "expanded_or": 1}
    discovered: dict[tuple[str, str, str], tuple[str, float]] = {}

    def _add_ref(ref: tuple[str, str, str], pass_name: str, bm25_pos: float = 0.0) -> None:
        prev = discovered.get(ref)
        if prev is None:
            discovered[ref] = (pass_name, bm25_pos)
            return
        prev_pass, prev_bm25 = prev
        best_pass = pass_name if pass_priority.get(pass_name, 0) > pass_priority.get(prev_pass, 0) else prev_pass
        discovered[ref] = (best_pass, max(prev_bm25, bm25_pos))

    # 1. Standing human safety constraints (indexed, <= 5 rows; skipped when vault has none)
    if stats.has_v2_tables and stats.has_standing:
        st_cols = "id, space" if stats.has_space_col else "id"
        st_sql = (
            f"SELECT {st_cols} FROM records "
            "WHERE standing = 1 AND status = 'active' AND kind = 'constraint' AND source_type = 'user_direct'"
        )
        st_params: list[Any] = []
        if v2_space:
            st_sql += " AND space = ?"
            st_params.append(v2_space)
        try:
            for srow in con.execute(st_sql, st_params).fetchall():
                sspace = str(srow[1]) if stats.has_space_col else "general"
                _add_ref(("record", sspace, str(srow[0])), "standing", 0.0)
        except sqlite3.Error:
            pass

    # 2. Exact whole-token key/id lookup + leaf-property lookup (O(1) via VaultStats)
    for ident in q_analysis.whole_idents:
        for ref in stats.exact_address_refs.get(ident, ()):
            _add_ref(ref, "exact", 0.0)

    for g in q_analysis.groups:
        if g.is_faint:
            continue
        for term in g.lit:
            refs = stats.slot_leaf_refs.get(term, ())
            for ref in refs[:20]:
                _add_ref(ref, "expanded_and", 0.0)
        for term in g.syns:
            refs = stats.slot_leaf_refs.get(term, ())
            for ref in refs[:12]:
                _add_ref(ref, "expanded_or", 0.0)

    # 3. Entity-inspect project fallback (for "What do we know about X?" / "Status of X")
    if q_analysis.is_entity_inspect:
        inspect_projects: set[str] = set()
        if project and wording.fold(project) not in _GENERIC_PROJECT_NAMES:
            inspect_projects.add(project)
        for pid, ptitle in stats.project_titles.items():
            pid_f = wording.fold(pid)
            if pid_f in _GENERIC_PROJECT_NAMES:
                continue
            ptoks = set(_split_ident(pid)) | set(_split_ident(ptitle))
            if any(g.term in ptoks for g in q_analysis.groups):
                inspect_projects.add(pid)
        for pid in list(inspect_projects)[:3]:
            try:
                if stats.has_space_col:
                    if v2_space:
                        for r in con.execute(
                            "SELECT id, space FROM records WHERE project_id = ? AND space = ? AND status IN ('active','open','waiting','disputed') LIMIT 25",
                            (pid, v2_space),
                        ).fetchall():
                            _add_ref(("record", str(r[1]), str(r[0])), "expanded_or", 0.0)
                        for r in con.execute(
                            "SELECT key, space FROM facts WHERE project_id = ? AND space = ? AND status IN ('current','disputed') LIMIT 25",
                            (pid, v2_space),
                        ).fetchall():
                            _add_ref(("fact", str(r[1]), str(r[0])), "expanded_or", 0.0)
                    else:
                        for r in con.execute(
                            "SELECT id, space FROM records WHERE project_id = ? AND status IN ('active','open','waiting','disputed') LIMIT 25",
                            (pid,),
                        ).fetchall():
                            _add_ref(("record", str(r[1]), str(r[0])), "expanded_or", 0.0)
                        for r in con.execute(
                            "SELECT key, space FROM facts WHERE project_id = ? AND status IN ('current','disputed') LIMIT 25",
                            (pid,),
                        ).fetchall():
                            _add_ref(("fact", str(r[1]), str(r[0])), "expanded_or", 0.0)
                else:
                    for r in con.execute(
                        "SELECT id FROM records WHERE project_id = ? AND status IN ('active','open','waiting','disputed') LIMIT 25",
                        (pid,),
                    ).fetchall():
                        _add_ref(("record", "general", str(r[0])), "expanded_or", 0.0)
                    for r in con.execute(
                        "SELECT key FROM facts WHERE project_id = ? AND status IN ('current','disputed') LIMIT 25",
                        (pid,),
                    ).fetchall():
                        _add_ref(("fact", "general", str(r[0])), "expanded_or", 0.0)
            except sqlite3.Error:
                pass

    # 3B. Scoped preference discovery for explicit preference inventory queries (NEVER in auto_turn)
    if mode == "explicit_recall" and _is_preference_inventory_query(q_analysis):
        pref_where = ["kind = 'preference'", "status IN ('active','open','waiting','disputed')"]
        pref_params: list[Any] = []
        if stats.has_space_col and v2_space:
            pref_where.append("space = ?")
            pref_params.append(v2_space)
        elif v1_proj_space:
            pref_where.append("project_id = ?")
            pref_params.append(v1_proj_space)
        pref_cols = "id, space" if stats.has_space_col else "id"
        try:
            for r in con.execute(
                f"SELECT {pref_cols} FROM records WHERE {' AND '.join(pref_where)} ORDER BY updated_at DESC LIMIT 25",
                pref_params,
            ).fetchall():
                pspace = str(r[1]) if stats.has_space_col else "general"
                _add_ref(("record", pspace, str(r[0])), "expanded_or", 0.0)
        except sqlite3.Error:
            pass

    # 4. FTS5 3-pass discovery (Pass 1 AND literal, Pass 2 AND expanded, Pass 3 OR expanded)
    active_groups = tuple(g for g in q_analysis.groups if not g.is_faint) or q_analysis.groups
    fts_passes: list[tuple[bool, bool, str]] = [(True, True, "literal_and"), (True, False, "expanded_and")]
    if len(active_groups) > 1:
        fts_passes.append((False, False, "expanded_or"))

    bm25_expr = (
        "bm25(search_fts, 0.0, 0.0, 0.0, 0.0, 0.0, 4.0, 1.0)"
        if stats.fts_has_space
        else "bm25(search_fts, 0.0, 0.0, 0.0, 0.0, 4.0, 1.0)"
    )

    seen_fts_exprs: set[str] = set()
    for req_all, lit_only, pass_name in fts_passes:
        expr = _build_fts_expr(active_groups, require_all=req_all, literal_only=lit_only, vocab=stats.fts_vocab)
        if not expr or expr in seen_fts_exprs:
            continue
        seen_fts_exprs.add(expr)
        where = ["search_fts MATCH ?", "entity IN ('fact', 'record')"]
        params: list[Any] = [expr]
        if stats.fts_has_space and v2_space:
            where.append("space = ?")
            params.append(v2_space)
        elif v1_proj_space:
            where.append("project_id = ?")
            params.append(v1_proj_space)
        fts_select = (
            f"SELECT entity, ref_id, space, {bm25_expr} AS rank "
            if stats.fts_has_space
            else f"SELECT entity, ref_id, {bm25_expr} AS rank "
        )
        sql = f"{fts_select}FROM search_fts WHERE {' AND '.join(where)} ORDER BY rank LIMIT ?"
        try:
            rows = con.execute(sql, (*params, fetch_cap)).fetchall()
        except sqlite3.OperationalError:
            rows = []
        for row in rows:
            rspace = str(row["space"]) if stats.fts_has_space else "general"
            ref = (str(row["entity"]), rspace, str(row["ref_id"]))
            bm25_pos = max(0.0, -float(row["rank"]))
            _add_ref(ref, pass_name, bm25_pos)

    eligible_candidates, eligible_by_ref = _hydrate_and_evaluate_refs(
        con,
        discovered,
        stats,
        v2_space=v2_space,
        v1_proj_space=v1_proj_space,
        now_ts=now_ts,
        include_tentative=include_tentative,
        not_loaded=not_loaded,
    )
    return eligible_candidates, eligible_by_ref, dict(not_loaded)


def _phrase_present(full_folded_text: str, phrase_str: str) -> bool:
    p = wording.phrase(phrase_str)
    if not p:
        return False
    if f" {p} " in full_folded_text:
        return True
    if " " in p:
        collapsed = p.replace(" ", "")
        if len(collapsed) >= 4 and f" {collapsed} " in full_folded_text:
            return True
    return False


def _match_terms_against_forms(
    terms: tuple[str, ...],
    surface_forms: frozenset[str],
    full_folded_text: str,
    *,
    allow_full_text_phrases: bool = True,
) -> str | None:
    for t in terms:
        if not t:
            continue
        if " " not in t:
            if t in surface_forms:
                return t
        elif allow_full_text_phrases and _phrase_present(full_folded_text, t):
            return t
    return None


def _match_standing_trigger(cand: CandidateItem, q_analysis: QueryAnalysis) -> str | None:
    if not cand.triggers:
        return None
    query_forms: set[str] = set()
    for g in q_analysis.groups:
        query_forms.add(g.term)
        query_forms.update(g.lit)
    q_padded = f" {wording.phrase(q_analysis.raw)} "
    for trig in cand.triggers:
        tf = wording.phrase(trig)
        if not tf:
            continue
        if " " in tf:
            if f" {tf} " in q_padded:
                return trig
        else:
            tforms = set(wording.forms(tf))
            tforms.add(tf)
            if tforms & query_forms:
                return trig
    return None


def _evaluate_candidate(
    cand: CandidateItem,
    q_analysis: QueryAnalysis,
    stats: _VaultStats,
    *,
    mode: RecallMode,
    project: str | None,
    eligible_count_by_group: dict[int, int],
    surfaces: CandidateSurfaces | None = None,
) -> tuple[AdmittedItem | None, str | None]:
    """Evaluate a single eligible candidate against Path S and mode-specific Stage-2 gates.

    Returns (AdmittedItem, None) on admission, or (None, reject_reason) on rejection.
    """
    # Disputed items are strictly suppressed in auto_turn.
    if mode == "auto_turn" and cand.status == "disputed":
        return None, "disputed"

    if surfaces is None:
        surfaces = build_candidate_surfaces(cand, stats)

    # 1. Shared Path S — Standing human safety constraints (even on utility turns!)
    if cand.standing and cand.kind == "constraint" and cand.source_type == "user_direct":
        matched_trig = _match_standing_trigger(cand, q_analysis)
        if matched_trig is not None:
            proj_f = wording.fold(project or "")
            cand_proj_f = wording.fold(cand.project_id)
            proj_count = stats.project_doc_counts.get(cand_proj_f, 0)
            other_max_proj = max(
                (
                    cnt
                    for pid, cnt in stats.project_doc_counts.items()
                    if pid != cand_proj_f and pid not in _GENERIC_PROJECT_NAMES
                ),
                default=0,
            )
            cand_proj_toks = set(_split_ident(cand_proj_f))
            explicit_other_proj_arg = bool(
                proj_f and proj_f not in _GENERIC_PROJECT_NAMES and proj_f != cand_proj_f
            )
            query_names_other_proj = any(
                (
                    lt in stats.project_tokens
                    and lt not in cand_proj_toks
                    and lt not in surfaces.entity_anchors
                    and lt not in _GENERIC_PROJECT_NAMES
                )
                for g in q_analysis.groups
                if not g.is_faint
                for lt in g.lit
            )
            is_dominant_workspace = bool(
                cand_proj_f
                and not explicit_other_proj_arg
                and not query_names_other_proj
                and stats.n_docs >= 25
                and proj_count >= max(15, int(0.25 * stats.n_docs))
                and proj_count >= 2 * other_max_proj
            )
            scope_ok = (
                cand_proj_f in _GENERIC_PROJECT_NAMES
                or is_dominant_workspace
                or (proj_f and proj_f == cand_proj_f)
                or any(
                    (set(g.lit) & surfaces.entity_anchors)
                    for g in q_analysis.groups
                    if not g.is_faint
                )
            )
            if scope_ok:
                return (
                    AdmittedItem(
                        candidate=cand,
                        score=1.0,
                        path="S_standing",
                        match_reason=f"standing safety rule: {matched_trig}",
                        reason_code="standing_trigger",
                        matched_groups=(),
                        covered_pred_groups=(),
                        focus_matched=True,
                        anchored=True,
                        is_standing=True,
                        is_override=cand.is_override,
                        is_disputed=(cand.status == "disputed"),
                        pred_coverage=1.0,
                        exact_slot_or_addr=True,
                        matched_pred_idf=4.0,
                        subdomain_tokens=surfaces.subdomain_tokens,
                    ),
                    None,
                )

    # 2. Hard utility-task brake (mechanical transforms / greetings / haikus without memory cue)
    if q_analysis.utility_kind == "hard" and not q_analysis.has_memory_cue:
        return None, "utility_task"

    # 3. Separate literal machine address hits (dotted key / rec-id / exact cand.id)
    # from multi-word natural-language phrases (surfaces.exact_phrases).
    # ONLY literal_addr_hit may override wh_focus / unmatched_named_entities and auto-admit!
    literal_addr_hit: str | None = None
    ov_target_fold = wording.fold(cand.overrides_target) if (cand.is_override and cand.overrides_target) else ""
    for ident in q_analysis.whole_idents:
        if ident in surfaces.exact_addresses:
            is_compact_code = (
                len(ident) >= 4
                and any(ch.isalpha() for ch in ident)
                and any(ch.isdigit() for ch in ident)
            )
            if (
                "." in ident
                or ident.startswith("rec-")
                or ident == wording.fold(cand.id)
                or (ov_target_fold and ident == ov_target_fold)
                or is_compact_code
            ):
                literal_addr_hit = ident
                break
    q_padded = f" {wording.phrase(q_analysis.raw)} "
    exact_phrase_hit: str | None = None
    for ph in surfaces.exact_phrases:
        if len(ph.split()) >= 2 and f" {ph} " in q_padded:
            exact_phrase_hit = ph
            break

    # 4. Partition non-FAINT query groups into entity-anchor groups vs predicate groups.
    active_groups = [g for g in q_analysis.groups if not g.is_faint]
    if not active_groups:
        active_groups = list(q_analysis.groups)

    anchor_group_indices: list[int] = []
    anchor_matched_terms: list[str] = []
    non_ambient_anchor = False
    pred_groups: list[QueryGroup] = []
    ambient_df_cutoff = max(15, int(0.18 * stats.n_docs)) if stats.n_docs >= 25 else 0
    for g in active_groups:
        # Check literal/form match against this candidate's entity_anchors
        if any(lt in surfaces.entity_anchors for lt in g.lit):
            anchor_group_indices.append(g.index)
            anchor_matched_terms.append(g.term)
            if not (ambient_df_cutoff and stats.df.get(g.term, 0) >= ambient_df_cutoff):
                non_ambient_anchor = True
        else:
            pred_groups.append(g)

    pfx_base = cand.slot.split(".", 1)[0] if (cand.slot and "." in cand.slot) else cand.project_id
    pfx_parts_set = {
        pt
        for pt in _split_ident(pfx_base)
        if len(pt) >= 2 and pt not in _GENERIC_PROJECT_NAMES and pt not in _PERSONAL_SLOT_PREFIXES
    }
    has_compound_prefix_anchor = bool(
        len(pfx_parts_set) >= 2
        and len(set(anchor_matched_terms) & pfx_parts_set) >= 2
    )
    explicit_anchor = (
        non_ambient_anchor
        or has_compound_prefix_anchor
        or (len(anchor_group_indices) > 0 and ambient_df_cutoff == 0)
    )
    proj_f = wording.fold(project or "")
    cand_proj_f = wording.fold(cand.project_id)
    ambient_project_anchor = bool(
        proj_f and proj_f not in _GENERIC_PROJECT_NAMES and proj_f == cand_proj_f
    )
    personal_self_anchor = bool(
        q_analysis.has_first_person
        and (cand.space == "personal" or surfaces.is_personal_self_slot or cand_proj_f == "personal")
        and (surfaces.is_personal_self_slot or cand_proj_f in _GENERIC_PROJECT_NAMES)
    )

    # Detect explicit named entities in the query that are completely absent from this candidate.
    unmatched_named_entities: set[str] = set()
    if q_analysis.named_entities:
        group_by_term = {g.term: g for g in q_analysis.groups}
        cand_surface_union = (
            surfaces.entity_anchors
            | surfaces.slot_attribute
            | surfaces.slot_leaf_forms
            | surfaces.predicate_tokens
            | surfaces.predicate_forms
        )
        for ent in q_analysis.named_entities:
            # On large vaults, an ambient vault-wide entity (e.g. employer name in >=18% of docs) is not a rare conflict.
            if stats.n_docs >= 25 and stats.df.get(ent, 0) >= max(15, int(0.18 * stats.n_docs)):
                continue
            cand_terms: list[str] = [ent, *wording.forms(ent)]
            grp = group_by_term.get(ent)
            if grp is not None:
                cand_terms.extend(grp.lit)
                cand_terms.extend(grp.syns)
            else:
                cand_terms.extend(wording.nicknames(ent, capitalized=True))
                cand_terms.extend(stats.acronym_phrases.get(ent, ()))
                cand_terms.extend(stats.alias_map.get(ent, ()))
            if ent in stats.alias_map:
                cand_terms.extend(stats.alias_map[ent])
            matched_ent = False
            for t in cand_terms:
                if not t:
                    continue
                if " " not in t:
                    if t in cand_surface_union or f" {t} " in surfaces.full_folded_text:
                        matched_ent = True
                        break
                elif _phrase_present(surfaces.full_folded_text, t):
                    matched_ent = True
                    break
            if not matched_ent:
                unmatched_named_entities.add(ent)

    # Reject before unique-slot / E2 / E4 / E3 when query names an explicit entity absent from this candidate
    # AND this candidate belongs to its own distinct entity anchor, personal self-slot, or unslotted personal fact.
    if unmatched_named_entities and literal_addr_hit is None and not explicit_anchor:
        if surfaces.entity_anchors or surfaces.is_personal_self_slot or (personal_self_anchor and cand.kind == "fact"):
            return None, "below_gate"

    # Check unique in-scope slot anchor (e.g. direct auto_turn question naming a unique key/slot leaf).
    unique_slot_anchor = False
    unique_slot_term: str | None = None
    if not unmatched_named_entities or explicit_anchor:
        for g in pred_groups:
            if g.is_value_like:
                continue
            slot_hit = _match_terms_against_forms(g.lit, surfaces.slot_leaf_forms, surfaces.full_folded_text, allow_full_text_phrases=False)
            if slot_hit is not None:
                owners = stats.slot_leaf_refs.get(slot_hit, stats.slot_leaf_refs.get(g.term, ()))
                same_space_owners = [o for o in owners if o[1] == cand.space]
                if len(same_space_owners) == 1 and same_space_owners[0] == (cand.entity, cand.space, cand.id):
                    unique_slot_anchor = True
                    unique_slot_term = slot_hit
                    break

    # Textbook utility brake (overridden by memory cue, explicit anchor, exact addr, or personal slot in explicit_recall)
    if q_analysis.utility_kind == "textbook" and not q_analysis.has_memory_cue:
        allow_personal_slot = (
            mode == "explicit_recall"
            and (personal_self_anchor or surfaces.is_personal_self_slot)
            and any(
                _match_terms_against_forms(g.lit, surfaces.slot_leaf_forms, surfaces.full_folded_text, allow_full_text_phrases=False)
                for g in pred_groups
            )
        )
        if not explicit_anchor and not literal_addr_hit and not allow_personal_slot:
            return None, "utility_task"

    # 5. Match predicate groups: literal/form first, then synonyms (subject to foothold rule).
    lit_pred_indices: list[int] = []
    lit_pred_terms: list[str] = []
    exact_slot_leaf_hit = False
    matched_slot_term: str | None = None

    for g in pred_groups:
        if g.is_value_like:
            continue
        # Check slot_attribute strictly against slot_leaf_forms / slot exact phrases (NEVER full body!)
        s_hit = _match_terms_against_forms(g.lit, surfaces.slot_leaf_forms, "", allow_full_text_phrases=False)
        if s_hit is None and surfaces.exact_phrases:
            for lt in g.lit:
                if " " in lt and lt in surfaces.exact_phrases:
                    s_hit = lt
                    break
        if s_hit is not None:
            exact_slot_leaf_hit = True
            if matched_slot_term is None:
                matched_slot_term = s_hit
            lit_pred_indices.append(g.index)
            lit_pred_terms.append(g.term)
            continue
        # Check predicate_tokens / predicate_forms
        p_hit = _match_terms_against_forms(g.lit, surfaces.predicate_forms, surfaces.full_folded_text, allow_full_text_phrases=True)
        if p_hit is not None:
            lit_pred_indices.append(g.index)
            lit_pred_terms.append(g.term)

    # Foothold determination: synonyms count ONLY with a foothold (or explicit_recall E4 / multi-synonym convergence).
    has_foothold = bool(
        literal_addr_hit is not None
        or exact_phrase_hit is not None
        or explicit_anchor
        or unique_slot_anchor
        or len(lit_pred_indices) >= 1
        or (cand.pass_hit == "literal_and" and (explicit_anchor or len(lit_pred_indices) >= 1))
        or (mode == "explicit_recall" and (ambient_project_anchor or personal_self_anchor))
    )

    query_all_forms: set[str] = set()
    for g in q_analysis.groups:
        query_all_forms.add(g.term)
        query_all_forms.update(g.lit)
        query_all_forms.update(g.syns)

    unasked_non_temporal_leaf = bool(
        surfaces.explicit_dotted_leaf_tokens
        and ((surfaces.explicit_dotted_leaf_tokens & _NON_TEMPORAL_ATTR_LEAVES) - query_all_forms)
        and not (surfaces.explicit_dotted_leaf_tokens & _TEMPORAL_TERMS)
    )
    has_non_temporal_pred_modifier = any(
        not pg.is_value_like and pg.term not in _TEMPORAL_HEAD_NOUNS
        for pg in pred_groups
    )

    syn_pred_indices: list[int] = []
    syn_pred_terms: list[str] = []
    syn_slot_leaf_hit = False
    lit_idx_set = set(lit_pred_indices)

    for g in pred_groups:
        if g.index in lit_idx_set or g.is_value_like:
            continue
        s_hit = _match_terms_against_forms(g.syns, surfaces.slot_leaf_forms, "", allow_full_text_phrases=False)
        if s_hit is None and surfaces.exact_phrases:
            for st in g.syns:
                if " " in st and st in surfaces.exact_phrases:
                    s_hit = st
                    break
        if s_hit is not None:
            syn_slot_leaf_hit = True
            if matched_slot_term is None:
                matched_slot_term = s_hit
            syn_pred_indices.append(g.index)
            syn_pred_terms.append(g.term)
            continue
        p_hit = _match_terms_against_forms(g.syns, surfaces.predicate_forms, surfaces.full_folded_text, allow_full_text_phrases=True)
        if p_hit is not None:
            syn_pred_indices.append(g.index)
            syn_pred_terms.append(g.term)
            continue
        # General temporal-schedule preference applicability (e.g. "time"/"book" matching a day/clock schedule preference)
        if (
            cand.kind in ("preference", "constraint")
            and (explicit_anchor or personal_self_anchor or len(lit_pred_indices) >= 1)
            and g.term in _SCHEDULE_QUERY_WORDS
            and surfaces.has_schedule_expr
            and not unasked_non_temporal_leaf
        ):
            syn_pred_indices.append(g.index)
            syn_pred_terms.append(g.term)
            continue
        # General temporal attribute equivalence (e.g. "date"/"deadline" matching a date/schedule claim with a foothold)
        if (
            (explicit_anchor or personal_self_anchor or len(lit_pred_indices) >= 1)
            and g.term in _TEMPORAL_HEAD_NOUNS
            and surfaces.has_temporal
            and not unasked_non_temporal_leaf
            and (not has_non_temporal_pred_modifier or len(lit_pred_indices) >= 1)
        ):
            syn_pred_indices.append(g.index)
            syn_pred_terms.append(g.term)

    # Apply foothold gate to synonym hits:
    # - auto_turn NEVER admits on synonym-only without a foothold.
    # - explicit_recall without foothold allows synonyms ONLY for unique single-attribute E4 or >=2-synonym convergence.
    allow_syn = has_foothold
    if not allow_syn and mode == "explicit_recall" and syn_pred_indices:
        if len(syn_pred_indices) >= 2:
            allow_syn = True
        elif len(pred_groups) <= 2 and syn_pred_indices:
            # Allow E4 uniqueness check downstream when single-attribute synonym matches a unique row in scope.
            if all(eligible_count_by_group.get(idx, 99) <= 2 for idx in syn_pred_indices):
                allow_syn = True

    active_syn_indices = syn_pred_indices if allow_syn else []
    active_syn_terms = syn_pred_terms if allow_syn else []
    if not allow_syn:
        syn_slot_leaf_hit = False

    matched_pred_set = set(lit_pred_indices) | set(active_syn_indices)
    matched_pred_indices = tuple(sorted(matched_pred_set))
    all_matched_indices = tuple(sorted(set(anchor_group_indices) | matched_pred_set))

    # 6. Universal grammatical wh-focus weighting & contradiction checks.
    wh = q_analysis.wh_focus
    focus_matched = False
    contradicts_focus = False

    if wh.focus_type == "where":
        leaf_toks = surfaces.explicit_dotted_leaf_tokens
        if (
            literal_addr_hit is None
            and leaf_toks
            and (leaf_toks & _NON_SPATIAL_ATTR_LEAVES)
            and not (leaf_toks & _SPATIAL_TERMS)
            and not surfaces.has_spatial
        ):
            contradicts_focus = True
        elif surfaces.has_spatial:
            focus_matched = True
        else:
            # Non-spatial candidate on a Where question without matching any spatial action verb
            spatial_query_hit = any(
                (g.term in _SPATIAL_TERMS or bool(set(g.syns) & _SPATIAL_TERMS))
                for g in pred_groups
                if g.index in matched_pred_set
            )
            if not spatial_query_hit and literal_addr_hit is None:
                contradicts_focus = True
    elif wh.focus_type == "when":
        asks_concrete_temporal = any(g.term in _TEMPORAL_HEAD_NOUNS for g in pred_groups)
        cand_answers_when = surfaces.has_concrete_temporal if asks_concrete_temporal else surfaces.has_temporal
        if unasked_non_temporal_leaf and literal_addr_hit is None:
            contradicts_focus = True
        elif cand_answers_when:
            focus_matched = True
        else:
            temporal_query_hit = any(
                (g.term in _TEMPORAL_TERMS or bool(set(g.syns) & _TEMPORAL_TERMS))
                for g in pred_groups
                if g.index in matched_pred_set
            )
            if not temporal_query_hit and literal_addr_hit is None:
                contradicts_focus = True
    elif wh.focus_type == "who":
        # Check if any matched predicate group or slot_attribute covers the asked role
        who_slot_hit = bool(surfaces.slot_leaf_forms & wh.focus_forms)
        focus_matched = bool(
            who_slot_hit
            or any(
                (g.term in wh.focus_tokens or bool(set(g.lit) & wh.focus_forms))
                for g in pred_groups
                if g.index in matched_pred_set
            )
        )
        if who_slot_hit and (explicit_anchor or ambient_project_anchor or personal_self_anchor):
            exact_slot_leaf_hit = True
            if matched_slot_term is None and wh.head_token:
                matched_slot_term = wh.head_token
        # Penalize/reject explicit contradicting role leaf (e.g. .author when asking for approver)
        leaf_toks = surfaces.explicit_dotted_leaf_tokens
        if (
            literal_addr_hit is None
            and leaf_toks
            and (leaf_toks & _ROLE_WORDS)
            and not (surfaces.slot_leaf_forms & wh.focus_forms)
            and not focus_matched
        ):
            contradicts_focus = True
    elif wh.focus_type == "what":
        head_tok = wh.head_token
        head_forms: frozenset[str] = (
            frozenset({head_tok, *wording.forms(head_tok), *wording.synonyms(head_tok)})
            if head_tok
            else frozenset()
        )
        head_matched = bool(
            head_tok
            and (
                (surfaces.slot_leaf_forms & head_forms)
                or (surfaces.predicate_forms & head_forms)
                or any(
                    (g.term == head_tok or bool(set(g.lit) & head_forms))
                    for g in pred_groups
                    if g.index in matched_pred_set
                )
                or (
                    head_tok in _TEMPORAL_HEAD_NOUNS
                    and surfaces.has_concrete_temporal
                    and not unasked_non_temporal_leaf
                    and (not has_non_temporal_pred_modifier or len(lit_pred_indices) >= 1)
                )
                or (
                    head_tok in _MEASUREMENT_HEAD_NOUNS
                    and surfaces.has_measurement
                    and not (
                        surfaces.explicit_dotted_leaf_tokens
                        and (surfaces.explicit_dotted_leaf_tokens & (_NON_SPATIAL_ATTR_LEAVES - _MEASUREMENT_HEAD_NOUNS))
                        and not (surfaces.slot_leaf_forms & head_forms)
                    )
                )
                or (
                    head_tok == "count"
                    and (
                        bool(_ANY_NUMBER_RE.search(cand.text or ""))
                        or bool(surfaces.slot_leaf_forms & {"count", "quota", "limit", "cap"})
                    )
                )
            )
        )
        if head_tok in _STRICT_CONCRETE_ATTR_NOUNS and not wh.is_multi_aspect:
            focus_matched = head_matched
            if not head_matched and literal_addr_hit is None:
                unmatched_leaf_attrs = (
                    (surfaces.explicit_dotted_leaf_tokens & _STRICT_CONCRETE_ATTR_NOUNS)
                    - head_forms
                )
                if head_tok in _MEASUREMENT_HEAD_NOUNS and not surfaces.has_measurement:
                    contradicts_focus = True
                elif head_tok in ("name", "names") and not (surfaces.slot_leaf_forms & head_forms) and not (surfaces.predicate_forms & head_forms):
                    contradicts_focus = True
                elif (
                    surfaces.explicit_dotted_leaf_tokens
                    and not (surfaces.slot_leaf_forms & head_forms)
                    and (not exact_slot_leaf_hit or bool(unmatched_leaf_attrs))
                ):
                    contradicts_focus = True
                elif surfaces.slot_attribute:
                    other_attrs = (surfaces.slot_attribute & _STRICT_CONCRETE_ATTR_NOUNS) - head_forms
                    if other_attrs:
                        contradicts_focus = True
        else:
            focus_matched = bool(
                any(
                    (g.term in wh.focus_tokens or bool(set(g.lit) & wh.focus_tokens))
                    for g in pred_groups
                    if g.index in matched_pred_set
                )
                or (
                    (exact_slot_leaf_hit or syn_slot_leaf_hit)
                    and bool(surfaces.slot_leaf_forms & wh.focus_forms)
                )
            )
            if (
                head_tok in _POLICY_UMBRELLA_NOUNS
                and not wh.is_multi_aspect
                and not head_matched
                and literal_addr_hit is None
                and surfaces.explicit_dotted_leaf_tokens
                and bool((surfaces.explicit_dotted_leaf_tokens & _NON_POLICY_ATTR_LEAVES) - query_all_forms)
            ):
                contradicts_focus = True

    # 6b. Compound modifier contrast guard (e.g. "ballot envelopes" MUST NOT match "donation envelopes"!)
    if literal_addr_hit is None and not explicit_anchor and len(pred_groups) >= 2 and matched_pred_set:
        q_raw_toks = wording.tokens(q_analysis.raw[:500])
        cand_raw_words = wording.words(wording.camel_split(cand.text or ""))
        unmatched_pred_terms = {g.term for g in pred_groups if g.index not in matched_pred_set and not g.is_value_like}
        matched_pred_terms_set = {g.term for g in pred_groups if g.index in matched_pred_set}
        for i_t in range(len(q_raw_toks) - 1):
            w_mod = q_raw_toks[i_t].word
            w_head = q_raw_toks[i_t + 1].word
            if (
                w_mod in unmatched_pred_terms
                and w_mod not in _GENERIC_MODIFIER_WORDS
                and (w_head in matched_pred_terms_set or wording.singular(w_head) in matched_pred_terms_set)
                and not q_raw_toks[i_t].asking
                and len(w_mod) >= 3
            ):
                # Check if candidate places a DIFFERENT non-asking content word directly before w_head!
                head_forms_c = {w_head, wording.singular(w_head), *wording.forms(w_head)}
                for j_c in range(1, len(cand_raw_words)):
                    if cand_raw_words[j_c] in head_forms_c:
                        prev_w = cand_raw_words[j_c - 1]
                        if (
                            prev_w != w_mod
                            and prev_w not in wording.ASKING
                            and prev_w not in wording.FAINT
                            and len(prev_w) >= 3
                            and prev_w not in query_all_forms
                        ):
                            return None, "focus_mismatch"

    # 7. Decoupled predicate coverage (strictly over non-anchor, non-FAINT, non-value predicate groups!).
    asked_pred_groups = [g for g in pred_groups if not g.is_value_like]
    total_weighted_pred_idf = 0.0
    matched_weighted_pred_idf = 0.0
    raw_matched_pred_idf = 0.0
    generic_matched_count = 0

    for g in asked_pred_groups:
        g_idf = stats.idf(g.term)
        focus_mult = 1.0
        if wh.focus_type == "who" and (g.term in wh.focus_tokens or bool(set(g.lit) & wh.focus_tokens)):
            focus_mult = 2.5
        elif wh.focus_type == "what":
            if wh.head_token in _STRICT_CONCRETE_ATTR_NOUNS and not wh.is_multi_aspect:
                if g.term == wh.head_token or wh.head_token in g.lit:
                    focus_mult = 2.5
            elif focus_matched and (g.term in wh.focus_tokens or bool(set(g.lit) & wh.focus_tokens)):
                focus_mult = 2.0
        total_weighted_pred_idf += g_idf * focus_mult

        if g.index in lit_idx_set:
            matched_weighted_pred_idf += g_idf * focus_mult * 1.0
            raw_matched_pred_idf += g_idf
            if stats.is_flood_generic(g.term):
                generic_matched_count += 1
        elif g.index in matched_pred_set:
            matched_weighted_pred_idf += g_idf * focus_mult * 0.85
            raw_matched_pred_idf += g_idf * 0.85
            if stats.is_flood_generic(g.term):
                generic_matched_count += 1

    pred_coverage = (
        min(1.0, matched_weighted_pred_idf / max(0.01, total_weighted_pred_idf))
        if asked_pred_groups
        else 0.0
    )
    generic_ratio = (
        generic_matched_count / max(1, len(matched_pred_indices))
        if matched_pred_indices
        else 1.0
    )

    # Deduplicated single-unit anchor IDF mass (compound entity counts as 1 unit, never 3!).
    anchor_idf_unit = max((stats.idf(t) for t in anchor_matched_terms), default=0.0)
    matched_total_idf = raw_matched_pred_idf + anchor_idf_unit

    # 8. Internal ranking score (never exposed in preview!).
    # Keep weights well-separated so partial-coverage siblings stay cleanly below the 0.78 cliff.
    idf_norm = matched_total_idf / (matched_total_idf + 3.0)
    pred_sig = (
        1.0 if (lit_pred_indices or exact_slot_leaf_hit)
        else (0.80 if active_syn_indices else 0.0)
    )
    anchor_bonus = (
        0.15 if (explicit_anchor or unique_slot_anchor or literal_addr_hit or exact_phrase_hit)
        else (0.10 if personal_self_anchor else (0.06 if ambient_project_anchor else 0.0))
    )
    focus_bonus = 0.10 if focus_matched else 0.0
    score = min(1.0, 0.50 * pred_coverage + 0.25 * idf_norm + 0.12 * pred_sig + anchor_bonus + focus_bonus)
    if literal_addr_hit is not None:
        score = max(score, 0.92)
    elif exact_phrase_hit is not None and not contradicts_focus and (focus_matched or pred_coverage >= 0.50):
        score = max(score, 0.88)
    elif exact_slot_leaf_hit and (explicit_anchor or personal_self_anchor or ambient_project_anchor) and pred_coverage >= 0.50:
        score = max(score, 0.88)
    if contradicts_focus:
        score *= 0.40

    # Episode guard in auto_turn (settled episodes are for explicit_recall unless strongly anchored).
    if mode == "auto_turn" and cand.kind == "episode":
        if literal_addr_hit is None and not (explicit_anchor and len(lit_pred_indices) >= 2 and pred_coverage >= 0.45):
            return None, "episode_suppressed"

    # Build plain-language match_reason (ZERO numeric scores!).
    anchor_label = (
        anchor_matched_terms[0] if anchor_matched_terms
        else (cand.project_id if ambient_project_anchor else (unique_slot_term or ""))
    )
    attr_label = matched_slot_term or (lit_pred_terms[0] if lit_pred_terms else (active_syn_terms[0] if active_syn_terms else ""))

    def _admit(path: str, reason_code: str, match_reason: str, *, anchored_flag: bool) -> tuple[AdmittedItem, None]:
        return (
            AdmittedItem(
                candidate=cand,
                score=score,
                path=path,
                match_reason=match_reason,
                reason_code=reason_code,
                matched_groups=all_matched_indices,
                covered_pred_groups=matched_pred_indices,
                focus_matched=focus_matched,
                anchored=anchored_flag,
                is_standing=False,
                is_override=cand.is_override,
                is_disputed=(cand.status == "disputed"),
                pred_coverage=pred_coverage,
                exact_slot_or_addr=bool(
                    literal_addr_hit is not None
                    or (exact_phrase_hit is not None and not contradicts_focus)
                    or exact_slot_leaf_hit
                ),
                matched_pred_idf=raw_matched_pred_idf,
                contradicts_focus=contradicts_focus,
                subdomain_tokens=surfaces.subdomain_tokens,
                is_personal_self=bool(surfaces.is_personal_self_slot),
                explicit_anchored=bool(explicit_anchor),
            ),
            None,
        )

    # 9. Mode-Specific Stage-2 Admission Paths
    if mode == "auto_turn":
        # A0: Exact whole-token literal machine address/key/id match ONLY
        if literal_addr_hit is not None and not contradicts_focus:
            label = f"matched key {cand.id}" if cand.entity == "fact" else f"matched id {literal_addr_hit}"
            return _admit("A0_exact", "exact_key", label, anchored_flag=True)

        if contradicts_focus:
            return None, "focus_mismatch"

        # Prevent bare literal 'preferences' in auto_turn from admitting an unrelated qualified preference
        # (e.g. 'What are my Acme travel preferences?' against an Acme communication preference).
        if any(g.term in _PREF_QUERY_TERMS for g in pred_groups):
            has_non_pref_hit = any(
                g.index in matched_pred_set and g.term not in _PREF_QUERY_TERMS
                for g in pred_groups
            )
            has_unmatched_qual = any(
                g.index not in matched_pred_set
                and g.term not in _PREF_QUERY_TERMS
                and g.term not in _PREF_SCOPE_FILLER
                for g in pred_groups
            )
            if has_unmatched_qual and not has_non_pref_hit:
                return None, "below_gate"

        # A2: Record-centric preference / constraint applicability (prevents full-prompt dilution).
        if cand.kind in ("preference", "constraint"):
            if (explicit_anchor or unique_slot_anchor) and len(matched_pred_indices) >= 1 and (exact_slot_leaf_hit or raw_matched_pred_idf >= 1.2):
                reason = f"{cand.kind} for {anchor_label or cand.project_id}"
                return _admit("A2_preference", "preference_match", reason, anchored_flag=True)
            if (
                personal_self_anchor
                and len(lit_pred_indices) >= 1
                and len(matched_pred_indices) >= 2
                and raw_matched_pred_idf >= 2.2
            ):
                reason = f"{cand.kind} matching {', '.join((lit_pred_terms + active_syn_terms)[:2])}"
                return _admit("A2_preference", "preference_match", reason, anchored_flag=True)

        # A1 / A3: Anchored decision/fact/task OR unique in-scope slot direct question (NEVER ambient project alone!)
        if (explicit_anchor or unique_slot_anchor) and len(matched_pred_indices) >= 1:
            if unique_slot_anchor and not explicit_anchor:
                # A3_unique_slot must never fire on one sub-word of a multi-word leaf (e.g. 'role' in
                # 'partner_role' or bare 'iso' in 'iso27001_status') or on casual non-question statements,
                # while still admitting direct full-slot questions like 'What is the ISO 27001 status?'.
                raw_leaf_parts = [
                    p
                    for p in re.split(r"[_\-\s]+", wording.fold(surfaces.explicit_dotted_leaf or ""))
                    if len(p) >= 2 and p not in wording.FAINT and p not in wording.ASKING
                ]
                has_multi_pred = len(matched_pred_indices) >= 2
                has_leaf_phrase = bool(exact_phrase_hit and exact_phrase_hit in surfaces.exact_phrases)
                is_direct_ask = bool(
                    wh.focus_type != "none"
                    or "?" in q_analysis.raw
                    or q_analysis.has_memory_cue
                    or personal_self_anchor
                )
                if len(raw_leaf_parts) >= 2 and not has_multi_pred and not has_leaf_phrase:
                    return None, "below_gate"
                if not has_multi_pred and not is_direct_ask:
                    return None, "below_gate"
                if len(raw_leaf_parts) == 1 and not has_multi_pred and not has_leaf_phrase:
                    seg = raw_leaf_parts[0]
                    seg_forms = {seg, wording.singular(seg), *wording.forms(seg), *wording.synonyms(seg)}
                    matched_forms = {
                        lt
                        for g in pred_groups
                        if g.index in matched_pred_set
                        for lt in (g.term, *g.lit, *g.syns)
                    }
                    if not (seg_forms & matched_forms):
                        return None, "below_gate"
            if (
                wh.focus_type in ("who", "what")
                and len(asked_pred_groups) >= 3
                and not focus_matched
                and not exact_slot_leaf_hit
                and pred_coverage < 0.38
            ):
                return None, "below_gate"
            if (
                exact_slot_leaf_hit
                or (pred_coverage >= 0.30 and raw_matched_pred_idf >= 1.5)
                or (len(lit_pred_indices) >= 2 and raw_matched_pred_idf >= 1.8)
            ):
                path = "A3_unique_slot" if (unique_slot_anchor and not explicit_anchor) else "A1_anchored"
                if anchor_label and attr_label:
                    reason = f"anchor {anchor_label} + attribute {attr_label}"
                else:
                    reason = f"matched attribute {attr_label or anchor_label}"
                return _admit(path, "anchored_attribute", reason, anchored_flag=True)

        return None, "below_gate"

    # mode == "explicit_recall"
    # E1: Exact whole-token literal machine key/id match ONLY
    if literal_addr_hit is not None and not contradicts_focus:
        label = f"matched key {cand.id}" if cand.entity == "fact" else f"matched key {literal_addr_hit}"
        return _admit("E1_exact", "exact_key", label, anchored_flag=True)

    if contradicts_focus:
        return None, "focus_mismatch"

    # Did the query explicitly name a different vault entity/project anchor that this candidate lacks?
    vault_anchor_pool = stats.project_tokens | stats.key_prefixes
    query_has_other_vault_anchor = bool(
        not explicit_anchor
        and any(g.term in vault_anchor_pool for g in asked_pred_groups)
    )

    # E2-pref: Bounded explicit_recall-only lookup over scoped kind='preference' records.
    # Runs BEFORE generic E2/E4 so a bare 'preferences'->'prefer' hit cannot hijack a qualified
    # preference question like 'What are my travel preferences?' or 'What are my coding preferences?'.
    if _is_preference_inventory_query(q_analysis):
        has_self_ref = bool(_SELF_REF_RE.search(q_analysis.raw))
        anchor_hit_set = set(anchor_matched_terms)
        qualifiers = [
            g
            for g in q_analysis.groups
            if not g.is_faint
            and g.term not in _PREF_QUERY_TERMS
            and not (set(g.lit) & _PREF_QUERY_TERMS)
            and g.term not in _PREF_SCOPE_FILLER
            and g.term not in anchor_hit_set
        ]
        cand_forms = surfaces.predicate_forms | surfaces.slot_leaf_forms | surfaces.entity_anchors

        def _qual_matches(qg: QueryGroup) -> bool:
            q_forms = set(qg.lit) | set(qg.syns) | {qg.term}
            alias_forms = _PREF_SUBJECT_ALIASES.get(qg.term, frozenset())
            return (
                bool(q_forms & cand_forms)
                or any(" " in t and _phrase_present(surfaces.full_folded_text, t) for t in q_forms)
                or bool(alias_forms & cand_forms)
            )

        pref_other_anchor = bool(
            not explicit_anchor
            and any(
                g.term in vault_anchor_pool and g.term not in _PREF_SUBJECT_ALIASES
                for g in asked_pred_groups
            )
        )
        if cand.kind == "preference" and not pref_other_anchor and not unmatched_named_entities:
            if not qualifiers:
                if has_self_ref:
                    score = 4.5
                    return _admit("E2_preference_inventory", "preference_match", "saved preference", anchored_flag=True)
                return None, "below_gate"
            if has_self_ref and all(_qual_matches(qg) for qg in qualifiers):
                score = 5.0
                return _admit(
                    "E2_preference_subject",
                    "preference_match",
                    f"preference for {qualifiers[0].term}",
                    anchored_flag=True,
                )
            return None, "below_gate"
        if not qualifiers and not has_self_ref:
            return None, "below_gate"
        if qualifiers and not any(_qual_matches(qg) for qg in qualifiers):
            return None, "below_gate"

    # E2: Anchored (explicit entity anchor, unique slot, ambient project, or personal self-anchor)
    is_e2_anchored = explicit_anchor or unique_slot_anchor or ambient_project_anchor or personal_self_anchor
    if is_e2_anchored:
        # Entity-inspect cue ("what do we know about X", "status of X") with no unstored asked attribute
        if q_analysis.is_entity_inspect and (explicit_anchor or ambient_project_anchor) and len(asked_pred_groups) == 0:
            return _admit(
                "E2_entity_inspect",
                "entity_inspect",
                f"project overview for {anchor_label or cand.project_id}",
                anchored_flag=True,
            )

        if wh.focus_type == "who" and focus_matched and exact_slot_leaf_hit and (explicit_anchor or ambient_project_anchor or personal_self_anchor):
            reason = f"anchor {anchor_label or cand.project_id} + role {attr_label or wh.head_token}"
            return _admit("E2_anchored", "anchored_attribute", reason, anchored_flag=True)

        if len(matched_pred_indices) >= 1:
            # Missing-attribute decoy check: 3+ asked predicates with only 1 non-focus modifier hit
            if (
                not wh.is_multi_aspect
                and len(asked_pred_groups) >= 3
                and len(matched_pred_indices) == 1
                and not focus_matched
                and not exact_slot_leaf_hit
                and pred_coverage < 0.30
            ):
                return None, "below_gate"
            # Multi-predicate wh-question where focus head missed and coverage is weak
            if (
                wh.focus_type in ("who", "what")
                and not wh.is_multi_aspect
                and len(asked_pred_groups) >= 3
                and not focus_matched
                and not exact_slot_leaf_hit
                and pred_coverage < 0.35
            ):
                return None, "below_gate"

            # Self-anchored personal slot guard: a single broad verb/leaf match (e.g. collect->pickup)
            # cannot hijack a multi-predicate question whose object nouns are absent from the candidate.
            if (
                personal_self_anchor
                and not explicit_anchor
                and not unique_slot_anchor
                and len(asked_pred_groups) >= 3
                and len(matched_pred_indices) == 1
                and pred_coverage < 0.45
            ):
                return None, "below_gate"

            admits_e2 = (
                (exact_slot_leaf_hit and explicit_anchor and pred_coverage >= 0.10)
                or (exact_slot_leaf_hit and ambient_project_anchor and pred_coverage >= 0.18)
                or (exact_slot_leaf_hit and unique_slot_anchor and len(asked_pred_groups) <= 3 and (q_analysis.has_memory_cue or pred_coverage >= 0.22))
                or (exact_slot_leaf_hit and (pred_coverage >= 0.30 or len(matched_pred_indices) >= 2 or len(asked_pred_groups) <= 2))
                or (syn_slot_leaf_hit and (has_foothold or personal_self_anchor) and (pred_coverage >= 0.40 or len(matched_pred_indices) >= 2 or len(asked_pred_groups) <= 2))
                or (wh.is_multi_aspect and (explicit_anchor or ambient_project_anchor) and len(lit_pred_indices) >= 1 and raw_matched_pred_idf >= 1.8 and pred_coverage >= 0.15)
                or (focus_matched and pred_coverage >= 0.25 and raw_matched_pred_idf >= 1.4)
                or (pred_coverage >= 0.30 and raw_matched_pred_idf >= 1.8)
                or (
                    len(matched_pred_indices) >= 2
                    and pred_coverage >= 0.25
                    and raw_matched_pred_idf >= 1.8
                    and (not wh.focus_tokens or focus_matched or wh.is_multi_aspect)
                )
            )
            if admits_e2:
                if personal_self_anchor and not explicit_anchor:
                    reason = f"asked attribute {attr_label}" if attr_label else "matched personal attribute"
                    return _admit("E2_self_anchored", "self_anchored_attribute", reason, anchored_flag=True)
                if anchor_label and attr_label:
                    reason = f"anchor {anchor_label} + attribute {attr_label}"
                else:
                    reason = f"matched attribute {attr_label or anchor_label}"
                return _admit("E2_anchored", "anchored_attribute", reason, anchored_flag=True)

    # E4: Single-attribute personal / scope question (avoids requiring 2-word unanchored floor).
    if len(matched_pred_indices) >= 1 and generic_ratio <= 0.50 and not query_has_other_vault_anchor and not unmatched_named_entities:
        focused_small = 1 <= len(asked_pred_groups) <= 2
        if focused_small:
            unique_in_scope = (
                (exact_slot_leaf_hit and surfaces.is_personal_self_slot)
                or q_analysis.is_plural_list
                or all(eligible_count_by_group.get(idx, 99) <= 2 for idx in matched_pred_indices)
            )
            attr_ok = (
                exact_slot_leaf_hit
                or syn_slot_leaf_hit
                or (pred_coverage >= 0.45 and raw_matched_pred_idf >= 1.8 and (len(lit_pred_indices) >= 1 or unique_in_scope))
            )
            if unique_in_scope and attr_ok:
                reason = f"asked attribute {attr_label}" if attr_label else "matched asked attribute"
                return _admit("E4_single_attr", "asked_attribute", reason, anchored_flag=bool(surfaces.is_personal_self_slot))

    # E3: Unanchored multi-token recall
    if len(matched_pred_indices) >= 2 and generic_ratio <= 0.45:
        if query_has_other_vault_anchor and not (len(lit_pred_indices) >= 2 and pred_coverage >= 0.55):
            return None, "below_gate"
        has_lit_or_multi_syn = (
            len(lit_pred_indices) >= 1
            or (len(active_syn_indices) >= 2 and pred_coverage >= 0.45 and raw_matched_pred_idf >= 2.5)
        )
        cov_ok = (
            (pred_coverage >= 0.38 and raw_matched_pred_idf >= 2.0)
            or (len(lit_pred_indices) >= 2 and pred_coverage >= 0.32 and raw_matched_pred_idf >= 2.0)
        )
        if has_lit_or_multi_syn and cov_ok:
            terms_str = ", ".join((lit_pred_terms + active_syn_terms)[:3])
            return _admit("E3_unanchored", "multi_term_match", f"matched terms: {terms_str}", anchored_flag=False)

    return None, "below_gate"


def render_claim_line(cand: CandidateItem, *, label_scope: bool = False, text_override: str | None = None) -> str:
    """Render one model-facing claim line with optional scope, disputed, and temporary-override prefixes."""
    text = (text_override if text_override is not None else cand.text).strip()
    if text_override is None and cand.entity == "record" and cand.title.strip():
        t_clean = cand.title.strip()
        if len(text) < 36 and t_clean.lower() not in text.lower() and not text.lower().startswith(t_clean.lower()[:20]):
            text = f"{t_clean}: {text}"
    prefixes: list[str] = []
    if cand.status == "disputed":
        prefixes.append("[DISPUTED]")
    if cand.is_override and cand.expires_at:
        prefixes.append(f"[TEMPORARY OVERRIDE until {cand.expires_at}]")
    prefix_str = (" ".join(prefixes) + " ") if prefixes else ""
    if label_scope:
        scope_tag = cand.space if cand.space in ("personal", "work") else (cand.project_id if cand.project_id in ("personal", "work") else "general")
        return f"- [{scope_tag}] {prefix_str}{text}"
    return f"- {prefix_str}{text}"


def format_admitted_item(
    adm: AdmittedItem,
    *,
    label_scope: bool = False,
    rendered_line: str | None = None,
) -> dict:
    """Serialize one packed AdmittedItem for recall() output (keeping plain-language match_reason)."""
    c = adm.candidate
    return {
        "id": c.id,
        "entity": c.entity,
        "text": c.text,
        "line": rendered_line if rendered_line is not None else render_claim_line(c, label_scope=label_scope),
        "scope": c.space,
        "project_id": c.project_id,
        "kind": c.kind,
        "status": c.status,
        "is_override": adm.is_override,
        "is_standing": adm.is_standing,
        "is_disputed": adm.is_disputed,
        "expires_at": c.expires_at,
        "match_reason": adm.match_reason,
        "reason_code": adm.reason_code,
        "path": adm.path,
    }


def _trim_utf8_body(text: str, max_bytes: int) -> str:
    """Trim UTF-8 text cleanly to <= max_bytes, preserving unspaced CJK/identifier text when no space exists."""
    cut = text.encode("utf-8")[: max(1, max_bytes)].decode("utf-8", errors="ignore")
    last_sp = cut.rfind(" ")
    if last_sp > len(cut) // 2:
        cut = cut[:last_sp]
    return cut.rstrip(" ,;:-")


_PROHIBITION_CUE_RE = re.compile(
    r"\b(?:never|do\s+not|don't|must\s+not|mustn't|cannot|can't|forbid(?:den)?|prohibit(?:ed)?|refuse|avoid|only)\b",
    re.I,
)
_TRAILING_NEGATION_RE = re.compile(
    r"(?:\s+\b(?:never|not|no|do|don't|must|mustn't|cannot|can't)\b)+\s*$",
    re.I,
)


def _trim_head_safely(text: str, max_bytes: int) -> str:
    """Trim prefix text without leaving a dangling negation word at the cut point."""
    cut = _trim_utf8_body(text, max_bytes)
    if not cut:
        return cut
    # Prefer ending on a complete sentence boundary in the latter half when available.
    m_end = list(re.finditer(r"[.!?](?=\s|$)", cut))
    if m_end and m_end[-1].end() >= len(cut) // 2:
        return cut[: m_end[-1].end()].rstrip()
    cleaned = _TRAILING_NEGATION_RE.sub("", cut).rstrip(" ,;:-")
    return cleaned or cut


_LIST_SEP_RE = re.compile(r"^\s+(?:[-*+•]|\d+[.)])\s+$")
_LINE_LIST_RE = re.compile(r"^\s*([-*+•]|\d+[.)])\s+(.*)$")


def _extract_complete_units(raw_body: str, body_flat: str) -> list[tuple[str, str]]:
    """Split text into complete (unit_text, head_anchor) pairs without severing governing list headers."""
    if "\n" in raw_body:
        units: list[tuple[str, str]] = []
        active_header = ""
        in_list = False
        raw_lines = raw_body.splitlines()
        for ln_idx, raw_ln in enumerate(raw_lines):
            ln = " ".join(raw_ln.split())
            if not ln:
                active_header = ""
                in_list = False
                continue
            m_li = _LINE_LIST_RE.match(ln)
            if m_li:
                in_list = True
                marker, item_body = m_li.group(1), m_li.group(2).strip()
                if active_header:
                    units.append((f"{active_header} {marker} {item_body}", active_header))
                    for sent in re.split(r"(?<=[.!?])\s+", item_body):
                        s = sent.strip()
                        if s and s != item_body:
                            units.append((f"{active_header} {marker} {s}", active_header))
                else:
                    units.append((item_body, ln))
                    for sent in re.split(r"(?<=[.!?])\s+", item_body):
                        s = sent.strip()
                        if s and s != item_body:
                            units.append((s, s))
                continue
            if in_list and raw_ln.startswith((" ", "\t")) and active_header:
                units.append((f"{active_header} - {ln}", active_header))
                continue
            # Non-bullet prose line: split into sentences first so "... Log all events. Do not:" sets active_header="Do not:".
            active_header = ""
            in_list = False
            next_ln = " ".join(raw_lines[ln_idx + 1].split()) if (ln_idx + 1) < len(raw_lines) else ""
            next_ln_is_list = bool(next_ln and _LINE_LIST_RE.match(next_ln))
            sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", ln) if s.strip()]
            for s_idx, s in enumerate(sents):
                is_last = s_idx == len(sents) - 1
                if s.endswith(":") or (is_last and next_ln_is_list and s[-1] not in ".!?"):
                    active_header = s
                units.append((s, s))
        if units:
            return units

    parts = re.split(r"(\s+[-*+•]\s+|\s+\d+[.)]\s+|(?<=[.!?])\s+)", body_flat)
    units = []
    active_header = ""
    prev_sep = ""
    in_bullet = False
    for i in range(0, len(parts), 2):
        chunk = parts[i].strip()
        next_sep = parts[i + 1] if (i + 1) < len(parts) else ""
        if not chunk:
            prev_sep = next_sep
            continue
        is_list_item = bool(prev_sep and _LIST_SEP_RE.match(prev_sep))
        next_is_list = bool(next_sep and _LIST_SEP_RE.match(next_sep))
        # Look ahead for another list marker before any new header so multi-sentence bullets keep their header.
        has_later_list = False
        if active_header and not next_is_list:
            for j in range(i + 2, len(parts), 2):
                sep_j = parts[j - 1] if (j - 1) < len(parts) else ""
                if sep_j and _LIST_SEP_RE.match(sep_j):
                    has_later_list = True
                    break
                if parts[j].strip().endswith(":"):
                    break
        if (is_list_item or (in_bullet and (next_is_list or has_later_list))) and active_header:
            sep_tok = prev_sep.strip() if is_list_item else "-"
            units.append((f"{active_header} {sep_tok} {chunk}", active_header))
            in_bullet = True
            if not next_is_list and not has_later_list:
                active_header = ""
                in_bullet = False
        else:
            in_bullet = is_list_item
            if next_is_list and (chunk.endswith(":") or chunk[-1] not in ".!?"):
                active_header = chunk
            elif not is_list_item:
                active_header = ""
            units.append((chunk, chunk))
        prev_sep = next_sep
    return units


def _compact_verbose_record_line(
    line: str,
    cand: CandidateItem,
    *,
    max_line_tokens: int,
    query_terms: frozenset[str],
) -> str:
    """Compact a verbose record (>100 tok) to fit max_line_tokens instead of dropping it with budget_exceeded."""
    if cand.entity != "record" or max_line_tokens < 36:
        return line
    if truth.estimate_tokens(line) <= max_line_tokens:
        return line
    m_pfx = re.match(
        r"^(-\s+(?:\[(?:personal|work|general)\]\s+)?(?:\[DISPUTED\]\s+)?(?:\[TEMPORARY OVERRIDE until [^\]]+\]\s+)?)",
        line,
    )
    pfx = m_pfx.group(1) if m_pfx else "- "
    raw_body_part = line[len(pfx) :]
    body_flat = " ".join(raw_body_part.split())
    if not body_flat:
        return line
    pfx_bytes = len(pfx.encode("utf-8"))
    exact_budget_bytes = max(24, (max_line_tokens * 4) - pfx_bytes)
    # Leave room for prefix + " ..." cleanly inside max_line_tokens * 4 UTF-8 bytes when truncating
    body_budget_bytes = max(24, exact_budget_bytes - 5)
    if truth.estimate_tokens(f"{pfx}{body_flat}") <= max_line_tokens:
        return f"{pfx}{body_flat}"

    head_cut = _trim_head_safely(body_flat, body_budget_bytes)
    best_extra = ""
    best_anchor = ""
    best_rank: tuple[int, int, int] = (0, 0, 0)
    # Split the COMPLETE body into header-preserving sentence/list units so negation is never sliced off!
    is_rule = bool(cand.standing or cand.kind == "constraint")
    all_units = _extract_complete_units(raw_body_part, body_flat)

    def _unit_rank(s_clean: str) -> tuple[int, int, int]:
        s_words = set(wording.words(s_clean))
        hits = len(s_words & query_terms) if query_terms else 0
        has_prohib = 1 if (is_rule and _PROHIBITION_CUE_RE.search(s_clean)) else 0
        fits_intact = 1 if truth.estimate_tokens(f"{pfx}{s_clean}") <= max_line_tokens else 0
        return (hits, has_prohib, fits_intact)

    if (query_terms or is_rule) and len(all_units) > 1:
        for s_clean, s_anchor in all_units[:64]:
            if len(s_clean) < 10:
                continue
            if not is_rule and truth.estimate_tokens(f"{pfx}{s_clean}") > max_line_tokens:
                continue
            if s_clean in head_cut:
                continue
            rank = _unit_rank(s_clean)
            if rank[0] == 0 and rank[1] == 0:
                continue
            if rank > best_rank:
                best_rank = rank
                best_extra = s_clean
                best_anchor = s_anchor

    if best_extra:
        extra_bytes = len(best_extra.encode("utf-8"))
        pos = body_flat.find(best_anchor) if best_anchor else body_flat.find(best_extra)
        head_src = body_flat[:pos].rstrip() if pos > 0 else ""
        if extra_bytes + 12 <= exact_budget_bytes and head_src:
            head_limit = exact_budget_bytes - extra_bytes - 5
            if head_limit >= 24:
                h2 = _trim_head_safely(head_src, head_limit)
                # Never trade away a stronger or prohibition sentence already intact in head_cut for a weaker tail unit!
                dropped_stronger = False
                if h2 and len(head_cut) > len(h2):
                    for u_txt, _ in all_units[:64]:
                        if len(u_txt) < 10:
                            continue
                        u_pos = head_cut.find(u_txt)
                        if u_pos >= 0 and (u_pos + len(u_txt)) > len(h2) and _unit_rank(u_txt) >= best_rank:
                            dropped_stronger = True
                            break
                if h2 and not dropped_stronger:
                    candidate_line = f"{pfx}{h2} ... {best_extra}"
                    if truth.estimate_tokens(candidate_line) <= max_line_tokens:
                        return candidate_line
                elif dropped_stronger:
                    best_extra = ""
        if best_extra:
            solo_line = f"{pfx}{best_extra}"
            if truth.estimate_tokens(solo_line) <= max_line_tokens:
                return solo_line
            if is_rule:
                trimmed_extra = _trim_utf8_body(best_extra, body_budget_bytes)
                if trimmed_extra:
                    solo_trim = f"{pfx}{trimmed_extra} ..."
                    if truth.estimate_tokens(solo_trim) <= max_line_tokens:
                        return solo_trim

    compacted = f"{pfx}{head_cut} ..."
    cur_bytes = body_budget_bytes
    while truth.estimate_tokens(compacted) > max_line_tokens and cur_bytes > 12:
        cur_bytes = max(12, cur_bytes - 16)
        head_cut = _trim_head_safely(body_flat, cur_bytes)
        compacted = f"{pfx}{head_cut} ..."
    return compacted


def _rank_key(adm: AdmittedItem) -> tuple:
    # Relevance strictly outranks weak siblings; canonical facts and structured decisions break ties over sprawling logs.
    c = adm.candidate
    struct_bonus = 0.0
    if not adm.is_standing:
        if c.entity == "fact":
            struct_bonus = 0.07
        elif c.kind in ("decision", "preference", "constraint") and len(c.text) <= 600:
            struct_bonus = 0.04
    return (
        1 if adm.is_standing else 0,
        1 if adm.focus_matched else 0,
        1 if adm.exact_slot_or_addr else 0,
        1 if (adm.explicit_anchored or adm.is_personal_self) else 0,
        round(adm.pred_coverage, 3),
        round(adm.score + struct_bonus, 4),
        1 if adm.is_override else 0,
        c.updated_at,
    )


def _apply_unanchored_flood_guard(admitted: list[AdmittedItem], not_loaded: dict[str, int]) -> list[AdmittedItem]:
    """Drop unanchored E3 admits when too many near-tied unanchored rows flood the result."""
    e3 = [a for a in admitted if a.path == "E3_unanchored"]
    if len(e3) < 6:
        return admitted
    e3_sorted = sorted(e3, key=lambda a: a.score, reverse=True)
    top_s = e3_sorted[0].score
    drop = False
    if len(e3_sorted) > 8:
        near_top = sum(1 for a in e3_sorted if a.score >= top_s - 0.06)
        if near_top > 8:
            drop = True
    if not drop and len(e3_sorted) >= 6:
        tail = [a.score for a in e3_sorted[3:]]
        tail_sorted = sorted(tail)
        mid = len(tail_sorted) // 2
        median_tail = tail_sorted[mid] if len(tail_sorted) % 2 == 1 else 0.5 * (tail_sorted[mid - 1] + tail_sorted[mid])
        if (top_s - median_tail) < 0.14:
            drop = True
    if not drop:
        return admitted
    not_loaded["flood_guard"] = not_loaded.get("flood_guard", 0) + len(e3)
    return [a for a in admitted if a.path != "E3_unanchored"]


@dataclass
class _PackUnit:
    unit_key: tuple
    items: list[AdmittedItem]
    is_standing: bool
    is_disputed: bool
    score: float
    path: str
    focus_matched: bool
    exact_slot_or_addr: bool
    contradicts_focus: bool
    covered_pred_groups: frozenset[int]
    space: str
    rank_key: tuple


def pack_admitted_units(
    admitted: list[AdmittedItem],
    *,
    mode: RecallMode = "explicit_recall",
    max_tokens: int = 400,
    max_items: int | None = None,
    label_scope: bool = False,
    single_attribute_focus: bool = False,
    is_plural_list: bool = False,
    query_terms: frozenset[str] = frozenset(),
) -> PackedResult:
    """Rank, deduplicate, apply contrastive sub-domain + cliff/marginal-coverage pruning,
    group atomic disputed pairs, and enforce strict UTF-8 token ceilings before admitting every unit.

    Shared by single-vault evaluate_vault_recall() and multi-vault VaultRouter.recall(scope='both').
    """
    not_loaded: dict[str, int] = defaultdict(int)
    if not admitted:
        return PackedResult(packed=[], items=[], injected_text="", tokens_injected=0, not_loaded={})

    mode_cap = AUTO_TURN_MAX_TOKENS if mode == "auto_turn" else EXPLICIT_RECALL_MAX_TOKENS
    effective_max_tokens = min(max(0, int(max_tokens)), mode_cap)
    default_items = DEFAULT_AUTO_TURN_ITEMS if mode == "auto_turn" else DEFAULT_EXPLICIT_RECALL_ITEMS
    effective_max_items = default_items if max_items is None else max(0, int(max_items))

    # 1. Preliminary sort + contrastive sub-domain penalty for weaker redundant siblings
    work = list(admitted)
    work.sort(key=_rank_key, reverse=True)

    non_standing = [a for a in work if not a.is_standing]
    if len(non_standing) >= 2 and not is_plural_list:
        top = non_standing[0]
        top_cov = set(top.covered_pred_groups)
        top_all_cov = set(top.matched_groups)
        top_sub = top.subdomain_tokens
        adjusted: list[AdmittedItem] = []
        for a in work:
            if a.is_standing or a is top:
                adjusted.append(a)
                continue
            a_cov = set(a.covered_pred_groups)
            a_all_cov = set(a.matched_groups)
            same_slot_peer = bool(
                a.candidate.slot
                and top.candidate.slot
                and wording.fold(a.candidate.slot) == wording.fold(top.candidate.slot)
            )
            if a.candidate.space == top.candidate.space and (a_cov <= top_cov or a_all_cov <= top_all_cov) and not same_slot_peer:
                new_score = a.score
                if top.is_personal_self and not a.is_personal_self:
                    new_score *= 0.55
                elif top.focus_matched and not a.focus_matched:
                    new_score *= 0.55
                elif top.explicit_anchored and not a.explicit_anchored and top.exact_slot_or_addr and not a.exact_slot_or_addr:
                    new_score *= 0.60
                else:
                    # Distinct unrequested sub-domain noun on a weaker same-space sibling
                    unrequested_sub = a.subdomain_tokens - top_sub - query_terms
                    if unrequested_sub and (a.pred_coverage < top.pred_coverage or a.score < top.score):
                        new_score *= 0.72
                if new_score != a.score:
                    a = AdmittedItem(
                        candidate=a.candidate,
                        score=new_score,
                        path=a.path,
                        match_reason=a.match_reason,
                        reason_code=a.reason_code,
                        matched_groups=a.matched_groups,
                        covered_pred_groups=a.covered_pred_groups,
                        focus_matched=a.focus_matched,
                        anchored=a.anchored,
                        is_standing=a.is_standing,
                        is_override=a.is_override,
                        is_disputed=a.is_disputed,
                        pred_coverage=a.pred_coverage,
                        exact_slot_or_addr=a.exact_slot_or_addr,
                        matched_pred_idf=a.matched_pred_idf,
                        contradicts_focus=a.contradicts_focus,
                        subdomain_tokens=a.subdomain_tokens,
                        dispute_peers=a.dispute_peers,
                        is_personal_self=a.is_personal_self,
                        explicit_anchored=a.explicit_anchored,
                    )
            adjusted.append(a)
        work = adjusted
        work.sort(key=_rank_key, reverse=True)

    # 2. Deduplicate identical refs and exact duplicate claim bodies within the same space.
    # Live non-disputed records with distinct bodies sharing a slot (e.g. `both_true` resolution) coexist!
    admitted_by_ref: dict[tuple[str, str, str], AdmittedItem] = {}
    deduped: list[AdmittedItem] = []
    seen_bodies: set[tuple[str, str]] = set()

    for a in work:
        c = a.candidate
        ref_key = (c.space, c.entity, c.id)
        if ref_key in admitted_by_ref:
            continue
        admitted_by_ref[ref_key] = a
        if not a.is_disputed:
            norm_body = " ".join(wording.fold(c.text).split())
            if norm_body:
                bk = (c.space, norm_body)
                if bk in seen_bodies:
                    continue
                seen_bodies.add(bk)
        deduped.append(a)

    # 3. Group into atomic PackUnits (disputed peers travel atomically with their owner!)
    units: list[_PackUnit] = []
    consumed_refs: set[tuple[str, str, str]] = set()

    for a in deduped:
        c = a.candidate
        ref_key = (c.space, c.entity, c.id)
        if ref_key in consumed_refs:
            continue

        if a.is_disputed and mode == "explicit_recall":
            if c.conflicts_with:
                expected_peer_ids = set(c.conflicts_with)
                peer_map: dict[str, CandidateItem] = {}
                for peer in a.dispute_peers:
                    if peer.space == c.space and peer.status == "disputed" and c.id in peer.conflicts_with:
                        peer_map[peer.id] = peer
                for pid in expected_peer_ids:
                    if pid not in peer_map:
                        ex = admitted_by_ref.get((c.space, "record", pid))
                        if ex is not None and ex.candidate.status == "disputed" and c.id in ex.candidate.conflicts_with:
                            peer_map[pid] = ex.candidate
                if not expected_peer_ids.issubset(peer_map.keys()) or any(
                    (c.space, peer_map[pid].entity, pid) in consumed_refs for pid in expected_peer_ids
                ):
                    not_loaded["disputed"] += 1
                    consumed_refs.add(ref_key)
                    continue
                resolved_peers = tuple(peer_map[pid] for pid in c.conflicts_with if pid in peer_map)
            else:
                resolved_peers = a.dispute_peers

            unit_items: list[AdmittedItem] = [a]
            consumed_refs.add(ref_key)
            for peer in resolved_peers:
                pref_key = (peer.space, peer.entity, peer.id)
                if pref_key in consumed_refs:
                    continue
                consumed_refs.add(pref_key)
                existing = admitted_by_ref.get(pref_key)
                if existing is not None:
                    unit_items.append(existing)
                else:
                    unit_items.append(
                        AdmittedItem(
                            candidate=peer,
                            score=a.score,
                            path=a.path,
                            match_reason=f"conflicting claim paired with {c.id}",
                            reason_code="disputed_pair",
                            matched_groups=a.matched_groups,
                            covered_pred_groups=a.covered_pred_groups,
                            focus_matched=a.focus_matched,
                            anchored=a.anchored,
                            is_standing=False,
                            is_override=peer.is_override,
                            is_disputed=True,
                            pred_coverage=a.pred_coverage,
                            exact_slot_or_addr=a.exact_slot_or_addr,
                            matched_pred_idf=a.matched_pred_idf,
                        )
                    )
            unit_key = tuple(sorted((it.candidate.space, it.candidate.entity, it.candidate.id) for it in unit_items))
            cov_union = frozenset().union(*(it.covered_pred_groups for it in unit_items))
            units.append(
                _PackUnit(
                    unit_key=unit_key,
                    items=unit_items,
                    is_standing=False,
                    is_disputed=True,
                    score=max(it.score for it in unit_items),
                    path=a.path,
                    focus_matched=any(it.focus_matched for it in unit_items),
                    exact_slot_or_addr=any(it.exact_slot_or_addr for it in unit_items),
                    contradicts_focus=all(it.contradicts_focus for it in unit_items),
                    covered_pred_groups=cov_union,
                    space=c.space,
                    rank_key=max(_rank_key(it) for it in unit_items),
                )
            )
        else:
            consumed_refs.add(ref_key)
            units.append(
                _PackUnit(
                    unit_key=(ref_key,),
                    items=[a],
                    is_standing=a.is_standing,
                    is_disputed=a.is_disputed,
                    score=a.score,
                    path=a.path,
                    focus_matched=a.focus_matched,
                    exact_slot_or_addr=a.exact_slot_or_addr,
                    contradicts_focus=a.contradicts_focus,
                    covered_pred_groups=frozenset(a.covered_pred_groups),
                    space=c.space,
                    rank_key=_rank_key(a),
                )
            )

    standing_units = [u for u in units if u.is_standing]
    regular_units = [u for u in units if not u.is_standing]
    standing_units.sort(key=lambda u: u.rank_key, reverse=True)
    regular_units.sort(key=lambda u: u.rank_key, reverse=True)

    # 4. Relative score cliff + marginal aspect-coverage retention on regular units
    surviving_regular: list[_PackUnit] = []
    if regular_units:
        top_u = regular_units[0]
        top_slots = {wording.fold(it.candidate.slot) for it in top_u.items if it.candidate.slot}
        surviving_regular.append(top_u)
        covered_groups: set[int] = set(top_u.covered_pred_groups)
        if is_plural_list:
            cliff = 0.55
        else:
            cliff = (
                0.78
                if (top_u.path in ("A0_exact", "E1_exact") or top_u.exact_slot_or_addr or top_u.score >= 0.72)
                else 0.65
            )
        for u in regular_units[1:]:
            u_slots = {wording.fold(it.candidate.slot) for it in u.items if it.candidate.slot}
            same_slot_coexisting = bool(top_slots and u_slots and (top_slots & u_slots) and u.space == top_u.space)
            new_groups = set(u.covered_pred_groups) - covered_groups
            if new_groups:
                # Marginal aspect-coverage retention preserves multi-record synthesis!
                surviving_regular.append(u)
                covered_groups.update(new_groups)
                continue
            if u.contradicts_focus:
                not_loaded["below_gate"] += len(u.items)
                continue
            if top_u.focus_matched and not u.focus_matched and u.space == top_u.space and not is_plural_list:
                not_loaded["below_gate"] += len(u.items)
                continue
            if u.score < cliff * top_u.score:
                # In scope="both", allow cross-space counterpart if it is strong in its own space
                if not (label_scope and u.space != top_u.space and u.score >= 0.60):
                    not_loaded["below_gate"] += len(u.items)
                    continue
            if (
                single_attribute_focus
                and not is_plural_list
                and u.space == top_u.space
                and not u.is_disputed
                and not same_slot_coexisting
                and u.path != "E2_entity_inspect"
                and not (u.path == "E1_exact" and all(it.candidate.slot is None for it in u.items))
            ):
                not_loaded["below_gate"] += len(u.items)
                continue
            surviving_regular.append(u)

    # 5. Strict UTF-8 token ceiling & item cap checked BEFORE admitting EVERY unit (including the first!)
    packed_admitted: list[AdmittedItem] = []
    packed_lines: list[str] = []
    standing_lines: list[str] = []
    standing_budget = min(MAX_STANDING_TOKENS, effective_max_tokens)

    # Two-pass standing packing: intact safety rules always pack first so verbose rules never displace them.
    deferred_verbose_standing: list[tuple[_PackUnit, str]] = []
    for u in standing_units:
        u_lines = [render_claim_line(it.candidate, label_scope=label_scope) for it in u.items]
        prosp_standing = "\n".join([*standing_lines, *u_lines])
        prosp_total = "\n".join([*packed_lines, *u_lines])
        fits = (
            len(packed_admitted) + len(u.items) <= effective_max_items
            and truth.estimate_tokens(prosp_standing) <= standing_budget
            and truth.estimate_tokens(prosp_total) <= effective_max_tokens
        )
        if not fits and any(it.candidate.raw_body and it.candidate.raw_body != it.candidate.text for it in u.items):
            # Fall back to intact raw body when prepending a distinct title pushes a standing rule over budget.
            u_lines_body = [
                render_claim_line(
                    it.candidate,
                    label_scope=label_scope,
                    text_override=(it.candidate.raw_body or None),
                )
                for it in u.items
            ]
            prosp_standing_b = "\n".join([*standing_lines, *u_lines_body])
            prosp_total_b = "\n".join([*packed_lines, *u_lines_body])
            if (
                len(packed_admitted) + len(u.items) <= effective_max_items
                and truth.estimate_tokens(prosp_standing_b) <= standing_budget
                and truth.estimate_tokens(prosp_total_b) <= effective_max_tokens
            ):
                u_lines = u_lines_body
                fits = True
        if fits:
            standing_lines.extend(u_lines)
            packed_lines.extend(u_lines)
            packed_admitted.extend(u.items)
        elif not u.is_disputed and len(u.items) == 1 and u.items[0].candidate.entity == "record":
            deferred_verbose_standing.append((u, u_lines[0]))
        else:
            not_loaded["budget"] += len(u.items)

    for v_idx, (u, raw_line) in enumerate(deferred_verbose_standing):
        if len(packed_admitted) + 1 > effective_max_items:
            not_loaded["budget"] += 1
            continue
        used_standing = truth.estimate_tokens("\n".join(standing_lines)) if standing_lines else 0
        used_total = truth.estimate_tokens("\n".join(packed_lines)) if packed_lines else 0
        rem_standing = max(0, standing_budget - used_standing - (1 if standing_lines else 0))
        rem_total = max(0, effective_max_tokens - used_total - (1 if packed_lines else 0))
        rem_count = len(deferred_verbose_standing) - v_idx
        cap_tok = min(rem_standing, rem_total)
        if rem_count > 1 and (cap_tok // rem_count) >= 36:
            cap_tok = cap_tok // rem_count
        packed_ok = False
        if cap_tok >= 36:
            compacted = _compact_verbose_record_line(
                raw_line,
                u.items[0].candidate,
                max_line_tokens=cap_tok,
                query_terms=query_terms,
            )
            prosp_standing_c = "\n".join([*standing_lines, compacted])
            prosp_total_c = "\n".join([*packed_lines, compacted])
            if (
                truth.estimate_tokens(prosp_standing_c) <= standing_budget
                and truth.estimate_tokens(prosp_total_c) <= effective_max_tokens
            ):
                standing_lines.append(compacted)
                packed_lines.append(compacted)
                packed_admitted.extend(u.items)
                packed_ok = True
        if not packed_ok:
            not_loaded["budget"] += 1

    for u_idx, u in enumerate(surviving_regular):
        u_lines = [render_claim_line(it.candidate, label_scope=label_scope) for it in u.items]
        used_so_far = truth.estimate_tokens("\n".join(packed_lines)) if packed_lines else 0
        rem_tokens = max(0, effective_max_tokens - used_so_far - (1 if packed_lines else 0))
        has_more = (u_idx + 1) < len(surviving_regular)
        if len(u.items) == 1 and u.items[0].candidate.entity == "record":
            raw_tok = truth.estimate_tokens(u_lines[0])
            if raw_tok > 100:
                per_item_cap = min(rem_tokens, 115 if has_more else rem_tokens)
                if per_item_cap >= 36 and raw_tok > per_item_cap:
                    u_lines[0] = _compact_verbose_record_line(
                        u_lines[0],
                        u.items[0].candidate,
                        max_line_tokens=per_item_cap,
                        query_terms=query_terms,
                    )
        prosp_total = "\n".join([*packed_lines, *u_lines])
        if (
            len(packed_admitted) + len(u.items) <= effective_max_items
            and truth.estimate_tokens(prosp_total) <= effective_max_tokens
        ):
            packed_lines.extend(u_lines)
            packed_admitted.extend(u.items)
        else:
            not_loaded["budget"] += len(u.items)

    injected_text = "\n".join(packed_lines)
    tokens_injected = truth.estimate_tokens(injected_text)
    serialized = [
        format_admitted_item(a, label_scope=label_scope, rendered_line=ln)
        for a, ln in zip(packed_admitted, packed_lines)
    ]
    return PackedResult(
        packed=packed_admitted,
        items=serialized,
        injected_text=injected_text,
        tokens_injected=tokens_injected,
        not_loaded=dict(not_loaded),
    )


def evaluate_vault_recall(
    instance_dir_or_con: str | Path | sqlite3.Connection,
    query: str,
    *,
    mode: RecallMode = "explicit_recall",
    scope: str = "general",
    space_filter: str | None = None,
    project: str | None = None,
    as_of: str | None = None,
    max_tokens: int = 400,
    max_items: int | None = None,
    include_tentative: bool = False,
    label_scope: bool = False,
    pack: bool = True,
    semantic_hook: Any = None,
) -> VaultRecallResult:
    """Run full Stage-1 discovery + truth evaluation + Stage-2 admission + optional semantic hook + packing."""
    t0 = time.perf_counter()

    def _elapsed_ms() -> float:
        return (time.perf_counter() - t0) * 1000.0

    # Fail closed on unbound, unknown, or vault-conflicting scope
    loaded_cfg = None
    cfg_scope: str | None = None
    if isinstance(instance_dir_or_con, (str, Path)):
        cfg_file = Path(instance_dir_or_con) / "brain.toml"
        if cfg_file.exists() or cfg_file.is_symlink():
            loaded_cfg = load_config(instance_dir_or_con)
            cfg_scope = str(loaded_cfg.scope or "shared").strip().lower()

    active_hook = semantic_hook
    if active_hook is None and loaded_cfg is not None and loaded_cfg.semantic.enabled:
        from brill_brain import semantic as semantic_mod

        active_hook = semantic_mod.load_semantic_hook(loaded_cfg.semantic)
    if active_hook is not None and not (active_hook.has_verifier() or active_hook.has_embedder()):
        active_hook = None
    hook_params: tuple[float, float, int] | None = None
    if active_hook is not None:
        hook_params = _validate_semantic_hook_params(active_hook)

    norm_scope = str(scope or "unbound").strip().lower()
    norm_sf = str(space_filter).strip().lower() if space_filter else None
    if norm_scope == "unbound" or norm_scope not in ("personal", "work", "both", "general"):
        return VaultRecallResult(
            abstained=True,
            abstain_reason="unbound_scope",
            items=[],
            admitted=[],
            injected_text="",
            tokens_injected=0,
            not_loaded={"unbound_scope": 1},
            latency_ms=_elapsed_ms(),
        )
    if cfg_scope == "unbound" and norm_sf is None and norm_scope == "general":
        return VaultRecallResult(
            abstained=True,
            abstain_reason="unbound_scope",
            items=[],
            admitted=[],
            injected_text="",
            tokens_injected=0,
            not_loaded={"unbound_scope": 1},
            latency_ms=_elapsed_ms(),
        )

    eff_space_filter: str | None
    if cfg_scope in ("personal", "work"):
        if norm_scope == "both":
            if norm_sf is not None and norm_sf != cfg_scope:
                return VaultRecallResult(
                    abstained=True,
                    abstain_reason="out_of_scope",
                    items=[],
                    admitted=[],
                    injected_text="",
                    tokens_injected=0,
                    not_loaded={"out_of_scope": 1},
                    latency_ms=_elapsed_ms(),
                )
            eff_space_filter = cfg_scope
        elif norm_scope != cfg_scope or (norm_sf is not None and norm_sf != cfg_scope):
            return VaultRecallResult(
                abstained=True,
                abstain_reason="out_of_scope",
                items=[],
                admitted=[],
                injected_text="",
                tokens_injected=0,
                not_loaded={"out_of_scope": 1},
                latency_ms=_elapsed_ms(),
            )
        else:
            eff_space_filter = cfg_scope
    else:
        if norm_sf is not None:
            eff_space_filter = norm_sf
        elif norm_scope in ("personal", "work", "general"):
            eff_space_filter = norm_scope
        else:
            eff_space_filter = None

    q = str(query or "").strip()
    if not q:
        return VaultRecallResult(
            abstained=True,
            abstain_reason="empty_query",
            items=[],
            admitted=[],
            injected_text="",
            tokens_injected=0,
            not_loaded={},
            latency_ms=_elapsed_ms(),
        )

    now_ts = truth.parse_iso_utc(as_of) if as_of else datetime.now(timezone.utc).timestamp()
    assert now_ts is not None
    as_of_iso = truth.format_iso_utc(now_ts)

    own_con = not isinstance(instance_dir_or_con, sqlite3.Connection)
    con = connect_ro(instance_dir_or_con) if own_con else instance_dir_or_con
    try:
        stats = _get_vault_stats(
            con,
            scope=norm_scope,
            space_filter=eff_space_filter,
            as_of_iso=as_of_iso,
            now_ts=now_ts,
            include_tentative=include_tentative,
        )
        v2_space = stats.v2_space
        v1_proj_space = stats.v1_proj_space
        if stats.n_docs == 0:
            return VaultRecallResult(
                abstained=True,
                abstain_reason="empty_vault",
                items=[],
                admitted=[],
                injected_text="",
                tokens_injected=0,
                not_loaded={},
                latency_ms=_elapsed_ms(),
            )

        q_analysis = analyze_query(q, stats)
        if not q_analysis.groups and not q_analysis.whole_idents:
            return VaultRecallResult(
                abstained=True,
                abstain_reason="empty_query",
                items=[],
                admitted=[],
                injected_text="",
                tokens_injected=0,
                not_loaded={},
                latency_ms=_elapsed_ms(),
            )

        default_items = DEFAULT_AUTO_TURN_ITEMS if mode == "auto_turn" else DEFAULT_EXPLICIT_RECALL_ITEMS
        eff_max_items = default_items if max_items is None else max(1, int(max_items))

        eligible, eligible_by_ref, not_loaded = _stage1_discover_and_hydrate(
            con,
            q_analysis,
            stats,
            mode=mode,
            v2_space=v2_space,
            v1_proj_space=v1_proj_space,
            project=project,
            now_ts=now_ts,
            include_tentative=include_tentative,
            max_items=eff_max_items,
        )

        # Stage-2 deterministic candidate evaluation
        admitted: list[AdmittedItem] = []
        reject_reasons: Counter[str] = Counter()
        if eligible:
            surfaces_list: list[CandidateSurfaces] = []
            scache = stats.surfaces_cache
            for cand in eligible:
                skey = (cand.entity, cand.space, cand.id, cand.updated_at, cand.is_override)
                surf = scache.get(skey)
                if surf is None:
                    surf = build_candidate_surfaces(cand, stats)
                    if len(scache) < 512:
                        scache[skey] = surf
                surfaces_list.append(surf)

            eligible_count_by_group: dict[int, int] = Counter()
            active_non_faint = [g for g in q_analysis.groups if not g.is_faint]
            if mode == "explicit_recall" and len(active_non_faint) <= 3:
                for g in active_non_faint:
                    single_terms = frozenset(t for t in (*g.lit, *g.syns) if " " not in t)
                    phrase_terms = tuple(t for t in (*g.lit, *g.syns) if " " in t)
                    cnt = 0
                    for surf in surfaces_list:
                        if (single_terms & surf.predicate_forms) or (single_terms & surf.slot_leaf_forms) or (
                            phrase_terms and any(_phrase_present(surf.full_folded_text, pt) for pt in phrase_terms)
                        ):
                            cnt += 1
                    eligible_count_by_group[g.index] = cnt

            for cand, surf in zip(eligible, surfaces_list):
                adm, rej = _evaluate_candidate(
                    cand,
                    q_analysis,
                    stats,
                    mode=mode,
                    project=project,
                    eligible_count_by_group=eligible_count_by_group,
                    surfaces=surf,
                )
                if adm is not None:
                    if adm.is_disputed:
                        peers: list[CandidateItem] = []
                        all_peers_valid = bool(cand.conflicts_with)
                        for pid in cand.conflicts_with:
                            peer = eligible_by_ref.get(("record", cand.space, pid))
                            if peer is None or peer.status != "disputed" or cand.id not in peer.conflicts_with:
                                all_peers_valid = False
                                break
                            peers.append(peer)
                        if not all_peers_valid or not peers:
                            not_loaded["disputed"] = not_loaded.get("disputed", 0) + 1
                            reject_reasons["disputed"] += 1
                            continue
                        adm.dispute_peers = tuple(peers)
                    admitted.append(adm)
                elif rej is not None:
                    not_loaded[rej] = not_loaded.get(rej, 0) + 1
                    reject_reasons[rej] += 1

            if mode == "explicit_recall" and admitted:
                admitted = _apply_unanchored_flood_guard(admitted, not_loaded)

        # Optional opt-in local semantic hook (strictly downstream of truth.py, strictly upstream of packing!)
        hard_utility = q_analysis.utility_kind == "hard" and not q_analysis.has_memory_cue
        if active_hook is not None and active_hook.has_verifier() and not hard_utility and _is_specific_question(q):
            assert hook_params is not None
            tau_veto, tau_rescue, hook_top_k = hook_params
            had_deterministic_admitted = bool(admitted)
            vetoed_refs: set[tuple[str, str, str]] = set()
            if admitted:
                protected = [a for a in admitted if a.is_standing or a.exact_slot_or_addr]
                verifiable = [a for a in admitted if not (a.is_standing or a.exact_slot_or_addr)]
                if verifiable:
                    v_scores = active_hook.verify_candidates(q, [_candidate_doc_text(a.candidate) for a in verifiable])
                    kept: list[AdmittedItem] = []
                    for adm, sc in zip(verifiable, v_scores):
                        score_val = _require_finite_score(sc.score)
                        if score_val < tau_veto:
                            not_loaded["below_gate"] = not_loaded.get("below_gate", 0) + 1
                            reject_reasons["below_gate"] += 1
                            vetoed_refs.add((adm.candidate.entity, adm.candidate.space, adm.candidate.id))
                        else:
                            kept.append(adm)
                    admitted = protected + kept

            # Empty-only explicit rescue (NEVER runs in auto_turn; NEVER runs after vetoing an existing deterministic answer!)
            if mode == "explicit_recall" and not had_deterministic_admitted and not admitted:
                rescue_cap = max(8, hook_top_k)
                rescue_pool: list[CandidateItem] = []
                rescue_seen: set[tuple[str, str, str]] = set(vetoed_refs)
                rescue_by_ref: dict[tuple[str, str, str], CandidateItem] = dict(eligible_by_ref)

                # Put dense-ranked truth-verified candidates FIRST so Stage-1 FTS5 distractors never crowd them out!
                if active_hook.has_embedder() or not eligible:
                    fb_items, fb_by_ref = _discover_semantic_fallback_candidates(
                        con,
                        q,
                        stats,
                        active_hook,
                        v2_space=v2_space,
                        v1_proj_space=v1_proj_space,
                        now_ts=now_ts,
                        include_tentative=include_tentative,
                    )
                    rescue_by_ref.update(fb_by_ref)
                    for cand in fb_items:
                        if not _has_valid_reciprocal_peers(cand, rescue_by_ref):
                            continue
                        rk = (cand.entity, cand.space, cand.id)
                        if rk not in rescue_seen:
                            rescue_seen.add(rk)
                            rescue_pool.append(cand)

                for cand in eligible:
                    if not _has_valid_reciprocal_peers(cand, rescue_by_ref):
                        continue
                    rk = (cand.entity, cand.space, cand.id)
                    if rk not in rescue_seen:
                        rescue_seen.add(rk)
                        rescue_pool.append(cand)

                rescue_pool = rescue_pool[: max(12, rescue_cap + 4)]
                if rescue_pool:
                    r_scores = active_hook.verify_candidates(q, [_candidate_doc_text(c) for c in rescue_pool])
                    rescued_scored: list[tuple[float, AdmittedItem]] = []
                    for cand, sc in zip(rescue_pool, r_scores):
                        score_val = _require_finite_score(sc.score)
                        if score_val < tau_rescue:
                            continue
                        peers_tuple: tuple[CandidateItem, ...] = ()
                        if cand.status == "disputed":
                            if not cand.conflicts_with:
                                continue
                            p_list: list[CandidateItem] = []
                            ok_peers = True
                            for pid in cand.conflicts_with:
                                peer = rescue_by_ref.get(("record", cand.space, pid))
                                if peer is None or peer.status != "disputed" or cand.id not in peer.conflicts_with:
                                    ok_peers = False
                                    break
                                p_list.append(peer)
                            if not ok_peers or not p_list:
                                continue
                            peers_tuple = tuple(p_list)
                        why_txt = f"matched answer: {sc.span}" if sc.span else "semantic answer match"
                        rescued_scored.append(
                            (
                                float(sc.score),
                                AdmittedItem(
                                    candidate=cand,
                                    score=float(sc.score) + 15.0,
                                    path="semantic_rescue",
                                    match_reason=why_txt,
                                    reason_code="semantic_rescue",
                                    focus_matched=True,
                                    anchored=True,
                                    is_standing=False,
                                    is_override=cand.is_override,
                                    is_disputed=(cand.status == "disputed"),
                                    dispute_peers=peers_tuple,
                                    explicit_anchored=True,
                                ),
                            )
                        )
                    if rescued_scored:
                        rescued_scored.sort(key=lambda pair: pair[0], reverse=True)
                        take = 3 if q_analysis.is_plural_list else 1
                        admitted = [adm for _, adm in rescued_scored[:take]]
    finally:
        if own_con:
            con.close()

    if not admitted:
        if not eligible and hard_utility:
            abstain_reason = "utility_task"
        elif reject_reasons.get("utility_task", 0) > 0 and sum(reject_reasons.values()) == reject_reasons["utility_task"]:
            abstain_reason = "utility_task"
        else:
            abstain_reason = "below_gate"
        return VaultRecallResult(
            abstained=True,
            abstain_reason=abstain_reason,
            items=[],
            admitted=[],
            injected_text="",
            tokens_injected=0,
            not_loaded=not_loaded,
            latency_ms=_elapsed_ms(),
        )

    if not pack:
        admitted.sort(key=_rank_key, reverse=True)
        return VaultRecallResult(
            abstained=False,
            abstain_reason="",
            items=[format_admitted_item(a, label_scope=label_scope) for a in admitted],
            admitted=admitted,
            injected_text="",
            tokens_injected=0,
            not_loaded=not_loaded,
            latency_ms=_elapsed_ms(),
        )

    is_pref_list = bool(admitted) and any(
        a.path in ("E2_preference_inventory", "E2_preference_subject") for a in admitted
    )
    eff_plural_list = bool(q_analysis.is_plural_list or is_pref_list)
    single_attr_focus = bool(
        q_analysis.wh_focus.focus_type in ("who", "what", "where", "when")
        and not q_analysis.wh_focus.is_multi_aspect
        and not eff_plural_list
    )
    q_terms = frozenset(
        w
        for w in (
            *(g.term for g in q_analysis.groups),
            *(tok for g in q_analysis.groups for lt in g.lit for tok in lt.split()),
            *(w for w in wording.words(wording.camel_split(q)) if len(w) >= 2 and w not in wording.ASKING),
        )
        if len(w) >= 2
    )
    packed = pack_admitted_units(
        admitted,
        mode=mode,
        max_tokens=max_tokens,
        max_items=max_items,
        label_scope=label_scope,
        single_attribute_focus=single_attr_focus,
        is_plural_list=eff_plural_list,
        query_terms=q_terms,
    )
    for k, v in packed.not_loaded.items():
        not_loaded[k] = not_loaded.get(k, 0) + v

    if not packed.packed:
        abstain_reason = "budget_exceeded" if packed.not_loaded.get("budget", 0) > 0 else "below_gate"
        return VaultRecallResult(
            abstained=True,
            abstain_reason=abstain_reason,
            items=[],
            admitted=admitted,
            injected_text="",
            tokens_injected=0,
            not_loaded=not_loaded,
            latency_ms=_elapsed_ms(),
        )

    return VaultRecallResult(
        abstained=False,
        abstain_reason="",
        items=packed.items,
        admitted=packed.packed,
        injected_text=packed.injected_text,
        tokens_injected=packed.tokens_injected,
        not_loaded=not_loaded,
        latency_ms=_elapsed_ms(),
    )
