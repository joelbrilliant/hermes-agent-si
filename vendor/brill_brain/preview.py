"""Read-only, side-effect-free recall preview formatter and runner for brill-brain v0.2.

Runs the exact same retrieval path as recall() with zero SQLite writes and zero receipt persistence.
Emits plain-language headlines, human-readable why_loaded explanations (never raw BM25, IDF, or
numeric scores), and collapsed human not_loaded buckets.
"""
from __future__ import annotations

import inspect
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from brill_brain import gate, truth

RecallMode = Literal["auto_turn", "explicit_recall"]

_ABSTAIN_REASON_TEXT: dict[str, str] = {
    "unbound_scope": "No scope was bound, so memory stayed closed.",
    "empty_query": "The query had no searchable terms.",
    "empty_vault": "This scope currently has no active memories.",
    "utility_task": "Looks like a general utility or how-to request unrelated to saved memory.",
    "budget_exceeded": "Matching memories exceeded the token limit.",
    "below_gate": "No saved memory closely matched what was asked.",
    "no_admitted_items": "No saved memory closely matched what was asked.",
}

_SCORE_LEAK_RE = re.compile(
    r"\b(?:bm25|idf|coverage|cov|score)\s*[:=]\s*[-+]?\d+(?:\.\d+)?\b",
    re.I,
)


def _clean_why_loaded(raw_reason: str, item: dict[str, Any]) -> str:
    """Guarantee plain-language why_loaded with zero raw BM25, IDF, or numeric score strings."""
    cleaned = _SCORE_LEAK_RE.sub("", str(raw_reason or "")).strip(" ,;:-")
    if cleaned:
        return cleaned
    reason_code = str(item.get("reason_code") or "")
    item_id = str(item.get("id") or "")
    kind = str(item.get("kind") or "memory")
    if reason_code == "standing_trigger":
        return "standing safety rule matched this turn"
    if reason_code == "exact_key":
        return f"matched key {item_id}" if item_id else "matched exact key"
    if reason_code == "preference_match":
        return f"matching {kind} for this topic"
    if reason_code == "disputed_pair":
        return "conflicting claim loaded alongside its counterpart"
    if reason_code == "entity_inspect":
        return "active memory for the requested project"
    return "matched the asked topic"


def format_preview(
    recall_result: dict[str, Any] | gate.VaultRecallResult,
    *,
    query: str,
    scope: str,
    mode: str,
    as_of: str,
) -> dict[str, Any]:
    """Convert a recall result into the human-facing preview payload (zero raw scores)."""
    if isinstance(recall_result, gate.VaultRecallResult):
        abstained = recall_result.abstained
        abstain_reason = recall_result.abstain_reason
        raw_items = recall_result.items
        raw_not_loaded = recall_result.not_loaded
    else:
        abstained = bool(recall_result.get("abstained", True))
        abstain_reason = str(recall_result.get("abstain_reason") or "")
        raw_items = list(recall_result.get("items") or [])
        raw_not_loaded = dict(recall_result.get("not_loaded") or {})

    collapsed = gate.collapse_not_loaded(raw_not_loaded)
    lines: list[dict[str, str]] = []
    for item in raw_items:
        # Preserve [DISPUTED] and [TEMPORARY OVERRIDE ...] labels from packed lines!
        raw_line = str(item.get("line") or "").strip()
        text_val = str(item.get("text") or "")
        if raw_line.startswith("- "):
            display = raw_line[2:].strip()
            if display.startswith("[personal] "):
                display = display[len("[personal] ") :].strip()
            elif display.startswith("[work] "):
                display = display[len("[work] ") :].strip()
            elif display.startswith("[general] "):
                display = display[len("[general] ") :].strip()
            if display:
                text_val = display
        lines.append({
            "id": str(item.get("id") or ""),
            "scope": str(item.get("scope") or scope),
            "kind": str(item.get("kind") or "fact"),
            "text": text_val,
            "why_loaded": _clean_why_loaded(str(item.get("match_reason") or ""), item),
        })

    would_load = (not abstained) and len(lines) > 0
    headline = "These lines would load." if would_load else "Nothing would load."
    if would_load:
        noun = "line" if len(lines) == 1 else "lines"
        reason = f"{len(lines)} {noun} would load for this turn."
    else:
        reason = _ABSTAIN_REASON_TEXT.get(
            abstain_reason,
            "No saved memory closely matched what was asked.",
        )

    return {
        "scope": str(scope),
        "query": str(query),
        "mode": str(mode),
        "as_of": str(as_of),
        "would_load": would_load,
        "headline": headline,
        "reason": reason,
        "lines": lines,
        "not_loaded": collapsed,
    }


def preview_instance(
    instance_dir_or_router: str | Path | Any,
    query: str,
    *,
    mode: RecallMode = "explicit_recall",
    scope: str = "general",
    project: str | None = None,
    as_of: str | None = None,
    max_tokens: int = 400,
    max_items: int | None = None,
    include_tentative: bool = False,
    semantic_hook: Any = None,
) -> dict[str, Any]:
    """Run read-only preview against a single instance directory or a VaultRouter (persist_receipt=False)."""
    now_ts = truth.parse_iso_utc(as_of) if as_of else datetime.now(timezone.utc).timestamp()
    assert now_ts is not None
    as_of_iso = truth.format_iso_utc(now_ts)

    # Support VaultRouter or any router exposing recall(..., persist_receipt=False).
    # Inspect signature explicitly so we never drop persist_receipt=False or swallow verifier TypeErrors!
    if not isinstance(instance_dir_or_router, (str, Path)) and hasattr(instance_dir_or_router, "recall"):
        recall_fn = instance_dir_or_router.recall
        call_kwargs: dict[str, Any] = {
            "mode": mode,
            "scope": scope,
            "project": project,
            "as_of": as_of_iso,
            "max_tokens": max_tokens,
            "max_items": max_items,
            "include_tentative": include_tentative,
        }
        try:
            params = inspect.signature(recall_fn).parameters
            accepts_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
        except (TypeError, ValueError):
            params = {}
            accepts_var_kw = True
        if accepts_var_kw or "persist_receipt" in params:
            call_kwargs["persist_receipt"] = False
        if semantic_hook is not None or accepts_var_kw or "semantic_hook" in params:
            if accepts_var_kw or "semantic_hook" in params:
                call_kwargs["semantic_hook"] = semantic_hook
        res = recall_fn(query, **call_kwargs)
        return format_preview(res, query=query, scope=scope, mode=mode, as_of=as_of_iso)

    # Single-instance read-only evaluation (zero writes, zero receipts, identical space_filter to recall()).
    eff_scope = str(scope or "unbound").strip().lower()
    res = gate.evaluate_vault_recall(
        instance_dir_or_router,
        query,
        mode=mode,
        scope=eff_scope,
        space_filter=eff_scope if eff_scope in ("personal", "work", "general") else None,
        project=project,
        as_of=as_of_iso,
        max_tokens=max_tokens,
        max_items=max_items,
        include_tentative=include_tentative,
        label_scope=(eff_scope == "both"),
        pack=True,
        semantic_hook=semantic_hook,
    )
    return format_preview(res, query=query, scope=scope, mode=mode, as_of=as_of_iso)


def preview_text(preview_dict: dict[str, Any]) -> str:
    """Render a preview dictionary into clean, plain-language CLI text with zero raw scores."""
    headline = str(preview_dict.get("headline") or "Nothing would load.")
    lines_out: list[str] = [headline]
    items = list(preview_dict.get("lines") or [])
    show_scope = str(preview_dict.get("scope") or "").lower() == "both"

    if items:
        for item in items:
            text = str(item.get("text") or "").strip()
            why = str(item.get("why_loaded") or "").strip()
            sc = str(item.get("scope") or "").strip()
            prefix = f"- [{sc}] " if (show_scope and sc) else "- "
            if why:
                lines_out.append(f"{prefix}{text} ({why})")
            else:
                lines_out.append(f"{prefix}{text}")
    else:
        reason = str(preview_dict.get("reason") or "").strip()
        if reason:
            lines_out.append(reason)

    not_loaded = dict(preview_dict.get("not_loaded") or {})
    nonzero = [
        f"{bucket}={int(not_loaded[bucket])}"
        for bucket in gate.PREVIEW_NOT_LOADED_BUCKETS
        if int(not_loaded.get(bucket, 0)) > 0
    ]
    if nonzero:
        lines_out.append("Not loaded: " + ", ".join(nonzero))

    return "\n".join(lines_out)
