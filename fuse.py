"""The per-turn recall formatter: verifiable silence when nothing applies, and crisp
gated lines when standing rules, verified facts, or exact past sessions match."""
from __future__ import annotations

import re
from typing import Any

RRF_K = 60
SNIPPET_CHARS = 220
EXCERPT_CHARS = 240


def rrf(ranked_lists: list[list[str]], k: int = RRF_K) -> list[tuple[str, float]]:
    """Keys ordered by summed 1 / (k + rank). Ties keep the order of first appearance."""
    scores: dict[str, float] = {}
    for ranked in ranked_lists:
        for position, key in enumerate(ranked):
            scores[key] = scores.get(key, 0.0) + 1.0 / (k + position + 1)
    return sorted(scores.items(), key=lambda item: -item[1])


def _clean(text: str, limit: int) -> str:
    text = re.sub(r"\s+", " ", str(text or "")).strip()
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "…"


def truth_item(hit: dict, rank: int) -> dict[str, Any]:
    """One gated hit from brill-brain recall or search."""
    return {
        "side": "truth",
        "id": hit.get("id", ""),
        "entity": hit.get("entity", "record"),
        "title": hit.get("title", ""),
        "date": hit.get("date") or "",
        "status": hit.get("status") or "",
        "is_standing": bool(hit.get("is_standing")),
        "is_override": bool(hit.get("is_override")),
        "is_disputed": bool(hit.get("is_disputed")),
        "match_reason": hit.get("match_reason") or "",
        "snippet": _clean(re.sub(r"[\[\]]", "", hit.get("text") or hit.get("snippet", "")), SNIPPET_CHARS),
        "rank_truth": rank,
    }


def history_item(session: dict, rank: int) -> dict[str, Any]:
    """One past session lead, with its `#n` message number preserved."""
    excerpts = session.get("excerpts") or []
    first = excerpts[0] if excerpts else {}
    return {
        "side": "history",
        "id": session.get("id", ""),
        "title": _clean(session.get("title", ""), 80),
        "date": session.get("date") or "",
        "excerpt": _clean(first.get("text", ""), EXCERPT_CHARS),
        "excerpt_role": first.get("role", ""),
        "excerpt_at": first.get("at", ""),
        "rank_history": rank,
    }


def merge(truth: list[dict], history: list[dict], limit: int) -> list[dict[str, Any]]:
    """Fuse gated truth items and past session leads. Standing constraints always come first."""
    items: dict[str, dict[str, Any]] = {}
    standing_keys: list[str] = []
    truth_keys: list[str] = []
    for rank, hit in enumerate(truth, start=1):
        key = f"truth:{hit.get('entity', 'record')}:{hit.get('id', '')}"
        if key not in items:
            t_item = truth_item(hit, rank)
            items[key] = t_item
            if t_item.get("is_standing"):
                standing_keys.append(key)
            else:
                truth_keys.append(key)
    history_keys: list[str] = []
    for rank, session in enumerate(history, start=1):
        key = "history:" + str(session.get("id", "")).partition("#")[0]
        if key not in items:
            items[key] = history_item(session, rank)
            history_keys.append(key)

    merged: list[dict[str, Any]] = []
    for key in standing_keys[:limit]:
        item = dict(items[key])
        item["score"] = 1.0
        merged.append(item)
    remaining = max(0, limit - len(merged))
    if remaining:
        for key, score in rrf([truth_keys, history_keys])[:remaining]:
            item = dict(items[key])
            item["score"] = round(score, 5)
            merged.append(item)
    return merged


def _line(item: dict[str, Any]) -> str:
    if item["side"] == "truth":
        tags: list[str] = []
        if item.get("is_standing"):
            tags.append("[STANDING]")
        if item.get("is_override"):
            tags.append("[OVERRIDE]")
        if item.get("is_disputed"):
            tags.append("[DISPUTED]")
        prefix = (" ".join(tags) + " ") if tags else ""
        head = f"- {prefix}{item['entity']} {item['id']}"
        if item.get("date"):
            head += f" ({item['date']})"
        text = item.get("title", "")
        if item.get("snippet"):
            text = f"{text}: {item['snippet']}" if text and text not in item["snippet"] else item["snippet"]
        return f"{head} {text}".rstrip()
    head = f"- session {item['id']}"
    if item.get("date"):
        head += f" ({item['date']})"
    text = item.get("title", "")
    if item.get("excerpt"):
        text += f': {item["excerpt_role"]} said "{item["excerpt"]}"'
    return f"{head} {text}".rstrip()


def recall_block(items: list[dict[str, Any]], budget: int = 1600) -> str:
    """The per-turn recall text, cut cleanly on whole lines. Empty when nothing qualified."""
    if not items:
        return ""
    truth_n = sum(1 for item in items if item["side"] == "truth")
    history_n = len(items) - truth_n
    header = (
        f"[agent-si brain] {len(items)} verified hits for this turn: {truth_n} from the brain, "
        f"{history_n} from past sessions. Open one with brain_get before relying on it."
    )
    lines = [header]
    for item in items:
        line = _line(item)
        if sum(len(x) + 1 for x in lines) + len(line) > budget:
            break
        lines.append(line)
    return "\n".join(lines)
