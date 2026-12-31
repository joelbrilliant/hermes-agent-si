"""Zero-model SQLite retrieval: gated two-stage recall & preview, deterministic UTF-8 byte-bounded TOC,
wording-expanded FTS5 diagnostic search (7-column space-isolated), space-scoped fact_get (zero history leak),
structured records_query, and full item lookup.
"""
from __future__ import annotations

import shlex
import sqlite3
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from brill_brain import gate, preview as preview_mod, truth, wording
from brill_brain.config import BrainConfig, load_config
from brill_brain.store import connect_ro

MAX_LIMIT = 100
DEFAULT_LIMIT = 8
MAX_TOC_BYTES = 4096


def _resolve_read_space(cfg: BrainConfig, requested_space: str | None) -> tuple[str | None, bool]:
    """Enforce dedicated vault scope boundaries on read operations.

    Returns (effective_space_filter, blocked). When blocked is True, the caller
    requested a space that conflicts with this vault's scope and MUST fail closed.
    """
    cfg_scope = str(cfg.scope or "shared").strip().lower()
    req = str(requested_space).strip().lower() if requested_space else None
    if cfg_scope in ("personal", "work"):
        if req is None or req == cfg_scope:
            return cfg_scope, False
        return None, True
    if cfg_scope == "unbound":
        if req is None or req == "unbound":
            return None, True
        return req, False
    if req == "unbound":
        return None, True
    return req, False


def _session_space_allowed(cfg: BrainConfig, requested_space: str | None) -> bool:
    """Validate whether session archive reads/searches are permitted for requested_space.

    sessions.sqlite3 has no per-row space column:
    - Dedicated personal/work vaults only allow omitted space or matching cfg.scope.
    - Unbound vaults always fail closed.
    - Shared vaults allow unscoped session access (space=None) and fail closed when an
      explicit space filter is requested so unscoped transcripts never leak across spaces.
    """
    cfg_scope = str(cfg.scope or "shared").strip().lower()
    if cfg_scope == "unbound":
        return False
    req = str(requested_space).strip().lower() if requested_space else None
    if req is None:
        return True
    if cfg_scope in ("personal", "work"):
        return req == cfg_scope
    return False


def _resolve_recall_scope(
    instance_dir: str | Path,
    scope: str | None,
    project: str | None = None,
) -> str:
    """Resolve effective scope identically for recall() and preview() on a single instance."""
    cfg = load_config(instance_dir)
    cfg_scope = str(cfg.scope or "shared").strip().lower()
    req = str(scope).strip().lower() if scope is not None else None

    if req == "unbound":
        return "unbound"
    if cfg_scope == "unbound":
        return req if req in ("personal", "work", "both", "general") else "unbound"
    if cfg_scope in ("personal", "work"):
        return cfg_scope if req is None else req

    # Shared / general ledger: never infer personal or work scope from a project hint.
    if req is not None:
        return req
    return "general"


def _fts_quote(term: str) -> str:
    clean = term.replace('"', "").strip()
    return f'"{clean}"' if clean else ""


def _build_fts_expr(
    groups: list[tuple[tuple[str, ...], tuple[str, ...]]],
    *,
    require_all: bool,
    literal_only: bool = False,
) -> str:
    clauses: list[str] = []
    for lit, syns in groups:
        pool = lit if literal_only else (*lit, *syns)
        terms = [_fts_quote(t) for t in pool if t]
        terms = [t for t in terms if t]
        if not terms:
            continue
        clauses.append("(" + " OR ".join(terms) + ")" if len(terms) > 1 else terms[0])
    if not clauses:
        return ""
    return (" AND " if require_all else " OR ").join(clauses)


def _public_score(raw_pos: float) -> float:
    if raw_pos <= 0.0:
        return 0.0
    rounded = round(raw_pos, 3)
    return rounded if rounded > 0.0 else float(f"{raw_pos:.3g}")


def _phrase_in(folded_text: str, terms: tuple[str, ...]) -> bool:
    return any(f" {p} " in folded_text for t in terms if (p := wording.phrase(t)))


def _expand_query_acronyms(
    con: sqlite3.Connection,
    query: str,
    groups: list[tuple[tuple[str, ...], tuple[str, ...]]],
    *,
    project: str | None = None,
    space: str | None = None,
) -> list[tuple[tuple[str, ...], tuple[str, ...]]]:
    """Expand uppercase 2-5 letter query acronyms strictly within the active project/space scope."""
    raw_acronyms = {
        tok.word
        for tok in wording.tokens(query[:500])
        if 2 <= len(tok.raw) <= 5 and tok.raw.isupper() and tok.raw.isalpha() and tok.word not in wording.COMMON_ACRONYMS
    }
    if not raw_acronyms:
        return groups

    acronym_phrases: dict[str, list[str]] = defaultdict(list)
    if project:
        if space:
            title_rows = con.execute(
                "SELECT title FROM projects WHERE id = ? AND space = ? AND status = 'active' "
                "UNION ALL SELECT title FROM records WHERE project_id = ? AND space = ? AND status != 'forgotten' ORDER BY 1 LIMIT 1000",
                (project, space, project, space),
            ).fetchall()
        else:
            title_rows = con.execute(
                "SELECT title FROM projects WHERE id = ? AND status = 'active' "
                "UNION ALL SELECT title FROM records WHERE project_id = ? AND status != 'forgotten' ORDER BY 1 LIMIT 1000",
                (project, project),
            ).fetchall()
    elif space:
        title_rows = con.execute(
            "SELECT title FROM projects WHERE space = ? AND status = 'active' "
            "UNION ALL SELECT title FROM records WHERE space = ? AND status != 'forgotten' ORDER BY 1 LIMIT 1000",
            (space, space),
        ).fetchall()
    else:
        title_rows = con.execute(
            "SELECT title FROM projects WHERE status = 'active' "
            "UNION ALL SELECT title FROM records WHERE status != 'forgotten' ORDER BY 1 LIMIT 1000"
        ).fetchall()

    for row in title_rows:
        title = str(row[0] or "")
        words = [w for w in wording.words(title) if w not in {"the", "of", "and", "for", "to", "in", "on", "at", "a", "an"}]
        if len(words) < 2:
            continue
        for n in range(2, min(6, len(words) + 1)):
            for i in range(0, len(words) - n + 1):
                initials = "".join(w[0] for w in words[i : i + n])
                if initials in raw_acronyms:
                    span = " ".join(words[i : i + n])
                    if span not in acronym_phrases[initials] and len(acronym_phrases[initials]) < 4:
                        acronym_phrases[initials].append(span)

    if not acronym_phrases:
        return groups

    out: list[tuple[tuple[str, ...], tuple[str, ...]]] = []
    for lit, syns in groups:
        extra: list[str] = []
        for term in lit:
            if term in acronym_phrases:
                for ph in acronym_phrases[term]:
                    if ph not in lit and ph not in syns and ph not in extra:
                        extra.append(ph)
        if extra:
            out.append((lit, tuple([*syns, *extra][:10])))
        else:
            out.append((lit, syns))
    return out


def _trim_utf8_bytes(text: str, max_bytes: int) -> str:
    raw = text.encode("utf-8")
    if len(raw) <= max_bytes:
        return text
    suffix = "\n... (truncated at 4 KB)\n"
    budget = max(0, max_bytes - len(suffix.encode("utf-8")))
    cut = raw[:budget].decode("utf-8", errors="ignore").rstrip()
    return cut + suffix


def build_toc(instance_dir: str | Path) -> str:
    """Build a compact (<= 4096 UTF-8 bytes), 100% deterministic Brain Table of Contents directly from SQLite."""
    cfg = load_config(instance_dir)
    con = connect_ro(instance_dir)
    try:
        projects = con.execute(
            "SELECT id, title, parent_id FROM projects WHERE status = 'active' ORDER BY id"
        ).fetchall()
        facts = con.execute(
            "SELECT key, value, confidence FROM facts WHERE status = 'current' AND epistemic = 'settled' ORDER BY key"
        ).fetchall()
        records = con.execute(
            "SELECT id, kind, status, project_id, title FROM records WHERE status IN ('active', 'open', 'waiting', 'done', 'parked', 'disputed') AND epistemic = 'settled' ORDER BY updated_at DESC"
        ).fetchall()
        write_count = int(con.execute("SELECT count(*) FROM write_log").fetchone()[0])
    finally:
        con.close()

    sess_line = "Sessions: off (enable `[sessions] record = true` in brain.toml after user consent)."
    if cfg.sessions.record:
        from brill_brain.sessions.store import sessions_status

        st = sessions_status(instance_dir)
        by_h = ", ".join(f"{h}:{c}" for h, c in sorted(st.get("by_harness", {}).items())) or "none indexed yet"
        sess_line = f"Sessions: {st.get('sessions', 0)} sessions, {st.get('messages', 0)} messages ({by_h})."

    if not facts and not records:
        inst_q = shlex.quote(str(Path(instance_dir).expanduser().resolve()))
        return _trim_utf8_bytes(
            "\n".join([
                f"# {cfg.name} — Brain Table of Contents (empty brain)",
                "",
                "This brain is newly created and currently holds 0 facts and 0 records.",
                sess_line,
                "",
                "## Day-1 Quick Start for Agents",
                f'- Save a user preference: `brill-brain remember "<preference>" --kind preference --project personal --instance {inst_q}`',
                f'- Save a confirmed fact: `brill-brain remember --key "app.region" --value "us-west-2" --project work --confirmed --instance {inst_q}`',
                f'- Save a project checkpoint: `brill-brain checkpoint --project work --summary "..." --next "..." --instance {inst_q}`',
                f'- Correct or supersede later: `brill-brain correct <key-or-id> "<new value>" --reason "..." --instance {inst_q}`',
                f"- Forget and redact: `brill-brain forget <key-or-id> --instance {inst_q}`",
                "",
                "Tools available over MCP: `recall`, `preview`, `toc`, `brief`, `search`, `fact_get`, `records_query`, `get`, `sessions_query`.",
            ]) + "\n",
            MAX_TOC_BYTES,
        )

    by_parent: dict[str | None, list[sqlite3.Row]] = defaultdict(list)
    for row in projects:
        by_parent[row["parent_id"]].append(row)
    proj_lines: list[str] = []
    for root in by_parent[None][:20]:
        kids = by_parent.get(root["id"], [])
        if kids:
            kid_s = ", ".join(f"{k['id']} ({k['title']})" for k in kids[:8])
            proj_lines.append(f"- {root['id']} ({root['title']}): {kid_s}")
        else:
            proj_lines.append(f"- {root['id']} ({root['title']})")

    by_pref: dict[str, list[str]] = defaultdict(list)
    for row in facts:
        pref = row["key"].split(".", 1)[0]
        by_pref[pref].append(row["key"])
    fact_lines: list[str] = []
    for pref, keys in sorted(by_pref.items(), key=lambda kv: -len(kv[1]))[:15]:
        if len(keys) <= 5:
            fact_lines.append(f"- `{pref}.*` ({len(keys)}): {', '.join(keys)}")
        else:
            sub: Counter[str] = Counter()
            for k in keys:
                for seg in k.split(".")[1:]:
                    for tok in seg.split("_"):
                        if len(tok) >= 3 and tok not in {"and", "the", "for", "status"}:
                            sub[tok] += 1
            themes = ", ".join(tok for tok, _ in sub.most_common(8))
            fact_lines.append(f"- `{pref}.*` ({len(keys)}): {themes}")

    kind_counts = Counter(r["kind"] for r in records)
    open_actions = [r for r in records if r["kind"] == "action" and r["status"] in ("open", "waiting")]
    recent_prefs = [r for r in records if r["kind"] == "preference"][:5]
    recent_decisions = [r for r in records if r["kind"] == "decision"][:5]

    lines = [
        f"# {cfg.name} — Brain Table of Contents",
        f"Ledger: {len(facts)} current facts, {len(records)} active records ({write_count} logged writes).",
        sess_line,
        "",
        "## Read Tools",
        "- `recall(query, mode?)`: gated two-stage recall (silence by default; returns empty on miss).",
        "- `preview(query, mode?)`: side-effect-free 'what would load' debugger with plain reasons.",
        "- `fact_get(key, space?, detail?)`: exact key or `prefix.*` (compact summary by default; `detail: true` for quotes/history).",
        "- `search(query, entities?, limit?)`: diagnostic high-recall FTS5 + synonym expansion.",
        "- `records_query(entity, filters?, limit?)`: filter `record`, `fact`, `project` by `space`, `project_id`, `kind`, `status`, `contains`.",
        "",
        "## Active Projects",
        *(proj_lines or ["- general (General)"]),
    ]

    if fact_lines:
        lines.extend(["", f"## Verified Fact Namespaces ({len(facts)} current)", *fact_lines])

    rec_summary = ", ".join(f"{k}:{v}" for k, v in sorted(kind_counts.items()))
    lines.extend(["", f"## Records ({rec_summary or 'none'})"])
    if recent_prefs:
        lines.append("- Preferences: " + "; ".join(r["title"][:60] for r in recent_prefs))
    if recent_decisions:
        lines.append("- Recent decisions: " + "; ".join(r["title"][:60] for r in recent_decisions))
    if open_actions:
        lines.append(
            f"- Open actions ({len(open_actions)}): "
            + "; ".join(f"{r['id']} [{r['project_id']}] {r['title'][:50]}" for r in open_actions[:5])
        )

    return _trim_utf8_bytes("\n".join(lines) + "\n", MAX_TOC_BYTES)


def brief(instance_dir: str | Path) -> dict:
    """Return a structured overview plus the deterministic TOC."""
    cfg = load_config(instance_dir)
    con = connect_ro(instance_dir)
    try:
        facts_n = int(con.execute("SELECT count(*) FROM facts WHERE status = 'current' AND epistemic = 'settled'").fetchone()[0])
        recs_n = int(con.execute("SELECT count(*) FROM records WHERE status IN ('active', 'open', 'waiting', 'done', 'parked', 'disputed') AND epistemic = 'settled'").fetchone()[0])
        projs_n = int(con.execute("SELECT count(*) FROM projects WHERE status = 'active'").fetchone()[0])
        open_act = int(
            con.execute(
                "SELECT count(*) FROM records WHERE kind = 'action' AND status IN ('open', 'waiting')"
            ).fetchone()[0]
        )
        inbox_n = int(con.execute("SELECT count(*) FROM records WHERE status = 'inbox'").fetchone()[0])
        disp_n = int(con.execute("SELECT count(*) FROM records WHERE status = 'disputed'").fetchone()[0])
        last = con.execute("SELECT seq, created_at, agent, op FROM write_log ORDER BY seq DESC LIMIT 1").fetchone()
    finally:
        con.close()
    return {
        "name": cfg.name,
        "scope": cfg.scope,
        "principal": cfg.principal,
        "timezone": cfg.timezone,
        "counts": {
            "projects": projs_n,
            "facts": facts_n,
            "records": recs_n,
            "open_actions": open_act,
            "inbox": inbox_n,
            "disputed": disp_n,
        },
        "last_write": dict(last) if last else None,
        "toc": build_toc(instance_dir),
    }


def fact_get(
    instance_dir: str | Path,
    key: str,
    *,
    space: str | None = None,
    detail: bool = False,
    limit: int = MAX_LIMIT,
    history_limit: int = 20,
    as_of: str | None = None,
) -> dict:
    """Fetch a single fact (with space-isolated source content & history disclosure) or a compact prefix wildcard listing."""
    k = str(key or "").strip()
    if not k:
        return {"key": k, "compact": False, "total": 0, "truncated": False, "facts": []}
    cap = max(1, min(int(limit), MAX_LIMIT))
    hcap = max(1, min(int(history_limit), 200))
    is_prefix = k.endswith("*")
    prefix = k[:-1] if is_prefix else k
    want_detail = detail or (not is_prefix)
    cfg = load_config(instance_dir)
    eff_space, blocked = _resolve_read_space(cfg, space)
    if blocked:
        return {"key": k, "compact": not want_detail, "total": 0, "truncated": False, "facts": []}
    now_ts = truth.parse_iso_utc(as_of) if as_of else datetime.now(timezone.utc).timestamp()
    assert now_ts is not None

    con = connect_ro(instance_dir)
    try:
        where_space = " AND f.space = ?" if eff_space else ""
        sp_params: tuple = (eff_space,) if eff_space else ()

        if is_prefix:
            like = prefix.replace("%", "").replace("_", r"\_") + "%"
            total = int(
                con.execute(
                    f"SELECT count(*) FROM facts f WHERE f.status = 'current' AND f.epistemic = 'settled' AND f.key LIKE ? ESCAPE '\\'{where_space}",
                    (like, *sp_params),
                ).fetchone()[0]
            )
            rows = con.execute(
                f"""
                SELECT f.*, s.author AS source_author, s.kind AS source_kind, s.content AS source_content
                FROM facts f JOIN sources s ON s.id = f.source_id
                WHERE f.status = 'current' AND f.epistemic = 'settled' AND f.key LIKE ? ESCAPE '\\'{where_space}
                ORDER BY f.space, f.key LIMIT ?
                """,
                (like, *sp_params, cap),
            ).fetchall()
        else:
            rows = con.execute(
                f"""
                SELECT f.*, s.author AS source_author, s.kind AS source_kind, s.content AS source_content
                FROM facts f JOIN sources s ON s.id = f.source_id
                WHERE f.key = ? AND f.status = 'current' AND f.epistemic = 'settled'{where_space}
                ORDER BY f.space
                """,
                (prefix, *sp_params),
            ).fetchall()
            total = len(rows)

        items = []
        want_detail = detail or (not is_prefix)
        any_history_truncated = False
        for row in rows:
            fspace = str(row["space"])
            ovs = con.execute(
                "SELECT * FROM fact_overrides WHERE space = ? AND fact_key = ? AND status = 'active'",
                (fspace, row["key"]),
            ).fetchall()
            fview = truth.evaluate_fact_truth(row, ovs, now_ts=now_ts)
            if fview is None:
                continue
            item: dict[str, Any] = {
                "key": fview.key,
                "space": fview.space,
                "value": fview.value,
                "unit": fview.unit,
                "confidence": fview.confidence,
                "project_id": fview.project_id,
                "version": fview.version,
                "updated_at": fview.updated_at,
            }
            if fview.is_override:
                item["is_override"] = True
                item["override_id"] = fview.override_id
                item["expires_at"] = fview.expires_at
                item["base_value"] = fview.base_value
            if want_detail:
                # Space-scoped history query permanently prevents cross-space history bleed (B08)!
                htotal = int(
                    con.execute(
                        "SELECT count(*) FROM fact_history WHERE space = ? AND fact_key = ?",
                        (fspace, row["key"]),
                    ).fetchone()[0]
                )
                hist = con.execute(
                    "SELECT version, old_value, new_value, reason, changed_by, changed_at "
                    "FROM fact_history WHERE space = ? AND fact_key = ? ORDER BY version DESC LIMIT ?",
                    (fspace, row["key"], hcap),
                ).fetchall()
                if fview.is_override and fview.source_id != row["source_id"]:
                    ov_src = con.execute(
                        "SELECT author, kind, content FROM sources WHERE id = ? AND redacted_at IS NULL",
                        (fview.source_id,),
                    ).fetchone()
                    item["source_id"] = fview.source_id
                    item["source_author"] = str(ov_src["author"]) if ov_src else fview.updated_by
                    item["source_kind"] = str(ov_src["kind"]) if ov_src else "user"
                    item["quote"] = fview.quote
                    item["source_content"] = str(ov_src["content"]) if ov_src else fview.quote
                    item["updated_by"] = fview.updated_by
                else:
                    item["source_id"] = row["source_id"]
                    item["source_author"] = row["source_author"]
                    item["source_kind"] = row["source_kind"]
                    item["quote"] = row["quote"]
                    item["source_content"] = row["source_content"]
                    item["updated_by"] = row["updated_by"]
                item["history_total"] = htotal
                item["history_truncated"] = htotal > len(hist)
                if item["history_truncated"]:
                    any_history_truncated = True
                item["history"] = [dict(h) for h in hist]
            items.append(item)
    finally:
        con.close()

    return {
        "key": k,
        "compact": not want_detail,
        "total": total,
        "truncated": (total > len(items)) or any_history_truncated,
        "facts": items,
    }


def records_query(
    instance_dir: str | Path,
    entity: str = "record",
    *,
    filters: dict | None = None,
    limit: int = 50,
) -> dict:
    """Structured filter queries over record, fact, project, or write_log (no raw SQL)."""
    ent = str(entity or "record").strip().lower()
    if ent not in ("record", "fact", "project", "write_log"):
        raise ValueError(f"unsupported entity {ent!r}; use record, fact, project, or write_log")
    flt = filters if isinstance(filters, dict) else {}
    cap = max(1, min(int(limit), MAX_LIMIT))
    cfg = load_config(instance_dir)
    eff_space, blocked = _resolve_read_space(cfg, str(flt["space"]) if flt.get("space") else None)
    if blocked:
        return {"entity": ent, "count": 0, "rows": []}

    con = connect_ro(instance_dir)
    try:
        where: list[str] = []
        params: list = []

        if ent == "record":
            where.append("status != 'forgotten'")
            if eff_space:
                where.append("space = ?")
                params.append(eff_space)
            if flt.get("project_id"):
                where.append("project_id = ?")
                params.append(str(flt["project_id"]))
            if flt.get("kind"):
                where.append("kind = ?")
                params.append(str(flt["kind"]))
            if flt.get("status"):
                st = flt["status"]
                if isinstance(st, list):
                    marks = ",".join("?" for _ in st)
                    where.append(f"status IN ({marks})")
                    params.extend(str(x) for x in st)
                else:
                    where.append("status = ?")
                    params.append(str(st))
            if flt.get("owner"):
                where.append("owner = ?")
                params.append(str(flt["owner"]))
            if flt.get("contains"):
                pat = f"%{flt['contains']}%"
                where.append("(title LIKE ? OR body LIKE ?)")
                params.extend([pat, pat])
            sql = (
                "SELECT id, space, kind, title, body, status, epistemic, confidence, project_id, source_id, "
                "next_step, due_date, owner, version, updated_at "
                f"FROM records WHERE {' AND '.join(where)} ORDER BY updated_at DESC LIMIT ?"
            )
            rows = [dict(r) for r in con.execute(sql, (*params, cap)).fetchall()]
        elif ent == "fact":
            where.append("status = 'current'")
            if eff_space:
                where.append("space = ?")
                params.append(eff_space)
            if flt.get("project_id"):
                where.append("project_id = ?")
                params.append(str(flt["project_id"]))
            if flt.get("confidence"):
                where.append("confidence = ?")
                params.append(str(flt["confidence"]))
            if flt.get("prefix"):
                where.append("key LIKE ?")
                params.append(f"{flt['prefix']}%")
            sql = (
                "SELECT space, key, value, unit, confidence, project_id, version, updated_at "
                f"FROM facts WHERE {' AND '.join(where)} ORDER BY space, key LIMIT ?"
            )
            rows = [dict(r) for r in con.execute(sql, (*params, cap)).fetchall()]
        elif ent == "project":
            if eff_space:
                where.append("space = ?")
                params.append(eff_space)
            if flt.get("status"):
                where.append("status = ?")
                params.append(str(flt["status"]))
            clause = f"WHERE {' AND '.join(where)}" if where else ""
            rows = [
                dict(r)
                for r in con.execute(
                    f"SELECT id, space, title, parent_id, status, description, updated_at FROM projects {clause} ORDER BY id LIMIT ?",
                    (*params, cap),
                ).fetchall()
            ]
        elif ent == "write_log":
            if eff_space:
                where.append("space = ?")
                params.append(eff_space)
            if flt.get("target_id"):
                where.append("target_id = ?")
                params.append(str(flt["target_id"]))
            clause = f"WHERE {' AND '.join(where)}" if where else ""
            rows = [
                dict(r)
                for r in con.execute(
                    f"SELECT seq, space, change_id, agent, intent, op, target_type, target_id, payload_sha256, created_at FROM write_log {clause} ORDER BY seq DESC LIMIT ?",
                    (*params, cap),
                ).fetchall()
            ]
    finally:
        con.close()

    return {"entity": ent, "count": len(rows), "rows": rows}


def get_item(instance_dir: str | Path, entity: str, item_id: str, *, space: str | None = None) -> dict:
    """Fetch a single fact, record, project, source, or session with strict space boundary enforcement."""
    ent = str(entity or "").strip().lower()
    if ent not in ("fact", "record", "project", "source", "session"):
        raise ValueError(f"unsupported entity {ent!r}")
    iid = str(item_id or "").strip()
    cfg = load_config(instance_dir)
    eff_space, blocked = _resolve_read_space(cfg, space)
    if blocked:
        return {"entity": ent, "found": False, "item": None}
    if ent == "fact":
        res = fact_get(instance_dir, iid, space=eff_space, detail=True)
        return {"entity": "fact", "found": bool(res["facts"]), "item": res["facts"][0] if res["facts"] else None}
    if ent == "session":
        if not _session_space_allowed(cfg, space):
            return {"entity": "session", "found": False, "item": None}
        from brill_brain.sessions.store import get_session

        return get_session(instance_dir, iid)

    con = connect_ro(instance_dir)
    try:
        if ent == "record":
            if eff_space:
                row = con.execute(
                    """
                    SELECT r.*, s.author AS source_author, s.kind AS source_kind, s.content AS source_content
                    FROM records r JOIN sources s ON s.id = r.source_id
                    WHERE r.id = ? AND r.space = ? AND r.status != 'forgotten' AND s.redacted_at IS NULL
                    """,
                    (iid, eff_space),
                ).fetchone()
            else:
                row = con.execute(
                    """
                    SELECT r.*, s.author AS source_author, s.kind AS source_kind, s.content AS source_content
                    FROM records r JOIN sources s ON s.id = r.source_id
                    WHERE r.id = ? AND r.status != 'forgotten' AND s.redacted_at IS NULL
                    """,
                    (iid,),
                ).fetchone()
            return {"entity": "record", "found": row is not None, "item": dict(row) if row else None}
        if ent == "source":
            row = con.execute("SELECT * FROM sources WHERE id = ? AND redacted_at IS NULL", (iid,)).fetchone()
            if row is not None and eff_space:
                # Enforce space boundary on source lookups (never disclose another space's source!)
                fts_sp = con.execute(
                    "SELECT space FROM search_fts WHERE entity = 'source' AND ref_id = ? LIMIT 1",
                    (iid,),
                ).fetchone()
                src_spaces: set[str] = set()
                if fts_sp and fts_sp["space"]:
                    src_spaces.add(str(fts_sp["space"]))
                for tbl in ("facts", "fact_history", "fact_overrides", "records", "record_history"):
                    for r in con.execute(f"SELECT DISTINCT space FROM {tbl} WHERE source_id = ?", (iid,)).fetchall():
                        if r["space"]:
                            src_spaces.add(str(r["space"]))
                if eff_space not in src_spaces:
                    row = None
            return {"entity": "source", "found": row is not None, "item": dict(row) if row else None}
        if ent == "project":
            if eff_space:
                row = con.execute("SELECT * FROM projects WHERE id = ? AND space = ?", (iid, eff_space)).fetchone()
            else:
                row = con.execute("SELECT * FROM projects WHERE id = ?", (iid,)).fetchone()
            return {"entity": "project", "found": row is not None, "item": dict(row) if row else None}
        raise ValueError(f"unsupported entity {ent!r}")
    finally:
        con.close()


def search(
    instance_dir: str | Path,
    query: str,
    *,
    entities: list[str] | None = None,
    project: str | None = None,
    space: str | None = None,
    limit: int = DEFAULT_LIMIT,
) -> dict:
    """Zero-model SQLite FTS5 diagnostic search with wording.py synonym/family expansion.

    Preserves full v0.1.1 diagnostic behavior across facts, records, projects, sources, and sessions.
    For gated model-facing injection with anti-cruft abstention, use `recall()` or `preview()`.
    """
    q = str(query or "").strip()
    cap = max(1, min(int(limit), MAX_LIMIT))
    wanted = [str(e).strip().lower() for e in (entities or ["fact", "record", "project", "source"])]
    want_sessions = "session" in wanted
    ledger_entities = [e for e in wanted if e in ("fact", "record", "project", "source")]

    if not q:
        return {"query": q, "expanded_terms": [], "hits": [], "sessions": []}

    cfg = load_config(instance_dir)
    eff_space, blocked = _resolve_read_space(cfg, space)
    if blocked:
        return {"query": q, "expanded_terms": [], "hits": [], "sessions": []}

    groups = wording.query_groups(q)
    if not groups:
        raw_words = [w for w in wording.words(q) if len(w) >= 2][:6]
        groups = [((w,), ()) for w in raw_words]
    if not groups:
        return {"query": q, "expanded_terms": [], "hits": [], "sessions": []}

    expanded_preview = [list(lit[:2] + syns[:2]) for lit, syns in groups]
    hits: list[dict] = []

    if ledger_entities:
        con = connect_ro(instance_dir)
        try:
            groups = _expand_query_acronyms(con, q, groups, project=project, space=eff_space)
            expanded_preview = [list(lit[:2] + syns[:2]) for lit, syns in groups]
            asks_recent = bool(wording.RECENT.search(q))
            ent_marks = ",".join("?" for _ in ledger_entities)
            fetch_cap = max(cap * 8, 60)

            candidates: dict[tuple[str, str, str], dict] = {}
            passes: list[tuple[bool, bool]] = [(True, True), (True, False)]
            if len(groups) > 1:
                passes.append((False, False))

            for req_all, lit_only in passes:
                expr = _build_fts_expr(groups, require_all=req_all, literal_only=lit_only)
                if not expr:
                    continue
                sql_where = ["search_fts MATCH ?", f"entity IN ({ent_marks})"]
                params: list = [expr, *ledger_entities]
                if eff_space:
                    sql_where.append("space = ?")
                    params.append(eff_space)
                if project:
                    sql_where.append("project_id = ?")
                    params.append(project)
                sql = (
                    "SELECT entity, ref_id, space, project_id, kind, title, body, "
                    "snippet(search_fts, 6, '[', ']', '...', 24) AS snippet, "
                    "bm25(search_fts, 0.0, 0.0, 0.0, 0.0, 0.0, 4.0, 1.0) AS rank "
                    f"FROM search_fts WHERE {' AND '.join(sql_where)} "
                    "ORDER BY rank LIMIT ?"
                )
                try:
                    rows = con.execute(sql, (*params, fetch_cap)).fetchall()
                except sqlite3.OperationalError:
                    rows = []
                for row in rows:
                    k = (row["entity"], row["space"], row["ref_id"])
                    bm25_pos = max(0.0, -float(row["rank"]))
                    prev = candidates.get(k)
                    if prev is None:
                        candidates[k] = {
                            "row": row,
                            "bm25_pos": bm25_pos,
                            "all_terms": req_all,
                        }
                    else:
                        if req_all:
                            prev["all_terms"] = True
                        if bm25_pos > prev["bm25_pos"]:
                            prev["bm25_pos"] = bm25_pos
                            prev["row"] = row

            enriched: list[dict] = []
            for (_ent, _sp, _ref_id), entry_data in candidates.items():
                row = entry_data["row"]
                item: dict = {
                    "entity": row["entity"],
                    "id": row["ref_id"],
                    "space": row["space"],
                    "kind": row["kind"],
                    "project_id": row["project_id"],
                    "title": row["title"],
                    "snippet": row["snippet"],
                }
                updated_at = ""
                is_historical = False
                if row["entity"] == "fact":
                    frow = con.execute(
                        "SELECT value, unit, confidence, source_id, updated_at FROM facts WHERE space = ? AND key = ? AND status = 'current'",
                        (row["space"], row["ref_id"]),
                    ).fetchone()
                    if frow is None:
                        continue
                    item["value"] = frow["value"]
                    item["unit"] = frow["unit"]
                    item["confidence"] = frow["confidence"]
                    item["source_id"] = frow["source_id"]
                    item["updated_at"] = frow["updated_at"]
                    updated_at = str(frow["updated_at"] or "")
                elif row["entity"] == "record":
                    if eff_space:
                        rrow = con.execute(
                            "SELECT status, confidence, source_id, updated_at FROM records WHERE id = ? AND space = ? AND status != 'forgotten'",
                            (row["ref_id"], eff_space),
                        ).fetchone()
                    else:
                        rrow = con.execute(
                            "SELECT status, confidence, source_id, updated_at FROM records WHERE id = ? AND status != 'forgotten'",
                            (row["ref_id"],),
                        ).fetchone()
                    if rrow is None:
                        continue
                    item["status"] = rrow["status"]
                    item["confidence"] = rrow["confidence"]
                    item["source_id"] = rrow["source_id"]
                    item["updated_at"] = rrow["updated_at"]
                    updated_at = str(rrow["updated_at"] or "")
                elif row["entity"] == "source":
                    srow = con.execute(
                        "SELECT author, kind, created_at FROM sources WHERE id = ? AND redacted_at IS NULL",
                        (row["ref_id"],),
                    ).fetchone()
                    if srow is None:
                        continue
                    if eff_space:
                        is_current = (
                            con.execute(
                                "SELECT 1 FROM facts WHERE source_id = ? AND space = ? AND status = 'current' LIMIT 1",
                                (row["ref_id"], eff_space),
                            ).fetchone() is not None
                            or con.execute(
                                "SELECT 1 FROM records WHERE source_id = ? AND space = ? AND status != 'forgotten' LIMIT 1",
                                (row["ref_id"], eff_space),
                            ).fetchone() is not None
                        )
                    else:
                        is_current = (
                            con.execute(
                                "SELECT 1 FROM facts WHERE source_id = ? AND status = 'current' LIMIT 1",
                                (row["ref_id"],),
                            ).fetchone() is not None
                            or con.execute(
                                "SELECT 1 FROM records WHERE source_id = ? AND status != 'forgotten' LIMIT 1",
                                (row["ref_id"],),
                            ).fetchone() is not None
                        )
                    item["author"] = srow["author"]
                    item["created_at"] = srow["created_at"]
                    item["historical"] = not is_current
                    is_historical = not is_current
                    updated_at = str(srow["created_at"] or "")
                elif row["entity"] == "project":
                    prow = con.execute(
                        "SELECT updated_at FROM projects WHERE id = ?",
                        (row["ref_id"],),
                    ).fetchone()
                    updated_at = str(prow["updated_at"] or "") if prow else ""

                folded_title = f" {wording.phrase(row['title'] or '')} "
                folded_body = f" {wording.phrase(row['body'] or '')} "
                folded_all = f"{folded_title}{folded_body}"

                lit_groups = 0
                syn_groups = 0
                title_lit_groups = 0
                title_syn_groups = 0
                for lit, syns in groups:
                    if _phrase_in(folded_title, lit):
                        lit_groups += 1
                        title_lit_groups += 1
                    elif _phrase_in(folded_all, lit):
                        lit_groups += 1
                    elif _phrase_in(folded_title, syns):
                        syn_groups += 1
                        title_syn_groups += 1
                    elif _phrase_in(folded_all, syns):
                        syn_groups += 1

                matched_groups = lit_groups + syn_groups
                all_matched = 1 if (matched_groups >= len(groups) or entry_data["all_terms"]) else 0
                if matched_groups == 0 and entry_data["bm25_pos"] > 0.0:
                    matched_groups = 1

                enriched.append({
                    "item": item,
                    "entity": row["entity"],
                    "updated_at": updated_at,
                    "is_historical": is_historical,
                    "all_matched": all_matched,
                    "matched_groups": matched_groups,
                    "lit_groups": lit_groups,
                    "title_lit_groups": title_lit_groups,
                    "title_syn_groups": title_syn_groups,
                    "bm25_pos": entry_data["bm25_pos"],
                })

            unique_dates = sorted({e["updated_at"] for e in enriched if e["updated_at"]})
            date_rank = (
                {d: i / (len(unique_dates) - 1) for i, d in enumerate(unique_dates)}
                if len(unique_dates) > 1
                else {d: 0.0 for d in unique_dates}
            )
            recency_weight = 4.0 if asks_recent else 1.25

            scored_items: list[tuple[tuple, dict]] = []
            for e in enriched:
                non_historical = 0 if e["is_historical"] else 1
                primary_entity = 0 if e["entity"] == "source" else 1
                rec_norm = date_rank.get(e["updated_at"], 0.0)
                combined_score = (
                    e["bm25_pos"]
                    + (1.5 * e["lit_groups"])
                    + (1.0 * e["title_lit_groups"])
                    + (0.5 * e["title_syn_groups"])
                    + (recency_weight * rec_norm)
                )
                sort_key = (
                    e["all_matched"],
                    e["matched_groups"],
                    non_historical,
                    primary_entity,
                    combined_score,
                    e["updated_at"],
                )
                item = e["item"]
                raw_public = (
                    (e["all_matched"] * 100.0)
                    + (e["matched_groups"] * 10.0)
                    + combined_score
                ) if (e["bm25_pos"] > 0.0 or e["matched_groups"] > 0) else 0.0
                item["score"] = _public_score(raw_public)
                item["match_mode"] = "all_terms" if e["all_matched"] else "any_term"
                scored_items.append((sort_key, item))

            scored_items.sort(key=lambda pair: pair[0], reverse=True)
            hits = [item for _sk, item in scored_items[:cap]]
        finally:
            con.close()

    sessions_out: list[dict] = []
    if want_sessions and _session_space_allowed(cfg, space):
        from brill_brain.sessions.store import search_sessions

        sessions_out = search_sessions(instance_dir, q, limit=cap)

    return {
        "query": q,
        "expanded_terms": expanded_preview,
        "hits": hits,
        "sessions": sessions_out,
    }


def recall(
    instance_dir_or_router: str | Path | Any,
    query: str,
    *,
    mode: Literal["auto_turn", "explicit_recall"] = "explicit_recall",
    as_of: str | None = None,
    max_tokens: int = 400,
    max_items: int | None = None,
    scope: str | None = None,
    project: str | None = None,
    include_tentative: bool = False,
    semantic_hook: Any = None,
) -> dict[str, Any]:
    """Gated, silence-by-default two-stage recall over a single instance or a VaultRouter."""
    if not isinstance(instance_dir_or_router, (str, Path)) and hasattr(instance_dir_or_router, "recall"):
        return instance_dir_or_router.recall(
            query,
            mode=mode,
            scope=scope or "unbound",
            project=project,
            as_of=as_of,
            max_tokens=max_tokens,
            max_items=max_items,
            include_tentative=include_tentative,
            semantic_hook=semantic_hook,
        )

    eff_scope = _resolve_recall_scope(instance_dir_or_router, scope, project)
    now_ts = truth.parse_iso_utc(as_of) if as_of else datetime.now(timezone.utc).timestamp()
    assert now_ts is not None
    as_of_iso = truth.format_iso_utc(now_ts)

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
    return {
        "query": query,
        "mode": mode,
        "scope": eff_scope,
        "as_of": as_of_iso,
        "abstained": res.abstained,
        "abstain_reason": res.abstain_reason,
        "items": res.items,
        "injected_text": res.injected_text,
        "tokens_injected": res.tokens_injected,
        "not_loaded": gate.collapse_not_loaded(res.not_loaded),
        "latency_ms": round(res.latency_ms, 3),
    }


def preview(
    instance_dir_or_router: str | Path | Any,
    query: str,
    *,
    mode: Literal["auto_turn", "explicit_recall"] = "explicit_recall",
    as_of: str | None = None,
    max_tokens: int = 400,
    max_items: int | None = None,
    scope: str | None = None,
    project: str | None = None,
    include_tentative: bool = False,
    semantic_hook: Any = None,
) -> dict[str, Any]:
    """Side-effect-free 'what would load' debugger sharing the exact recall() path."""
    eff_scope = scope
    if isinstance(instance_dir_or_router, (str, Path)):
        eff_scope = _resolve_recall_scope(instance_dir_or_router, scope, project)
    return preview_mod.preview_instance(
        instance_dir_or_router,
        query,
        mode=mode,
        scope=eff_scope or "unbound",
        project=project,
        as_of=as_of,
        max_tokens=max_tokens,
        max_items=max_items,
        include_tentative=include_tentative,
        semantic_hook=semantic_hook,
    )
