"""End-to-end diagnostics and real MCP-consumer smoke check (`brill-brain doctor`)."""
from __future__ import annotations

import json
import secrets
from pathlib import Path

from brill_brain import ledger, search
from brill_brain.config import load_config
from brill_brain.connect import (
    ConnectError,
    call_mcp_stdio,
    detect_harnesses,
    inspect_cli_harnesses,
    inspect_json_harnesses,
    make_entry,
    smoke_test_mcp,
)
from brill_brain.sessions.store import sessions_status
from brill_brain.store import check_writable, verify_integrity


def run_doctor(instance_dir: str | Path, *, smoke: bool = False, command: str | None = None) -> dict:
    """Inspect SQLite health, writeability, UTF-8 TOC size, MCP stdio server, real harness configs, and optional MCP round-trip smoke."""
    inst = Path(instance_dir).expanduser().resolve()
    checks: list[dict] = []

    # 1. Config, SQLite integrity, and write capability (M8: catch read-only ledgers even without --smoke)
    try:
        cfg = load_config(inst)
        integ = verify_integrity(inst)
        writable, write_detail = check_writable(inst)
        checks.append({
            "name": "sqlite_integrity",
            "status": "fail" if not integ["ok"] else ("warn" if integ.get("pending_physical_scrub") else "pass"),
            "detail": (
                f"schema v{integ['schema_version']}, integrity={integ['integrity_check']}, counts={integ['counts']}"
                + (f"; pending physical scrub: {integ['pending_physical_scrub']}" if integ.get("pending_physical_scrub") else "")
            ),
        })
        checks.append({
            "name": "sqlite_writable",
            "status": "pass" if writable else "fail",
            "detail": write_detail,
        })
    except Exception as exc:
        return {
            "ok": False,
            "status": "incomplete",
            "instance": str(inst),
            "checks": [{"name": "sqlite_integrity", "status": "fail", "detail": str(exc)}],
        }

    # 2. Deterministic TOC build (enforced in UTF-8 bytes)
    try:
        toc = search.build_toc(inst)
        toc_bytes = len(toc.encode("utf-8"))
        checks.append({
            "name": "deterministic_toc",
            "status": "pass" if 0 < toc_bytes <= search.MAX_TOC_BYTES else "fail",
            "detail": f"{toc_bytes} UTF-8 bytes",
        })
    except Exception as exc:
        checks.append({"name": "deterministic_toc", "status": "fail", "detail": str(exc)})

    # 3. Sessions status & integrity (M5 & M8: full PRAGMA integrity_check lives strictly in doctor, never TOC!)
    try:
        sess = sessions_status(inst, check_integrity=True)
        sess_ok = sess.get("integrity") in ("absent", "ok")
        pending_sess = sess.get("pending_physical_scrub")
        checks.append({
            "name": "sessions_archive",
            "status": "fail" if not sess_ok else ("warn" if pending_sess else "pass"),
            "detail": (
                f"record={cfg.sessions.record}, integrity={sess.get('integrity')}, sessions={sess['sessions']}, messages={sess['messages']}"
                + (f"; pending physical scrub: {pending_sess}" if pending_sess else "")
            ),
        })
    except Exception as exc:
        checks.append({"name": "sessions_archive", "status": "fail", "detail": f"corrupt or unreadable sessions.sqlite3: {exc}"})

    # 4. MCP stdio handshake + real harness config readback (with live verification of each registered executable, env & cwd)
    entry = None
    smoke_cache: dict[tuple, dict] = {}
    try:
        entry = make_entry(inst, command=command)
        mcp = smoke_test_mcp(entry)
        try:
            smoke_cache[(entry.command, str(Path(entry.command).resolve()), tuple(entry.args), (), "")] = mcp
        except OSError:
            pass
        checks.append({
            "name": "mcp_stdio_handshake",
            "status": "pass" if mcp.get("ok") else "fail",
            "detail": f"tools={mcp.get('tools', [])}" if mcp.get("ok") else mcp.get("error", "failed"),
        })
    except ConnectError as exc:
        checks.append({"name": "mcp_stdio_handshake", "status": "warn", "detail": str(exc)})

    # 5. Inspect actual JSON and CLI harness configs (never silently verify missing/broken/disabled/unchecked entries!)
    harnesses = detect_harnesses()
    if entry is not None:
        cfg_checks = inspect_json_harnesses(entry, smoke_cache=smoke_cache) + inspect_cli_harnesses(entry, smoke_cache=smoke_cache)
        broken = [c for c in cfg_checks if c["status"] == "broken"]
        warn_items = [c for c in cfg_checks if c["status"] in ("missing", "mismatch", "unchecked")]
        configured = [c for c in cfg_checks if c["status"] == "configured"]
        if broken:
            checks.append({
                "name": "harness_configs",
                "status": "fail",
                "detail": "; ".join(f"{c['harness']} ({c['detail']})" for c in broken),
            })
        elif warn_items:
            checks.append({
                "name": "harness_configs",
                "status": "warn",
                "detail": "; ".join(f"{c['harness']}={c['status']} ({c['detail']})" for c in cfg_checks),
            })
        elif configured:
            checks.append({
                "name": "harness_configs",
                "status": "pass",
                "detail": ", ".join(f"{c['harness']}=configured" for c in configured),
            })
        else:
            checks.append({
                "name": "harness_configs",
                "status": "warn",
                "detail": "no configured harnesses found",
            })
    else:
        checks.append({
            "name": "harness_configs",
            "status": "warn",
            "detail": f"detected={harnesses or 'none'} (CLI binary unresolved)",
        })

    # 6. Live round-trip smoke check driving the REAL MCP stdio consumer path!
    if smoke:
        token = f"smoke-{secrets.token_hex(6)}"
        fkey = f"doctor.{token.replace('-', '_')}"
        val_init = f"initial-alpha-{token}"
        val_upd = f"updated-beta-{token}"
        pref_tag = f"smoke{token.split('-')[-1]}"
        pref_text = f"Prefer concise replies with runnable commands for {pref_tag}."
        smoke_space = cfg.scope if cfg.scope in ("personal", "work") else "general"
        smoke_project = smoke_space if smoke_space in ("personal", "work", "general") else "general"
        smoke_pref_query = f"What are my {pref_tag} communication preferences?"
        mcp_recall_args: dict = {
            "query": smoke_pref_query,
            "mode": "explicit_recall",
            "max_items": 5,
        }
        mcp_silence_args: dict = {
            "query": "Please alphabetise the words orchid, marble, and lantern.",
            "mode": "auto_turn",
        }
        if cfg.scope == "shared":
            mcp_recall_args["scope"] = "general"
            mcp_silence_args["scope"] = "general"
        fkey_created = False
        pref_id: str | None = None
        try:
            r1 = ledger.remember(inst, key=fkey, value=val_init, project=smoke_project, space=smoke_space, agent="doctor")
            fkey_created = True
            orig_src_id = r1["source_id"]
            r2 = ledger.correct(inst, fkey, val_upd, space=smoke_space, reason="doctor smoke test", agent="doctor")
            rp = ledger.remember(
                inst,
                pref_text,
                kind="preference",
                project=smoke_project,
                space=smoke_space,
                confirmed=True,
                agent="doctor",
            )
            pref_id = rp["id"]

            if entry is not None:
                mcp_read = call_mcp_stdio(
                    entry,
                    [
                        ("search", {"query": val_upd, "entities": ["fact"], "space": smoke_space}),
                        ("fact_get", {"key": fkey, "space": smoke_space, "detail": True}),
                        ("recall", mcp_recall_args),
                        ("recall", mcp_silence_args),
                    ],
                )
                s_data = json.loads(mcp_read["results"][0]["text"]) if mcp_read["ok"] else {}
                fg_data = json.loads(mcp_read["results"][1]["text"]) if mcp_read["ok"] else {}
                rec_data = json.loads(mcp_read["results"][2]["text"]) if mcp_read["ok"] else {}
                sil_data = json.loads(mcp_read["results"][3]["text"]) if mcp_read["ok"] else {}
                read_ok = (
                    mcp_read["ok"]
                    and any(h["id"] == fkey for h in s_data.get("hits", []))
                    and bool(fg_data.get("facts"))
                    and fg_data["facts"][0]["value"] == val_upd
                    and (not rec_data.get("abstained"))
                    and (pref_tag in str(rec_data.get("injected_text", "")))
                    and bool(sil_data.get("abstained"))
                    and int(sil_data.get("tokens_injected", -1)) == 0
                )
            else:
                s_data = search.search(inst, val_upd, entities=["fact"], space=smoke_space)
                fg_data = search.fact_get(inst, fkey, space=smoke_space, detail=True)
                rec_data = search.recall(
                    inst,
                    smoke_pref_query,
                    mode="explicit_recall",
                    scope=mcp_recall_args.get("scope"),
                    max_items=5,
                )
                sil_data = search.recall(
                    inst,
                    "Please alphabetise the words orchid, marble, and lantern.",
                    mode="auto_turn",
                    scope=mcp_silence_args.get("scope"),
                )
                read_ok = (
                    any(h["id"] == fkey for h in s_data["hits"])
                    and fg_data["facts"][0]["value"] == val_upd
                    and (not rec_data.get("abstained"))
                    and (pref_tag in str(rec_data.get("injected_text", "")))
                    and bool(sil_data.get("abstained"))
                    and int(sil_data.get("tokens_injected", -1)) == 0
                )

            r3 = ledger.forget(inst, fkey, space=smoke_space, reason="doctor_cleanup", agent="doctor")
            fkey_created = False
            r4 = ledger.forget(inst, pref_id, space=smoke_space, reason="doctor_cleanup", agent="doctor")
            pref_id = None

            if entry is not None:
                mcp_after = call_mcp_stdio(
                    entry,
                    [
                        ("search", {"query": val_upd, "entities": ["fact", "source"], "space": smoke_space}),
                        ("fact_get", {"key": fkey, "space": smoke_space}),
                        ("get", {"entity": "source", "id": orig_src_id, "space": smoke_space}),
                        ("search", {"query": pref_tag, "entities": ["record", "source"], "space": smoke_space}),
                    ],
                )
                s_after = json.loads(mcp_after["results"][0]["text"]) if mcp_after["ok"] else {"hits": ["err"]}
                fg_after = json.loads(mcp_after["results"][1]["text"]) if mcp_after["ok"] else {"facts": ["err"]}
                src_after = json.loads(mcp_after["results"][2]["text"]) if mcp_after["ok"] else {"found": True}
                pref_after = json.loads(mcp_after["results"][3]["text"]) if mcp_after["ok"] else {"hits": ["err"]}
                gone_ok = (
                    mcp_after["ok"]
                    and not any(h["id"] == fkey for h in s_after.get("hits", []))
                    and len(fg_after.get("facts", [])) == 0
                    and src_after.get("found") is False
                    and len(pref_after.get("hits", [])) == 0
                )
            else:
                gone_ok = (
                    not any(h["id"] == fkey for h in search.search(inst, val_upd, entities=["fact", "source"], space=smoke_space)["hits"])
                    and len(search.fact_get(inst, fkey, space=smoke_space)["facts"]) == 0
                    and search.get_item(inst, "source", orig_src_id, space=smoke_space)["found"] is False
                    and len(search.search(inst, pref_tag, entities=["record", "source"], space=smoke_space)["hits"]) == 0
                )

            ok_smoke = (
                r1["status"] == "applied"
                and r2["status"] == "applied"
                and rp["status"] == "applied"
                and read_ok
                and r3["status"] == "applied"
                and r4["status"] == "applied"
                and gone_ok
            )
            scrub_ok = bool(r3.get("physical_scrub_complete", True)) and bool(r4.get("physical_scrub_complete", True))
            if ok_smoke and scrub_ok:
                smoke_status = "pass"
                smoke_detail = "remember -> correct -> MCP recall/silence/search -> forget -> MCP source-redaction + physical scrub verified"
            elif ok_smoke and not scrub_ok:
                smoke_status = "warn"
                smoke_detail = f"logical round-trip passed, but physical cleanup deferred: {r4.get('physical_scrub_warning') or r3.get('physical_scrub_warning', 'concurrent reader active')}"
            else:
                smoke_status = "fail"
                smoke_detail = "round-trip mismatch"
            checks.append({
                "name": "round_trip_smoke",
                "status": smoke_status,
                "detail": smoke_detail,
            })
        except Exception as exc:
            if fkey_created:
                try:
                    ledger.forget(inst, fkey, space=smoke_space, reason="doctor_cleanup", agent="doctor")
                except Exception:
                    pass
            if pref_id is not None:
                try:
                    ledger.forget(inst, pref_id, space=smoke_space, reason="doctor_cleanup", agent="doctor")
                except Exception:
                    pass
            checks.append({"name": "round_trip_smoke", "status": "fail", "detail": str(exc)})

    failed = [c for c in checks if c["status"] == "fail"]
    warned = [c for c in checks if c["status"] == "warn"]
    overall = "incomplete" if failed else ("warn" if warned else "verified")
    return {
        "ok": len(failed) == 0,
        "status": overall,
        "instance": str(inst),
        "name": cfg.name,
        "checks": checks,
    }
