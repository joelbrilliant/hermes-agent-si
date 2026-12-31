"""End-to-end provider tests in a fresh Hermes home: brill-brain creation, verifiable silence,
standing safety rules, quote/attribution gating, five-harness session archive, physical forgetting,
Example Co demo, and legacy 0.2.0 auto-migration."""
from __future__ import annotations

import json
import sqlite3

import pytest


@pytest.fixture
def provider(plugin, plugin_module, home, tmp_path, monkeypatch):
    history = plugin_module("history")
    empty = tmp_path / "empty"
    empty.mkdir()

    def roots(hermes_home, **_):
        return history.roots_for(
            hermes_home,
            claude=empty / "claude",
            codex=empty / "codex",
            grok=empty / "grok",
            antigravity=empty / "antigravity",
        )

    monkeypatch.setattr(plugin, "roots_for", roots)
    plugin.settings.save(home, {"principal": "Alex Example"})
    prov = plugin.AgentSiMemoryProvider()
    assert prov.is_available(), prov.unavailable_reason()
    prov.initialize("sess-1", hermes_home=str(home), platform="cli", agent_context="primary")
    yield prov
    prov.shutdown()


def call(prov, tool, **args):
    return json.loads(prov.handle_tool_call(tool, args))


def test_brain_is_created_with_owner_and_overview(provider, home):
    brain = provider._brain
    assert brain.exists and brain.dir == home / "agent-si" / "brain"
    assert brain.principal().person_id == "per-alex-example"
    assert (brain.dir / "OVERVIEW.md").is_file()
    writable, why = brain.writable()
    assert writable, why
    block = provider.system_prompt_block()
    assert block.startswith("# agent-si brain") and "Rules for this memory" in block and "brain_remember" in block
    assert [t["name"] for t in provider.get_tool_schemas()] == [
        "brain_search",
        "brain_get",
        "brain_remember",
        "brain_preview",
        "brain_forget",
    ]


def test_prefetch_verifiable_silence_and_standing_safety_rules(provider):
    assert provider.prefetch("ok") == "" and provider.recall_status() is None
    assert provider.prefetch("what is the launch date for the widget") == ""

    # Store a verified note and a standing safety rule
    provider.on_turn_start(1, "Our Atlas production region is ap-southeast-2 in Sydney.")
    kept = call(
        provider,
        "brain_remember",
        fact="Atlas production region is ap-southeast-2.",
        quote="Atlas production region is ap-southeast-2 in Sydney",
        key="atlas.prod_region",
        value="ap-southeast-2",
    )
    assert kept["status"] == "remembered", kept

    provider.on_turn_start(2, "Important rule: never upload customer payroll spreadsheets to public links.")
    rule = call(
        provider,
        "brain_remember",
        fact="Never upload customer payroll spreadsheets to public links.",
        quote="never upload customer payroll spreadsheets to public links",
        title="No public payroll uploads",
        standing=True,
        triggers=["payroll", "spreadsheet", "upload"],
    )
    assert rule["status"] == "remembered" and rule["standing"] is True, rule

    # Unrelated coding/general prompts stay completely silent (0 tokens!)
    assert provider.prefetch("Write a Python regex to parse ISO timestamps") == ""
    assert provider.prefetch("Explain how DNS caching works in Linux") == ""
    assert provider.recall_status() is None

    # Standing safety rule auto-fires with [STANDING] marker and intact prohibition
    safety = provider.prefetch("Can I upload the payroll spreadsheet to a shared link?")
    assert "[STANDING]" in safety and "Never upload customer payroll spreadsheets" in safety

    # Anchored question recalls the verified fact
    region = provider.prefetch("What is the Atlas prod region?")
    assert "ap-southeast-2" in region


def test_remember_is_gated_then_searchable_and_forgettable(provider):
    provider.on_turn_start(1, "Quick update: we moved the widget launch to March, and Sam's team owns the rollout.")
    out = call(provider, "brain_remember", fact="The launch is in April.", quote="moved the widget launch to April")
    assert out["status"] == "refused" and "not in anything the user wrote" in out["error"]
    out = call(provider, "brain_remember", fact="The launch is in March.", quote="launch to March")
    assert out["status"] == "refused" and "consecutive words" in out["error"]

    out = call(
        provider,
        "brain_remember",
        fact="The widget launch is in March. Sam's team owns the rollout.",
        quote="moved the widget launch to March, and Sam's team owns the rollout",
        title="Widget launch moved to March",
    )
    assert out["status"] == "remembered", out
    record_id, source_id = out["record_id"], out["source_id"]

    row = call(provider, "brain_get", id=record_id)
    assert row["row"]["id"] == record_id and row["source"]["id"] == source_id
    assert row["source"]["author_person_id"] == "per-alex-example" and row["source"]["kind"] == "user_note"
    source = call(provider, "brain_get", id=source_id)
    assert "moved the widget launch to March" in json.dumps(source)

    found = call(provider, "brain_search", query="widget launch March")
    assert found["hits"][0]["id"] == record_id and found["hits"][0]["entity"] == "record"
    block = provider.prefetch("when is the widget launch?")
    assert record_id in block and provider.recall_status().count >= 1

    today = found["hits"][0]["date"]
    assert call(provider, "brain_search", query="widget launch March", since=today)["hits"]
    assert call(provider, "brain_search", query="widget launch March", until="2000-01-01")["hits"] == []

    # Idempotent replay
    again = call(
        provider,
        "brain_remember",
        fact="The widget launch is in March. Sam's team owns the rollout.",
        quote="moved the widget launch to March, and Sam's team owns the rollout",
        title="Widget launch moved to March",
    )
    assert again["status"] == "remembered" and again["record_id"] == record_id

    # Preview is side-effect free (writes zero rows to write_log)
    con = sqlite3.connect(provider._brain.dir / "brain.sqlite3")
    before_seq = con.execute("SELECT MAX(seq) FROM write_log").fetchone()[0]
    con.close()
    prev = call(provider, "brain_preview", query="when is the widget launch?", mode="auto_turn")
    assert prev["would_load"] is True and prev["lines"][0]["id"] == record_id
    con = sqlite3.connect(provider._brain.dir / "brain.sqlite3")
    after_seq = con.execute("SELECT MAX(seq) FROM write_log").fetchone()[0]
    con.close()
    assert after_seq == before_seq

    # Physical forget erases it from reads and raw SQLite bytes
    gone = call(provider, "brain_forget", target=record_id)
    assert gone["status"] == "forgotten" and gone["physical_scrub_complete"] is True
    assert "error" in call(provider, "brain_get", id=record_id)
    assert call(provider, "brain_search", query="widget launch March")["hits"] == []
    assert b"moved the widget launch to March" not in (provider._brain.dir / "brain.sqlite3").read_bytes()


def test_gate_refuses_words_put_in_the_owners_mouth(provider):
    provider.on_turn_start(1, "The vendor review is done and the backup restore test passed on Friday.")
    out = call(
        provider,
        "brain_remember",
        fact="Alex decided that the vendor review is finished and no further checks are needed.",
        quote="vendor review is done and the backup restore test passed",
    )
    assert out["status"] == "refused" and out["step"] == "record"
    assert "attributes words or a decision to Alex Example" in out["error"]
    neutral = call(
        provider,
        "brain_remember",
        fact="The vendor review is done. The backup restore test passed on Friday.",
        quote="vendor review is done and the backup restore test passed",
    )
    assert neutral["status"] == "remembered", neutral


def test_bad_ids_and_unknown_tools_answer_cleanly(provider):
    assert "error" in call(provider, "brain_get", id="nonsense")
    assert "error" in call(provider, "brain_search", query="")
    assert "no tool" in json.loads(provider.handle_tool_call("brain_nonexistent", {}))["error"]
    missing = call(provider, "brain_get", id="rec-not-here")
    assert "error" in missing or missing.get("code")


def session_ids(answer: dict) -> list[str]:
    return [session["id"].partition("#")[0] for session in answer.get("sessions", [])]


@pytest.mark.parametrize("current_schema", [False, True])
def test_history_records_both_hermes_schemas(provider, home, make_state_db, current_schema):
    make_state_db(
        home / "state.db",
        current_schema=current_schema,
        sessions=[
            {
                "id": "old-1",
                "surface": "cli",
                "title": "Rollout planning",
                "messages": [
                    ("user", "Let's plan the kestrel rollout for the Brisbane office"),
                    ("assistant", "The kestrel rollout plan has three steps."),
                ],
            },
            {
                "id": "cron-1",
                "surface": "cron",
                "title": "nightly",
                "messages": [("user", "kestrel cron noise"), ("assistant", "done")],
            },
            {
                "id": "sess-1",
                "surface": "cli",
                "title": "live",
                "messages": [("user", "kestrel live chat in this very session"), ("assistant", "ok")],
            },
        ],
    )
    result = provider._history.refresh()
    assert result.sessions.get("hermes") == 2
    assert provider._history.db == provider._brain.dir / "sessions.sqlite3" and provider._history.db.is_file()
    found = call(provider, "brain_search", query="kestrel rollout", side="history")
    assert session_ids(found) == ["hermes:old-1"] and found["hits"] == []
    page = call(provider, "brain_get", id=found["sessions"][0]["id"])
    assert page["entity"] == "session" and page["row"]["messages"] == 2
    assert "Let's plan the kestrel rollout" in page["row"]["content"]
    both = call(provider, "brain_search", query="kestrel rollout")
    assert session_ids(both) == ["hermes:old-1"]
    block = provider.prefetch("how did the kestrel rollout go?")
    assert "hermes:old-1" in block


def test_a_search_sees_a_session_written_since_the_last_refresh(provider, home, make_state_db):
    make_state_db(
        home / "state.db",
        current_schema=True,
        sessions=[
            {
                "id": "fresh-1",
                "title": "Petrel",
                "messages": [("user", "the petrel invoice is due on Friday"), ("assistant", "Friday, noted.")],
            }
        ],
    )
    provider.shutdown()
    assert session_ids(call(provider, "brain_search", query="petrel invoice")) == ["hermes:fresh-1"]


def test_search_ranks_by_any_word_and_recall_keeps_every_word_strictly(provider, home, make_state_db):
    make_state_db(
        home / "state.db",
        current_schema=True,
        sessions=[
            {
                "id": "long-note",
                "title": "Handover",
                "messages": [
                    ("user", "Handover note: osprey ledger migration status, plus the rota and the lunch order"),
                    ("assistant", "Noted."),
                ],
            },
            {
                "id": "short-answer",
                "title": "Ledger",
                "messages": [("user", "The osprey ledger moved to the shared drive."), ("assistant", "Good.")],
            },
        ],
    )
    provider._history.refresh()
    found = session_ids(call(provider, "brain_search", query="osprey ledger migration", side="history"))
    assert set(found) == {"hermes:long-note", "hermes:short-answer"} and found[0] == "hermes:long-note"
    block = provider.prefetch("osprey ledger migration status")
    assert "hermes:long-note" in block and "hermes:short-answer" not in block


def test_search_by_date_and_the_period_listing(provider, home, make_state_db):
    from datetime import datetime, timezone

    make_state_db(
        home / "state.db",
        current_schema=True,
        sessions=[
            {
                "id": "march-10",
                "title": "Budget",
                "started": datetime(2026, 3, 10, 12, 0, tzinfo=timezone.utc).timestamp(),
                "messages": [("user", "heron budget agreed at forty"), ("assistant", "Forty it is.")],
            },
            {
                "id": "march-12",
                "title": "Budget again",
                "started": datetime(2026, 3, 12, 12, 0, tzinfo=timezone.utc).timestamp(),
                "messages": [
                    ("user", "good morning"),
                    ("assistant", "Morning."),
                    ("user", "heron budget raised to fifty"),
                    ("assistant", "Fifty it is."),
                ],
            },
        ],
    )
    # Force UTC zone on history for deterministic clock assertions
    provider._history.zone = "UTC"
    provider._history.refresh()

    def ids(**args):
        return session_ids(call(provider, "brain_search", side="history", **args))

    assert sorted(ids(query="heron budget")) == ["hermes:march-10", "hermes:march-12"]
    assert ids(query="heron budget", since="2026-03-11") == ["hermes:march-12"]
    assert ids(query="heron budget", until="2026-03-10") == ["hermes:march-10"]
    assert ids(query="heron budget", since="2026-03-13") == []

    listed = call(
        provider,
        "brain_search",
        query="what did we talk about",
        side="history",
        since="2026-03-12",
        until="2026-03-12",
    )
    assert session_ids(listed) == ["hermes:march-12"] and "newest first" in listed["warnings"][-1]
    assert ids(since="2026-03-10", until="2026-03-12") == ["hermes:march-12", "hermes:march-10"]
    assert "error" in call(provider, "brain_search", query="heron", since="March")
    assert "error" in call(provider, "brain_search")

    hit = call(provider, "brain_search", query="heron budget raised", side="history", since="2026-03-12")["sessions"][0]
    assert hit["id"] == "hermes:march-12#3" and hit["excerpts"][0]["at"] == "2026-03-12 12:02"
    page = call(provider, "brain_get", id=hit["id"])
    assert "[3] user 2026-03-12 12:02\nheron budget raised to fifty" in page["row"]["content"]
    assert "[4] assistant 2026-03-12 12:03\nFifty it is." in page["row"]["content"]
    assert page["row"]["messages"] == 4 and page["pages"]["content"]["next_offset"] is None
    assert page["row"]["started_at"] == "2026-03-12 12:00" and page["id"] == "hermes:march-12"
    assert "no message 9" in call(provider, "brain_get", id="hermes:march-12#9")["error"]
    assert "error" in call(provider, "brain_get", id="hermes:not-here")


def test_sessions_beside_brain_hits_are_a_few_short_leads(provider, home, make_state_db, plugin_module):
    provider.on_turn_start(1, "For the record, the gannet contract renewal is due on the first of June.")
    kept = call(
        provider,
        "brain_remember",
        fact="The gannet contract renewal is due on 1 June.",
        quote="the gannet contract renewal is due on the first of June",
        title="Gannet contract renewal",
    )
    assert kept["status"] == "remembered", kept
    make_state_db(
        home / "state.db",
        current_schema=True,
        sessions=[
            {
                "id": f"gannet-{n}",
                "title": f"Gannet {n}",
                "messages": [
                    ("user", f"gannet contract, point {n}: " + "and more about the renewal terms " * 12),
                    ("assistant", f"Understood, point {n} of the renewal terms."),
                ],
            }
            for n in range(5)
        ],
    )
    provider._history.refresh()
    history = plugin_module("history")
    both = call(provider, "brain_search", query="gannet contract renewal")
    assert both["hits"] and both["hits"][0]["id"] == kept["record_id"]
    assert len(both["sessions"]) == history.SESSIONS_BESIDE
    assert all(
        len(s["excerpts"]) == 1 and len(s["excerpts"][0]["text"]) <= history.LEAD_CHARS + 4
        for s in both["sessions"]
    )
    assert call(provider, "brain_search", query="gannet contract renewal", side="truth").get("sessions") is None
    alone = call(provider, "brain_search", query="understood point")
    assert alone["hits"] == [] and len(alone["sessions"]) == history.SESSIONS_ALONE
    assert max(len(s["excerpts"]) for s in alone["sessions"]) >= 1


def test_a_forgotten_session_leaves_the_record_and_stays_out(provider, home, make_state_db):
    make_state_db(
        home / "state.db",
        current_schema=True,
        sessions=[
            {"id": "keep-1", "title": "Keep", "messages": [("user", "the dunlin survey starts on Monday"), ("assistant", "ok")]},
            {"id": "drop-1", "title": "Drop", "messages": [("user", "the dunlin secret note is private"), ("assistant", "ok")]},
        ],
    )
    provider._history.refresh()
    assert sorted(session_ids(call(provider, "brain_search", query="dunlin", side="history"))) == [
        "hermes:drop-1",
        "hermes:keep-1",
    ]
    gone = call(provider, "brain_forget", target="hermes:drop-1#1")
    assert gone["status"] == "forgotten" and gone["session"] == "hermes:drop-1" and gone["messages_removed"] == 2
    assert gone["physical_scrub_complete"] is True
    provider._history.refresh()
    assert session_ids(call(provider, "brain_search", query="dunlin", side="history")) == ["hermes:keep-1"]
    assert "error" in call(provider, "brain_get", id="hermes:drop-1")
    assert "error" in provider._history.forget("rec-not-a-session")


def test_antigravity_sessions_and_brill_brain_vendored(plugin, plugin_module, plugin_dir, home, tmp_path, monkeypatch):
    assert (plugin_dir / "vendor" / "brill_brain" / "gate.py").is_file()
    assert not (plugin_dir / "vendor" / "brain").exists()
    assert not (home / "agent-si" / "sessions.db").exists()

    history = plugin_module("history")
    empty = tmp_path / "empty"
    empty.mkdir()
    agy = tmp_path / "agy"
    logs = agy / "conv-alpha" / ".system_generated" / "logs"
    logs.mkdir(parents=True)
    (logs / "transcript_full.jsonl").write_text(
        json.dumps({"step_index": 1, "type": "USER_INPUT", "created_at": "2026-11-10T09:00:00Z", "content": "<USER_REQUEST>Let us review the albatross deployment runbook</USER_REQUEST>"})
        + "\n"
        + json.dumps({"step_index": 2, "type": "PLANNER_RESPONSE", "created_at": "2026-11-10T09:01:00Z", "content": "The albatross deployment runbook uses blue-green cutover."})
        + "\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(
        plugin,
        "roots_for",
        lambda hermes_home, **_: history.roots_for(
            hermes_home, claude=empty / "c", codex=empty / "x", grok=empty / "g", antigravity=agy
        ),
    )
    plugin.settings.save(home, {"principal": "Alex Example"})
    prov = plugin.AgentSiMemoryProvider()
    prov.initialize("sess-a", hermes_home=str(home), platform="cli", agent_context="primary")
    try:
        prov._history.refresh()
        found = call(prov, "brain_search", query="albatross deployment", side="history")
        assert session_ids(found) == ["antigravity:conv-alpha"]
        page = call(prov, "brain_get", id=found["sessions"][0]["id"])
        assert page["row"]["tool"] == "antigravity" and "blue-green cutover" in page["row"]["content"]
    finally:
        prov.shutdown()


def test_hermes_sessions_come_from_the_home_the_provider_was_started_for(plugin_module, tmp_path, monkeypatch):
    history = plugin_module("history")
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "another-home"))
    roots = history.roots_for(tmp_path / "this-home")
    assert roots.hermes_db == tmp_path / "this-home" / "state.db"


def test_recording_off_in_the_settings_leaves_sessions_out(plugin, plugin_module, home, tmp_path, monkeypatch, make_state_db):
    history = plugin_module("history")
    empty = tmp_path / "empty"
    empty.mkdir()
    monkeypatch.setattr(
        plugin,
        "roots_for",
        lambda hermes_home, **_: history.roots_for(
            hermes_home,
            claude=empty / "claude",
            codex=empty / "codex",
            grok=empty / "grok",
            antigravity=empty / "antigravity",
        ),
    )
    plugin.settings.save(home, {"principal": "Alex Example", "index_sessions": "no"})
    make_state_db(
        home / "state.db",
        current_schema=True,
        sessions=[{"id": "quiet-1", "title": "Quiet", "messages": [("user", "the curlew plan is private"), ("assistant", "ok")]}],
    )
    prov = plugin.AgentSiMemoryProvider()
    prov.initialize("sess-1", hermes_home=str(home), platform="cli", agent_context="primary")
    try:
        assert "not recorded" in call(prov, "brain_search", query="curlew plan", side="history")["error"]
        assert call(prov, "brain_search", query="curlew plan").get("sessions") is None
        assert "not recorded" in call(prov, "brain_get", id="hermes:quiet-1")["error"]
        assert not (prov._brain.dir / "sessions.sqlite3").exists()
    finally:
        prov.shutdown()


def test_demo_brain_has_disputed_fact_and_standing_rule(plugin_module, tmp_path):
    brainside = plugin_module("brainside")
    brain, receipts = brainside.build_demo(tmp_path)
    assert all(r.get("status") == "applied" for r in receipts), receipts
    fact = brain.get("vendor.compliance.instance")
    text = json.dumps(fact)
    assert "disputed" in text and "eu" in text and "us" in text, text[:600]
    assert "Disputed vendor.compliance.instance" in brain.brief()
    writable, why = brain.writable()
    assert writable, why
    hits = brain.search("Robin renewal quote")
    assert hits["hits"], "Robin's renewal quote should be searchable"
    # Standing safety rule auto-fires in auto_turn
    safety = brain.recall("Can I email the customer billing spreadsheet?", mode="auto_turn")
    assert not safety["abstained"] and "Never email customer billing spreadsheets" in safety["injected_text"]
    # Unrelated coding prompt stays silent
    silent = brain.recall("Write a Python function to reverse a list", mode="auto_turn")
    assert silent["abstained"] is True and silent["tokens_injected"] == 0


def test_legacy_v02_migration_backs_up_and_preserves_notes_and_disputes(plugin, plugin_module, home, tmp_path, monkeypatch):
    history = plugin_module("history")
    empty = tmp_path / "empty"
    empty.mkdir()
    monkeypatch.setattr(
        plugin,
        "roots_for",
        lambda hermes_home, **_: history.roots_for(
            hermes_home, claude=empty / "c", codex=empty / "x", grok=empty / "g", antigravity=empty / "a"
        ),
    )

    def _seed_legacy(folder):
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "brain.toml").write_text(
            '[instance]\nname = "brain"\ntimezone = "UTC"\n[principal]\ndisplay_name = "Alex Example"\n[sessions]\nrecord = false\n',
            encoding="utf-8",
        )
        con = sqlite3.connect(folder / "brain.sqlite3")
        con.executescript(
            """
            CREATE TABLE sources (id TEXT PRIMARY KEY, kind TEXT, title TEXT, content TEXT);
            CREATE TABLE records (id TEXT PRIMARY KEY, kind TEXT, status TEXT, project_id TEXT, title TEXT, summary TEXT, body TEXT, source_id TEXT, updated_at TEXT);
            CREATE TABLE claims (id TEXT PRIMARY KEY, key TEXT, value_raw TEXT, status TEXT, as_of TEXT, quote TEXT, source_id TEXT);
            INSERT INTO sources VALUES ('src-1', 'user_note', 'chat', 'Our standby cluster is located in Tokyo.');
            INSERT INTO records VALUES ('rec-legacy-1', 'note', 'active', 'general', 'Standby cluster', 'Standby in Tokyo', 'Our standby cluster is located in Tokyo.', 'src-1', '2026-10-01');
            INSERT INTO records VALUES ('rec legacy with spaces', 'note', 'active', 'general', 'Spaced note', 'Spaced note summary', 'The failover playbook lives in runbooks/failover.md.', 'src-1', '2026-10-02');
            INSERT INTO claims VALUES ('clm-1', 'vendor.region', 'eu', 'active', '2026-10-01', 'eu region', 'src-1');
            INSERT INTO claims VALUES ('clm-2', 'vendor.region', 'us', 'active', '2026-10-02', 'us region', 'src-1');
            """
        )
        con.commit()
        con.close()

    # 1) Plugin-managed default brain auto-migrates with .v02.bak backups
    managed = home / "agent-si" / "brain"
    _seed_legacy(managed)
    prov = plugin.AgentSiMemoryProvider()
    prov.initialize("sess-mig", hermes_home=str(home), platform="cli", agent_context="primary")
    try:
        assert not prov._brain.is_legacy_v02()
        assert (managed / "brain.sqlite3.v02.bak").is_file()
        assert (managed / "brain.toml.v02.bak").is_file()
        rec = call(prov, "brain_get", id="rec-legacy-1")
        assert "Tokyo" in rec["row"]["body"]
        # Legacy note with spaces in its ID is sanitised and preserved (never silently dropped)
        spaced = call(prov, "brain_search", query="failover playbook", side="truth")
        assert spaced["hits"] and "failover" in json.dumps(spaced["hits"]).lower()
        assert "Tokyo" in (managed / "OVERVIEW.md").read_text(encoding="utf-8")
        fact = call(prov, "brain_get", id="vendor.region")
        assert fact["facts"][0]["status"] == "disputed"
        assert {v["value"] for v in fact["facts"][0]["claims"]["values"]} == {"eu", "us"}
    finally:
        prov.shutdown()

    # 2) External brain_dir pointing at a legacy 0.2.0 DB is NEVER mutated automatically
    ext = tmp_path / "external-legacy"
    _seed_legacy(ext)
    before_bytes = (ext / "brain.sqlite3").read_bytes()
    plugin.settings.save(home, {"brain_dir": str(ext)})
    prov2 = plugin.AgentSiMemoryProvider()
    prov2.initialize("sess-ext", hermes_home=str(home), platform="cli", agent_context="primary")
    try:
        assert "legacy 0.2.0" in prov2._setup_error
        assert (ext / "brain.sqlite3").read_bytes() == before_bytes
        assert not (ext / "brain.sqlite3.v02.bak").exists()
    finally:
        prov2.shutdown()
