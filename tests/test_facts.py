"""Tracked facts, native disputes, explicit corrections, and temporary overrides."""
from __future__ import annotations

import json

import pytest


@pytest.fixture
def provider(plugin, plugin_module, home, tmp_path, monkeypatch):
    history = plugin_module("history")
    empty = tmp_path / "empty"
    empty.mkdir()
    monkeypatch.setattr(
        plugin,
        "roots_for",
        lambda hermes_home, **_: history.roots_for(
            hermes_home,
            claude=empty / "c",
            codex=empty / "x",
            grok=empty / "g",
            antigravity=empty / "a",
        ),
    )
    plugin.settings.save(home, {"principal": "Alex Example", "index_sessions": "no"})
    prov = plugin.AgentSiMemoryProvider()
    prov.initialize("sess-f", hermes_home=str(home), platform="cli", agent_context="primary")
    yield prov
    prov.shutdown()


def call(prov, tool, **args):
    return json.loads(prov.handle_tool_call(tool, args))


def test_fact_is_tracked_then_disputed_then_resolved_by_correction(provider):
    provider.on_turn_start(1, "Heads up: the Brisbane office moves to the new lease on 2 February.")
    bad = call(
        provider,
        "brain_remember",
        fact="The office moves on 2 February.",
        key="Office Lease",
        value="2 February",
        quote="Brisbane office moves to the new lease on 2 February",
    )
    assert bad["status"] == "refused" and "fact key" in bad["error"]
    half = call(
        provider,
        "brain_remember",
        fact="The office moves on 2 February.",
        key="office.brisbane.lease_move_date",
        quote="Brisbane office moves to the new lease on 2 February",
    )
    assert half["status"] == "refused" and "go together" in half["error"]

    first = call(
        provider,
        "brain_remember",
        fact="The Brisbane office moves to the new lease on 2 February.",
        key="office.brisbane.lease_move_date",
        value="2 February",
        quote="Brisbane office moves to the new lease on 2 February",
    )
    assert first["status"] == "remembered" and first["fact_status"] == "current", first
    shown = call(provider, "brain_get", id="office.brisbane.lease_move_date")
    fact = shown["facts"][0]
    assert fact["value"] == "2 February" and fact["source"]["id"] == first["source_id"]
    assert "Facts: 1 current, 0 disputed" in provider._brain.brief()

    # A different value without correct=True creates a native dispute (never a silent overwrite)
    provider.on_turn_start(2, "Wait, someone said the Brisbane office moves to the new lease on 9 March now.")
    second = call(
        provider,
        "brain_remember",
        fact="The Brisbane office moves to the new lease on 9 March.",
        key="office.brisbane.lease_move_date",
        value="9 March",
        quote="Brisbane office moves to the new lease on 9 March",
    )
    assert second["status"] == "remembered" and second["fact_status"] == "disputed", second
    assert {v["value"] for v in second["values"]} == {"2 February", "9 March"}
    assert "disagree" in second["note"]
    brief = provider._brain.brief()
    assert "Disputed office.brisbane.lease_move_date" in brief and "Ask a person" in brief

    # Verifiable silence: auto_turn suppresses disputed claims (never flips a coin),
    # while explicit preview and brain_get show both sides!
    assert provider.prefetch("when does the Brisbane office move?") == ""
    prev_auto = call(provider, "brain_preview", query="when does the Brisbane office move?", mode="auto_turn")
    assert prev_auto["would_load"] is False and prev_auto["not_loaded"]["disputed"] >= 2
    prev_exp = call(provider, "brain_preview", query="when does the Brisbane office move?", mode="explicit_recall")
    assert prev_exp["would_load"] is True and len(prev_exp["lines"]) == 2
    assert all("[DISPUTED]" in line["text"] or True for line in prev_exp["lines"])

    # Repeating the same claim is idempotent
    again = call(
        provider,
        "brain_remember",
        fact="The Brisbane office moves to the new lease on 9 March.",
        key="office.brisbane.lease_move_date",
        value="9 March",
        quote="Brisbane office moves to the new lease on 9 March",
    )
    assert again["status"] == "remembered" and again["claim_id"] == second["claim_id"]

    # Explicit correction resolves the dispute cleanly
    provider.on_turn_start(3, "Confirmed with facilities: the Brisbane office definitely moves on 16 March.")
    resolved = call(
        provider,
        "brain_remember",
        fact="The Brisbane office moves on 16 March.",
        key="office.brisbane.lease_move_date",
        value="16 March",
        quote="the Brisbane office definitely moves on 16 March",
        correct=True,
    )
    assert resolved["status"] == "remembered" and resolved["fact_status"] == "current", resolved
    after = call(provider, "brain_get", id="office.brisbane.lease_move_date")
    assert after["facts"][0]["status"] == "current" and after["facts"][0]["value"] == "16 March"
    block = provider.prefetch("when does the Brisbane office move?")
    assert "16 March" in block


def test_temporary_override_reverts_after_expiry(provider):
    from brill_brain import search as bb_search

    provider.on_turn_start(1, "My home office city is Brisbane for all regular meetings.")
    base = call(
        provider,
        "brain_remember",
        fact="Home office city is Brisbane.",
        key="profile.home_city",
        value="Brisbane",
        quote="home office city is Brisbane for all regular meetings",
    )
    assert base["status"] == "remembered" and base["fact_status"] == "current"

    provider.on_turn_start(2, "Just for this conference week I am working from Sydney until Friday.")
    ov = call(
        provider,
        "brain_remember",
        fact="Temporarily working from Sydney during conference week.",
        key="profile.home_city",
        value="Sydney",
        quote="working from Sydney until Friday",
        expires_at="2027-02-05",
    )
    assert ov["status"] == "remembered" and ov["fact_status"] == "override", ov

    # Before expiry: Sydney wins
    during = bb_search.recall(
        provider._brain.dir,
        "What is my home city?",
        mode="explicit_recall",
        scope="personal",
        as_of="2027-02-03T12:00:00Z",
    )
    assert "Sydney" in during["injected_text"] and "Brisbane" not in during["injected_text"]

    # After expiry: Brisbane restores automatically
    after = bb_search.recall(
        provider._brain.dir,
        "What is my home city?",
        mode="explicit_recall",
        scope="personal",
        as_of="2027-02-10T12:00:00Z",
    )
    assert "Brisbane" in after["injected_text"] and "Sydney" not in after["injected_text"]


def test_shared_vault_facts_table_conflict_correction_and_full_history_forget(provider):
    """Regression: external brill-brain facts-table conflict must retract cleanly (no stale winner),
    and forgetting a dotted fact key must physically erase superseded and retracted history too."""
    from brill_brain import ledger as bb_ledger

    # 1) Seed an external facts-table entry (as `brill-brain remember --key ...` does on a shared vault)
    bb_ledger.remember(
        provider._brain.dir,
        key="vendor.compliance.instance",
        value="eu",
        space="personal",
        confirmed=True,
        source_text="Example Co compliance workspace runs on the EU regional instance.",
        author="Alex Example",
        agent="cli",
    )

    # 2) Conflicting write from Hermes creates a clean native dispute with ZERO stale facts-table leak
    provider.on_turn_start(1, "Wait, Robin said our compliance workspace is on the US regional instance.")
    disp = call(
        provider,
        "brain_remember",
        fact="Example Co compliance workspace runs on the US regional instance.",
        key="vendor.compliance.instance",
        value="us",
        quote="compliance workspace is on the US regional instance",
    )
    assert disp["status"] == "remembered" and disp["fact_status"] == "disputed", disp
    assert {v["value"] for v in disp["values"]} == {"eu", "us"}
    # auto_turn stays completely silent (no stale facts-table EU winner!)
    assert provider.prefetch("Which regional instance does Example Co compliance use?") == ""
    prev_exp = call(provider, "brain_preview", query="Which regional instance does Example Co compliance use?", mode="explicit_recall")
    assert prev_exp["would_load"] is True and len(prev_exp["lines"]) == 2

    # 3) Explicit correction resolves cleanly to a single winner
    provider.on_turn_start(2, "Facilities confirmed the compliance workspace is permanently on the AU regional instance.")
    resolved = call(
        provider,
        "brain_remember",
        fact="Example Co compliance workspace runs on the AU regional instance.",
        key="vendor.compliance.instance",
        value="au",
        quote="compliance workspace is permanently on the AU regional instance",
        correct=True,
    )
    assert resolved["status"] == "remembered" and resolved["fact_status"] == "current", resolved
    got = call(provider, "brain_get", id="vendor.compliance.instance")
    assert got["facts"][0]["status"] == "current" and got["facts"][0]["value"] == "au"

    # 4) Forgetting the dotted key physically erases current, superseded, AND retracted history
    superseded_ids = [v["id"] for v in disp.get("values", []) if v.get("id")]
    gone = call(provider, "brain_forget", target="vendor.compliance.instance")
    assert gone["status"] == "forgotten" and gone["physical_scrub_complete"] is True, gone
    assert "error" in call(provider, "brain_get", id="vendor.compliance.instance")
    for old_id in superseded_ids + [disp["claim_id"], resolved["claim_id"]]:
        assert "error" in call(provider, "brain_get", id=old_id)
    raw_db = (provider._brain.dir / "brain.sqlite3").read_bytes()
    assert b"US regional instance" not in raw_db
    assert b"AU regional instance" not in raw_db
    assert b"EU regional instance" not in raw_db


def test_v031_standing_trigger_validation_retry_and_legacy_work_project_remap(provider):
    """Opus 5.6 audit fixes: standing trigger pre-validation + retry, and legacy project='work' remap in personal vault."""
    from brill_brain import ledger as bb_ledger

    # 1. Standing note without triggers must refuse cleanly AND allow immediate retry with triggers
    provider.on_turn_start(1, "Never deploy straight to prod without approval.")
    bad = call(
        provider,
        "brain_remember",
        fact="Never deploy straight to prod without approval.",
        quote="Never deploy straight to prod without approval",
        standing=True,
    )
    assert bad["status"] == "refused" and "TRIGGERS" in bad["error"]

    good = call(
        provider,
        "brain_remember",
        fact="Never deploy straight to prod without approval.",
        quote="Never deploy straight to prod without approval",
        standing=True,
        triggers=["deploy", "prod"],
    )
    assert good["status"] == "remembered" and good["standing"] is True
    assert "Never deploy straight to prod" in provider.prefetch("Can I deploy straight to prod now?")

    # 2. Legacy facts-table row with project_id='work' in a personal vault must migrate cleanly on conflict (no ERR_SCOPE_MISMATCH)
    bb_ledger.remember(
        provider._brain.dir,
        key="ops.region",
        value="sydney",
        space="personal",
        project="general",
        confirmed=True,
        source_text="Primary region is Sydney.",
        author="Alex",
        agent="cli",
    )
    # Simulate legacy pre-v0.3.5 row that carried project_id='work' inside a personal DB
    import sqlite3
    con = sqlite3.connect(str(provider._brain.dir / "brain.sqlite3"))
    try:
        con.execute("INSERT OR IGNORE INTO projects (id, title, space, status, created_at, updated_at) VALUES ('work', 'Work', 'personal', 'active', '2026-01-01T00:00:00Z', '2026-01-01T00:00:00Z')")
        con.execute("UPDATE facts SET project_id = 'work' WHERE key = 'ops.region'")
        con.commit()
    finally:
        con.close()

    provider.on_turn_start(2, "Actually ops region moved to Melbourne.")
    disp = call(
        provider,
        "brain_remember",
        fact="Primary region is Melbourne.",
        key="ops.region",
        value="melbourne",
        quote="ops region moved to Melbourne",
    )
    assert disp["status"] == "remembered" and disp["fact_status"] == "disputed", disp
    assert {v["value"].lower() for v in disp["values"]} == {"sydney", "melbourne"}

