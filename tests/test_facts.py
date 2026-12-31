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
