"""The pure parts: rank fusion, standing priority, quote rules, and attribution checks."""
from __future__ import annotations

from datetime import date


def _session(session_id: str, title: str, text: str, n: int = 4) -> dict:
    return {
        "id": f"hermes:{session_id}#{n}",
        "title": title,
        "date": "2026-10-02",
        "excerpts": [{"n": n, "role": "user", "text": text, "at": "2026-10-02 09:15"}],
    }


def test_rrf_prefers_an_item_both_sides_rank(plugin_module):
    fuse = plugin_module("fuse")
    order = [key for key, _ in fuse.rrf([["a", "b", "c"], ["c", "d"]])]
    assert order[0] == "c"
    assert order[1] == "a"


def test_merge_labels_sides_prioritises_standing_and_keeps_limit(plugin_module):
    fuse = plugin_module("fuse")
    truth = [
        {"entity": "record", "id": "rec-a", "title": "A", "snippet": "x [y] z", "date": "2026-10-01"},
        {"entity": "record", "id": "rec-safe", "title": "Rule", "text": "Never email secrets.", "is_standing": True},
    ]
    history = [_session("s1", "Session one", "we moved the launch to March")]
    items = fuse.merge(truth, history, limit=5)
    assert items[0]["id"] == "rec-safe" and items[0]["is_standing"] is True
    assert {item["side"] for item in items} == {"truth", "history"}
    truth_item = next(item for item in items if item["id"] == "rec-a")
    assert truth_item["snippet"] == "x y z"
    history_item = next(item for item in items if item["side"] == "history")
    assert history_item["id"] == "hermes:s1#4" and history_item["excerpt"].startswith("we moved")
    assert len(fuse.merge(truth * 3, history, limit=1)) == 1
    assert len(fuse.merge([], history + [_session("s1", "Session one", "another line", n=9)], limit=5)) == 1


def test_recall_block_stays_in_budget_and_names_both_sides(plugin_module):
    fuse = plugin_module("fuse")
    truth = [
        {"entity": "record", "id": f"rec-{n}", "title": "T" * 60, "snippet": "s" * 180, "date": "2026-10-01"}
        for n in range(10)
    ]
    block = fuse.recall_block(fuse.merge(truth, [], limit=10), budget=700)
    assert block.startswith("[agent-si brain]")
    assert len(block) <= 700
    assert "from the brain" in block and "past sessions" in block
    assert fuse.recall_block([]) == ""


def test_quote_attribution_and_expiry_rules(plugin_module):
    rem = plugin_module("remember")
    assert rem.quote_problem("too short") is not None
    assert rem.quote_problem("five words are enough here") is None
    messages = ["Hello there.", "We moved the launch to March, and  Sam’s team owns the rollout."]
    assert rem.find_quote("moved the launch to March, and Sam's team", messages) == messages[1]
    assert rem.find_quote("MOVED THE LAUNCH TO MARCH", messages) == messages[1]
    assert rem.find_quote("moved the launch to April", messages) is None

    assert rem.attribution_problem(
        "Alex decided the rollout is finished.",
        "the rollout is finished and ready for shipping",
        "Alex Example",
    ) is not None
    # Regression checks: 6-word window, possessives, passive voice, and fake curly-quoted attribution
    for bad_fact in [
        "Alex really very clearly decided the review is finished.",
        "Alex's decided the review is finished.",
        "Alex's decision was that the review is finished.",
        "It was decided by Alex that the review is finished.",
        "“Alex decided” the review is finished.",
    ]:
        assert rem.attribution_problem(
            bad_fact,
            "vendor review is done and the backup restore test passed",
            "Alex Example",
        ) is not None, f"expected attribution refusal for: {bad_fact}"
    assert rem.attribution_problem(
        "The rollout is finished and ready for shipping.",
        "the rollout is finished and ready for shipping",
        "Alex Example",
    ) is None
    assert rem.attribution_problem(
        "Alex lives in Brisbane.",
        "I live in Brisbane all year round",
        "Alex Example",
    ) is None

    assert rem.expiry_problem("2027-03-01") is None
    assert rem.expiry_problem("2027-03-01T10:00:00Z") is None
    assert rem.expiry_problem("next Friday") is not None
    assert rem.normalize_expires_at("2027-03-01") == "2027-03-01T23:59:59Z"

    today = date(2026, 11, 5)
    assert rem.source_id("sess-1", "We moved the launch to March.").startswith("src-hermes-")
    assert rem.record_id("Launch is in March", today, "sess-1", "moved the launch to March").startswith(
        "rec-launch-is-in-march-20261105-"
    )
