"""CLI smoke tests for `hermes agent-si <status|preview|demo|check|forget>`."""
from __future__ import annotations

import argparse


def _run_cli(cli_mod, argv: list[str]) -> int:
    parser = argparse.ArgumentParser()
    cli_mod.register_cli(parser)
    args = parser.parse_args(argv)
    return int(cli_mod.main(args))


def test_cli_demo_status_preview_check_and_forget(plugin_module, home, capsys):
    cli = plugin_module("cli")
    assert _run_cli(cli, ["demo"]) == 0
    out = capsys.readouterr().out
    assert "Example Co demo brain built" in out

    assert _run_cli(cli, ["status"]) == 0
    out = capsys.readouterr().out
    assert "brill-brain engine" in out and "no problems" in out

    assert _run_cli(cli, ["check"]) == 0
    assert "no problems" in capsys.readouterr().out

    assert _run_cli(cli, ["preview", "Can I email the customer billing spreadsheet?"]) == 0
    out = capsys.readouterr().out
    assert "billing" in out.lower()

    assert _run_cli(cli, ["preview", "Which regional instance does Example Co use?", "--mode", "explicit_recall"]) == 0
    out = capsys.readouterr().out
    assert "vendor.compliance.instance" in out

    assert _run_cli(cli, ["forget", "vendor.compliance.instance"]) == 0
    out = capsys.readouterr().out
    assert "physical scrub complete" in out

    assert _run_cli(cli, ["demo", "--off"]) == 0
    assert "back to your own brain" in capsys.readouterr().out
