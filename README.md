# agent-si (powered by brill-brain)

## Verifiable-silence, anti-hallucination memory for Hermes Agent

**Simple, fast, local, accurate. No helper LLM, no API key, no network, zero pip dependencies.**

- **Verifiable silence.** Most memory plugins inject noisy chunks on every turn. v0.3.0 vendors
  [brill-brain](https://github.com/joelbrilliant/brill-brain) (`v0.3.3`) with a two-stage retrieval gate:
  casual turns and coding utility tasks inject **0 tokens**, while verified facts and standing safety rules
  load automatically when relevant.
- **Anti-hallucination write gate.** Hermes keeps a memory from chat only when it can quote at least five
  consecutive words you actually typed, and refuses facts that put words or decisions in your mouth.
- **Disputes, corrections and temporary overrides.** Two conflicting values for a tracked fact become a
  native dispute (suppressed during automatic turns; both sides shown side-by-side on lookup so Hermes asks
  you instead of guessing). Explicit corrections update cleanly, and temporary overrides expire automatically
  back to the base value.
- **One search across five harnesses.** Your facts, notes, standing rules and past Hermes, Claude Code,
  Codex, Grok and Antigravity sessions on this machine in one call, with secret scrubbing and physical
  SQLite/FTS5 forgetting.
- **Local and deterministic.** Pure Python stdlib + SQLite WAL/FTS5. Sub-10 ms local lookups, human-readable
  `OVERVIEW.md` beside the vault, nothing leaves your machine.

## Install

```bash
hermes plugins install agent-si      # from the Hermes plugin catalog
hermes memory setup                  # pick agent-si, type your name
```

For the latest release directly from GitHub:

```bash
hermes plugins install joelbrilliant/hermes-agent-si
```

Start a new Hermes session. The vault is created on first run at `$HERMES_HOME/agent-si/brain` (or share an
existing `brill-brain` vault via `brain_dir`). Nothing is downloaded and nothing is installed into Hermes'
Python: `brill-brain` is vendored byte-for-byte in `vendor/brill_brain/` (see `vendor/VENDORED.md`).

Try the synthetic Example Co demo first:

```bash
hermes agent-si demo         # builds Example Co and selects it; --off switches back
```

## What happens each turn

- **Silent by default.** Before the model answers, the plugin runs `brill-brain`'s `auto_turn` gate. Utility
  prompts ("write a regex", "ok", "thanks") and unrelated questions return empty (`0` tokens). Standing safety
  rules auto-fire (`<= 100` tokens) when triggered, and verified facts or exact past sessions load only when
  all distinctive terms match.
- **Side-effect-free inspection.** Run `brain_preview` (or `hermes agent-si preview "<query>"`) at any time to
  see exactly what would load, why it matched, and why other rows stayed silent.
- **History kept fresh.** After each turn, a background thread syncs new dialogue from Hermes' `state.db` and
  local Claude Code, Codex, Grok and Antigravity transcripts into `sessions.sqlite3` beside the brain. Messages
  matching secret patterns are never recorded.

## Tools

| Tool | What it does |
|---|---|
| `brain_search(query, limit, side, since, until)` | Searches the brain (facts, standing rules, notes) and past sessions across five harnesses. Supports `side` (`all`, `truth`, `history`) and local `YYYY-MM-DD` date windows (`since`, `until`). |
| `brain_get(id, offset)` | Opens a brain record (`rec-…`), source (`src-…`), project, dotted fact key (showing all claims and whether sources disagree), or past session (`hermes:<id>#12` opens straight at message 12, paginated at 3,000 chars). |
| `brain_remember(fact, quote, key, value, title, kind, correct, standing, triggers, expires_at)` | Stores a verbatim-quoted memory. With `key` + `value` it tracks a fact (disputed on conflict unless `correct=true` or `expires_at` sets a temporary override). Without `key` + `value` it stores a sourced note, or a standing safety rule when `standing=true`. |
| `brain_preview(query, mode)` | Read-only debugger showing exactly what `auto_turn` or `explicit_recall` would load, plain-English match reasons, and `not_loaded` counts. Writes nothing. |
| `brain_forget(target)` | Durably erases a record id, dotted fact key, or past session id. Rebuilds FTS5, runs SQLite `VACUUM`, and records a replay-blocking tombstone so erased data stays gone. |

## Config

`hermes memory setup` writes `$HERMES_HOME/agent-si/config.json`, shared with the Hermes Desktop panel
(Capabilities, Tools, Memory).

| Key | Default | Meaning |
|---|---|---|
| `principal` | (none) | Your name. Enables the anti-hallucination attribution check. |
| `brain_dir` | `$HERMES_HOME/agent-si/brain` | Point at any existing `brill-brain` vault to share memory across Hermes, Codex, Claude Code, Cursor/Grok Build and Antigravity. |
| `index_sessions` | `yes` | Record past local agent sessions beside the brain. |

### CLI commands

- `hermes agent-si status`: vault location, counts, write status, and five-harness session totals.
- `hermes agent-si preview "<query>" [--mode auto_turn|explicit_recall]`: inspect what would load with zero writes.
- `hermes agent-si check`: SQLite integrity and `brill-brain` doctor check.
- `hermes agent-si forget <target>`: durably erase a record, fact key, or past session.
- `hermes agent-si demo [--off]`: build and toggle the synthetic Example Co demo brain.

## Upgrading from 0.2.0

If you already have a plugin-managed brain at `$HERMES_HOME/agent-si/brain` created by `0.2.0`, `0.3.0`
automatically backs up `brain.sqlite3.v02.bak`, `brain.toml.v02.bak`, and `sessions.sqlite3.v02.bak`, then
migrates your active notes and fact claims (including disputed facts) into `brill-brain` v2 on your first
session. External databases pointed at via `brain_dir` are never auto-mutated.

## What it reads and writes (disclosure)

- **Reads**, on this machine only: Hermes' `state.db` in the active Hermes home, plus local session files for
  Claude Code (`~/.claude/projects`), Codex (`~/.codex/sessions`), Grok (`~/.grok/sessions`), and Antigravity
  when they exist. Set `index_sessions` to `no` to disable session indexing.
- **Writes**, inside the active Hermes home only (unless `brain_dir` points elsewhere): `agent-si/brain/`
  (`brain.sqlite3`, `brain.toml`, `ROUTER.md`, `OVERVIEW.md`, `sessions.sqlite3`, owner-readable `0600`),
  `agent-si/demo/`, and `agent-si/config.json`.
- **No network calls, no helper LLM, no shell commands, no credentials.**

## Development

```bash
python -m pytest tests                               # requires Hermes source on sys.path ($HERMES_AGENT_SRC or ~/.hermes/hermes-agent)
python3 tools/vendor.py --brill-brain <checkout>     # re-vendor brill-brain at a new pin
```

Apache-2.0. Copyright 2026-2027 Joel Brilliant.
