#!/usr/bin/env python3
"""Vendor the brill-brain engine this plugin runs on, byte for byte, from a pinned checkout.

    python3 tools/vendor.py --brill-brain PATH

PATH is a checkout of joelbrilliant/brill-brain at the tag to pin. The script copies the pure-stdlib
engine modules (zero optional ML dependencies), its schema and licence files, then writes
vendor/VENDORED.md with every file's SHA-256 so a reviewer can verify the copy against upstream.

Nothing is modified, and the plugin replaces nothing in these modules at run time.
"""
from __future__ import annotations

import argparse
import hashlib
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VENDOR = ROOT / "vendor"

ENGINE_FILES = (
    "__init__.py",
    "config.py",
    "connect.py",
    "doctor.py",
    "gate.py",
    "human_md.py",
    "ledger.py",
    "migrations.py",
    "preview.py",
    "reconcile.py",
    "schema.sql",
    "search.py",
    "store.py",
    "truth.py",
    "vaults.py",
    "wording.py",
    "sessions/__init__.py",
    "sessions/adapters.py",
    "sessions/store.py",
)


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def describe(repo: Path) -> tuple[str, str, str]:
    """(remote url, commit sha, exact tag if any) of a checkout, for the record."""
    def git(*args: str) -> str:
        done = subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True, check=False)
        return done.stdout.strip() if done.returncode == 0 else ""
    url = git("config", "--get", "remote.origin.url") or str(repo)
    commit = git("rev-parse", "HEAD") or "unknown"
    tag = git("describe", "--tags", "--exact-match")
    return url, commit, tag


def copy_file(src: Path, dest: Path, rows: list[tuple[str, str]]) -> None:
    if src.suffix in (".pyc", ".pyo"):
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, dest)
    rows.append((str(dest.relative_to(ROOT)), sha(dest)))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--brill-brain", required=True, type=Path)
    args = ap.parse_args()
    engine_src = args.brill_brain / "src" / "brill_brain"
    if not (engine_src / "gate.py").is_file() or not (engine_src / "ledger.py").is_file():
        raise SystemExit(f"{args.brill_brain} is not a brill-brain checkout (missing src/brill_brain/gate.py)")

    if VENDOR.exists():
        shutil.rmtree(VENDOR)
    rows: list[tuple[str, str]] = []
    for rel in ENGINE_FILES:
        src = engine_src / rel
        if not src.is_file():
            raise SystemExit(f"missing expected upstream file: {src}")
        copy_file(src, VENDOR / "brill_brain" / rel, rows)
    for name in ("LICENSE", "NOTICE"):
        if (args.brill_brain / name).is_file():
            copy_file(args.brill_brain / name, VENDOR / f"{name}-brill-brain", rows)

    url, commit, tag = describe(args.brill_brain)
    pin = f"{tag} ({commit})" if tag else commit
    lines = [
        "# Vendored code",
        "",
        "Copied byte for byte by `tools/vendor.py`. Nothing here is edited; a change belongs upstream.",
        "",
        f"- brill-brain: {url} at {pin} (`src/brill_brain/`, pure-stdlib core + SQLite WAL/FTS5 + cross-harness sessions,",
        "  plus LICENSE and NOTICE). Zero optional ML dependencies are vendored.",
        "",
        "| file | sha256 |",
        "|---|---|",
    ]
    lines += [f"| {path} | {digest} |" for path, digest in rows]
    (VENDOR / "VENDORED.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"vendored {len(rows)} files from {url} @ {pin}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
