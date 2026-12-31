"""Connect brill-brain's read-only MCP server to local AI harnesses safely and reversibly.

Supports: codex, antigravity, t3, cursor, claude, gemini, hermes, grok.
Safety guarantees:
- Checks MCP stdio handshake BEFORE writing any harness config; stops if smoke fails.
- Uses structured, exact-scope configuration inspection (no fragile stdout regexes) and fails closed on inspection errors.
- Validates registered executable, transport, enabled state, and exact args during doctor checks.
- Backs up existing JSON configs with collision-proof unique suffixes and writes atomically.
- Uses shlex.quote for all generated undo commands so paths with spaces work cleanly.
"""
from __future__ import annotations

import json
import os
import re
import secrets
import shlex
import shutil
import stat
import subprocess
import sys
import tomllib
from dataclasses import dataclass
from pathlib import Path

from brill_brain.config import load_config
from brill_brain.store import utc_now

HARNESSES = ("codex", "antigravity", "t3", "cursor", "claude", "gemini", "hermes", "grok")


class ConnectError(Exception):
    """Raised when connect prerequisites fail."""


@dataclass(frozen=True)
class McpEntry:
    name: str
    command: str
    args: tuple[str, ...]
    instance: Path

    def std_snippet(self) -> dict:
        return {
            "mcpServers": {
                self.name: {
                    "type": "stdio",
                    "command": self.command,
                    "args": list(self.args),
                }
            }
        }

    def antigravity_entry(self) -> dict:
        return {"command": self.command, "args": list(self.args)}

    def t3_entry(self) -> dict:
        return {
            "enabled": True,
            "transport": {
                "type": "stdio",
                "command": self.command,
                "args": list(self.args),
                "env": {},
            },
        }


@dataclass(frozen=True)
class RegisteredServer:
    """Structured inspection result for one harness's exact target scope."""

    state: str  # "owned", "other", "absent", "error"
    command: str | None = None
    args: list[str] | None = None
    transport: str | None = None
    enabled: bool = True
    instance: str | None = None
    env: dict[str, str] | None = None
    cwd: str | None = None
    env_error: str = ""
    detail: str = ""


def resolve_command() -> str:
    """Resolve the persistent brill-brain executable path for MCP configs."""
    env_bin = os.environ.get("BRILL_BRAIN_BIN", "").strip()
    if env_bin and Path(env_bin).is_file():
        return str(Path(env_bin).resolve())
    argv0 = Path(sys.argv[0]).expanduser() if sys.argv else None
    if argv0 and argv0.name == "brill-brain" and argv0.is_file():
        return str(argv0.resolve())
    found = shutil.which("brill-brain")
    if found:
        return str(Path(found).resolve())
    for candidate in (Path(sys.executable).parent / "brill-brain", Path.home() / ".local" / "bin" / "brill-brain"):
        if candidate.is_file():
            return str(candidate.resolve())
    raise ConnectError(
        "cannot locate the `brill-brain` executable on PATH; install brill-brain or set BRILL_BRAIN_BIN"
    )


def make_entry(instance_dir: str | Path, *, command: str | None = None) -> McpEntry:
    inst = Path(instance_dir).expanduser().resolve()
    cfg = load_config(inst)
    cmd = command or resolve_command()
    server_name = f"brill-brain-{cfg.name}" if cfg.name != "brill-brain" else "brill-brain"
    return McpEntry(name=server_name, command=cmd, args=("serve", "--instance", str(inst)), instance=inst)


def _antigravity_mcp_path() -> Path:
    home = Path.home()
    primary = home / ".gemini" / "config" / "mcp_config.json"
    legacy = home / ".gemini" / "antigravity" / "mcp_config.json"
    if (home / ".gemini" / "config").is_dir() or primary.exists():
        return primary
    if legacy.exists() and not legacy.is_symlink():
        return legacy
    return primary


def _t3_settings_path() -> Path:
    return Path.home() / ".t3" / "userdata" / "settings.json"


def _cursor_mcp_path() -> Path:
    return Path.home() / ".cursor" / "mcp.json"


def _gemini_settings_path() -> Path:
    return Path.home() / ".gemini" / "settings.json"


def _codex_config_path() -> Path:
    base = Path(os.environ.get("CODEX_HOME") or (Path.home() / ".codex")).expanduser()
    return base / "config.toml"


def _claude_user_config_path() -> Path:
    cfg_dir = os.environ.get("CLAUDE_CONFIG_DIR", "").strip()
    if cfg_dir:
        return Path(cfg_dir).expanduser() / ".claude.json"
    return Path.home() / ".claude.json"


def _grok_config_path() -> Path:
    return Path.home() / ".grok" / "config.toml"


def _hermes_config_path() -> Path:
    base = Path(os.environ.get("HERMES_HOME") or (Path.home() / ".hermes")).expanduser()
    return base / "config.yaml"


def detect_harnesses() -> list[str]:
    """Detect installed agent harnesses under PATH and Path.home()."""
    home = Path.home()
    codex_dir = Path(os.environ.get("CODEX_HOME") or (home / ".codex")).expanduser()
    found: list[str] = []
    if shutil.which("codex") or codex_dir.is_dir():
        found.append("codex")
    if (home / ".gemini" / "antigravity").is_dir() or (home / ".gemini" / "config").is_dir():
        found.append("antigravity")
    if (home / ".t3" / "userdata").is_dir():
        found.append("t3")
    if (home / ".cursor").is_dir():
        found.append("cursor")
    if shutil.which("claude"):
        found.append("claude")
    if shutil.which("gemini"):
        found.append("gemini")
    if shutil.which("hermes") or _hermes_config_path().is_file():
        found.append("hermes")
    if shutil.which("grok"):
        found.append("grok")
    return found


def _extract_instance_from_args(args) -> str | None:
    if not isinstance(args, list):
        return None
    for i, tok in enumerate(args):
        if tok == "--instance" and i + 1 < len(args) and isinstance(args[i + 1], str):
            return str(Path(args[i + 1]).expanduser().resolve())
        if isinstance(tok, str) and tok.startswith("--instance="):
            val = tok.split("=", 1)[1]
            if val:
                return str(Path(val).expanduser().resolve())
    return None


def _extract_entry_instance(raw_entry) -> str | None:
    """Return the `--instance` path from a JSON MCP server entry (standard or T3 shape), or None."""
    if not isinstance(raw_entry, dict):
        return None
    args = raw_entry.get("args")
    if args is None and isinstance(raw_entry.get("transport"), dict):
        args = raw_entry["transport"].get("args")
    return _extract_instance_from_args(args)


def _owns_json_entry(raw_entry, instance: Path) -> bool:
    found = _extract_entry_instance(raw_entry)
    return found is not None and found == str(instance.resolve())


def _command_is_executable(cmd: str | None) -> bool:
    if not cmd:
        return False
    p = Path(cmd).expanduser()
    if "/" in cmd or p.is_absolute():
        return p.is_file() and os.access(p, os.X_OK)
    return shutil.which(cmd) is not None


def _resolve_executable_path(cmd: str | None) -> str | None:
    if not cmd:
        return None
    p = Path(cmd).expanduser()
    if "/" in cmd or p.is_absolute():
        try:
            return str(p.resolve()) if p.is_file() else None
        except OSError:
            return None
    found = shutil.which(cmd)
    if not found:
        return None
    try:
        return str(Path(found).resolve())
    except OSError:
        return None


def _stdout_owns_instance(stdout: str, instance: Path) -> bool:
    """Exact line/quote-aware `--instance <path>` comparison.

    Never treats spaces or commas inside paths as boundaries, so `personal` never matches
    `personal-archive`, `personal archive`, or `personal,archive`.
    """
    inst_str = str(instance.resolve())
    for raw_line in stdout.splitlines():
        line = raw_line.strip()
        if "--instance" not in line:
            continue
        # Handle JSON-array fragments like `"--instance", "/path/with spaces"`
        m_json = re.search(r'"--instance"\s*,\s*"((?:[^"\\]|\\.)+)"', line)
        if m_json:
            try:
                val = json.loads(f'"{m_json.group(1)}"')
                if str(Path(val).expanduser().resolve()) == inst_str:
                    return True
            except ValueError:
                pass
            continue
        # Handle quoted `--instance "/path"` or `--instance '/path'`
        m_q = re.search(r"""--instance(?:\s+|=)(?:"((?:[^"\\]|\\.)+)"|'([^']+)')(?:\s|$)""", line)
        if m_q:
            val = m_q.group(1) if m_q.group(1) is not None else m_q.group(2)
            if str(Path(val).expanduser().resolve()) == inst_str:
                return True
            continue
        # Handle unquoted `--instance <rest of line>` (preserving spaces and commas in path!)
        m_eol = re.search(r"--instance(?:\s+|=)(.+)$", line)
        if m_eol:
            val = m_eol.group(1).strip()
            if str(Path(val).expanduser().resolve()) == inst_str:
                return True
    return False


def _resolve_registered_executable(
    cmd: str | None,
    *,
    extra_env: dict[str, str] | None = None,
    cwd: str | None = None,
) -> tuple[str | None, str]:
    """Resolve and verify a registered command strictly under its effective registered env and cwd (M3)."""
    if not cmd or not isinstance(cmd, str):
        return None, "missing executable command"
    eff_env = {**os.environ, **(extra_env or {})}
    eff_cwd = Path(cwd).expanduser() if cwd else Path.cwd()
    p = Path(cmd).expanduser()
    if "/" in cmd or p.is_absolute():
        candidate = p if p.is_absolute() else (eff_cwd / p)
        try:
            if not candidate.is_file() or not os.access(candidate, os.X_OK):
                return None, f"configured command is missing or not executable ({cmd!r} under cwd {eff_cwd})"
            return str(candidate.resolve()), ""
        except OSError as exc:
            return None, f"cannot access configured command {cmd!r}: {exc}"
    # Resolve relative PATH entries strictly against eff_cwd (M3)!
    raw_path = eff_env.get("PATH", "")
    resolved_dirs: list[str] = []
    for part in raw_path.split(os.pathsep):
        if not part:
            resolved_dirs.append(str(eff_cwd))
        else:
            dp = Path(part).expanduser()
            resolved_dirs.append(str(dp if dp.is_absolute() else (eff_cwd / dp)))
    found = shutil.which(cmd, path=os.pathsep.join(resolved_dirs))
    if not found:
        return None, f"configured command {cmd!r} not found on effective PATH"
    try:
        fp = Path(found)
        if not fp.is_file() or not os.access(fp, os.X_OK):
            return None, f"resolved command {found!r} is not executable"
        return str(fp.resolve()), ""
    except OSError as exc:
        return None, f"cannot resolve configured command {cmd!r}: {exc}"


def _strip_yaml_comment(raw: str) -> str:
    """Strip an unquoted YAML `# ...` comment even when `#` starts at index 0 (e.g. `mcp_servers: # tools`)."""
    s = raw.strip()
    in_sq = False
    in_dq = False
    i = 0
    while i < len(s):
        ch = s[i]
        if ch == "'" and not in_dq:
            if in_sq and i + 1 < len(s) and s[i + 1] == "'":
                i += 2
                continue
            in_sq = not in_sq
        elif ch == '"' and not in_sq and (i == 0 or s[i - 1] != "\\"):
            in_dq = not in_dq
        elif ch == "#" and not in_sq and not in_dq and (i == 0 or s[i - 1].isspace()):
            return s[:i].rstrip()
        i += 1
    return s.rstrip()


def _split_yaml_kv(s: str) -> tuple[str, str] | None:
    """Split a YAML mapping line `key: val` at the first unquoted mapping colon."""
    in_sq = False
    in_dq = False
    key_quoted = False
    i = 0
    while i < len(s):
        ch = s[i]
        if ch == "'" and not in_dq:
            if in_sq and i + 1 < len(s) and s[i + 1] == "'":
                i += 2
                continue
            if not in_sq and i == 0:
                key_quoted = True
            in_sq = not in_sq
        elif ch == '"' and not in_sq and (i == 0 or s[i - 1] != "\\"):
            if not in_dq and i == 0:
                key_quoted = True
            in_dq = not in_dq
        elif ch == ":" and not in_sq and not in_dq:
            if i + 1 == len(s) or s[i + 1] in (" ", "\t") or key_quoted:
                return s[:i].strip(), s[i + 1 :]
        elif ch == "#" and not in_sq and not in_dq and (i == 0 or s[i - 1].isspace()):
            return None
        i += 1
    return None


def _parse_yaml_quoted_str(s: str) -> str:
    """Parse a strictly quoted single- or double-quoted YAML string."""
    if s.startswith('"'):
        if not s.endswith('"') or len(s) < 2:
            raise ValueError("unterminated double-quoted YAML string")
        try:
            val = json.loads(s)
        except ValueError as exc:
            raise ValueError("invalid double-quoted YAML string") from exc
        if not isinstance(val, str):
            raise ValueError("invalid double-quoted YAML string")
        return val
    if s.startswith("'"):
        if not s.endswith("'") or len(s) < 2:
            raise ValueError("unterminated single-quoted YAML string")
        inner = s[1:-1]
        # Every single quote inside a single-quoted YAML string must be doubled ('')
        idx = 0
        while idx < len(inner):
            if inner[idx] == "'":
                if idx + 1 >= len(inner) or inner[idx + 1] != "'":
                    raise ValueError("unescaped single quote in YAML string")
                idx += 2
            else:
                idx += 1
        return inner.replace("''", "'")
    raise ValueError("expected quoted YAML string")


_YAML11_NONSTRING_WORDS = frozenset({
    "true", "false", "yes", "no", "on", "off",
    "null", "~", ".nan", ".inf", "+.inf", "-.inf",
})
_YAML_PLAIN_INT_RE = re.compile(r"^[-+]?(?:0|[1-9][0-9]*)$")
_YAML_HEX_INT_RE = re.compile(r"^[-+]?0x[0-9a-fA-F]+$")
_YAML_FLOAT_RE = re.compile(r"^[-+]?(?:[0-9]+\.[0-9]*|\.[0-9]+)(?:[eE][-+]?[0-9]+)?$")
_YAML_AMBIGUOUS_NONSTRING_RE = re.compile(
    r"^(?:"
    r"[-+]?0[0-7_]+"
    r"|[-+]?0b[01_]+"
    r"|[-+]?0x[0-9a-fA-F]*_[0-9a-fA-F_]*"
    r"|[-+]?[1-9][0-9_]*_[0-9_]*"
    r"|[-+]?(?:[0-9_]*_[0-9_]*\.[0-9_]*|[0-9_]*\.[0-9_]*_[0-9_]*)(?:[eE][-+]?[0-9]+)?"
    r"|[-+]?[1-9][0-9_]*(?::[0-5]?[0-9])+(?:\.[0-9_]*)?"
    r"|\d{4}-\d{2}-\d{2}(?:(?:[Tt]|[ \t]+)\d{1,2}:\d{2}:\d{2}(?:\.\d+)?(?:[ \t]*(?:Z|[-+]\d{1,2}(?::\d{2})?))?)?"
    r")$"
)
_BLOCK_SCALAR_HDR_RE = re.compile(r"^[|>](?:([1-9])([-+])?|([-+])([1-9])?)?$")


def _is_yaml11_nonstring_unquoted(s: str) -> bool:
    if not s:
        return True
    if s.lower() in _YAML11_NONSTRING_WORDS:
        return True
    if (
        _YAML_PLAIN_INT_RE.match(s)
        or _YAML_HEX_INT_RE.match(s)
        or _YAML_FLOAT_RE.match(s)
        or _YAML_AMBIGUOUS_NONSTRING_RE.match(s)
    ):
        return True
    return False


def _parse_yaml_key(raw: str, *, context: str) -> str:
    """Parse a YAML mapping key, rejecting unquoted YAML 1.1 non-string keys (M2)."""
    s = raw.strip()
    if not s:
        raise ValueError(f"empty YAML key in {context}")
    if s.startswith(('"', "'")):
        return _parse_yaml_quoted_str(s)
    if s.startswith(("{", "[", "?", "&", "*", "!", "|", ">")):
        raise ValueError(f"unsupported YAML key construct in {context}")
    if _is_yaml11_nonstring_unquoted(s):
        raise ValueError(f"non-string unquoted YAML key in {context}; quote it explicitly")
    return s


def _parse_yaml_typed_scalar(raw: str, *, context: str = "YAML value"):
    """Parse a YAML scalar preserving bool/int/float/null types and rejecting ambiguous YAML 1.1 non-strings (M2)."""
    s = _strip_yaml_comment(raw)
    if not s:
        return None
    if s.startswith(('"', "'")):
        return _parse_yaml_quoted_str(s)
    low = s.lower()
    if low in ("null", "~"):
        return None
    if low in ("true", "yes", "on"):
        return True
    if low in ("false", "no", "off"):
        return False
    if low in (".nan", ".inf", "+.inf", "-.inf") or _YAML_AMBIGUOUS_NONSTRING_RE.match(s):
        raise ValueError(f"ambiguous unquoted YAML scalar for {context}; quote it as a string")
    if _YAML_PLAIN_INT_RE.match(s):
        return int(s)
    if _YAML_HEX_INT_RE.match(s):
        return int(s, 16)
    if _YAML_FLOAT_RE.match(s):
        return float(s)
    return s


def _parse_yaml_scalar(raw: str) -> str:
    s = _strip_yaml_comment(raw)
    if not s:
        return ""
    if s.startswith(('"', "'")):
        try:
            return _parse_yaml_quoted_str(s)
        except ValueError:
            return s[1:-1] if len(s) >= 2 else s
    return s


def _block_scalar_chomp(stripped: str) -> str | None:
    """Return 'keep', 'clip', or 'strip' if line opens a YAML block scalar (both mapping & sequence forms, L2)."""
    clean = _strip_yaml_comment(stripped)
    if not clean:
        return None
    work = clean
    while work == "-" or work.startswith("- "):
        work = work[1:].lstrip() if work == "-" else work[2:].lstrip()
    m = _BLOCK_SCALAR_HDR_RE.match(work)
    if m:
        chomp = m.group(2) or m.group(3)
        return "keep" if chomp == "+" else ("strip" if chomp == "-" else "clip")
    kv = _split_yaml_kv(work)
    if kv is not None:
        val_clean = _strip_yaml_comment(kv[1])
        m2 = _BLOCK_SCALAR_HDR_RE.match(val_clean)
        if m2:
            chomp = m2.group(2) or m2.group(3)
            return "keep" if chomp == "+" else ("strip" if chomp == "-" else "clip")
    return None


def _extract_yaml_comment(raw: str) -> str:
    """Return any trailing unquoted `# ...` comment (with leading space) using consistent stripped offsets (L1)."""
    s = raw.strip()
    body = _strip_yaml_comment(s)
    tail = s[len(body) :].strip()
    if tail.startswith("#"):
        return f" {tail}"
    return ""


def _optional_pyyaml_load(yaml_text: str):
    """When PyYAML is available in the environment, parse independently to cross-verify YAML semantics.

    Returns (available, parsed_obj, error_str). Zero hard third-party runtime dependency.
    """
    try:
        import yaml  # type: ignore
    except ImportError:
        return False, None, ""
    try:
        docs = list(yaml.safe_load_all(yaml_text))
    except Exception as exc:
        return True, None, str(exc)
    if len(docs) > 1:
        return True, None, "multi-document YAML is unsupported"
    return True, (docs[0] if docs else {}), ""


def _validate_hermes_yaml_document(yaml_text: str) -> None:
    """Enforce a strict block-mapping YAML document boundary before reading or mutating Hermes config.yaml (H1/L2).

    - Strips UTF-8 BOM safely during inspection (never misparsing `\\ufeffmcp_servers` as a distinct key).
    - Rejects root flow/JSON documents even when indented or preceded by `--- ` (`  {...}`, `--- {...}`).
    - Rejects top-level YAML merges (`<<:`), directives (`%`), multi-document markers, and root sequences.
    - Rejects keep-chomping block scalars (`|+`, `>+`, `|2+`, `|+2`, `- |+`, etc.) and clip scalars without
      a trailing newline so edits/appends can never alter unrelated scalar values.
    - Allows standard PyYAML unindented block sequences under mapping keys (`toolsets:\\n- terminal`).
    """
    body_text = yaml_text[1:] if yaml_text.startswith("\ufeff") else yaml_text
    has_trailing_nl = body_text.endswith("\n") if body_text else True
    lines = body_text.splitlines()
    saw_content = False
    in_mcp = False
    root_key_allows_seq = False

    for line_no, raw_line in enumerate(lines, start=1):
        stripped = raw_line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        leading = raw_line[: len(raw_line) - len(raw_line.lstrip(" \t"))]
        if "\t" in leading and (len(leading) == 0 or in_mcp or "mcp_servers" in stripped):
            raise ValueError(f"tab indentation at line {line_no} in YAML config is unsupported; edit Hermes config.yaml manually")
        indent = len(leading)

        # Check document-start markers and root flow/JSON at ANY indentation BEFORE content!
        if not saw_content:
            if stripped.startswith("%"):
                raise ValueError("YAML directives (%YAML/%TAG) are unsupported; edit Hermes config.yaml manually")
            if stripped == "---" or re.match(r"^---\s+#", stripped):
                continue
            if stripped.startswith("---"):
                raise ValueError("inline content on YAML document start marker (---) is unsupported; edit Hermes config.yaml manually")
            if stripped.startswith("..."):
                raise ValueError("empty/multi-document YAML marker (...) is unsupported; edit Hermes config.yaml manually")
            if stripped.startswith(("{", "[")):
                raise ValueError("root flow/JSON YAML document is unsupported; edit Hermes config.yaml manually")
            if indent > 0:
                raise ValueError("indented root YAML document is unsupported; edit Hermes config.yaml manually")

        # L2: Detect both indicator orders and sequence forms for keep/clip block scalars!
        chomp = _block_scalar_chomp(stripped)
        if chomp == "keep":
            raise ValueError(f"keep-chomping YAML block scalar at line {line_no} is unsupported; edit Hermes config.yaml manually")
        if chomp == "clip" and not has_trailing_nl:
            raise ValueError(
                f"YAML block scalar at line {line_no} without trailing file newline is unsupported; edit Hermes config.yaml manually"
            )

        if indent == 0:
            if stripped in ("---", "...") or stripped.startswith(("--- ", "... ")):
                raise ValueError("multi-document YAML is unsupported; edit Hermes config.yaml manually")
            saw_content = True
            # Standard PyYAML `yaml.safe_dump` emits sequence items at indent 0 right under `key:` (e.g. `toolsets:\n- terminal`)!
            if stripped == "-" or stripped.startswith("- "):
                if root_key_allows_seq and not in_mcp:
                    continue
                raise ValueError("root YAML sequence or sequence under mcp_servers is unsupported; edit Hermes config.yaml manually")
            if stripped.startswith(("?", "!", "&", "*", "{", "[")):
                raise ValueError(f"unsupported top-level YAML construct at line {line_no}; edit Hermes config.yaml manually")
            kv = _split_yaml_kv(stripped)
            if kv is None:
                raise ValueError(f"unsupported non-mapping top-level YAML line at line {line_no}; edit Hermes config.yaml manually")
            key_part, val_part = kv
            key_name = _parse_yaml_scalar(key_part)
            val_clean = _strip_yaml_comment(val_part)
            if key_name == "<<":
                raise ValueError("top-level YAML merge key (<<:) is unsupported; edit Hermes config.yaml manually")
            if val_clean.startswith(("&", "*", "!")):
                if key_name == "mcp_servers" or val_clean.startswith("*"):
                    raise ValueError("YAML anchor/alias/tag at root is unsupported; edit Hermes config.yaml manually")
            in_mcp = (key_name == "mcp_servers" and val_clean in ("", "null", "~"))
            root_key_allows_seq = (key_name != "mcp_servers" and val_clean == "")
        else:
            saw_content = True
            if stripped.startswith("<<:"):
                raise ValueError("YAML merge key (<<:) is unsupported; edit Hermes config.yaml manually")


def _parse_yaml_flow_list(raw: str) -> list | None:
    s = raw.strip()
    if not (s.startswith("[") and s.endswith("]")):
        return None
    try:
        parsed = json.loads(s)
        if isinstance(parsed, list):
            return parsed
        return None
    except ValueError:
        pass
    inner = s[1:-1].strip()
    if not inner:
        return []
    items: list = []
    cur: list[str] = []
    in_sq = False
    in_dq = False
    i = 0
    while i < len(inner):
        ch = inner[i]
        if ch == "'" and not in_dq:
            if in_sq and i + 1 < len(inner) and inner[i + 1] == "'":
                cur.append("''")
                i += 2
                continue
            in_sq = not in_sq
            cur.append(ch)
        elif ch == '"' and not in_sq and (i == 0 or inner[i - 1] != "\\"):
            in_dq = not in_dq
            cur.append(ch)
        elif ch in ("[", "{", "]", "}") and not in_sq and not in_dq:
            return None
        elif ch == "," and not in_sq and not in_dq:
            items.append(_parse_yaml_typed_scalar("".join(cur)))
            cur = []
        else:
            cur.append(ch)
        i += 1
    if in_sq or in_dq:
        return None
    if cur:
        items.append(_parse_yaml_typed_scalar("".join(cur)))
    return items


def _parse_yaml_flow_map(raw: str, *, context: str) -> dict:
    """Parse a simple YAML flow mapping (`{LANG: "en_US.UTF-8"}` or JSON object) with strict key & scalar validation."""
    s = raw.strip()
    if not (s.startswith("{") and s.endswith("}")):
        raise ValueError(f"unsupported inline YAML mapping for {context}")
    inner = s[1:-1].strip()
    if not inner:
        return {}
    entries: list[str] = []
    cur: list[str] = []
    in_sq = False
    in_dq = False
    i = 0
    while i < len(inner):
        ch = inner[i]
        if in_dq:
            cur.append(ch)
            if ch == "\\" and i + 1 < len(inner):
                i += 1
                cur.append(inner[i])
            elif ch == '"':
                in_dq = False
            i += 1
            continue
        if in_sq:
            cur.append(ch)
            if ch == "'":
                if i + 1 < len(inner) and inner[i + 1] == "'":
                    i += 1
                    cur.append(inner[i])
                else:
                    in_sq = False
            i += 1
            continue
        if ch == '"':
            in_dq = True
            cur.append(ch)
        elif ch == "'":
            in_sq = True
            cur.append(ch)
        elif ch in ("{", "}", "[", "]"):
            raise ValueError(f"unsupported nested inline YAML collection for {context}")
        elif ch == "#" and (not cur or cur[-1].isspace()):
            raise ValueError(f"unsupported comment inside inline YAML mapping for {context}")
        elif ch == ",":
            part = "".join(cur).strip()
            if not part:
                raise ValueError(f"empty entry in inline YAML mapping for {context}")
            entries.append(part)
            cur = []
        else:
            cur.append(ch)
        i += 1
    if in_sq or in_dq:
        raise ValueError(f"unterminated string in inline YAML mapping for {context}")
    tail = "".join(cur).strip()
    if tail:
        entries.append(tail)

    out: dict = {}
    for part in entries:
        kv = _split_yaml_kv(part)
        if kv is None:
            raise ValueError(f"unsupported entry in inline YAML mapping for {context}")
        ek_raw, ev_raw = kv
        ek = _parse_yaml_key(ek_raw, context=context)
        if ek in out:
            raise ValueError(f"duplicate key {ek!r} in inline YAML mapping for {context}")
        ev_clean = ev_raw.strip()
        if ev_clean.startswith(("{", "[", "|", ">", "&", "*", "!")):
            raise ValueError(f"unsupported inline YAML value for {context}.{ek}")
        out[ek] = _parse_yaml_typed_scalar(ev_raw, context=f"{context}.{ek}")
    return out


def _parse_hermes_mcp_servers(yaml_text: str) -> dict[str, dict]:
    """Parse the top-level `mcp_servers:` mapping from Hermes config.yaml strictly using stdlib only.

    H1/H2/M2: Enforces strict direct-child indentation (never flattening nested blocks like `options.args`),
    strict raw unquoted booleans (`true`/`false`), string-only keys, and zero secret/value disclosure in
    diagnostics. Cross-verifies against PyYAML when available.
    """
    _validate_hermes_yaml_document(yaml_text)
    body_text = yaml_text[1:] if yaml_text.startswith("\ufeff") else yaml_text
    lines = body_text.splitlines()
    servers: dict[str, dict] = {}
    mcp_key_count = 0
    in_mcp = False
    srv_indent: int | None = None
    cur_name: str | None = None
    cur_srv: dict | None = None
    cur_srv_closed = False
    prop_indent: int | None = None
    sub_kind: str | None = None  # None | "args" | "env" | "other_nested"
    sub_item_indent: int | None = None

    for line_no, raw_line in enumerate(lines, start=1):
        stripped = raw_line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        leading = raw_line[: len(raw_line) - len(raw_line.lstrip(" \t"))]
        if "\t" in leading:
            if in_mcp or "mcp_servers" in stripped:
                raise ValueError(f"tab indentation at line {line_no} inside YAML mcp_servers is unsupported")
            continue
        indent = len(leading)

        if indent == 0:
            if in_mcp:
                in_mcp = False
                cur_name = None
                cur_srv = None
                prop_indent = None
                sub_kind = None
                sub_item_indent = None
            kv = _split_yaml_kv(stripped)
            if kv is not None:
                key_part, val_part = kv
                key_name = _parse_yaml_scalar(key_part)
                if key_name == "mcp_servers":
                    mcp_key_count += 1
                    if mcp_key_count > 1:
                        raise ValueError("duplicate top-level mcp_servers key in config.yaml")
                    val_clean = _strip_yaml_comment(val_part)
                    if val_clean in ("", "null", "~"):
                        in_mcp = True
                        srv_indent = None
                    elif re.match(r"^\{\s*\}$", val_clean):
                        in_mcp = False
                    else:
                        raise ValueError("unsupported inline YAML value for mcp_servers")
            continue

        if not in_mcp:
            continue

        # Reject YAML anchors, aliases, merge keys, and tags inside mcp_servers
        if re.match(r"^(?:<<\s*:|[&*!])", stripped):
            raise ValueError(f"unsupported YAML anchor/alias/merge at line {line_no} inside mcp_servers")

        if srv_indent is None:
            srv_indent = indent
        if indent < srv_indent:
            raise ValueError(f"inconsistent indentation at line {line_no} inside mcp_servers")

        if indent == srv_indent:
            if stripped == "-" or stripped.startswith("- "):
                raise ValueError(f"unsupported sequence entry at line {line_no} inside mcp_servers")
            kv = _split_yaml_kv(stripped)
            if kv is None:
                raise ValueError(f"unsupported non-mapping entry at line {line_no} inside mcp_servers")
            key_part, val_part = kv
            cur_name = _parse_yaml_key(key_part, context="mcp_servers")
            if cur_name in servers:
                raise ValueError(f"duplicate server entry {cur_name!r} inside mcp_servers")
            val_clean = _strip_yaml_comment(val_part)
            if val_clean and val_clean not in ("null", "~") and not re.match(r"^\{\s*\}$", val_clean):
                raise ValueError(f"unsupported inline YAML value for mcp_servers.{cur_name}")
            cur_srv = {}
            cur_srv_closed = bool(re.match(r"^\{\s*\}$", val_clean))
            servers[cur_name] = cur_srv
            prop_indent = None
            sub_kind = None
            sub_item_indent = None
            continue

        # Inside a server entry (indent > srv_indent)
        assert cur_srv is not None and cur_name is not None
        if cur_srv_closed:
            raise ValueError(f"unexpected nested block at line {line_no} under inline empty server mcp_servers.{cur_name}")
        if prop_indent is not None:
            if indent < prop_indent:
                raise ValueError(f"inconsistent indentation at line {line_no} inside mcp_servers.{cur_name}")
            if indent == prop_indent:
                is_seq = (stripped == "-" or stripped.startswith("- "))
                if is_seq:
                    if sub_kind not in ("args", "other_nested"):
                        raise ValueError(f"unsupported sequence at line {line_no} inside mcp_servers.{cur_name}")
                else:
                    sub_kind = None
                    sub_item_indent = None

        if sub_kind == "args":
            if not (stripped == "-" or stripped.startswith("- ")):
                raise ValueError(f"unsupported non-list entry at line {line_no} inside mcp_servers.{cur_name}.args")
            if sub_item_indent is None:
                sub_item_indent = indent
            elif indent != sub_item_indent:
                raise ValueError(f"inconsistent indentation at line {line_no} inside mcp_servers.{cur_name}.args")
            item_raw = _strip_yaml_comment(stripped[2:] if stripped.startswith("- ") else "")
            if item_raw.startswith(("{", "[", "|", ">", "&", "*", "!")):
                raise ValueError(f"unsupported YAML list item at line {line_no} inside mcp_servers.{cur_name}.args")
            cur_srv["args"].append(_parse_yaml_typed_scalar(item_raw, context=f"mcp_servers.{cur_name}.args"))
            continue

        if sub_kind == "env":
            if stripped == "-" or stripped.startswith("- "):
                raise ValueError(f"unsupported sequence at line {line_no} inside mcp_servers.{cur_name}.env")
            if sub_item_indent is None:
                sub_item_indent = indent
            elif indent != sub_item_indent:
                raise ValueError(f"unsupported nested YAML at line {line_no} inside mcp_servers.{cur_name}.env")
            ekv = _split_yaml_kv(stripped)
            if ekv is None:
                raise ValueError(f"unsupported non-mapping entry at line {line_no} inside mcp_servers.{cur_name}.env")
            ek_raw, ev_raw = ekv
            ek = _parse_yaml_key(ek_raw, context=f"mcp_servers.{cur_name}.env")
            if ek in cur_srv["env"]:
                raise ValueError(f"duplicate env key {ek!r} inside mcp_servers.{cur_name}.env")
            ev_clean = _strip_yaml_comment(ev_raw)
            if ev_clean.startswith(("{", "[", "|", ">", "&", "*", "!")):
                raise ValueError(f"unsupported YAML env value for mcp_servers.{cur_name}.env.{ek}")
            cur_srv["env"][ek] = _parse_yaml_typed_scalar(ev_raw, context=f"mcp_servers.{cur_name}.env.{ek}")
            continue

        if sub_kind == "other_nested":
            # H1: Never promote nested lines under unknown/other keys (e.g. headers/options) to direct server properties!
            continue

        # Direct child property of cur_srv
        if prop_indent is None:
            prop_indent = indent
        elif indent > prop_indent:
            raise ValueError(f"unsupported nested or multi-line YAML at line {line_no} inside mcp_servers.{cur_name}")

        if stripped == "-" or stripped.startswith("- "):
            raise ValueError(f"unsupported sequence entry at line {line_no} inside mcp_servers.{cur_name}")
        kv = _split_yaml_kv(stripped)
        if kv is None:
            raise ValueError(f"unsupported non-mapping line at line {line_no} inside mcp_servers.{cur_name}")
        key_part, val_part = kv
        k = _parse_yaml_key(key_part, context=f"mcp_servers.{cur_name}")
        if k in cur_srv:
            raise ValueError(f"duplicate key {k!r} inside mcp_servers.{cur_name}")
        v_raw = val_part.strip()
        v_clean = _strip_yaml_comment(v_raw)
        if v_clean.startswith(("&", "*", "|", ">", "!")):
            raise ValueError(f"unsupported YAML construct for mcp_servers.{cur_name}.{k}")
        if k == "args":
            if not v_clean:
                cur_srv["args"] = []
                sub_kind = "args"
                sub_item_indent = None
            elif v_clean.startswith("[") and v_clean.endswith("]"):
                fl = _parse_yaml_flow_list(v_clean)
                if fl is None:
                    raise ValueError(f"invalid YAML args list for mcp_servers.{cur_name}")
                cur_srv["args"] = fl
            else:
                raise ValueError(f"unsupported YAML args value for mcp_servers.{cur_name}")
        elif k == "env":
            if not v_clean:
                cur_srv["env"] = {}
                sub_kind = "env"
                sub_item_indent = None
            elif re.match(r"^\{\s*\}$", v_clean):
                cur_srv["env"] = {}
            elif v_clean.startswith("{") and v_clean.endswith("}"):
                cur_srv["env"] = _parse_yaml_flow_map(v_clean, context=f"mcp_servers.{cur_name}.env")
            else:
                raise ValueError(f"unsupported YAML env value for mcp_servers.{cur_name}")
        elif k in ("enabled", "disabled"):
            # M2: Strictly require unquoted `true` or `false` (reject `"true"`, `'false'`, `off`, `no`, `yes`, `True`, etc.)!
            if v_clean == "true":
                cur_srv[k] = True
            elif v_clean == "false":
                cur_srv[k] = False
            else:
                raise ValueError(f"unsupported boolean value for mcp_servers.{cur_name}.{k}; use unquoted true or false")
        elif k in ("command", "url", "cwd"):
            if v_clean.startswith(("{", "[")):
                raise ValueError(f"unsupported inline collection for mcp_servers.{cur_name}.{k}")
            cur_srv[k] = _parse_yaml_typed_scalar(v_raw, context=f"mcp_servers.{cur_name}.{k}")
        else:
            if v_clean.startswith(("{", "[")):
                raise ValueError(f"unsupported inline collection for mcp_servers.{cur_name}.{k}")
            if not v_clean:
                cur_srv[k] = None
                sub_kind = "other_nested"
                sub_item_indent = None
            else:
                cur_srv[k] = _parse_yaml_typed_scalar(v_raw, context=f"mcp_servers.{cur_name}.{k}")

    # M1/H2/M2: Cross-verify keys, values, and exact types against PyYAML without disclosing any values!
    has_yaml, py_doc, py_err = _optional_pyyaml_load(yaml_text)
    if has_yaml:
        if py_err:
            raise ValueError("invalid YAML syntax in config.yaml")
        if py_doc is not None and not isinstance(py_doc, dict):
            raise ValueError("YAML root is not a mapping")
        py_mcp = (py_doc or {}).get("mcp_servers")
        if py_mcp is not None and not isinstance(py_mcp, dict):
            raise ValueError("mcp_servers is not a YAML mapping")
        py_map = py_mcp or {}
        if any(not isinstance(k, str) for k in py_map.keys()):
            raise ValueError("mcp_servers contains a non-string YAML key; quote it explicitly")
        if set(py_map.keys()) != set(servers.keys()):
            raise ValueError(
                f"YAML parser disagreement on mcp_servers keys (expected {sorted(py_map.keys())}, parsed {sorted(servers.keys())})"
            )
        for sname, std_srv in servers.items():
            py_srv = py_map.get(sname)
            if py_srv is None:
                py_srv = {}
            if not isinstance(py_srv, dict):
                raise ValueError(f"mcp_servers.{sname} is not a YAML mapping")
            if any(not isinstance(k, str) for k in py_srv.keys()):
                raise ValueError(f"mcp_servers.{sname} contains a non-string YAML key; quote it explicitly")
            for fld in ("command", "args", "url", "enabled", "disabled", "env", "cwd"):
                in_py = fld in py_srv
                in_std = fld in std_srv
                if in_py != in_std:
                    raise ValueError(f"YAML parser disagreement on mcp_servers.{sname}.{fld} presence")
                if in_py:
                    pv, sv = py_srv[fld], std_srv[fld]
                    if type(pv) is not type(sv):
                        raise ValueError(
                            f"YAML parser disagreement on mcp_servers.{sname}.{fld} (type {type(pv).__name__} vs {type(sv).__name__})"
                        )
                    if isinstance(pv, dict) and isinstance(sv, dict):
                        if any(not isinstance(k, str) for k in pv.keys()):
                            raise ValueError(f"mcp_servers.{sname}.{fld} contains a non-string YAML key")
                        if set(pv.keys()) != set(sv.keys()):
                            raise ValueError(f"YAML parser disagreement on mcp_servers.{sname}.{fld} keys")
                        type_diffs = [
                            f"{ek} ({type(pv[ek]).__name__} vs {type(sv[ek]).__name__})"
                            for ek in sorted(pv.keys())
                            if type(pv[ek]) is not type(sv[ek])
                        ]
                        if type_diffs:
                            raise ValueError(
                                f"YAML parser disagreement on mcp_servers.{sname}.{fld} types: {', '.join(type_diffs)}"
                            )
                        if pv != sv:
                            raise ValueError(f"YAML parser disagreement on mcp_servers.{sname}.{fld} value")
                    elif pv != sv:
                        raise ValueError(f"YAML parser disagreement on mcp_servers.{sname}.{fld} value")
    return servers


def _normalize_env_cwd(raw_env, raw_cwd) -> tuple[dict[str, str] | None, str | None, str]:
    """Validate optional server env mapping and working directory."""
    errs: list[str] = []
    env_out: dict[str, str] | None = None
    if raw_env is not None:
        if not isinstance(raw_env, dict) or not all(isinstance(k, str) and isinstance(v, str) for k, v in raw_env.items()):
            errs.append("configured env must map string keys to string values")
        else:
            env_out = dict(raw_env)
    cwd_out: str | None = None
    if raw_cwd is not None and raw_cwd != "":
        if not isinstance(raw_cwd, str):
            errs.append("configured cwd must be a string path")
        else:
            cwd_out = str(Path(raw_cwd).expanduser())
    return env_out, cwd_out, "; ".join(errs)


def _build_registered(
    *,
    entry: McpEntry,
    command: str | None,
    args: list[str] | None,
    transport: str | None,
    enabled: bool,
    raw_env=None,
    raw_cwd=None,
    detail: str = "",
) -> RegisteredServer:
    found_inst = _extract_instance_from_args(args)
    state = "owned" if (found_inst is not None and found_inst == str(entry.instance.resolve())) else "other"
    env_map, cwd_val, env_err = _normalize_env_cwd(raw_env, raw_cwd)
    return RegisteredServer(
        state=state,
        command=command,
        args=args,
        transport=transport,
        enabled=enabled,
        instance=found_inst,
        env=env_map,
        cwd=cwd_val,
        env_error=env_err,
        detail=detail,
    )


def _inspect_json_entry(harness: str, path: Path, entry: McpEntry) -> RegisteredServer:
    if path.is_symlink():
        return RegisteredServer(state="error", detail=f"{path} is a symlink")
    if not path.is_file():
        return RegisteredServer(state="absent", detail="config file not created yet")
    try:
        raw = path.read_text(encoding="utf-8")
        data = json.loads(raw) if raw.strip() else {}
    except (OSError, ValueError) as exc:
        return RegisteredServer(state="error", detail=f"invalid JSON: {exc}")
    if not isinstance(data, dict):
        return RegisteredServer(state="error", detail="config root is not a JSON object")
    servers = data.get("mcpServers")
    if servers is None:
        return RegisteredServer(state="absent", detail=f"mcpServers.{entry.name} absent")
    if not isinstance(servers, dict):
        return RegisteredServer(state="error", detail="mcpServers is not a JSON object")
    if entry.name not in servers:
        return RegisteredServer(state="absent", detail=f"mcpServers.{entry.name} absent")
    stored = servers[entry.name]
    if not isinstance(stored, dict):
        return RegisteredServer(state="error", detail=f"mcpServers.{entry.name} is not a JSON object")

    if harness == "t3":
        enabled = stored.get("enabled") is True
        tr = stored.get("transport")
        if not isinstance(tr, dict):
            return RegisteredServer(state="error", detail="T3 entry missing transport object")
        tr_type = tr.get("type") if isinstance(tr.get("type"), str) else None
        cmd = tr.get("command") if isinstance(tr.get("command"), str) else None
        args = tr.get("args") if isinstance(tr.get("args"), list) and all(isinstance(x, str) for x in tr.get("args")) else None
        return _build_registered(
            entry=entry,
            command=cmd,
            args=args,
            transport=tr_type,
            enabled=enabled,
            raw_env=tr.get("env"),
            raw_cwd=tr.get("cwd"),
        )

    enabled = stored.get("disabled") is not True and stored.get("enabled", True) is not False
    cmd = stored.get("command") if isinstance(stored.get("command"), str) else None
    args = stored.get("args") if isinstance(stored.get("args"), list) and all(isinstance(x, str) for x in stored.get("args")) else None
    raw_type = stored.get("type")
    if isinstance(raw_type, str):
        tr_type = raw_type
    elif (stored.get("url") or stored.get("serverUrl")) and not cmd:
        tr_type = "http"
    else:
        tr_type = "stdio"
    return _build_registered(
        entry=entry,
        command=cmd,
        args=args,
        transport=tr_type,
        enabled=enabled,
        raw_env=stored.get("env"),
        raw_cwd=stored.get("cwd"),
    )


def _inspect_toml_server(path: Path, entry: McpEntry) -> RegisteredServer:
    """Inspect `[mcp_servers.<name>]` from Codex or Grok TOML config strictly."""
    try:
        data = tomllib.loads(path.read_text(encoding="utf-8"))
    except (OSError, tomllib.TOMLDecodeError) as exc:
        return RegisteredServer(state="error", detail=f"invalid TOML in {path}: {exc}")
    servers = data.get("mcp_servers")
    if servers is None:
        return RegisteredServer(state="absent", detail=f"{entry.name} absent from {path}")
    if not isinstance(servers, dict):
        return RegisteredServer(state="error", detail=f"mcp_servers in {path} is not a table")
    if entry.name not in servers:
        return RegisteredServer(state="absent", detail=f"{entry.name} absent from {path}")
    srv = servers[entry.name]
    if not isinstance(srv, dict):
        return RegisteredServer(state="error", detail=f"mcp_servers.{entry.name} is not a table")
    enabled_raw = srv.get("enabled", True)
    enabled = enabled_raw is True and srv.get("disabled") is not True
    cmd = srv.get("command") if isinstance(srv.get("command"), str) else None
    raw_args = srv.get("args")
    args = list(raw_args) if isinstance(raw_args, list) and all(isinstance(x, str) for x in raw_args) else None
    tr_type = "http" if (srv.get("url") and not cmd) else (srv.get("type") if isinstance(srv.get("type"), str) else "stdio")
    return _build_registered(
        entry=entry,
        command=cmd,
        args=args,
        transport=tr_type,
        enabled=enabled,
        raw_env=srv.get("env"),
        raw_cwd=srv.get("cwd"),
    )


def _inspect_cli_registration(harness: str, exe: str | None, entry: McpEntry) -> RegisteredServer:
    """Inspect exact target-scope registration for CLI-managed harnesses (fails closed on errors)."""
    if harness == "gemini":
        return _inspect_json_entry("gemini", _gemini_settings_path(), entry)

    if harness == "claude":
        # User scope (`--scope user`) lives strictly in ~/.claude.json top-level mcpServers.
        return _inspect_json_entry("claude", _claude_user_config_path(), entry)

    if harness == "hermes":
        hpath = _hermes_config_path()
        if hpath.is_symlink():
            return RegisteredServer(state="error", detail=f"{hpath} is a symlink")
        if not hpath.is_file():
            return RegisteredServer(state="absent", detail=f"{hpath} not found")
        try:
            servers = _parse_hermes_mcp_servers(hpath.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            return RegisteredServer(state="error", detail=f"cannot parse {hpath}: {exc}")
        srv = servers.get(entry.name)
        if srv is None:
            return RegisteredServer(state="absent", detail=f"{entry.name} absent from {hpath}")
        enabled = srv.get("disabled") is not True and srv.get("enabled", True) is not False
        cmd = srv.get("command") if isinstance(srv.get("command"), str) else None
        raw_args = srv.get("args")
        args = list(raw_args) if isinstance(raw_args, list) and all(isinstance(x, str) for x in raw_args) else None
        tr_type = "http" if (srv.get("url") and not cmd) else "stdio"
        return _build_registered(
            entry=entry,
            command=cmd,
            args=args,
            transport=tr_type,
            enabled=enabled,
            raw_env=srv.get("env"),
            raw_cwd=srv.get("cwd"),
        )

    if harness == "codex":
        cpath = _codex_config_path()
        if cpath.is_file():
            from_file = _inspect_toml_server(cpath, entry)
            if from_file.state != "absent":
                return from_file
        if not exe:
            return RegisteredServer(state="absent", detail="codex config absent")
        res = _run_cmd([exe, "mcp", "get", entry.name, "--json"])
        if res.returncode == 0:
            try:
                data = json.loads(res.stdout)
            except ValueError as exc:
                return RegisteredServer(state="error", detail=f"codex mcp get returned non-JSON: {exc}")
            if not isinstance(data, dict):
                return RegisteredServer(state="error", detail="codex mcp get JSON is not an object")
            enabled = data.get("enabled", True) is True
            tr = data.get("transport") if isinstance(data.get("transport"), dict) else {}
            tr_type = tr.get("type") if isinstance(tr.get("type"), str) else None
            cmd = tr.get("command") if isinstance(tr.get("command"), str) else None
            raw_args = tr.get("args")
            args = list(raw_args) if isinstance(raw_args, list) and all(isinstance(x, str) for x in raw_args) else None
            return _build_registered(
                entry=entry,
                command=cmd,
                args=args,
                transport=tr_type,
                enabled=enabled,
                raw_env=tr.get("env"),
                raw_cwd=tr.get("cwd"),
            )
        err = (res.stderr + "\n" + res.stdout).strip()
        if re.search(r"\bno mcp server named\b", err, re.IGNORECASE) and not re.search(
            r"\b(?:unknown option|unrecognized|configuration file|invalid|parse error)\b", err, re.IGNORECASE
        ):
            return RegisteredServer(state="absent", detail=f"{entry.name} not registered in codex")
        return RegisteredServer(state="error", detail=f"codex inspection failed: {err[:160]}")

    if harness == "grok":
        gpath = _grok_config_path()
        if gpath.is_file():
            return _inspect_toml_server(gpath, entry)
        if not exe:
            return RegisteredServer(state="absent", detail="grok config absent")
        res = _run_cmd([exe, "mcp", "doctor", entry.name, "--json"])
        if res.returncode == 0:
            try:
                data = json.loads(res.stdout)
            except ValueError as exc:
                return RegisteredServer(state="error", detail=f"grok mcp doctor returned non-JSON: {exc}")
            if not isinstance(data, dict):
                return RegisteredServer(state="error", detail="grok mcp doctor JSON is not an object")
            # Confirm whether user-scoped ~/.grok/config.toml holds the server (doctor aggregates other tools too).
            sources = data.get("sources")
            if isinstance(sources, list):
                grok_src = [s for s in sources if isinstance(s, dict) and ".grok/config.toml" in str(s.get("path") or "")]
                if grok_src and (grok_src[0].get("status") or {}).get("server_count") == 0:
                    return RegisteredServer(state="absent", detail="not in ~/.grok/config.toml")
            return RegisteredServer(state="error", detail="grok user config missing; cannot verify ownership safely")
        err = (res.stderr + "\n" + res.stdout).strip()
        if re.search(r"\b(?:no mcp server|server .* not found|no server named)\b", err, re.IGNORECASE) and not re.search(
            r"\b(?:file not found|unknown option|unrecognized|invalid|parse error|config)\b", err, re.IGNORECASE
        ):
            return RegisteredServer(state="absent", detail=f"{entry.name} not registered in grok")
        return RegisteredServer(state="error", detail=f"grok inspection failed: {err[:160]}")

    return RegisteredServer(state="error", detail=f"unsupported harness {harness!r}")


def _validate_registered_server(
    harness: str,
    reg: RegisteredServer,
    entry: McpEntry,
    *,
    path: Path | None = None,
    smoke_cache: dict[tuple, dict] | None = None,
) -> dict:
    """Validate ownership, enabled state, stdio transport, exact args, env/cwd, and real MCP handshake."""
    base = {"harness": harness, **({"path": str(path)} if path else {})}
    if reg.state == "absent":
        return {**base, "status": "missing", "detail": reg.detail or f"{entry.name} not registered"}
    if reg.state == "error":
        return {**base, "status": "broken", "detail": reg.detail or "failed to inspect config"}
    if reg.state == "other":
        return {**base, "status": "mismatch", "detail": f"points to different instance ({reg.instance})"}

    if not reg.enabled:
        return {**base, "status": "broken", "detail": f"{entry.name} is disabled in {harness}"}
    if reg.transport not in (None, "stdio"):
        return {**base, "status": "broken", "detail": f"unexpected transport {reg.transport!r} (expected 'stdio')"}
    if reg.env_error:
        return {**base, "status": "broken", "detail": reg.env_error}
    if reg.cwd and not Path(reg.cwd).is_dir():
        return {**base, "status": "broken", "detail": f"configured cwd does not exist ({reg.cwd!r})"}
    expected_args = ["serve", "--instance", str(entry.instance.resolve())]
    if reg.args != expected_args:
        return {**base, "status": "broken", "detail": f"configured args {reg.args!r} do not match expected {expected_args!r}"}

    # M3: Resolve and launch the registered command STRICTLY under its effective registered env & cwd!
    resolved_cmd, cmd_err = _resolve_registered_executable(reg.command, extra_env=reg.env, cwd=reg.cwd)
    if not resolved_cmd:
        return {**base, "status": "broken", "detail": cmd_err}
    env_items = tuple(sorted((reg.env or {}).items()))
    cwd_key = reg.cwd or ""
    cache = smoke_cache if smoke_cache is not None else {}
    cache_key = (reg.command, resolved_cmd, tuple(expected_args), env_items, cwd_key)
    smoke_res = cache.get(cache_key)
    if smoke_res is None:
        smoke_res = smoke_test_mcp(
            McpEntry(name=entry.name, command=str(reg.command), args=tuple(expected_args), instance=entry.instance),
            extra_env=reg.env,
            cwd=reg.cwd,
        )
        cache[cache_key] = smoke_res
    if not smoke_res.get("ok"):
        return {
            **base,
            "status": "broken",
            "detail": f"registered command failed MCP stdio handshake ({smoke_res.get('error', 'handshake failed')})",
        }
    return {**base, "status": "configured", "detail": f"{entry.name} verified (enabled, stdio, command + instance)"}


def inspect_json_harnesses(
    entry: McpEntry,
    *,
    smoke_cache: dict[tuple, dict] | None = None,
) -> list[dict]:
    """Read back configured JSON harness files for doctor verification."""
    checks: list[dict] = []
    home = Path.home()
    candidates = [
        ("antigravity", (home / ".gemini" / "antigravity").is_dir() or (home / ".gemini" / "config").is_dir(), _antigravity_mcp_path()),
        ("t3", (home / ".t3" / "userdata").is_dir(), _t3_settings_path()),
        ("cursor", (home / ".cursor").is_dir(), _cursor_mcp_path()),
        ("gemini", bool(shutil.which("gemini")), _gemini_settings_path()),
    ]
    cache = smoke_cache if smoke_cache is not None else {}
    for harness, installed, path in candidates:
        if not installed:
            continue
        reg = _inspect_json_entry(harness, path, entry)
        checks.append(_validate_registered_server(harness, reg, entry, path=path, smoke_cache=cache))
    return checks


def inspect_cli_harnesses(
    entry: McpEntry,
    *,
    smoke_cache: dict[tuple, dict] | None = None,
) -> list[dict]:
    """Inspect CLI-managed harnesses (codex, claude, hermes, grok) honestly for doctor."""
    checks: list[dict] = []
    home = Path.home()
    cache = smoke_cache if smoke_cache is not None else {}
    dir_map = {
        "codex": Path(os.environ.get("CODEX_HOME") or (home / ".codex")).expanduser(),
        "claude": Path(os.environ.get("CLAUDE_CONFIG_DIR") or (home / ".claude")).expanduser(),
        "hermes": Path(os.environ.get("HERMES_HOME") or (home / ".hermes")).expanduser(),
        "grok": home / ".grok",
    }
    for harness in ("codex", "claude", "hermes", "grok"):
        exe = shutil.which(harness)
        dir_exists = dir_map[harness].is_dir()
        if not exe and not dir_exists:
            continue
        reg = _inspect_cli_registration(harness, exe, entry)
        if reg.state == "absent" and not exe:
            checks.append({"harness": harness, "status": "unchecked", "detail": f"{dir_map[harness]} exists but `{harness}` CLI not on PATH"})
            continue
        checks.append(_validate_registered_server(harness, reg, entry, smoke_cache=cache))
    return checks


def call_mcp_stdio(
    entry: McpEntry,
    calls: list[tuple[str, dict]],
    *,
    timeout: float = 15.0,
    extra_env: dict[str, str] | None = None,
    cwd: str | None = None,
) -> dict:
    """Spawn the configured MCP server binary over stdio (with registered env & cwd) and run tool calls."""
    requests: list[dict] = [
        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-03-26", "capabilities": {}, "clientInfo": {"name": "brill-brain-smoke", "version": "0.1"}}},
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}},
    ]
    for idx, (tname, targs) in enumerate(calls, start=3):
        requests.append({"jsonrpc": "2.0", "id": idx, "method": "tools/call", "params": {"name": tname, "arguments": targs}})

    stdin_payload = "".join(json.dumps(r) + "\n" for r in requests)
    run_env = {**os.environ, **extra_env} if extra_env else None
    try:
        proc = subprocess.run(
            [entry.command, *entry.args],
            input=stdin_payload,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
            env=run_env,
            cwd=cwd or None,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}", "results": []}

    if proc.returncode != 0:
        return {"ok": False, "error": f"exit {proc.returncode}: {(proc.stderr or proc.stdout).strip()[:200]}", "results": []}

    responses: dict[int, dict] = {}
    for line in proc.stdout.splitlines():
        if not line.strip():
            continue
        try:
            msg = json.loads(line)
        except ValueError:
            continue
        if isinstance(msg, dict) and isinstance(msg.get("id"), int):
            responses[msg["id"]] = msg

    init_ok = "result" in responses.get(1, {}) and "serverInfo" in responses[1]["result"]
    tools = ((responses.get(2, {}).get("result") or {}).get("tools")) or []
    tool_names = [t.get("name") for t in tools if isinstance(t, dict)]
    call_results: list[dict] = []
    all_calls_ok = True
    for idx, (tname, _targs) in enumerate(calls, start=3):
        res = responses.get(idx, {}).get("result") or {}
        is_err = bool(res.get("isError")) or not res.get("content")
        text = (res.get("content") or [{}])[0].get("text", "") if res.get("content") else ""
        if is_err:
            all_calls_ok = False
        call_results.append({"tool": tname, "isError": is_err, "text": text})

    return {
        "ok": init_ok and ("toc" in tool_names) and ("search" in tool_names) and all_calls_ok,
        "tools": tool_names,
        "results": call_results,
    }


def smoke_test_mcp(
    entry: McpEntry,
    *,
    timeout: float = 15.0,
    extra_env: dict[str, str] | None = None,
    cwd: str | None = None,
) -> dict:
    res = call_mcp_stdio(entry, [("toc", {})], timeout=timeout, extra_env=extra_env, cwd=cwd)
    toc_text = res["results"][0]["text"] if res.get("results") else ""
    return {
        "ok": res["ok"],
        "tools": res.get("tools", []),
        "toc_bytes": len(toc_text.encode("utf-8")),
        **({"error": res["error"]} if "error" in res else {}),
    }


def _run_cmd(argv: list[str]) -> subprocess.CompletedProcess:
    try:
        return subprocess.run(argv, capture_output=True, text=True, timeout=60, check=False, stdin=subprocess.DEVNULL)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return subprocess.CompletedProcess(argv, 127, "", f"{type(exc).__name__}: {exc}")


def _hermes_server_block(entry: McpEntry, indent: str = "  ") -> list[str]:
    """Render one JSON-safe YAML server block inside Hermes `mcp_servers:`."""
    key_yaml = json.dumps(entry.name) if re.search(r"[^A-Za-z0-9_-]", entry.name) else entry.name
    sub = indent + "  "
    item = sub + "  "
    lines = [
        f"{indent}{key_yaml}:",
        f"{sub}command: {json.dumps(entry.command)}",
        f"{sub}args:",
        *(f"{item}- {json.dumps(a)}" for a in entry.args),
        f"{sub}enabled: true",
    ]
    return lines


def _owned_hermes_is_valid(reg: RegisteredServer, entry: McpEntry) -> bool:
    """Return True iff an owned Hermes registration already matches entry AND passes effective env/cwd validation."""
    if (
        reg.state != "owned"
        or not reg.enabled
        or reg.transport not in (None, "stdio")
        or reg.env_error
        or reg.args != list(entry.args)
    ):
        return False
    if reg.cwd and not Path(reg.cwd).is_dir():
        return False
    resolved_cmd, _ = _resolve_registered_executable(reg.command, extra_env=reg.env, cwd=reg.cwd)
    if not resolved_cmd or resolved_cmd != _resolve_executable_path(entry.command):
        return False
    if reg.env or reg.cwd:
        smoke = smoke_test_mcp(
            McpEntry(name=entry.name, command=str(reg.command), args=tuple(entry.args), instance=entry.instance),
            extra_env=reg.env,
            cwd=reg.cwd,
        )
        if not smoke.get("ok"):
            return False
    return True


def _extract_preserved_hermes_props(
    owned_body_lines: list[str],
    *,
    drop_keys: set[str],
    target_prop_indent: str,
) -> list[str]:
    """Preserve valid unrelated properties (e.g. env, cwd, timeout) when repairing an owned Hermes server block."""
    orig_prop_indent: int | None = None
    for ln in owned_body_lines:
        s = ln.strip()
        if s and not s.startswith("#"):
            orig_prop_indent = len(ln) - len(ln.lstrip(" "))
            break
    if orig_prop_indent is None:
        return []
    kept: list[str] = []
    keep_cur = False
    for ln in owned_body_lines:
        s = ln.strip()
        if not s:
            if keep_cur:
                kept.append(ln)
            continue
        bind = len(ln) - len(ln.lstrip(" "))
        if bind == orig_prop_indent and not (s == "-" or s.startswith("- ") or s.startswith("#")):
            kv = _split_yaml_kv(s)
            if kv is not None:
                key = _parse_yaml_scalar(kv[0])
                keep_cur = key not in drop_keys
        if keep_cur:
            if bind >= orig_prop_indent:
                kept.append(target_prop_indent + ln[orig_prop_indent:])
            else:
                kept.append(ln)
    while kept and kept[-1] == "":
        kept.pop()
    return kept


def _compute_hermes_drop_keys(reg: RegisteredServer, entry: McpEntry) -> set[str]:
    """Compute which keys must be regenerated/dropped when repairing an existing owned Hermes server block."""
    drop = {"command", "args", "enabled", "disabled", "url"}
    if "env" in reg.env_error:
        drop.add("env")
    if "cwd" in reg.env_error or (reg.cwd and not Path(reg.cwd).is_dir()):
        drop.add("cwd")

    keep_env = reg.env if ("env" not in drop and reg.env) else None
    keep_cwd = reg.cwd if ("cwd" not in drop and reg.cwd) else None
    if keep_env or keep_cwd:
        def _works(e_val, c_val) -> bool:
            rcmd, _ = _resolve_registered_executable(entry.command, extra_env=e_val, cwd=c_val)
            if not rcmd:
                return False
            return bool(smoke_test_mcp(entry, extra_env=e_val, cwd=c_val).get("ok"))

        if not _works(keep_env, keep_cwd):
            if keep_env and keep_cwd:
                env_ok = _works(keep_env, None)
                cwd_ok = _works(None, keep_cwd)
                if not env_ok:
                    drop.add("env")
                if not cwd_ok:
                    drop.add("cwd")
                if env_ok and cwd_ok:
                    drop.update({"env", "cwd"})
            elif keep_env:
                drop.add("env")
            elif keep_cwd:
                drop.add("cwd")
    return drop


def _merge_hermes_yaml(path: Path, entry: McpEntry, *, remove: bool, dry_run: bool) -> dict:
    """Safely add, update, or remove one owned server in Hermes config.yaml without touching other sections."""
    if path.is_symlink():
        return {"action": "incomplete", "path": str(path), "message": f"{path} is a symlink; edit target manually"}

    reg = _inspect_cli_registration("hermes", None, entry)
    if reg.state == "error":
        return {"action": "incomplete", "path": str(path), "message": f"cannot inspect {path}: {reg.detail}"}

    if remove:
        if reg.state == "absent":
            return {"action": "unchanged", "path": str(path), "message": "not configured"}
        if reg.state == "other":
            return {
                "action": "unchanged",
                "path": str(path),
                "message": f"kept existing {entry.name} in {path} (belongs to different instance {reg.instance})",
            }
        change_desc = f"remove mcp_servers.{entry.name} from {path}"
    else:
        if reg.state == "other":
            return {
                "action": "conflict",
                "path": str(path),
                "message": f"refused to overwrite mcp_servers.{entry.name} in {path} belonging to different instance ({reg.instance}); use a distinct --name",
            }
        if _owned_hermes_is_valid(reg, entry):
            return {"action": "unchanged", "path": str(path), "message": "already configured"}
        change_desc = f"set mcp_servers.{entry.name} in {path}"

    if dry_run:
        return {"action": "planned", "path": str(path), "message": change_desc}

    existing_text = path.read_text(encoding="utf-8") if path.is_file() else ""
    has_bom = existing_text.startswith("\ufeff")
    body_text = existing_text[1:] if has_bom else existing_text
    had_eof_nl = body_text.endswith("\n") if body_text else True
    before_yaml_ok, before_py_doc, before_py_err = _optional_pyyaml_load(existing_text) if existing_text.strip() else (False, {}, "")
    if before_yaml_ok and before_py_err:
        return {"action": "incomplete", "path": str(path), "message": f"invalid YAML in {path}"}
    lines = body_text.splitlines()

    # Locate top-level `mcp_servers` key bounds [mcp_start, mcp_end) matching unquoted or quoted keys!
    mcp_start: int | None = None
    mcp_inline_empty = False
    mcp_comment = ""
    mcp_end: int = len(lines)
    for i, raw in enumerate(lines):
        s = raw.strip()
        if not s or s.startswith("#"):
            continue
        ind = len(raw) - len(raw.lstrip(" "))
        if mcp_start is None:
            if ind == 0 and not (s == "-" or s.startswith("- ")):
                kv = _split_yaml_kv(s)
                if kv is not None and _parse_yaml_scalar(kv[0]) == "mcp_servers":
                    v_clean = _strip_yaml_comment(kv[1])
                    mcp_comment = _extract_yaml_comment(kv[1])
                    mcp_start = i
                    if re.match(r"^(?:\{\s*\}|null|~)$", v_clean):
                        mcp_inline_empty = True
                        mcp_end = i + 1
                        break
        elif ind == 0:
            mcp_end = i
            break

    # Remove or repair owned entry sub-block inside [mcp_start + 1, mcp_end), preserving valid settings, root footers, and trailing blanks!
    appended_at_eof = False
    if mcp_start is not None and not mcp_inline_empty:
        body = list(lines[mcp_start + 1 : mcp_end])
        trailing_tail: list[str] = []
        while body and (body[-1] == "" or (body[-1].startswith("#") and not body[-1].startswith(" "))):
            trailing_tail.append(body.pop())
        trailing_tail.reverse()
        srv_indent: int | None = None
        for b in body:
            bs = b.strip()
            if bs and not bs.startswith("#"):
                srv_indent = len(b) - len(b.lstrip(" "))
                break
        new_body: list[str] = []
        existing_owned_body: list[str] = []
        skipping = False
        for b in body:
            bs = b.strip()
            bind = len(b) - len(b.lstrip(" "))
            if bs.startswith("#") and bind < (srv_indent if srv_indent is not None else 1):
                skipping = False
            elif bs and not bs.startswith("#") and srv_indent is not None and bind == srv_indent:
                kv = _split_yaml_kv(bs)
                if kv is not None and _parse_yaml_scalar(kv[0]) == entry.name:
                    skipping = True
                    continue
                skipping = False
            if skipping:
                existing_owned_body.append(b)
            else:
                new_body.append(b)
        ind_str = " " * (srv_indent if srv_indent is not None else 2)
        if not remove:
            block = _hermes_server_block(entry, indent=ind_str)
            if existing_owned_body:
                drop_keys = _compute_hermes_drop_keys(reg, entry)
                preserved = _extract_preserved_hermes_props(
                    existing_owned_body,
                    drop_keys=drop_keys,
                    target_prop_indent=ind_str + "  ",
                )
                block.extend(preserved)
            new_body.extend(block)
        has_children = any(b.strip() and not b.strip().startswith("#") for b in new_body)
        if remove and not has_children:
            # L1/L2: Preserve original inline comment, root footer comments, and untouched trailing blank lines!
            new_lines = lines[:mcp_start] + [f"mcp_servers: {{}}{mcp_comment}"] + trailing_tail + lines[mcp_end:]
        else:
            new_lines = lines[: mcp_start + 1] + new_body + trailing_tail + lines[mcp_end:]
    elif mcp_start is not None and mcp_inline_empty:
        if remove:
            new_lines = lines
        else:
            new_lines = lines[:mcp_start] + [f"mcp_servers:{mcp_comment}", *_hermes_server_block(entry)] + lines[mcp_end:]
    else:
        if remove:
            new_lines = lines
        else:
            # Low: Insert new mcp_servers mapping BEFORE existing root footer comments and trailing blank lines!
            prefix = list(lines)
            trailing_tail = []
            has_any_key = any(ln.strip() and not ln.strip().startswith("#") for ln in prefix)
            if has_any_key:
                while prefix and (prefix[-1] == "" or (prefix[-1].startswith("#") and not prefix[-1].startswith(" "))):
                    trailing_tail.append(prefix.pop())
            else:
                while prefix and prefix[-1] == "":
                    trailing_tail.append(prefix.pop())
            trailing_tail.reverse()
            appended_at_eof = len(trailing_tail) == 0
            new_lines = [*prefix, "mcp_servers:", *_hermes_server_block(entry), *trailing_tail]

    eof_suffix = "\n" if (had_eof_nl or appended_at_eof or not body_text) else ""
    rendered = ("\ufeff" if has_bom else "") + "\n".join(new_lines) + eof_suffix
    # Validate strict round-trip parse AND independent PyYAML check (when installed) BEFORE touching disk!
    try:
        parsed = _parse_hermes_mcp_servers(rendered)
    except ValueError as exc:
        return {"action": "incomplete", "path": str(path), "message": f"rendered {path} failed YAML verification ({exc})"}
    after_yaml_ok, after_py_doc, after_py_err = _optional_pyyaml_load(rendered)
    if after_yaml_ok:
        if after_py_err or not isinstance(after_py_doc, dict):
            return {"action": "incomplete", "path": str(path), "message": f"rendered {path} failed independent YAML parse ({after_py_err})"}
        if before_yaml_ok and isinstance(before_py_doc, dict):
            # Guarantee every unrelated top-level key and every unrelated server entry survived intact!
            for k, v in before_py_doc.items():
                if k != "mcp_servers" and after_py_doc.get(k) != v:
                    return {"action": "incomplete", "path": str(path), "message": f"rendered {path} altered unrelated top-level key {k!r}"}
            before_srvs = before_py_doc.get("mcp_servers") or {}
            after_srvs = after_py_doc.get("mcp_servers") or {}
            if isinstance(before_srvs, dict) and isinstance(after_srvs, dict):
                for sk, sv in before_srvs.items():
                    if sk != entry.name and after_srvs.get(sk) != sv:
                        return {"action": "incomplete", "path": str(path), "message": f"rendered {path} altered unrelated server {sk!r}"}
    if remove:
        if entry.name in parsed:
            return {"action": "incomplete", "path": str(path), "message": f"failed to remove {entry.name} cleanly from {path}"}
    else:
        got = parsed.get(entry.name)
        if not (isinstance(got, dict) and got.get("command") == entry.command and got.get("args") == list(entry.args)):
            return {"action": "incomplete", "path": str(path), "message": f"rendered {path} failed round-trip verification"}

    # M1: Preserve private file permissions on atomic replacement (default 0600 for new Hermes config.yaml).
    orig_mode = stat.S_IMODE(path.stat().st_mode) if path.exists() else 0o600
    if path.exists():
        stamp = utc_now().replace(":", "").replace("-", "")
        backup = path.with_name(f"{path.name}.brill-brain-bak-{stamp}-{secrets.token_hex(3)}")
        shutil.copy2(path, backup)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{secrets.token_hex(3)}.tmp")
    tmp.write_text(rendered, encoding="utf-8")
    os.chmod(tmp, orig_mode)
    os.replace(tmp, path)
    return {"action": "removed" if remove else "written", "path": str(path), "message": change_desc}


def _merge_json_server(
    path: Path,
    entry: McpEntry,
    server_value: dict,
    *,
    remove: bool,
    dry_run: bool,
) -> dict:
    if path.is_symlink():
        return {"action": "incomplete", "path": str(path), "message": f"{path} is a symlink; edit the target file manually"}
    if path.exists():
        try:
            raw = path.read_text(encoding="utf-8")
            data = json.loads(raw) if raw.strip() else {}
        except (OSError, ValueError) as exc:
            return {"action": "incomplete", "path": str(path), "message": f"{path} is not valid JSON ({exc})"}
        if not isinstance(data, dict):
            return {"action": "incomplete", "path": str(path), "message": f"{path} root is not a JSON object"}
    else:
        data = {}

    servers = data.get("mcpServers")
    if servers is None:
        servers = {}
    if not isinstance(servers, dict):
        return {"action": "incomplete", "path": str(path), "message": f"{path} mcpServers is not an object"}

    existing = servers.get(entry.name)
    if remove:
        if existing is None:
            return {"action": "unchanged", "path": str(path), "message": "not configured"}
        if not _owns_json_entry(existing, entry.instance):
            return {
                "action": "unchanged",
                "path": str(path),
                "message": f"kept existing mcpServers.{entry.name} (belongs to different instance {_extract_entry_instance(existing)})",
            }
        after_servers = {k: v for k, v in servers.items() if k != entry.name}
        change_desc = f"remove mcpServers.{entry.name} from {path}"
    else:
        if existing is not None and existing != server_value and not _owns_json_entry(existing, entry.instance):
            return {
                "action": "conflict",
                "path": str(path),
                "message": f"refused to overwrite mcpServers.{entry.name} belonging to different instance ({_extract_entry_instance(existing)}); use a distinct --name",
            }
        if existing == server_value:
            return {"action": "unchanged", "path": str(path), "message": "already configured"}
        after_servers = {**servers, entry.name: server_value}
        change_desc = f"set mcpServers.{entry.name} in {path}"

    if dry_run:
        return {"action": "planned", "path": str(path), "message": change_desc}

    after = {**data, "mcpServers": after_servers}
    orig_mode = stat.S_IMODE(path.stat().st_mode) if path.exists() else None
    if path.exists():
        stamp = utc_now().replace(":", "").replace("-", "")
        backup = path.with_name(f"{path.name}.brill-brain-bak-{stamp}-{secrets.token_hex(3)}")
        shutil.copy2(path, backup)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{secrets.token_hex(3)}.tmp")
    tmp.write_text(json.dumps(after, indent=2) + "\n", encoding="utf-8")
    if orig_mode is not None:
        os.chmod(tmp, orig_mode)
    os.replace(tmp, path)
    return {"action": "removed" if remove else "written", "path": str(path), "message": change_desc}


def _cli_entry_state(harness: str, exe: str, entry: McpEntry) -> str:
    """Return 'owned', 'other', 'absent', or 'error' for a CLI-managed harness."""
    return _inspect_cli_registration(harness, exe, entry).state


def _connect_cli(harness: str, entry: McpEntry, *, remove: bool, dry_run: bool) -> dict:
    exe = shutil.which(harness)
    if exe is None:
        return {
            "harness": harness,
            "status": "incomplete",
            "method": "print",
            "message": f"{harness} CLI not found on PATH; add MCP entry manually",
            "snippet": entry.std_snippet(),
        }
    plans = {
        "claude": (
            ["mcp", "add", "--transport", "stdio", "--scope", "user", entry.name, "--", entry.command, *entry.args],
            ["mcp", "remove", "--scope", "user", entry.name],
        ),
        "codex": (
            ["mcp", "add", entry.name, "--", entry.command, *entry.args],
            ["mcp", "remove", entry.name],
        ),
        "gemini": (
            ["mcp", "add", "-s", "user", entry.name, entry.command, "--", *entry.args],
            ["mcp", "remove", "-s", "user", entry.name],
        ),
        "grok": (
            ["mcp", "add", "-s", "user", entry.name, entry.command, "--", *entry.args],
            ["mcp", "remove", "-s", "user", entry.name],
        ),
        "hermes": (
            ["mcp", "add", entry.name, "--command", entry.command, "--args", *entry.args],
            ["mcp", "remove", entry.name],
        ),
    }
    add_args, rm_args = plans[harness]
    if dry_run:
        cmd_preview = " ".join(shlex.quote(a) for a in (rm_args if remove else add_args))
        return {
            "harness": harness,
            "status": "planned",
            "method": "cli",
            "message": f"would run `{harness} {cmd_preview}`",
        }

    reg = _inspect_cli_registration(harness, exe, entry)
    state = reg.state

    # H2: Fail closed on inspection errors for BOTH add and remove!
    if state == "error":
        return {
            "harness": harness,
            "status": "failed",
            "method": "cli",
            "message": f"could not inspect {harness} MCP config safely ({reg.detail}); aborting without modifying config",
        }

    if remove:
        if state == "absent":
            return {"harness": harness, "status": "unchanged", "method": "cli", "message": "not configured"}
        if state == "other":
            return {
                "harness": harness,
                "status": "unchanged",
                "method": "cli",
                "message": f"kept existing {entry.name} in {harness} (belongs to different brain instance {reg.instance})",
            }
        done = _run_cmd([exe, *rm_args])
        if done.returncode == 0:
            after = _inspect_cli_registration(harness, exe, entry)
            # M2: Require confirmed absence (fail if post-remove readback errors or still sees an entry!)
            if after.state != "absent":
                return {
                    "harness": harness,
                    "status": "failed",
                    "method": "cli",
                    "message": f"{harness} mcp remove exited 0 but post-remove check returned {after.state} ({after.detail})",
                }
            return {"harness": harness, "status": "removed", "method": "cli", "message": f"removed from {harness}"}
        return {
            "harness": harness,
            "status": "failed",
            "method": "cli",
            "message": f"{harness} mcp remove failed: {(done.stderr or done.stdout).strip()[:160]}",
        }

    if state == "other":
        return {
            "harness": harness,
            "status": "conflict",
            "method": "cli",
            "message": f"refused to overwrite {entry.name} in {harness} belonging to a different brain instance ({reg.instance}); use a distinct --name",
        }
    if state == "owned":
        _run_cmd([exe, *rm_args])

    done = _run_cmd([exe, *add_args])
    if done.returncode != 0:
        err = (done.stderr or done.stdout).strip()[:180]
        return {
            "harness": harness,
            "status": "incomplete",
            "method": "print",
            "message": f"{harness} mcp add failed ({err}); add manually",
            "snippet": entry.std_snippet(),
        }

    # Verify post-add registration via exact structured inspection
    after = _inspect_cli_registration(harness, exe, entry)
    expected_args = list(entry.args)
    if (
        after.state != "owned"
        or after.args != expected_args
        or _resolve_executable_path(after.command) != _resolve_executable_path(entry.command)
        or not after.enabled
        or after.env_error
        or after.transport not in (None, "stdio")
    ):
        return {
            "harness": harness,
            "status": "incomplete",
            "method": "print",
            "message": f"{harness} registration check failed after add (state={after.state}, detail={after.detail}); verify manually",
            "snippet": entry.std_snippet(),
        }
    return {"harness": harness, "status": "restart_required", "method": "cli", "message": f"configured in {harness}; restart {harness} to load MCP server"}


def connect_harness(
    harness: str,
    entry: McpEntry,
    *,
    remove: bool = False,
    dry_run: bool = False,
) -> dict:
    h = harness.strip().lower()
    if h not in HARNESSES:
        raise ConnectError(f"unknown harness {harness!r}; supported: {', '.join(HARNESSES)}")

    if h == "antigravity":
        res = _merge_json_server(_antigravity_mcp_path(), entry, entry.antigravity_entry(), remove=remove, dry_run=dry_run)
        return {"harness": h, "status": _map_json_status(res["action"], remove=remove), "method": "json", "path": res["path"], "message": res["message"]}

    if h == "t3":
        res = _merge_json_server(_t3_settings_path(), entry, entry.t3_entry(), remove=remove, dry_run=dry_run)
        return {"harness": h, "status": _map_json_status(res["action"], remove=remove), "method": "json", "path": res["path"], "message": res["message"]}

    if h == "cursor":
        res = _merge_json_server(
            _cursor_mcp_path(),
            entry,
            entry.std_snippet()["mcpServers"][entry.name],
            remove=remove,
            dry_run=dry_run,
        )
        return {"harness": h, "status": _map_json_status(res["action"], remove=remove), "method": "json", "path": res["path"], "message": res["message"]}

    if h == "hermes":
        res = _merge_hermes_yaml(_hermes_config_path(), entry, remove=remove, dry_run=dry_run)
        return {"harness": h, "status": _map_json_status(res["action"], remove=remove), "method": "yaml", "path": res["path"], "message": res["message"]}

    return _connect_cli(h, entry, remove=remove, dry_run=dry_run)


def _map_json_status(action: str, *, remove: bool) -> str:
    if action == "planned":
        return "planned"
    if action == "conflict":
        return "conflict"
    if action == "incomplete":
        return "incomplete"
    if action == "removed":
        return "removed"
    if action == "unchanged":
        return "unchanged" if remove else "verified"
    return "restart_required"


def format_undo_command(command: str, instance: Path) -> str:
    return f"{shlex.quote(command)} connect all --remove --yes --instance {shlex.quote(str(instance))}"


def connect_all(
    instance_dir: str | Path,
    *,
    targets: list[str] | None = None,
    remove: bool = False,
    dry_run: bool = False,
    command: str | None = None,
) -> dict:
    """Connect (or plan/remove) MCP wiring across detected or explicitly listed harnesses."""
    entry = make_entry(instance_dir, command=command)
    chosen = targets if targets is not None else detect_harnesses()
    smoke = {"ok": True, "skipped": True} if (remove or dry_run) else smoke_test_mcp(entry)

    # Never write harness configs if the MCP server binary itself failed smoke!
    if not remove and not dry_run and not smoke.get("ok"):
        return {
            "overall": "incomplete",
            "server_name": entry.name,
            "command": entry.command,
            "args": list(entry.args),
            "detected": detect_harnesses(),
            "targets": chosen,
            "connected_count": 0,
            "mcp_smoke": smoke,
            "results": [],
            "error": "MCP stdio smoke check failed; no harness configs were modified",
            "undo": format_undo_command(entry.command, entry.instance),
        }

    results = [connect_harness(h, entry, remove=remove, dry_run=dry_run) for h in chosen]
    connected_count = sum(1 for r in results if r["status"] in ("verified", "restart_required"))

    if dry_run:
        overall = "planned"
    elif remove:
        overall = "incomplete" if any(r["status"] in ("failed", "incomplete") for r in results) else "removed"
    elif not chosen or connected_count == 0:
        overall = "incomplete"
    elif any(r["status"] in ("incomplete", "conflict", "failed") for r in results):
        overall = "partial"
    elif any(r["status"] == "restart_required" for r in results):
        overall = "restart_required"
    else:
        overall = "verified"

    return {
        "overall": overall,
        "server_name": entry.name,
        "command": entry.command,
        "args": list(entry.args),
        "detected": detect_harnesses(),
        "targets": chosen,
        "connected_count": connected_count,
        "mcp_smoke": smoke,
        "results": results,
        "undo": format_undo_command(entry.command, entry.instance),
    }
