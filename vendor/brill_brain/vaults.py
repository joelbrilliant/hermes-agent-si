"""Physical multi-vault isolation router (personal vs work) with fail-closed unbound default,
counts-only session open, atomic cross-vault packing, and content-free dead-letter error logging.
"""
from __future__ import annotations

import json
import os
import secrets
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from brill_brain import gate, ledger, preview as preview_mod, store, truth, wording
from brill_brain.config import load_workspace_config, render_workspace_toml
from brill_brain.truth import (
    VALID_VAULT_SCOPES,
    ConflictResolution,
    MemoryEvent,
    QueryScope,
    VaultScope,
)


def _reject_symlink(path: Path) -> None:
    if path.is_symlink():
        raise ledger.LedgerError(f"refusing symlinked vault path: {path}")


class VaultRouter:
    """Physical multi-vault orchestrator isolating personal and work SQLite vaults on disk."""

    def __init__(
        self,
        root_dir: str | Path,
        *,
        principal: str = "",
        timezone_name: str | None = None,
        personal_dir: str | Path | None = None,
        work_dir: str | Path | None = None,
    ) -> None:
        self.root = Path(root_dir).expanduser().resolve()
        _reject_symlink(self.root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.principal = principal.strip()
        self.timezone_name = timezone_name

        ws_toml = self.root / "workspace.toml"
        if not ws_toml.exists() and personal_dir is None and work_dir is None:
            ws_toml.write_text(render_workspace_toml(), encoding="utf-8")
            try:
                os.chmod(ws_toml, 0o600)
            except OSError:
                pass
        cfg = load_workspace_config(self.root)
        self._vault_dirs: dict[VaultScope, Path] = {
            "personal": Path(personal_dir).expanduser().resolve() if personal_dir else cfg.personal_dir,
            "work": Path(work_dir).expanduser().resolve() if work_dir else cfg.work_dir,
        }
        self._deadletter = self.root / ".deadletter.jsonl"

    def _log_deadletter(self, op: str, scope: str, error_code: str) -> None:
        """Append strictly content-free failure metadata (zero user text or secrets)."""
        try:
            entry = {
                "ts": store.utc_now(),
                "op": str(op)[:40],
                "scope": str(scope)[:20],
                "error_code": str(error_code)[:80],
            }
            with open(self._deadletter, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(entry, sort_keys=True) + "\n")
            try:
                os.chmod(self._deadletter, 0o600)
            except OSError:
                pass
        except OSError:
            pass

    def vault_dir(self, scope: str, *, create: bool = True) -> Path:
        norm = str(scope or "").strip().lower()
        if norm not in VALID_VAULT_SCOPES:
            raise ledger.LedgerError(f"ERR_SCOPE_REQUIRED: invalid vault scope {scope!r}; expected 'personal' or 'work'")
        vdir = self._vault_dirs[norm]  # type: ignore[index]
        _reject_symlink(vdir.parent)
        _reject_symlink(vdir)
        if create and not (vdir / store.DB_FILENAME).is_file():
            vdir.mkdir(parents=True, exist_ok=True)
            try:
                os.chmod(vdir, 0o700)
            except OSError:
                pass
            store.init_instance(
                vdir,
                name=norm,
                principal=self.principal,
                timezone_name=self.timezone_name,
                scope=norm,
                exist_ok=True,
            )
        return vdir

    def _vault_exists(self, scope: VaultScope) -> bool:
        vdir = self._vault_dirs[scope]
        return (vdir / store.DB_FILENAME).is_file() and (vdir / "brain.toml").is_file()

    def open(self, scope: QueryScope = "unbound") -> dict[str, Any]:
        """Counts-only session open (zero prose dump, zero TOC dump; fails closed on 'unbound')."""
        norm = str(scope or "unbound").strip().lower()
        if norm == "unbound" or norm not in ("personal", "work", "both"):
            return {
                "ok": True,
                "scope": "unbound",
                "active_count": 0,
                "fact_count": 0,
                "inbox_count": 0,
                "dispute_count": 0,
                "standing_count": 0,
            }
        scopes: tuple[VaultScope, ...] = ("personal", "work") if norm == "both" else (norm,)  # type: ignore[assignment]
        totals = {"active_count": 0, "fact_count": 0, "inbox_count": 0, "dispute_count": 0, "standing_count": 0}
        for sc in scopes:
            if not self._vault_exists(sc):
                continue
            con = store.connect_ro(self._vault_dirs[sc])
            try:
                totals["active_count"] += int(
                    con.execute("SELECT count(*) FROM records WHERE status IN ('active','open','waiting') AND epistemic = 'settled'").fetchone()[0]
                )
                totals["fact_count"] += int(
                    con.execute("SELECT count(*) FROM facts WHERE status = 'current' AND epistemic = 'settled'").fetchone()[0]
                )
                totals["inbox_count"] += int(
                    con.execute("SELECT count(*) FROM records WHERE status = 'inbox'").fetchone()[0]
                )
                totals["dispute_count"] += int(
                    con.execute("SELECT count(*) FROM records WHERE status = 'disputed'").fetchone()[0]
                )
                totals["standing_count"] += int(
                    con.execute("SELECT count(*) FROM records WHERE standing = 1 AND status = 'active' AND epistemic = 'settled'").fetchone()[0]
                )
            finally:
                con.close()
        return {"ok": True, "scope": norm, **totals}

    def note(self, event: MemoryEvent, *, enforce_content_tombstones: bool = True) -> dict[str, Any]:
        """Route a reconciled MemoryEvent strictly to its physical personal or work vault."""
        try:
            vdir = self.vault_dir(event.space, create=True)
            return ledger.note(vdir, event, enforce_content_tombstones=enforce_content_tombstones)
        except Exception as exc:
            self._log_deadletter("note", str(event.space), type(exc).__name__)
            raise

    def recall(
        self,
        query: str,
        *,
        scope: QueryScope = "unbound",
        mode: Literal["auto_turn", "explicit_recall"] = "explicit_recall",
        project: str | None = None,
        harness: str = "unknown",
        as_of: str | None = None,
        timestamp: str | None = None,
        max_tokens: int = 400,
        max_items: int | None = None,
        include_tentative: bool = False,
        persist_receipt: bool = False,
        semantic_hook: Any = None,
    ) -> dict[str, Any]:
        """Fail-closed multi-vault recall. Never opens the other vault on single-scope requests."""
        t0 = time.perf_counter()
        eff_as_of = as_of or timestamp
        now_ts = truth.parse_iso_utc(eff_as_of) if eff_as_of else datetime.now(timezone.utc).timestamp()
        assert now_ts is not None
        as_of_iso = truth.format_iso_utc(now_ts)

        norm_scope = str(scope or "unbound").strip().lower()
        if norm_scope == "unbound" or norm_scope not in ("personal", "work", "both"):
            return {
                "query": query,
                "mode": mode,
                "scope": "unbound",
                "as_of": as_of_iso,
                "abstained": True,
                "abstain_reason": "unbound_scope",
                "items": [],
                "injected_text": "",
                "tokens_injected": 0,
                "not_loaded": gate.collapse_not_loaded({}),
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 3),
            }

        if norm_scope in ("personal", "work"):
            sc: VaultScope = norm_scope  # type: ignore[assignment]
            if not self._vault_exists(sc):
                return {
                    "query": query,
                    "mode": mode,
                    "scope": sc,
                    "as_of": as_of_iso,
                    "abstained": True,
                    "abstain_reason": "empty_vault",
                    "items": [],
                    "injected_text": "",
                    "tokens_injected": 0,
                    "not_loaded": gate.collapse_not_loaded({}),
                    "latency_ms": round((time.perf_counter() - t0) * 1000.0, 3),
                }
            res = gate.evaluate_vault_recall(
                self._vault_dirs[sc],
                query,
                mode=mode,
                scope=sc,
                space_filter=sc,
                project=project,
                as_of=as_of_iso,
                max_tokens=max_tokens,
                max_items=max_items,
                include_tentative=include_tentative,
                label_scope=False,
                pack=True,
                semantic_hook=semantic_hook,
            )
            if persist_receipt and res.items:
                self._record_receipt(sc, mode=mode, harness=harness, items=res.items, tokens=res.tokens_injected)
            return {
                "query": query,
                "mode": mode,
                "scope": sc,
                "as_of": as_of_iso,
                "abstained": res.abstained,
                "abstain_reason": res.abstain_reason,
                "items": res.items,
                "injected_text": res.injected_text,
                "tokens_injected": res.tokens_injected,
                "not_loaded": gate.collapse_not_loaded(res.not_loaded),
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 3),
            }

        # Explicit authorized scope == "both": evaluate both vaults independently, then pack atomically under one shared budget!
        combined_admitted: list[gate.AdmittedItem] = []
        merged_not_loaded: dict[str, int] = defaultdict(int)
        abstain_reasons: list[str] = []

        for sc in ("personal", "work"):
            if not self._vault_exists(sc):
                continue
            vres = gate.evaluate_vault_recall(
                self._vault_dirs[sc],
                query,
                mode=mode,
                scope=sc,
                space_filter=sc,
                project=project,
                as_of=as_of_iso,
                max_tokens=max_tokens,
                max_items=max_items,
                include_tentative=include_tentative,
                label_scope=True,
                pack=False,
                semantic_hook=semantic_hook,
            )
            combined_admitted.extend(vres.admitted)
            for k, v in vres.not_loaded.items():
                merged_not_loaded[k] += v
            if vres.abstain_reason:
                abstain_reasons.append(vres.abstain_reason)

        if not combined_admitted:
            reason = "utility_task" if (abstain_reasons and all(r == "utility_task" for r in abstain_reasons)) else "below_gate"
            return {
                "query": query,
                "mode": mode,
                "scope": "both",
                "as_of": as_of_iso,
                "abstained": True,
                "abstain_reason": reason,
                "items": [],
                "injected_text": "",
                "tokens_injected": 0,
                "not_loaded": gate.collapse_not_loaded(dict(merged_not_loaded)),
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 3),
            }

        q_terms = frozenset(w for w in wording.words(wording.camel_split(query or "")) if len(w) >= 2)
        packed = gate.pack_admitted_units(
            combined_admitted,
            mode=mode,
            max_tokens=max_tokens,
            max_items=max_items,
            label_scope=True,
            single_attribute_focus=False,
            is_plural_list=bool(gate._PLURAL_LIST_CUE_RE.search(query or "")),
            query_terms=q_terms,
        )
        for k, v in packed.not_loaded.items():
            merged_not_loaded[k] += v

        if not packed.packed:
            return {
                "query": query,
                "mode": mode,
                "scope": "both",
                "as_of": as_of_iso,
                "abstained": True,
                "abstain_reason": "budget_exceeded" if merged_not_loaded.get("budget", 0) > 0 else "below_gate",
                "items": [],
                "injected_text": "",
                "tokens_injected": 0,
                "not_loaded": gate.collapse_not_loaded(dict(merged_not_loaded)),
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 3),
            }

        if persist_receipt:
            for sc in ("personal", "work"):
                sc_items = [it for it in packed.items if it.get("scope") == sc]
                if sc_items and self._vault_exists(sc):
                    sc_toks = truth.estimate_tokens(
                        "\n".join(str(it.get("line") or f"- [{sc}] {it['text']}") for it in sc_items)
                    )
                    self._record_receipt(sc, mode=mode, harness=harness, items=sc_items, tokens=sc_toks)

        return {
            "query": query,
            "mode": mode,
            "scope": "both",
            "as_of": as_of_iso,
            "abstained": False,
            "abstain_reason": "",
            "items": packed.items,
            "injected_text": packed.injected_text,
            "tokens_injected": packed.tokens_injected,
            "not_loaded": gate.collapse_not_loaded(dict(merged_not_loaded)),
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 3),
        }

    def _record_receipt(
        self,
        scope: VaultScope,
        *,
        mode: str,
        harness: str,
        items: list[dict[str, Any]],
        tokens: int,
    ) -> None:
        try:
            con = store.connect_rw(self._vault_dirs[scope])
            try:
                rid = f"rcpt-{secrets.token_hex(6)}"
                con.execute("BEGIN IMMEDIATE")
                con.execute(
                    """
                    INSERT INTO recall_receipts (receipt_id, space, mode, harness, item_ids_json, reason_codes_json, tokens_injected, created_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        rid,
                        scope,
                        mode,
                        harness or "unknown",
                        json.dumps([str(it.get("id") or "") for it in items]),
                        json.dumps([str(it.get("reason_code") or "admitted") for it in items]),
                        int(tokens),
                        store.utc_now(),
                    ),
                )
                con.commit()
            finally:
                con.close()
        except Exception:
            pass

    def preview(
        self,
        query: str,
        *,
        scope: QueryScope = "unbound",
        mode: Literal["auto_turn", "explicit_recall"] = "explicit_recall",
        project: str | None = None,
        as_of: str | None = None,
        max_tokens: int = 400,
        max_items: int | None = None,
        include_tentative: bool = False,
        semantic_hook: Any = None,
    ) -> dict[str, Any]:
        """Side-effect-free preview across personal, work, both, or unbound."""
        res = self.recall(
            query,
            scope=scope,
            mode=mode,
            project=project,
            as_of=as_of,
            max_tokens=max_tokens,
            max_items=max_items,
            include_tentative=include_tentative,
            persist_receipt=False,
            semantic_hook=semantic_hook,
        )
        return preview_mod.format_preview(
            res,
            query=query,
            scope=str(scope),
            mode=mode,
            as_of=str(res["as_of"]),
        )

    def forget(
        self,
        *,
        scope: VaultScope | None,
        target_id: str | None = None,
        topic: str | None = None,
        forget_all_in_space: bool = False,
        allow_multi_scope: bool = False,
        reason: str = "user_forget",
        actor: str = "human",
        timestamp: str | None = None,
    ) -> dict[str, Any]:
        """Require explicit single scope unless allow_multi_scope=True so forget never crosses boundaries silently."""
        try:
            if scope is None:
                if not allow_multi_scope:
                    raise ledger.LedgerError("ERR_SCOPE_REQUIRED: explicit scope ('personal' or 'work') is required for forget")
                scopes: tuple[VaultScope, ...] = ("personal", "work")
            else:
                norm = str(scope).strip().lower()
                if norm not in VALID_VAULT_SCOPES:
                    raise ledger.LedgerError(f"ERR_SCOPE_INVALID: invalid scope {scope!r}")
                scopes = (norm,)  # type: ignore[assignment]

            removed: list[str] = []
            all_scrubbed = True
            for sc in scopes:
                if not self._vault_exists(sc):
                    continue
                res = ledger.forget_scoped(
                    self._vault_dirs[sc],
                    target_id=target_id,
                    topic=topic,
                    space=sc,
                    forget_all_in_space=forget_all_in_space,
                    reason=reason,
                    actor=actor,
                    timestamp=timestamp,
                )
                removed.extend(res.get("removed_ids", []))
                if not res.get("physical_scrub_complete", True):
                    all_scrubbed = False
            return {
                "status": "applied" if removed else "no_match",
                "removed_ids": removed,
                "physical_scrub_complete": all_scrubbed,
            }
        except Exception as exc:
            self._log_deadletter("forget", str(scope or "none"), type(exc).__name__)
            raise

    def settle_inbox(self, scope: VaultScope, record_id: str, **kwargs: Any) -> dict[str, Any]:
        try:
            vdir = self.vault_dir(scope, create=False)
            return ledger.settle_inbox(vdir, record_id, **kwargs)
        except Exception as exc:
            self._log_deadletter("settle_inbox", scope, type(exc).__name__)
            raise

    def resolve_conflict(
        self,
        scope: VaultScope,
        left_id: str,
        right_id: str,
        resolution: ConflictResolution,
        **kwargs: Any,
    ) -> dict[str, Any]:
        try:
            vdir = self.vault_dir(scope, create=False)
            return ledger.resolve_conflict(vdir, left_id, right_id, resolution, **kwargs)
        except Exception as exc:
            self._log_deadletter("resolve_conflict", scope, type(exc).__name__)
            raise

    def inspect_vaults(self, scope: QueryScope = "both") -> dict[str, Any]:
        norm = str(scope or "both").strip().lower()
        if norm == "unbound":
            return {"scope": "unbound", "active_items": 0, "files": [], "vaults": {}}
        scopes: tuple[VaultScope, ...] = ("personal", "work") if norm == "both" else (norm,)  # type: ignore[assignment]
        total_active = 0
        files: list[str] = []
        details: dict[str, Any] = {}
        for sc in scopes:
            if not self._vault_exists(sc):
                continue
            vdir = self._vault_dirs[sc]
            con = store.connect_ro(vdir)
            try:
                active_recs = int(
                    con.execute("SELECT count(*) FROM records WHERE status IN ('active','open','waiting','disputed') AND epistemic = 'settled'").fetchone()[0]
                )
                active_facts = int(
                    con.execute("SELECT count(*) FROM facts WHERE status = 'current' AND epistemic = 'settled'").fetchone()[0]
                )
            finally:
                con.close()
            total_active += active_recs + active_facts
            ov = vdir / "OVERVIEW.md"
            if ov.is_file():
                files.append(str(ov.relative_to(self.root)) if ov.is_relative_to(self.root) else str(ov))
            details[sc] = {"active_records": active_recs, "active_facts": active_facts, "overview_md": str(ov)}
        return {"scope": norm, "active_items": total_active, "files": files, "vaults": details}

    def verify(self, scope: VaultScope) -> dict[str, Any]:
        return store.verify_integrity(self.vault_dir(scope, create=False))


MultiVault = VaultRouter
