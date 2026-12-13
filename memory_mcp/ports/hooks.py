# memory_mcp/ports/hooks.py
"""ACL and audit hooks. Defaults are no-ops, so single-user is unaffected.

The corporate plugin replaces them at startup via set_acl()/set_audit().
Core call sites are added in M4; until then these are inert.
"""
from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol

from memory_mcp.core.principal import Principal


class ACLHook(Protocol):
    """Decides what a principal may read and write."""

    def filter_rows(self, principal: Principal | None,
                    rows: Sequence[dict]) -> list[dict]: ...

    def may_write(self, principal: Principal | None,
                  scope: str, classification: str) -> bool: ...


class AuditHook(Protocol):
    """Records memory access. Must never raise into the request path."""

    def record(self, principal: Principal | None, action: str, *,
               scope: str | None = None, node_id: str | None = None,
               detail: dict | None = None) -> None: ...


class AllowAll:
    """Single-user default: no filtering, no denial."""

    def filter_rows(self, principal: Principal | None,
                    rows: Sequence[dict]) -> list[dict]:
        return list(rows)

    def may_write(self, principal: Principal | None,
                  scope: str, classification: str) -> bool:
        return True


class NoAudit:
    """Single-user default: nothing recorded."""

    def record(self, principal: Principal | None, action: str, *,
               scope: str | None = None, node_id: str | None = None,
               detail: dict | None = None) -> None:
        return None


_acl: ACLHook = AllowAll()
_audit: AuditHook = NoAudit()


def get_acl() -> ACLHook:
    return _acl


def get_audit() -> AuditHook:
    return _audit


def set_acl(hook: ACLHook | None) -> None:
    global _acl
    _acl = hook or AllowAll()


def set_audit(hook: AuditHook | None) -> None:
    global _audit
    _audit = hook or NoAudit()
