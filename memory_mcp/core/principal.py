# memory_mcp/core/principal.py
"""Caller identity. Optional everywhere: None means single-user, no ACL."""
from __future__ import annotations

from dataclasses import dataclass

LOCAL_USER = "local"
LOCAL_TENANT = "local"


@dataclass(frozen=True)
class Principal:
    """Who is calling. Corporate plugins build this from verified headers.

    The core never requires it: passing None keeps single-user semantics.
    LOCAL exists for code paths that need a non-optional value.
    """

    user_id: str
    groups: frozenset[str] = frozenset()
    tenant_id: str = LOCAL_TENANT
    role: str = "user"

    @property
    def user_scope(self) -> str:
        return f"user:{self.user_id}"

    @property
    def is_local(self) -> bool:
        return self.user_id == LOCAL_USER


LOCAL = Principal(user_id=LOCAL_USER)
