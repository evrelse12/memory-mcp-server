# memory_mcp/ports/__init__.py
"""Ports the core depends on. Adapters live outside; hooks default to no-op."""
from memory_mcp.ports.embedder import Embedder
from memory_mcp.ports.hooks import (
    ACLHook,
    AllowAll,
    AuditHook,
    NoAudit,
    get_acl,
    get_audit,
    set_acl,
    set_audit,
)

__all__ = [
    "Embedder", "ACLHook", "AuditHook", "AllowAll", "NoAudit",
    "get_acl", "get_audit", "set_acl", "set_audit",
]
