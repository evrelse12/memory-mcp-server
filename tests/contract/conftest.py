# tests/contract/conftest.py
"""Backend-parametrized fixture. Add 'postgres' here in M1.3 — tests unchanged."""
import pytest

from memory_mcp.core.database import Database
from memory_mcp.core.storage import Storage
from memory_mcp.core.write_queue import WriteQueue


@pytest.fixture(params=["sqlite"])
async def store(request, tmp_path):
    if request.param == "sqlite":
        db = Database(tmp_path / "contract.db")
        await db.initialize()
        queue = WriteQueue(db.take_write_connection())
        await queue.start()
        s = Storage(db, queue)
        await s.ensure_vec_triggers()
        try:
            yield s
        finally:
            await queue.stop(timeout=3)
            await db.close()
    else:
        pytest.skip(f"backend not implemented yet: {request.param}")
