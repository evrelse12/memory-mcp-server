# memory_mcp/mcp_server/server.py
"""Memory MCP server (stdio). Graceful shutdown; short model instructions."""
from __future__ import annotations

import asyncio
import logging
import os
import signal
import sys
from contextlib import asynccontextmanager
from dataclasses import dataclass
from functools import wraps
from logging.handlers import RotatingFileHandler
from typing import TYPE_CHECKING, Annotated, Literal

from apscheduler.schedulers.asyncio import AsyncIOScheduler
from fastmcp import FastMCP
from fastmcp.exceptions import ToolError
from pydantic import Field

from memory_mcp.agents.consolidator import Consolidator
from memory_mcp.agents.maintenance import MaintenanceService
from memory_mcp.config.settings import settings
from memory_mcp.core.database import Database
from memory_mcp.core.storage import Storage
from memory_mcp.core.tasks import drain as drain_tasks
from memory_mcp.core.write_queue import WriteQueue
from memory_mcp.prompts import SYSTEM_PROMPT_EN, SYSTEM_PROMPT_RU
from memory_mcp.services.decay import DecayService
from memory_mcp.services.embedding import EmbeddingService
from memory_mcp.services.entity_index import EntityIndex
from memory_mcp.services.hot_path import HotPath
from memory_mcp.services.search import SearchService
from memory_mcp.tools.memory_tools import MemoryToolError, MemoryTools

if TYPE_CHECKING:  # pragma: no cover - typing only, keeps asyncpg optional
    from memory_mcp.adapters.pg.database import PgDatabase
    from memory_mcp.adapters.pg.store import PgStore

logger = logging.getLogger(__name__)

# Short on purpose: small models follow few crisp rules better than long essays.
SERVER_INSTRUCTIONS = (
    "You have persistent long-term memory. Every turn: first call record_message "
    "with the user's exact text, then call get_turn_context with the user's "
    "message and follow its Directives. Store durable facts with remember_fact; "
    "use constraint=true for strict rules. If a response has "
    "requires_user_clarification=true, ask the user before changing the stored "
    "fact. Replace outdated facts with correct_fact; pin with confirm_fact; "
    "delete with forget_fact. Never guess from context alone.")

@dataclass
class AppContext:
    db: Database | PgDatabase
    queue: WriteQueue | None          # None on Postgres: MVCC, no single-writer queue
    storage: Storage | PgStore
    embedding: EmbeddingService
    entity_index: EntityIndex
    hot_path: HotPath
    search: SearchService
    decay: DecayService
    consolidator: Consolidator
    maintenance: MaintenanceService
    tools: MemoryTools
    scheduler: AsyncIOScheduler | None

ctx: AppContext | None = None

async def build_context() -> AppContext:
    if settings.backend == "postgres":
        if not settings.pg_dsn:
            raise RuntimeError("MEMORY_BACKEND=postgres requires MEMORY_PG_DSN")
        from memory_mcp.adapters.pg.database import PgDatabase
        from memory_mcp.adapters.pg.retrieval import PgRetrieval
        from memory_mcp.adapters.pg.store import PgStore

        db = PgDatabase(settings.pg_dsn,
                        embedding_dim=settings.embedding_dim,
                        embedding_model=settings.embedding_model,
                        min_size=settings.pg_pool_min,
                        max_size=settings.pg_pool_max)
        await db.initialize()
        queue = None
        storage = PgStore(db)
        # PgStore has no .db — retrieval MUST be passed explicitly
        retrieval = PgRetrieval(db.pool)
    else:
        db = Database()
        await db.initialize()
        queue = WriteQueue(db.take_write_connection())
        await queue.start()
        storage = Storage(db, queue)
        await storage.ensure_vec_triggers()   # vec0 does not cascade; PG uses FK
        retrieval = None                      # SearchService builds SqliteRetrieval
    logger.info("storage backend: %s", settings.backend)

    embedding = EmbeddingService()
    entity_index = EntityIndex(storage, embedding)
    await entity_index.load()

    hot_path = HotPath(storage, embedding, entity_index)
    search = SearchService(storage, embedding, entity_index, retrieval)
    decay = DecayService(storage)
    consolidator = Consolidator(storage, search, embedding, entity_index)
    maintenance = MaintenanceService(storage, consolidator, decay, embedding,
                                     entity_index, search)
    tools = MemoryTools(storage, search, embedding, entity_index, decay)

    scheduler = AsyncIOScheduler()
    scheduler.add_job(maintenance.run_nightly, "cron",
                      hour=settings.consolidation_cron_hour,
                      minute=settings.consolidation_cron_minute,
                      id="nightly-maintenance", max_instances=1, coalesce=True)
    scheduler.add_job(maintenance.run_consolidation_tick, "interval",
                      minutes=settings.session_timeout_minutes,
                      id="consolidation-tick", max_instances=1, coalesce=True)
    scheduler.start()

    app = AppContext(db, queue, storage, embedding, entity_index, hot_path,
                     search, decay, consolidator, maintenance, tools, scheduler)
    await maintenance.run_if_overdue()   # spawns catch-up task via registry
    return app

async def teardown(app: AppContext | None) -> None:
    if app is None:
        return
    # 1. Stop scheduler first (no wait)
    if app.scheduler:
        try:
            app.scheduler.shutdown(wait=False)
        except Exception:
            pass
    # 2. Drain background tasks
    try:
        await asyncio.wait_for(drain_tasks(timeout=3), timeout=5)
    except Exception:
        pass
    # 3. Planner stats BEFORE closing connections (needs a live connection)
    try:
        await asyncio.wait_for(app.storage.quick_optimize(), timeout=2)
    except Exception:
        pass
    # 4. Flush WriteQueue (SQLite only)
    if app.queue is not None:
        try:
            await asyncio.wait_for(app.queue.stop(timeout=3), timeout=5)
        except Exception:
            pass
    # 5. Close services
    for svc in (app.embedding, app.consolidator, app.db):
        try:
            await asyncio.wait_for(svc.close(), timeout=2)
        except Exception:
            pass

# Single-flight protection for concurrent signals
_SHUTTING_DOWN = False

async def _graceful_shutdown(sig: int) -> None:
    global ctx, _SHUTTING_DOWN
    if _SHUTTING_DOWN:
        return
    _SHUTTING_DOWN = True
    logger.warning("signal %s: shutting down gracefully", sig)
    if ctx:
        try:
            await asyncio.wait_for(teardown(ctx), timeout=10)
        except Exception:
            logger.exception("teardown failed")
        ctx = None
    # Restore default handler and re-raise the signal so the process
    # exits with the correct status and the parent sees it.
    loop = asyncio.get_running_loop()
    try:
        loop.remove_signal_handler(sig)
    except (NotImplementedError, RuntimeError):
        pass
    os.kill(os.getpid(), sig)

@asynccontextmanager
async def lifespan(server):
    global ctx
    ctx = await build_context()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGTERM, signal.SIGINT):
        try:
            loop.add_signal_handler(
                sig, lambda s=sig: asyncio.ensure_future(_graceful_shutdown(s)))
        except (NotImplementedError, RuntimeError):
            pass
    try:
        yield
    finally:
        await teardown(ctx)
        ctx = None

def _is_loopback(host: str) -> bool:
    return host in ("127.0.0.1", "::1", "localhost")

def _build_auth():
    if not settings.http_token:
        return None
    from fastmcp.server.auth.providers.jwt import StaticTokenVerifier
    return StaticTokenVerifier(
        tokens={settings.http_token: {"client_id": "memory-client",
                                      "scopes": ["memory"]}},
        required_scopes=["memory"],
    )

def _validate_http_settings() -> None:
    """No token is allowed, but it must be a deliberate, visible choice.

    Default host is loopback, so any non-loopback value was set explicitly.
    """
    if settings.http_token:
        return
    if _is_loopback(settings.http_host):
        logger.warning(
            "HTTP without token: loopback-only (%s) — not reachable from other "
            "hosts, nor from outside a container", settings.http_host)
    else:
        logger.warning(
            "INSECURE: HTTP bound to %s WITHOUT a bearer token — anyone who can "
            "reach this port can read and rewrite your memory. Set "
            "MEMORY_HTTP_TOKEN; generate one with: "
            'python -c "import secrets; print(secrets.token_urlsafe(32))"',
            settings.http_host)

def tool_errors(fn):
    @wraps(fn)
    async def wrapper(*args, **kwargs):
        try:
            return await fn(*args, **kwargs)
        except MemoryToolError as e:
            raise ToolError(str(e)) from e
        except Exception:
            logger.exception("%s failed", fn.__name__)
            raise ToolError(f"{fn.__name__} failed") from None
    return wrapper

@mcp.tool()
@tool_errors
async def record_message(
    message: Annotated[str, Field(max_length=4000,
        description="The user's exact raw message for this turn")],
    role: Literal["user", "assistant"] = "user",
    session_id: Annotated[str | None, Field(max_length=64,
        description="Host chat/conversation id; omit for auto-managed session")] = None,
) -> dict:
    """Record a dialogue message as an episode. Call FIRST every turn."""
    sid = ctx.hot_path.current_session(session_id)
    episode_id = await ctx.hot_path.record_message(sid, message, role=role)
    return {"status": "recorded", "episode_id": episode_id}

@mcp.tool(annotations={"readOnlyHint": True})
@tool_errors
async def get_turn_context(
    user_message: Annotated[str, Field(description="The user's current message")],
    limit: Annotated[int, Field(ge=1, le=30)] = 8,
) -> dict:
    """One-call memory context: directives + profile + relevant facts as a ready
    <user_memory> block. Call after record_message, before answering."""
    return await ctx.tools.get_turn_context(user_message, limit=limit)

@mcp.tool(annotations={"readOnlyHint": True})
@tool_errors
async def get_active_directives(
    limit: Annotated[int, Field(ge=1, le=100)] = 50,
) -> list[dict]:
    """Hard constraints and pinned preferences (absolute priority)."""
    return await ctx.tools.get_active_directives(limit=limit)

@mcp.tool(annotations={"readOnlyHint": True})
@tool_errors
async def search_memory(
    query: Annotated[str, Field(description="Question or keywords, RU or EN")],
    node_types: Annotated[
        list[Literal["episodic", "semantic", "procedural", "opinion"]] | None,
        Field(description="Filter node types; omit for facts only")] = None,
    limit: Annotated[int, Field(ge=1, le=50)] = 10,
    include_hypotheses: Annotated[bool, Field(
        description="Also return unverified LLM hypotheses")] = False,
) -> list[dict]:
    """Search long-term memory before answering about user, people, projects, past."""
    return await ctx.tools.search_memory(query, node_types=node_types, limit=limit,
                                         include_hypotheses=include_hypotheses)

@mcp.tool()
@tool_errors
async def remember_fact(
    content: Annotated[str, Field(max_length=1000,
        description="Self-contained sentence, explicit names, no pronouns")],
    node_type: Literal["semantic", "procedural", "opinion"] = "semantic",
    confidence: Annotated[float, Field(ge=0, le=1)] = 0.9,
    entities: Annotated[list[str] | None,
        Field(description="Entity names; auto-extracted when omitted")] = None,
    pin: Annotated[bool, Field(description="Protect from forgetting")] = False,
    force: Annotated[bool, Field(
        description="Store even if a similar fact already exists")] = False,
    constraint: Annotated[bool, Field(
        description="Hard rule: pinned forever, always in Directives")] = False,
    session_id: Annotated[str | None, Field(max_length=64,
        description="Host chat/conversation id; omit for auto-managed session")] = None,
) -> dict:
    """Store a durable fact. May return duplicate/similar instead of creating."""
    sid = ctx.hot_path.current_session(session_id)
    ep = await ctx.storage.last_episode_id(sid)
    return await ctx.tools.remember_fact(
        content, node_type=node_type, confidence=confidence, entities=entities,
        pin=pin, force=force, constraint=constraint,
        source_episode_ids=[ep] if ep else ())

@mcp.tool(annotations={"destructiveHint": True})
@tool_errors
async def correct_fact(
    old_node_id: Annotated[str, Field(description="Id of the outdated fact")],
    new_content: Annotated[str, Field(max_length=1000,
        description="Replacement sentence, self-contained")],
    new_confidence: Annotated[float, Field(ge=0, le=1)] = 0.9,
    session_id: Annotated[str | None, Field(max_length=64,
        description="Host chat/conversation id; omit for auto-managed session")] = None,
) -> dict:
    """Replace an outdated fact when new info contradicts it."""
    sid = ctx.hot_path.current_session(session_id)
    ep = await ctx.storage.last_episode_id(sid)
    return await ctx.tools.correct_fact(
        old_node_id, new_content, new_confidence=new_confidence,
        source_episode_ids=[ep] if ep else ())

@mcp.tool()
@tool_errors
async def confirm_fact(
    node_id: Annotated[str, Field(description="Id of an existing fact")],
) -> dict:
    """Pin a fact permanently (confidence=1.0, no decay)."""
    return await ctx.tools.confirm_fact(node_id)

@mcp.tool(annotations={"destructiveHint": True})
@tool_errors
async def forget_fact(
    node_id: Annotated[str, Field(description="Id of the fact to remove")],
    hard: Annotated[bool, Field(description="Physically delete")] = False,
) -> dict:
    """Remove a fact (soft by default, hard on request)."""
    return await ctx.tools.forget_fact(node_id, hard=hard)

@mcp.tool(annotations={"readOnlyHint": True})
@tool_errors
async def get_entity_info(
    entity_name: Annotated[str, Field(description="Person/project/tool name")],
) -> dict:
    """Entity profile: summary, aliases, linked facts."""
    return await ctx.tools.get_entity_info(entity_name)

@mcp.tool(annotations={"readOnlyHint": True})
@tool_errors
async def get_timeline(
    entity_name: Annotated[str | None, Field(description="One entity")] = None,
    time_from: Annotated[int | None, Field(description="Unix ts start")] = None,
    time_to: Annotated[int | None, Field(description="Unix ts end")] = None,
    limit: Annotated[int, Field(ge=1, le=50)] = 20,
) -> list[dict]:
    """Chronological dialogue episodes."""
    return await ctx.tools.get_timeline(entity_name=entity_name,
                                        time_from=time_from, time_to=time_to,
                                        limit=limit)

@mcp.tool(annotations={"readOnlyHint": True})
@tool_errors
async def memory_stats() -> dict:
    """Graph metrics and DB size."""
    return await ctx.tools.memory_stats()

@mcp.tool(annotations={"readOnlyHint": True})
@tool_errors
async def explain_fact(
    node_id: Annotated[str, Field(description="Id of the fact to justify")],
) -> dict:
    """Provenance: source episodes, supersedes chain, entities."""
    return await ctx.tools.explain_fact(node_id)

@mcp.tool(annotations={"readOnlyHint": True})
@tool_errors
async def weak_facts(
    limit: Annotated[int, Field(ge=1, le=50)] = 20,
) -> list[dict]:
    """Facts fading below effective confidence 0.3."""
    return await ctx.tools.weak_facts(limit=limit)

@mcp.tool()
@tool_errors
async def run_maintenance() -> dict:
    """Manually trigger the full nightly maintenance and reflection pipeline.
    Runs consolidation, dedup, decay, enrichment, NLI shadow, regulator, and critic.
    Safe to call concurrently with the scheduler (uses internal lock)."""
    return await ctx.maintenance.run_nightly()

@mcp.prompt()
def memory_protocol(language: str = "en") -> str:
    """Reference system prompt for hosts: the per-turn memory protocol."""
    return SYSTEM_PROMPT_RU if language.lower().startswith("ru") else SYSTEM_PROMPT_EN

# ---------------------------------------------------------------- resources
# MCP resources are application-driven: the host decides whether to inject them.
# priority/audience are hints (1.0 = effectively required), never a guarantee.
def _res_kwargs(priority: float) -> dict:
    """text/markdown + spec annotations, if this FastMCP version accepts them."""
    import inspect
    kw: dict = {"mime_type": "text/markdown"}
    params = inspect.signature(mcp.resource).parameters
    if ("annotations" in params
            or any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values())):
        kw["annotations"] = {"audience": ["assistant"], "priority": priority}
    return kw

@mcp.resource("memory://user/profile", **_res_kwargs(1.0))
async def user_profile_resource() -> str:
    """Stable facts about the user (pinned semantic nodes)."""
    return await ctx.tools.render_profile()

@mcp.resource("memory://user/constraints", **_res_kwargs(1.0))
async def user_constraints_resource() -> str:
    """Hard rules that always apply."""
    return await ctx.tools.render_constraints()

@mcp.resource("memory://user/preferences", **_res_kwargs(0.8))
async def user_preferences_resource() -> str:
    """Pinned soft preferences."""
    return await ctx.tools.render_preferences()

@mcp.resource("memory://episodes/recent", **_res_kwargs(0.3))
async def recent_episodes_resource() -> str:
    """Last dialogue episodes, chronological."""
    return await ctx.tools.render_recent_episodes()

@mcp.resource("memory://entities/{entity_id}", **_res_kwargs(0.5))
async def entity_resource(entity_id: str) -> str:
    """Entity profile: summary, aliases, linked facts."""
    return await ctx.tools.render_entity(entity_id)

@mcp.resource("memory://session/{session_id}/summary", **_res_kwargs(0.6))
async def session_summary_resource(session_id: str) -> str:
    """Extractive digest of one session: recent turns + its facts."""
    return await ctx.tools.render_session_digest(session_id)

def main() -> None:
    handlers: list[logging.Handler] = [logging.StreamHandler(sys.stderr)]
    if settings.log_to_file:
        settings.log_file.parent.mkdir(parents=True, exist_ok=True)
        handlers.append(RotatingFileHandler(
            settings.log_file, maxBytes=5_000_000, backupCount=3, encoding="utf-8"))
    logging.basicConfig(
        level=getattr(logging, settings.log_level, logging.INFO),
        format="%(asctime)s %(name)s %(levelname)s %(message)s",
        handlers=handlers,
    )
    logging.getLogger("apscheduler").setLevel(logging.WARNING)
    if settings.transport == "http":
        _validate_http_settings()
        if not settings.http_token:
            logger.warning("HTTP without token: loopback-only; do not expose to the network")
        logger.info("memory-mcp starting (http://%s:%s%s)",
                    settings.http_host, settings.http_port, settings.http_path)
        mcp.run(transport="http", host=settings.http_host,
                port=settings.http_port, path=settings.http_path)
    else:
        logger.info("memory-mcp starting (stdio)")
        mcp.run(transport="stdio")

if __name__ == "__main__":
    main()
