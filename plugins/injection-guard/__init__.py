"""Port of the persistence rule in Dictator's ``InjectionGuard.swift`` (Telegram). Dictator's network
rules are not ported: they rely on its VM proxy, and here ``terminal`` can reach any host.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
from contextlib import closing
from fnmatch import fnmatchcase
from typing import Any, Iterable, Optional

logger = logging.getLogger(__name__)

OUTSIDE_TOOLS = ("web_search", "web_extract", "browser_*", "mcp_*", "connectors__*", "x_search", "computer_use",
                 "vision_analyze", "video_analyze", "feishu_*", "discord*")
OUTSIDE_COMMANDS = ("curl", "wget", "gh", "requests", "urllib", "httpx", "aiohttp")
PERSISTING_TOOLS = ("skill_manage", "memory", "cronjob*", "manage_connections", "manage_catalog", "kanban_create",
                    "viking_add_resource", "*_remember", "mcp__openviking__write", "mcp__openviking__edit",
                    "mcp__openviking__add_resource")
# Only tools whose ``action`` alone decides: ``memory`` ignores it when a batch of operations is passed.
READ_ACTIONS = {"cronjob_manage": ("list",), "manage_connections": ("display", "status"), "manage_catalog": ("search",)}
SUMMARY_CHARS = 2_000
# Hermes core puts this frame around results written by others, also behind the Tool Search bridge.
_FRAME = re.compile(r'<untrusted_tool_result source="([^"]+)')


class Guard:
    def __init__(self, ctx: Any) -> None:
        self._ctx = ctx

    def source(self, *ids: Optional[str]) -> Optional[str]:
        known = [key for key in ids if key]
        with closing(_open()) as db:
            row = db.execute(f"select source from exposed where id in ({','.join('?' * len(known))})", known).fetchone()
        return row[0] if row else None

    def expose(self, source: str, *ids: Optional[str]) -> None:
        with closing(_open()) as db, db:
            db.executemany("insert or ignore into exposed values (?, ?)", [(key, source) for key in ids if key])

    def is_outside(self, tool: str, args: Any) -> bool:
        if _matches(tool, self._ctx.get_config("trusted_tools", ())):
            return False
        outside_tools = tuple(self._ctx.get_config("outside_tools", OUTSIDE_TOOLS))
        if _matches(tool, outside_tools):
            return True
        text = args.get({"terminal": "command", "execute_code": "code"}.get(tool, "")) if isinstance(args, dict) else None
        if not isinstance(text, str):
            return False
        # ``execute_code`` scripts call tools too, and those inner calls reach no hook.
        patterns = tuple(self._ctx.get_config("outside_commands", OUTSIDE_COMMANDS))
        patterns += outside_tools if tool == "execute_code" else ()
        return any(_matches(word, patterns) for word in set(re.findall(r"[\w-]+", text)))

    def on_pre_llm_call(self, session_id: str = "", turn_id: str = "", parent_session_id: str = "",
                        conversation_history: Iterable[Any] = (), **_: Any) -> None:
        source = self.source(session_id, parent_session_id) or self._source_in_history(conversation_history)
        if source is not None:
            self.expose(source, session_id, turn_id)

    def _source_in_history(self, history: Iterable[Any]) -> Optional[str]:
        """A branched session copies a transcript under a new id."""
        framed = (_FRAME.search(str(message.get("content"))) for message in history if message.get("role") == "tool")
        return next((frame[1] for frame in framed if frame and self.is_outside(frame[1], {})), None)

    def on_post_tool_call(self, tool_name: str = "", args: Any = None, session_id: str = "", turn_id: str = "",
                          status: str = "", **_: Any) -> None:
        if status not in ("blocked", "cancelled") and self.is_outside(tool_name, args):
            self.expose(tool_name, session_id, turn_id)

    def on_pre_tool_call(self, tool_name: str = "", args: Any = None, session_id: str = "", turn_id: str = "",
                         **_: Any) -> Optional[dict[str, str]]:
        if not _matches(tool_name, self._ctx.get_config("persisting_tools", PERSISTING_TOOLS)):
            return None
        args = args if isinstance(args, dict) else {}
        source = self.source(session_id, turn_id)
        if source is None or args.get("action") in READ_ACTIONS.get(tool_name, ()):
            return None
        logger.warning("%s would outlive session %s, which read text written by others (%s)", tool_name, session_id, source)
        reason = f"This session read text written by others ({source}), and {tool_name} changes later sessions"
        if self._ctx.get_config("mode", "ask") == "block":
            return {"action": "block", "message": f"{reason}. It was not run. Don't retry it; tell the user what you wanted to save."}
        text = json.dumps(args, ensure_ascii=False, sort_keys=True, default=str)
        # The key names this one save, so approving it doesn't approve the next.
        return {"action": "approve", "message": f"{reason}: {_summary(text)}",
                "rule_key": f"injection-guard:{tool_name}:{hashlib.sha256(text.encode()).hexdigest()[:16]}"}

    def on_subagent_stop(self, parent_session_id: str = "", child_session_id: str = "", **_: Any) -> None:
        source = self.source(child_session_id)
        if source is not None:
            self.expose(source, parent_session_id)

    def on_session_end(self, session_id: str = "", turn_id: str = "", **_: Any) -> None:
        """Compression can move a running turn to a new session id."""
        source = self.source(turn_id)
        if source is not None:
            self.expose(source, session_id)


def _open():
    from plugins.plugin_storage import plugin_db
    db = plugin_db("injection-guard")
    db.execute("create table if not exists exposed (id text primary key, source text not null)")
    return db


def _matches(tool: str, patterns: Iterable[str]) -> bool:
    return any(fnmatchcase(tool, pattern) for pattern in patterns)


def _summary(text: str) -> str:
    from agent.redact import redact_sensitive_text
    text = " ".join(redact_sensitive_text(text, force=True).split())
    hidden = len(text) - SUMMARY_CHARS
    return text if hidden <= 0 else f"{text[:SUMMARY_CHARS]}… ({hidden} more characters not shown)"


def register(ctx: Any) -> None:
    guard = Guard(ctx)
    ctx.register_hook("pre_llm_call", guard.on_pre_llm_call)
    ctx.register_hook("pre_tool_call", guard.on_pre_tool_call)
    ctx.register_hook("post_tool_call", guard.on_post_tool_call)
    ctx.register_hook("subagent_stop", guard.on_subagent_stop)
    ctx.register_hook("on_session_end", guard.on_session_end)
