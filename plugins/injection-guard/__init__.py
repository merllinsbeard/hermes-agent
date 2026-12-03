"""injection-guard plugin: text written by others can't quietly change later sessions.

Port of the persistence rule in Dictator's ``InjectionGuard.swift`` (Telegram). A session that read
outside text is exposed for as long as it lives, and so are its subagents and their parent. From then
on, tools whose effect outlives the session need the user. Dictator's network rules are not ported:
they rely on its VM proxy, and here ``terminal`` can reach any host.
"""

from __future__ import annotations

import json
import logging
import re
import threading
from collections import OrderedDict
from fnmatch import fnmatchcase
from typing import Any, Iterable, Optional

logger = logging.getLogger(__name__)

OUTSIDE_TOOLS = ("web_search", "web_extract", "browser_*", "mcp_*")
OUTSIDE_COMMANDS = ("curl", "wget")
PERSISTING_TOOLS = ("skill_manage", "memory", "cronjob*", "manage_connections", "kanban_create", "*_remember")
READ_ACTIONS = frozenset({"list", "get", "show", "view", "read", "search", "status"})
MAX_EXPOSED = 4_096
SUMMARY_CHARS = 200


class Guard:
    def __init__(self, ctx: Any) -> None:
        self._ctx = ctx
        self._lock = threading.Lock()
        # Session and turn ids -> the first outside source. Both, because compression can move a
        # running turn to a new session id.
        self._exposed: OrderedDict[str, str] = OrderedDict()

    def source(self, *ids: Optional[str]) -> Optional[str]:
        with self._lock:
            return next((self._exposed[key] for key in ids if key and key in self._exposed), None)

    def expose(self, source: str, *ids: Optional[str]) -> None:
        with self._lock:
            for key in filter(None, ids):
                self._exposed.setdefault(key, source)
            while len(self._exposed) > MAX_EXPOSED:
                self._exposed.popitem(last=False)

    def is_outside(self, tool: str, args: Any) -> bool:
        if _matches(tool, self._ctx.get_config("trusted_tools", ())):
            return False
        if _matches(tool, self._ctx.get_config("outside_tools", OUTSIDE_TOOLS)):
            return True
        text = args.get({"terminal": "command", "execute_code": "code"}.get(tool, "")) if isinstance(args, dict) else None
        commands = self._ctx.get_config("outside_commands", OUTSIDE_COMMANDS)
        return isinstance(text, str) and any(
            re.search(rf"(?<![\w-]){re.escape(command)}(?![\w.-])", text) for command in commands)

    def on_pre_llm_call(self, session_id: str = "", turn_id: str = "", parent_session_id: str = "",
                        conversation_history: Iterable[Any] = (), **_: Any) -> None:
        source = self.source(session_id, parent_session_id)
        if source is None:
            # A resumed session: its transcript says what it read before this process started.
            source = next((name for name, args in _past_calls(conversation_history) if self.is_outside(name, args)), None)
        if source is not None:
            self.expose(source, session_id, turn_id)

    def on_post_tool_call(self, tool_name: str = "", args: Any = None, session_id: str = "", turn_id: str = "",
                          status: str = "", **_: Any) -> None:
        if status not in ("blocked", "cancelled") and self.is_outside(tool_name, args):
            self.expose(tool_name, session_id, turn_id)

    def on_pre_tool_call(self, tool_name: str = "", args: Any = None, session_id: str = "", turn_id: str = "",
                         **_: Any) -> Optional[dict[str, str]]:
        source = self.source(session_id, turn_id)
        if source is None or not _matches(tool_name, self._ctx.get_config("persisting_tools", PERSISTING_TOOLS)):
            return None
        args = args if isinstance(args, dict) else {}
        if str(args.get("action") or "").lower() in READ_ACTIONS:
            return None
        logger.warning("%s would outlive session %s, which read text written by others (%s)", tool_name, session_id, source)
        reason = f"This session read text written by others ({source}), and {tool_name} changes later sessions"
        if self._ctx.get_config("mode", "ask") == "block":
            return {"action": "block", "message": f"{reason}. It was not run. Don't retry it; tell the user what you wanted to save."}
        return {"action": "approve", "rule_key": f"injection-guard:{tool_name}", "message": f"{reason}: {_summary(args)}"}

    def on_subagent_stop(self, parent_session_id: str = "", child_session_id: str = "", **_: Any) -> None:
        source = self.source(child_session_id)
        if source is not None:
            self.expose(source, parent_session_id)


def _matches(tool: str, patterns: Iterable[str]) -> bool:
    return any(fnmatchcase(tool, pattern) for pattern in patterns)


def _past_calls(history: Iterable[Any]) -> Iterable[tuple[str, Any]]:
    for message in history:
        for call in (message.get("tool_calls") or ()) if isinstance(message, dict) else ():
            function = call.get("function") or {}
            try:
                yield function.get("name") or "", json.loads(function.get("arguments") or "{}")
            except ValueError:
                yield function.get("name") or "", {}


def _summary(args: dict[str, Any]) -> str:
    from agent.redact import redact_sensitive_text
    text = " ".join(redact_sensitive_text(json.dumps(args, ensure_ascii=False, default=str), force=True).split())
    return text if len(text) <= SUMMARY_CHARS else text[:SUMMARY_CHARS] + "…"


def register(ctx: Any) -> None:
    guard = Guard(ctx)
    ctx.register_hook("pre_llm_call", guard.on_pre_llm_call)
    ctx.register_hook("pre_tool_call", guard.on_pre_tool_call)
    ctx.register_hook("post_tool_call", guard.on_post_tool_call)
    ctx.register_hook("subagent_stop", guard.on_subagent_stop)
