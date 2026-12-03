"""tool-learning plugin: watches a turn's tool calls and gives later, similar requests what they taught.

``pre_llm_call`` adds lessons to the user message (the cached prefix is untouched), ``post_tool_call``
collects the turn's calls, ``on_session_end`` (end of each turn) learns from them. Rules: ``learning.py``.
"""

from __future__ import annotations

import hashlib
import json
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any, Optional

from . import learning

MAX_OPEN_TURNS = 256


@dataclass
class _OpenTurn:
    request: str
    sender: str
    given: list[int]
    calls: list[learning.Call] = field(default_factory=list)


class _Recorder:
    def __init__(self, ctx: Any) -> None:
        self._ctx = ctx
        self._lock = threading.Lock()
        # Keyed by turn id. A turn that dies without its end hook ages out.
        self._turns: OrderedDict[str, _OpenTurn] = OrderedDict()

    def on_pre_llm_call(self, turn_id: str = "", user_message: Any = "", sender_id: str = "", **_: Any) -> Optional[dict]:
        request = _text(user_message)
        lessons = []
        if self._ctx.get_config("inject", True):
            lessons = _read().hint(request, sender_id, time.time())
        with self._lock:
            self._turns[turn_id] = _OpenTurn(request, sender_id, [lesson.id for lesson in lessons])
            while len(self._turns) > MAX_OPEN_TURNS:
                self._turns.popitem(last=False)
        return {"context": learning.render(lessons)} if lessons else None

    def on_post_tool_call(self, tool_name: str = "", args: Any = None, result: Any = None, turn_id: str = "",
                          duration_ms: int = 0, status: str = "", error_message: Optional[str] = None, **_: Any) -> None:
        # Blocked and cancelled calls are the user's or the harness's decision, not the tool's.
        if status in ("blocked", "cancelled"):
            return
        error = None
        if status != "ok":
            error = learning.error_of(result)
            error = _redact(error_message or "" if error is None else error)
        call = learning.Call(tool_name, _redact(args if isinstance(args, dict) else {}), error, duration_ms / 1000)
        with self._lock:
            turn = self._turns.get(turn_id)
            if turn is not None:
                turn.calls.append(call)

    def on_session_end(self, turn_id: str = "", **_: Any) -> None:
        with self._lock:
            turn = self._turns.pop(turn_id, None)
        if turn is None or not turn.calls:
            return
        schemas = _schemas({call.tool for call in turn.calls})
        _update(lambda memory: memory.learn(turn.request, turn.sender, turn.calls, turn.given, schemas, time.time()))


def _text(message: Any) -> str:
    """The words of a user message; a multimodal one is a list of parts."""
    if isinstance(message, list):
        return " ".join(str(part.get("text") or "") for part in message if isinstance(part, dict))
    return str(message or "")


def _redact(value: Any) -> Any:
    if isinstance(value, str):
        from agent.redact import redact_sensitive_text
        # One character past the diff limit still marks the text as too long to compare.
        return redact_sensitive_text(value[:learning.DIFF_CHARS + 1], force=True)
    if isinstance(value, dict):
        return {name: _redact(item) for name, item in value.items()}
    return [_redact(item) for item in value] if isinstance(value, list) else value


def _schemas(tools: set[str]) -> dict[str, str]:
    from tools.registry import registry
    found = {tool: (registry.get_schema(tool) or {}).get("parameters") for tool in tools}
    return {tool: hashlib.sha256(json.dumps(schema, sort_keys=True, default=str).encode()).hexdigest()[:12]
            for tool, schema in found.items() if schema}


def _open():
    from plugins.plugin_storage import plugin_db
    db = plugin_db("tool-learning")
    db.isolation_level = None
    db.execute("create table if not exists memory (id integer primary key check (id = 1), data text not null)")
    return db


def _load(db: Any) -> learning.Memory:
    row = db.execute("select data from memory").fetchone()
    return learning.Memory.load(row[0] if row else None)


def _read() -> learning.Memory:
    db = _open()
    try:
        return _load(db)
    finally:
        db.close()


def _update(change: Any) -> None:
    """Read, change and write in one transaction: gateway, cron and Kanban workers share the file."""
    db = _open()
    try:
        db.execute("begin immediate")
        memory = _load(db)
        change(memory)
        db.execute("insert or replace into memory values (1, ?)", (memory.dump(),))
        db.execute("commit")
    finally:
        db.close()


def report(limit: int = 20) -> str:
    memory = _read()
    lessons = sorted(memory.lessons, key=lambda lesson: (lesson.seen, lesson.date), reverse=True)
    if not memory.profiles:
        return "Nothing learned yet: lessons come from turns where a tool call failed."
    lines = ["Errors that keep coming back (fix the skill, script or PATH that causes them):"]
    lines += [f"  {lesson.seen}x, helped {lesson.helped}, hurt {lesson.hurt} - {lesson.line()}" for lesson in lessons[:limit]]
    lines.append("Tools:")
    for tool, profile in sorted(memory.profiles.items(), key=lambda item: -item[1]["failures"])[:limit]:
        calls = int(profile["calls"])
        lines.append(f"  {tool}: {calls} calls, {profile['failures'] / calls:.0%} failed, {profile['seconds'] / calls:.1f}s average")
    return "\n".join(lines)


def _run(action: str) -> str:
    if action == "reset":
        _update(lambda memory: memory.__init__())
        return "Tool lessons cleared."
    return report()


def register(ctx: Any) -> None:
    recorder = _Recorder(ctx)
    ctx.register_hook("pre_llm_call", recorder.on_pre_llm_call)
    ctx.register_hook("post_tool_call", recorder.on_post_tool_call)
    ctx.register_hook("on_session_end", recorder.on_session_end)
    ctx.register_command("tool-lessons", handler=lambda raw: _run(raw.strip()), args_hint="[reset]",
                         description="Show or clear what failed tool calls taught.")
    ctx.register_cli_command(
        "tool-lessons", help="Show or clear what failed tool calls taught",
        setup_fn=lambda parser: parser.add_argument("action", nargs="?", choices=("report", "reset"), default="report"),
        handler_fn=lambda args: print(_run(args.action)))
