"""Replay recorded turns through the tool-learning plugin, oldest first, without calling a model.

Reads a Hermes ``state.db`` read-only in short chunks and answers two questions: would a lesson have
been in the prompt when the same tool error came back (coverage), and how often was an injected lesson
about an error the turn then really made (precision)? The recorded turns ran WITHOUT lessons, so this
measures prediction, not errors prevented.

    python evals/tool_learning/replay.py ~/.hermes/state.db --days 30 [--show 20]
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import re
import sqlite3
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Iterator

_spec = importlib.util.spec_from_file_location(
    "tool_learning_core", Path(__file__).resolve().parents[2] / "plugins" / "tool-learning" / "learning.py")
learning = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = learning
_spec.loader.exec_module(learning)

CHUNK = 4_000
# Rows the harness writes into the transcript as user messages inside a running turn.
CONTINUATION = re.compile(r"\[(CONTEXT COMPACTION|Your active task list|STILL IN PROGRESS|System:|OUT-OF-BAND)")
WRAPPER = re.compile(r"\A<untrusted_tool_result[^>]*>\n.*?\n\n(.*)\n</untrusted_tool_result>\s*\Z", re.DOTALL)


def rows(path: str, since: float) -> Iterator[tuple[Any, ...]]:
    db = sqlite3.connect(f"file:{Path(path).expanduser()}?mode=ro", uri=True, timeout=10)
    low = db.execute("select min(id) from messages where timestamp >= ?", (since,)).fetchone()[0] or 0
    high = db.execute("select max(id) from messages").fetchone()[0] or 0
    for start in range(low, high + 1, CHUNK):
        yield from db.execute(
            "select m.session_id, coalesce(s.user_id, ''), m.role, m.content, m.tool_calls, m.tool_call_id, m.timestamp "
            "from messages m join sessions s on s.id = m.session_id "
            "where m.id >= ? and m.id < ? and s.source != 'subagent' and m.role in ('user', 'assistant', 'tool') order by m.id",
            (start, start + CHUNK)).fetchall()


def turns(path: str, since: float) -> Iterator[tuple[str, str, list[Any], float]]:
    """``(request, sender, calls, finished_at)`` per recorded turn, ordered by when the turn ended."""
    open_turns: dict[str, dict[str, Any]] = {}
    done = []
    for session, sender, role, content, tool_calls, call_id, at in rows(path, since):
        if role == "user" and not CONTINUATION.match(content or ""):
            if session in open_turns:
                done.append(open_turns.pop(session))
            open_turns[session] = {"request": content or "", "sender": sender, "calls": [], "names": {}, "at": at}
        turn = open_turns.get(session)
        if turn is None:
            continue
        turn["at"] = at
        if role == "assistant" and tool_calls:
            for call in json.loads(tool_calls):
                function = call.get("function") or {}
                turn["names"][call.get("id")] = (function.get("name") or "", function.get("arguments") or "{}")
        elif role == "tool" and call_id in turn["names"]:
            name, arguments = turn["names"][call_id]
            try:
                args = json.loads(arguments)
            except ValueError:
                args = {}
            if name == "tool_call":  # live hooks see the tool behind the Tool Search bridge
                inner = args.get("calls") if isinstance(args, dict) else None
                if not isinstance(inner, list) or len(inner) != 1 or not isinstance(inner[0], dict):
                    continue
                name, args = inner[0].get("name") or name, inner[0].get("arguments")
            wrapped = WRAPPER.match(content or "")
            error = learning.error_of(wrapped.group(1) if wrapped else content)
            args = args if isinstance(args, dict) else {}
            turn["calls"].append(learning.Call(name, args, error, private=learning.is_private(name, args)))
    done.extend(open_turns.values())
    for turn in sorted(done, key=lambda item: item["at"]):
        yield turn["request"], turn["sender"], turn["calls"], turn["at"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("db")
    parser.add_argument("--days", type=float, default=30)
    parser.add_argument("--show", type=int, default=0, help="print this many of the most useful lessons")
    options = parser.parse_args()
    memory = learning.Memory()
    totals: Counter[str] = Counter()
    hits: Counter[int] = Counter()
    texts = {}
    for request, sender, calls, at in turns(options.db, time.time() - options.days * 86_400):
        if not calls:
            continue
        given = memory.hint(request, sender, at)
        errors = {(call.tool, learning.signature(call.error)) for call in calls if call.error is not None}
        known = {(item.tool, item.signature) for item in memory.lessons if item.sender == sender}
        useful = [item for item in given if (item.tool, item.signature) in errors]
        totals.update(turns=1, calls=len(calls), errors=sum(call.error is not None for call in calls),
                      distinct=len(errors), repeats=len(errors & known), given=len(given), useful=len(useful),
                      hinted=bool(given), chars=len(learning.render(given)) if given else 0)
        for item in useful:
            hits[item.id] += 1
            texts[item.id] = item.line()
        # No credit: the recorded turn never saw the lesson, so it can't be blamed for the error.
        memory.learn(request, sender, calls, [], {}, at)
    print(json.dumps({
        **totals, "lessons": len(memory.lessons), "with_fix": sum(item.fix is not None for item in memory.lessons),
        "coverage_of_repeats": round(totals["useful"] / max(totals["repeats"], 1), 3),
        "precision": round(totals["useful"] / max(totals["given"], 1), 3),
        "chars_per_hinted_turn": totals["chars"] // max(totals["hinted"], 1)}, indent=2))
    for lesson_id, count in hits.most_common(options.show):
        print(f"{count:4} {texts[lesson_id]}")


if __name__ == "__main__":
    main()
