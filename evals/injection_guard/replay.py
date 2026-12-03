"""Replay recorded tool calls through the injection-guard plugin: how often would it have asked?

Reads a Hermes ``state.db`` read-only. Subagent exposure is not replayed, so counts are a lower bound.

    python evals/injection_guard/replay.py ~/.hermes/state.db --days 30 [--setting trusted_tools='["mcp__notes__*"]']
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import logging
import sqlite3
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
_spec = importlib.util.spec_from_file_location("injection_guard", ROOT / "plugins" / "injection-guard" / "__init__.py")
plugin = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(plugin)
CHUNK = 4_000


class Settings(dict):
    get_config = dict.get


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("db")
    parser.add_argument("--days", type=float, default=30)
    parser.add_argument("--setting", action="append", default=[], metavar="KEY=JSON")
    options = parser.parse_args()
    logging.disable(logging.WARNING)
    settings = Settings({key: json.loads(value) for key, value in (item.split("=", 1) for item in options.setting)})
    guard = plugin.Guard(settings)
    db = sqlite3.connect(f"file:{Path(options.db).expanduser()}?mode=ro", uri=True, timeout=10)
    low = db.execute("select min(id) from messages where timestamp >= ?",
                     (time.time() - options.days * 86_400,)).fetchone()[0] or 0
    high = db.execute("select max(id) from messages").fetchone()[0] or 0
    asked: Counter[tuple[str, str]] = Counter()
    sessions = set()
    persisting = 0
    for start in range(low, high + 1, CHUNK):
        for session, source, calls in db.execute(
                "select m.session_id, s.source, m.tool_calls from messages m join sessions s on s.id = m.session_id "
                "where m.id >= ? and m.id < ? and m.role = 'assistant' and m.tool_calls is not null order by m.id",
                (start, start + CHUNK)).fetchall():
            for tool, args in plugin._past_calls([{"tool_calls": json.loads(calls)}]):
                persisting += plugin._matches(tool, plugin.PERSISTING_TOOLS)
                if guard.on_pre_tool_call(tool_name=tool, args=args, session_id=session):
                    asked[source, tool] += 1
                    sessions.add(session)
                guard.on_post_tool_call(tool_name=tool, args=args, session_id=session)
    print(f"persisting calls {persisting}, would ask {sum(asked.values())} in {len(sessions)} sessions")
    for (source, tool), count in asked.most_common():
        print(f"{count:5} {source:10} {tool}")


if __name__ == "__main__":
    main()
