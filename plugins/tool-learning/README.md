# tool-learning

Remembers which tool calls failed and what worked next, and tells later requests like that one. A port of
Dictator's `ToolLearning` (Telegram for macOS).

- **A lesson** is a tool, an error without its values, and the change that made the next call work. Refusals
  (blocked, denied, not allowed) never become lessons; a timeout becomes one only when a similar call then worked.
- **Who gets it:** a request gets at most 4, and only errors that at least 2 similar past requests, and at
  least 20% of them, ran into. Lessons stay with the sender they came from; subagents get none.
- **Private calls teach nothing:** calls that send messages, carry a credential or URL, or read text written by
  others (web, browser, MCP, downloads). Text from others that a local script prints can still end up in an
  error line, so lessons arrive framed as data.
- **Retirement:** a lesson goes when its error came back twice despite it, after 90 days without the error,
  or when the tool's schema changes.
- **Cache:** lessons join the new user message, so the cached prefix is unchanged.

`hermes tool-lessons` lists the errors that keep coming back. Fixing the skill, script or
`PATH` behind one is worth more than the lesson. `hermes tool-lessons reset` clears everything.

Off by default. Setting `inject: false` keeps learning and reporting without touching prompts.

    hermes plugins enable tool-learning

`evals/tool_learning/replay.py` replays a recorded `state.db` through the plugin, without calling a model.
Data lives in `<hermes home>/plugin-data/tool-learning/`. It holds fragments of commands
and error lines. A credential that no rule recognises (a short `-P` password, say) stays in its fragment, as it
does in `state.db`.
