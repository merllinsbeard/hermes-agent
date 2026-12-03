# injection-guard

A web page, a chat or a tool result can carry hidden instructions. This plugin keeps them from outliving the
session: once a session has read text written by others, saving a skill, a memory, a cron job or a Kanban card
needs the user. A port of the persistence rule in Dictator's `InjectionGuard` (Telegram for macOS).

Exposure follows subagents, compression and resumed sessions. Reading, running commands and editing project
files are not gated.

| Setting | Meaning |
|---|---|
| `mode: ask` (default) | Hermes' approval prompt. With `approvals.mode: off`, or cron and single-query runs set to approve, the call runs and only a log line remains. |
| `mode: block` | Refuse the call. Unattended jobs that read the web and save skills or memories will fail. |
| `trusted_tools`, `outside_tools`, `outside_commands`, `persisting_tools` | Patterns for what counts as outside text and what persists. |

Not covered: `terminal`, `write_file` and `patch` can still write the same files directly. Keep
`security.protected_instruction_files` on (the default) for instruction files. `evals/injection_guard/replay.py` counts how often the plugin
would have asked on a recorded `state.db`.

Off by default.

    hermes plugins enable injection-guard
