# injection-guard

A web page, a chat or a tool result can carry hidden instructions. This plugin keeps them from outliving the
session: once a session has read text written by others, saving a skill, a memory, a cron job or a Kanban card
needs the user. A port of the persistence rule in Dictator's `InjectionGuard` (Telegram for macOS).

Exposure is stored per session, so it survives compression and restarts. It also follows subagents and branched
sessions. Reading, running commands and editing project files are not gated.

| Setting | Meaning |
|---|---|
| `mode: ask` (default) | Hermes' approval prompt. With `approvals.mode: off`, or cron and single-query runs set to approve, the call runs and only a log line remains. |
| `mode: block` | Refuse the call. Unattended jobs that read the web and save skills or memories will fail. |
| `trusted_tools`, `outside_tools`, `outside_commands`, `persisting_tools` | Patterns for what counts as outside text and what persists. |

Not covered:

- `terminal`, `write_file` and `patch` can still write the same files directly. Keep
  `security.protected_instruction_files` on (the default) for instruction files.
- Comments and results on existing Kanban cards, because a worker has to report what it found.
- Text from earlier sessions that comes back through `session_search` or memory.
- Scripts that fetch pages without naming one of the `outside_commands`, and outside text saved to a file earlier.
- With `compression.in_place: false`, a session that rotates before its first call of a turn starts clean.

`evals/injection_guard/replay.py` counts how often the plugin would have asked on a recorded `state.db`. Expect
a lot: an agent that reads the web in most sessions is asked about most saves.

Off by default.

    hermes plugins enable injection-guard
