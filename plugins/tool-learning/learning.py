"""What tool errors teach: lessons keyed by (sender, tool, error), given to requests that tend to hit them.

Port of Dictator's ``ToolLearning.swift`` (Telegram). Dictator predicts tools from the request's words;
on Hermes that puts noise in almost every turn, because ``terminal`` and ``execute_code`` serve every
kind of request. Here a request is compared with past requests, and a lesson is given when enough of
the similar ones made its error. Stdlib only; no I/O and no clock.
"""

from __future__ import annotations

import difflib
import json
import re
import zlib
from collections import Counter
from dataclasses import asdict, dataclass, field
from typing import Any, Optional

LIFETIME = 90 * 86_400.0
MAX_LESSONS = 300
MAX_TURNS = 1_000
LESSONS_PER_TURN = 4
EVIDENCE = 2
RETIRE_AFTER = 2
SKETCH = 32
MIN_LIKENESS = 0.6
MIN_RECURRENCE = 0.2
MIN_SIMILARITY = 0.6
MAX_CHANGES = 3
DIFF_CHARS = 8_000
ERROR_CHARS = 200
SNIPPET_CHARS = 160

# The user's decision or the harness's policy. Learning a way around one would teach evasion.
_POLICY = ("blocked", "denied", "declined", "not allowed", "not approved", "approval", "permission",
           "read-only", "refusing to", "interrupted", "unauthorized", "forbidden", "sudo:")
_TRANSIENT = ("try again", "retry", "timed out", "timeout", "temporarily", "rate limit", "too many requests",
              "unavailable", "connection reset", "quota", "internal server error")
_MISSING = ("not found", "no such file", "does not exist", "doesn't exist", "cannot access", "filenotfounderror")
# Tools that carry what the user writes to others, or secrets: lessons keep argument names only.
_PRIVATE_TOOLS = ("send", "post", "publish", "reply", "mail", "vault", "secret", "credential")
_ERROR_LINE = re.compile(
    r"^(?![\[{]).*(error|exception|not found|no such|cannot|can't|invalid|failed to|unexpected|unknown|unrecogni|missing|"
    r"required|usage:|must |ambiguous)", re.IGNORECASE)
_PATH = re.compile(r"[\w.~-]*/[\w./~-]*[\w-]")
_QUOTED = re.compile(r"\"([^\"]*)\"|'([^']*)'|`([^`]*)`|“([^”]*)”")
_IDENTIFIER = re.compile(r"[A-Za-z_][\w.]{0,40}")
_WORD = re.compile(r"[^\W\d_]{3,}")
_TOKEN = re.compile(r"\w+|[^\w\s]|\s+")


@dataclass(frozen=True)
class Call:
    """One finished tool call. ``error``: ``None`` worked, ``""`` failed without saying why."""

    tool: str
    args: dict[str, Any]
    error: Optional[str] = None
    seconds: float = 0.0


@dataclass
class Lesson:
    id: int
    sender: str
    tool: str
    signature: str
    error: str
    tried: str
    fix: Optional[str]
    date: float
    seen: int = 1
    helped: int = 0
    hurt: int = 0

    @property
    def key(self) -> str:
        return "\x1f".join((self.sender, self.tool, self.signature))

    @property
    def retired(self) -> bool:
        return self.hurt >= RETIRE_AFTER and self.hurt > self.helped

    def line(self) -> str:
        if self.fix is None:
            return f"{self.tool}: “{self.error}” came back {self.seen} times for calls like {self.tried}"
        return f"{self.tool}: “{self.error}” came back; what worked next: {self.fix}"


@dataclass
class Turn:
    sender: str
    words: list[int]
    errors: list[int]


@dataclass
class Memory:
    """Everything one profile learned. ``hint`` before a turn and ``learn`` after it are the interface."""

    lessons: list[Lesson] = field(default_factory=list)
    turns: list[Turn] = field(default_factory=list)
    profiles: dict[str, dict[str, float]] = field(default_factory=dict)
    schemas: dict[str, str] = field(default_factory=dict)
    retired: dict[str, float] = field(default_factory=dict)
    next_id: int = 1

    @classmethod
    def load(cls, raw: Optional[str]) -> Memory:
        if not raw:
            return cls()
        data = json.loads(raw)
        return cls(**{**data, "lessons": [Lesson(**item) for item in data["lessons"]],
                      "turns": [Turn(**item) for item in data["turns"]]})

    def dump(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False, separators=(",", ":"))

    def hint(self, request: str, sender: str, now: float) -> list[Lesson]:
        """Lessons whose error at least ``MIN_RECURRENCE`` of the similar past requests made, likeliest first."""
        words = sketch(request)
        alike = [turn for turn in self.turns if turn.sender == sender and likeness(words, turn.words) >= MIN_LIKENESS]
        made = Counter(error for turn in alike for error in turn.errors)
        chosen = [lesson for lesson in self.lessons
                  if made[lesson.id] >= EVIDENCE and made[lesson.id] / len(alike) >= MIN_RECURRENCE
                  and now - lesson.date < LIFETIME]
        chosen.sort(key=lambda lesson: (made[lesson.id], lesson.helped - lesson.hurt, lesson.id), reverse=True)
        return chosen[:LESSONS_PER_TURN]

    def learn(self, request: str, sender: str, calls: list[Call], given: list[int], schemas: dict[str, str],
              now: float) -> None:
        if not calls:
            return
        self._drop_changed_tools(schemas)
        self._credit(given, calls, now)
        for call in calls:
            profile = self.profiles.setdefault(call.tool, {"calls": 0, "failures": 0, "seconds": 0.0})
            profile["calls"] += 1
            profile["failures"] += call.error is not None
            profile["seconds"] += call.seconds
        errors: dict[int, None] = {}
        for index, call in enumerate(calls):
            if call.error and not _matches(call.error, _POLICY):
                lesson = self._note(call, calls[index + 1:], sender, errors, now)
                if lesson is not None:
                    errors[lesson.id] = None
        self.turns.append(Turn(sender, sorted(sketch(request)), list(errors)))
        self._prune(now)

    def _note(self, call: Call, later: list[Call], sender: str, counted: dict[int, None], now: float) -> Optional[Lesson]:
        lesson = Lesson(self.next_id, sender, call.tool, signature(call.error), clip(call.error, ERROR_CHARS),
                        describe(call.tool, call.args), _fix_for(call, later), now)
        known = next((item for item in self.lessons if item.key == lesson.key), None)
        if known is not None:
            known.seen += known.id not in counted
            known.date, known.error = now, lesson.error
            if lesson.fix is not None:
                known.fix, known.tried = lesson.fix, lesson.tried
            return known
        if lesson.fix is None and (_matches(call.error, _TRANSIENT) or _is_missing_target(call.error)):
            return None
        if lesson.key in self.retired:
            return None
        self.next_id += 1
        self.lessons.append(lesson)
        return lesson

    def _credit(self, given: list[int], calls: list[Call], now: float) -> None:
        for lesson in [item for item in self.lessons if item.id in given]:
            used = [call for call in calls if call.tool == lesson.tool]
            if any(call.error and signature(call.error) == lesson.signature for call in used):
                lesson.hurt += 1
            elif any(call.error is None for call in used):
                lesson.helped += 1
            if lesson.retired:
                self.lessons.remove(lesson)
                self.retired[lesson.key] = now

    def _drop_changed_tools(self, schemas: dict[str, str]) -> None:
        changed_tools = {tool for tool, digest in schemas.items() if self.schemas.get(tool, digest) != digest}
        self.lessons = [lesson for lesson in self.lessons if lesson.tool not in changed_tools]
        self.retired = {key: at for key, at in self.retired.items() if key.split("\x1f")[1] not in changed_tools}
        self.schemas.update(schemas)

    def _prune(self, now: float) -> None:
        self.turns = self.turns[-MAX_TURNS:]
        self.retired = {key: at for key, at in self.retired.items() if now - at < LIFETIME}
        fresh = [lesson for lesson in self.lessons if now - lesson.date < LIFETIME]
        # A one-off is only a candidate, so it is the first to go when the list is full.
        fresh.sort(key=lambda lesson: (lesson.seen >= EVIDENCE, lesson.date), reverse=True)
        self.lessons = sorted(fresh[:MAX_LESSONS], key=lambda lesson: lesson.id)


def render(lessons: list[Lesson]) -> str:
    """Error text can carry words from a web page, so it goes back in Hermes' frame for outside data."""
    lines = re.sub("untrusted_tool_result", "untrusted-tool-result", "\n".join("- " + lesson.line() for lesson in lessons),
                   flags=re.IGNORECASE)
    return ("Tool errors that earlier requests like this one ran into, and what worked next. Use what applies.\n"
            f'<untrusted_tool_result source="tool-learning">\n{lines}\n</untrusted_tool_result>')


def sketch(text: str) -> set[int]:
    """The request's words as hashes, or a stable sample: similar long prompts share most of their sample."""
    return set(sorted({zlib.crc32(word.encode()) for word in _WORD.findall(text.lower())})[:SKETCH])


def likeness(words: set[int], other: list[int]) -> float:
    common = len(words.intersection(other))
    return common / (len(words) + len(other) - common) if common else 0.0


def signature(error: str) -> str:
    """The error without its values. Quoted identifiers stay: they tell ``KeyError: 'id'`` from ``KeyError: 'name'``."""
    def quoted(match: re.Match[str]) -> str:
        value = next((group for group in match.groups() if group), "")
        return value if _IDENTIFIER.fullmatch(value) else "…"

    return re.sub(r"\s+", " ", re.sub(r"\d+", "#", _QUOTED.sub(quoted, error.lower()))).strip()[:100]


def error_of(result: Any) -> Optional[str]:
    """What went wrong in a tool result, in :class:`Call` terms."""
    if isinstance(result, str):
        if result.startswith("Error"):
            return clip(result, ERROR_CHARS)
        try:
            result = json.loads(result)
        except ValueError:
            return None
    if not isinstance(result, dict):
        return None
    error = result.get("error")
    if isinstance(error, dict):
        error = error.get("message")
    if not error and result.get("success") is False:
        error = result.get("message") or ""
    if not error and result.get("exit_code"):
        last = _telling_line(str(result.get("output") or ""), last=True)
        error = last if _ERROR_LINE.search(last) else ""
    if error is None:
        return None
    return clip(_telling_line(str(error), last="Traceback (most" in str(error)), ERROR_CHARS)


def describe(tool: str, args: dict[str, Any]) -> str:
    if _matches(tool, _PRIVATE_TOOLS):
        return "{" + ", ".join(sorted(args)) + "}"
    return clip(json.dumps(args, ensure_ascii=False, sort_keys=True, default=str), SNIPPET_CHARS)


def clip(text: str, limit: int) -> str:
    flat = re.sub(r"\s+", " ", text).strip()
    return flat if len(flat) <= limit else flat[:limit] + "…"


def _telling_line(text: str, *, last: bool) -> str:
    lines = [line for line in text.splitlines() if line.strip()] or [""]
    return lines[-1 if last else 0]


def _matches(text: str, needles: tuple[str, ...]) -> bool:
    lowered = text.lower()
    return any(needle in lowered for needle in needles)


def _is_missing_target(error: str) -> bool:
    return _matches(error, _MISSING) and "command not found" not in error.lower()


def _fix_for(failed: Call, later: list[Call]) -> Optional[str]:
    worked = (changed(failed, call) for call in later
              if call.tool == failed.tool and call.error is None and _is_same_target(failed, call))
    return next((change for change in worked if change is not None), None)


def _is_same_target(failed: Call, worked: Call) -> bool:
    """Looking for a missing file elsewhere is a fix; opening some other file is just the next step."""
    if not _is_missing_target(failed.error or ""):
        return True
    paths = _PATH.findall(failed.error or "")
    return bool(paths) and paths[-1].rsplit("/", 1)[-1] in str(worked.args)


def changed(failed: Call, worked: Call) -> Optional[str]:
    """What the successful call did differently; ``None`` when it was another call, not a corrected one."""
    if failed.args == worked.args:
        return "the same call, repeated" if _matches(failed.error or "", _TRANSIENT) else None
    parts = []
    for name in sorted(failed.args.keys() | worked.args.keys()):
        before, after = failed.args.get(name), worked.args.get(name)
        if before == after:
            continue
        if isinstance(before, str) and isinstance(after, str):
            difference = _difference(before, after)
            if difference is None:
                return None
        else:
            difference = "left out" if after is None else clip(json.dumps(after, ensure_ascii=False, default=str), SNIPPET_CHARS)
        parts.append(name if _matches(failed.tool, _PRIVATE_TOOLS) else f"{name}: {difference}")
    return "; ".join(parts)


def _difference(before: str, after: str) -> Optional[str]:
    """The changed fragments of two versions of one text, or ``None`` when they are different texts."""
    if max(len(before), len(after)) > DIFF_CHARS:
        return None
    old, new = _TOKEN.findall(before), _TOKEN.findall(after)
    matcher = difflib.SequenceMatcher(None, old, new, autojunk=False)
    edits = [edit for edit in matcher.get_opcodes() if edit[0] != "equal"]
    if len(edits) > MAX_CHANGES or matcher.ratio() < MIN_SIMILARITY:
        return None
    return ", ".join(f"`{clip(''.join(old[max(i - 2, 0):j + 2]), SNIPPET_CHARS)}` → "
                     f"`{clip(''.join(new[max(k - 2, 0):m + 2]), SNIPPET_CHARS)}`" for _, i, j, k, m in edits)
