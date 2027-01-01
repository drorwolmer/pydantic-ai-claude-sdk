"""Prompt caching across requests: a request resumes the CLI's own saved session of the request
before it, instead of being sent pydantic-ai's history as messages.

The CLI adds to each request what the history doesn't have (its reminders, as rendered
attachments; a tail system message on 5.5 models; the prompt or CONTINUE), so the next request
differed from the cached prefix right after the system prompt, and every request wrote the
whole history to the cache again (a 5-request Haiku tool loop: 32k read / 38k written; resuming
the CLI's sessions, 61k read / 10k written).

- every run persists its session (no --no-session-persistence) under an id chosen here;
- after the run, the file must hold the whole response (its message id, and the CLI's denied
  tool_result for each of its calls: the CLI is stopped right after its result); it is then
  moved to a private store, keyed by the conversation as pydantic-ai will send it back (this
  request's messages + the response, as `conversation` maps them: thinking included);
- a request whose history (all but its last request) is a stored key resumes a copy of that
  session under its own id (so concurrent branches never share a file), its denied tool
  results replaced by the real ones (the last request's);
- otherwise (a first request, an edited history, another process) the history goes in as
  messages (_mapping.frames), and that session is persisted: the next request hits. So a CLI
  whose session files change only costs cache hits: this module then finds nothing to resume;
- the instructions are always the request's own, not those of the session's first request
  (`snapshot`: False, the SDK's option). Unchanged, the request starts with the same bytes.

A chat keeps two sessions in the store: its latest, and the one its last question started from,
so that asking that question again ("Try again") hits too. A run that goes on from a session
drops the ones before. Two conversations that branch from one history share it only until one
of them goes on; the other then sends its history once. (An answer that "Try again" replaced
stays until it is the oldest: it may be such a branch.)

The store keeps the last 64 sessions; past that, those kept for "Try again" go first (they hold
the whole conversation and the account email: a private temp dir, files 0600, deleted at exit).
Never stored: count_tokens's runs (cut off), NativeOutput's (the answer is a StructuredOutput
call that ran inside the CLI, not the text pydantic-ai replays), a stream left early, a
response cut off at max_tokens, a file that doesn't hold the whole response.
Nothing is left in the CLI's projects/ folder.
"""

import atexit
import hashlib
import json
import logging
import os
import shutil
import tempfile
import threading
import uuid
from collections import OrderedDict
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from pydantic_ai.messages import ModelMessage, ModelRequest, ModelResponse, UserPromptPart
from pydantic_ai.tools import ToolDefinition

from pydantic_ai_claude_sdk._mapping import Block, conversation, tool_id

_log = logging.getLogger(__name__)
LIMIT = 64  # sessions kept; each holds its whole conversation
# what the CLI notes on an entry whose tool call the hook denied
_DENIAL_KEYS = ("toolUseResult", "toolDenialKind", "permissionDecision")


@dataclass
class Plan:
    """A request's session file: which stored session it resumes, and whether it's kept."""

    id: str  # the run's session id (its file: projects/<cwd key>/<id>.jsonl)
    lookup: str | None  # the key of its history, all but the last request (None: no history)
    results: dict[str, Block]  # the last request's tool results, by tool_use_id
    question: bool = False  # the last request asks something (not only tool results)
    resumed: bool = False  # the stored session was found
    store: bool = True  # persist the run's session and keep it for the next request
    finished: bool = False  # the run's result came (not stopped early)
    # the tools it refers to, by name (_references): a session with a reference needs its tool
    loaded: dict[str, ToolDefinition] = field(default_factory=dict)


def key(messages: Sequence[ModelMessage]) -> str | None:
    """The conversation as the model sees it: the first request's system prompts and the turns
    (not the instructions or tools: the session file holds neither)."""
    system, turns = conversation(messages)
    if not turns:
        return None
    data = json.dumps([system, turns], sort_keys=True, default=str)
    return hashlib.sha256(data.encode()).hexdigest()


def plan(messages: Sequence[ModelMessage], *, store: bool) -> Plan:
    last = messages[-1]
    blocks = conversation([last])[1] if isinstance(last, ModelRequest) else []
    results = {b["tool_use_id"]: b for _, bs in blocks for b in bs if b["type"] == "tool_result"}
    return Plan(
        id=str(uuid.uuid4()),
        lookup=key(messages[:-1]),
        results=results,
        question=isinstance(last, ModelRequest)
        and any(isinstance(p, UserPromptPart) for p in last.parts),
        store=store,
    )


@dataclass
class _Saved:
    path: Path
    start: str | None = None  # the key of the session its last question started from
    loaded: dict[str, ToolDefinition] = field(default_factory=dict)  # as the plan's


class SessionStore:
    """Saved sessions by the key of the conversation they hold; at most `limit`, the least
    recently used dropped (see the module's docstring). Thread-safe: requests run concurrently."""

    def __init__(self, limit: int = LIMIT, directory: Path | None = None) -> None:
        self.limit = limit
        self._directory = directory
        self._sessions: OrderedDict[str, _Saved] = OrderedDict()
        self._held: dict[str, Path] = {}  # run id -> its session, until settled
        self._lock = threading.Lock()

    def __len__(self) -> int:
        return len(self._sessions)

    @property
    def directory(self) -> Path:
        with self._lock:
            if self._directory is None:
                self._directory = Path(tempfile.mkdtemp(prefix="claude-code-sessions-"))
                atexit.register(shutil.rmtree, self._directory, ignore_errors=True)
            self._directory.mkdir(mode=0o700, parents=True, exist_ok=True)
            return self._directory

    def loaded(self, plan: Plan) -> dict[str, ToolDefinition] | None:
        """The tools that the session stored for the plan's history refers to; None: no session."""
        with self._lock:
            saved = self._sessions.get(plan.lookup or "")
        return saved.loaded if saved else None

    def resume(self, plan: Plan, path: Path) -> bool:
        """Write the session stored for the plan's history to `path` as the plan's, its denied
        tool results replaced by the real ones. False when none is stored, it doesn't fit, or it
        can't be written (a full disk): the history is then sent as messages."""
        if plan.lookup is None:
            return False
        with self._lock:
            saved = self._sessions.get(plan.lookup)
            if saved is not None:
                self._sessions.move_to_end(plan.lookup)
        if saved is None:
            return False
        try:
            text = _patched(saved.path.read_text(), plan.id, plan.results)
        except OSError, ValueError:  # dropped meanwhile, or a broken line
            return False
        if text is None:
            return False
        try:
            _write_private(path, text)
        except OSError as e:
            _log.warning("Claude Code session not resumed: %s", e)
            path.unlink(missing_ok=True)  # half of it
            with self._lock:  # its room, for the session of the run that now sends the history
                self._sessions.pop(plan.lookup, None)
            saved.path.unlink(missing_ok=True)
            return False
        plan.resumed = True
        return True

    def hold(self, plan: Plan, path: Path) -> None:
        """The run's session file, once the CLI has stopped: into the store until settled."""
        if not plan.store or not path.exists():
            return
        try:
            held = self.directory / f"{plan.id}.jsonl"
        except OSError as e:  # not kept: the next request sends its history
            _log.warning("Claude Code session not kept: %s", e)
            return
        try:
            shutil.move(path, held)
            held.chmod(0o600)
        except OSError as e:
            _log.warning("Claude Code session not kept: %s", e)
            held.unlink(missing_ok=True)
            return
        with self._lock:
            self._held[plan.id] = held

    def settle(
        self, plan: Plan, messages: Sequence[ModelMessage], response: ModelResponse | None
    ) -> None:
        """Keep the run's held session under the conversation it now holds, if it holds the
        whole response; drop it otherwise (response None: the request failed). Kept, it takes
        the place of the session it resumed, unless the last question started from that one."""
        with self._lock:
            held = self._held.pop(plan.id, None)
        if held is None:
            return
        name = key([*messages, response]) if response is not None and plan.finished else None
        if name is None or response is None or not _whole(held, response):
            held.unlink(missing_ok=True)
            return
        with self._lock:
            dropped = [self._sessions.pop(name, None)]
            before = self._sessions.get(plan.lookup or "") if plan.resumed else None
            start = before.start if before else None
            if before and plan.question:  # a new question: the one before can't be asked again
                dropped.append(self._sessions.pop(start or "", None))
                start = plan.lookup
            elif before:  # a tool step
                dropped.append(self._sessions.pop(plan.lookup or "", None))
            self._sessions[name] = _Saved(held, start, plan.loaded)
            while len(self._sessions) > self.limit:
                starts = {s.start for s in self._sessions.values()}
                oldest = next((k for k in self._sessions if k in starts), None)
                dropped.append(self._sessions.pop(oldest or next(iter(self._sessions))))
        for saved in dropped:
            if saved is not None:
                saved.path.unlink(missing_ok=True)


STORE = SessionStore()


def _entries(text: str) -> list[dict[str, Any]]:
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def _blocks(entry: dict[str, Any]) -> list[dict[str, Any]]:
    message = entry.get("message")
    content = message.get("content") if isinstance(message, dict) else None
    return [b for b in content if isinstance(b, dict)] if isinstance(content, list) else []


def _whole(path: Path, response: ModelResponse) -> bool:
    """The session holds the response's message and a tool_result for each of its calls: a
    CLI stopped mid-write must not be resumed as if the conversation were whole."""
    try:
        entries = _entries(path.read_text())
    except OSError, ValueError:
        return False
    ids = {e["message"].get("id") for e in entries if e.get("type") == "assistant" and _blocks(e)}
    results = {
        b.get("tool_use_id")
        for e in entries
        if e.get("type") == "user"
        for b in _blocks(e)
        if b.get("type") == "tool_result"
    }
    calls = {tool_id(p.tool_call_id) for p in response.tool_calls}
    return response.provider_response_id in ids and calls <= results


def _patched(text: str, session_id: str, results: dict[str, Block]) -> str | None:
    """The session as `session_id`'s, the last response's denied tool results replaced by
    `results`. None unless `results` answers exactly the last response's calls."""
    entries = _entries(text)
    assistant = [e for e in entries if e.get("type") == "assistant" and _blocks(e)]
    if not assistant:
        return None
    last_id = assistant[-1]["message"].get("id")
    calls = {
        b.get("id")
        for e in assistant
        if e["message"].get("id") == last_id
        for b in _blocks(e)
        if b.get("type") == "tool_use"
    }
    if calls != set(results):
        return None
    replaced: set[str] = set()
    for entry in entries:
        if "sessionId" in entry:
            entry["sessionId"] = session_id
        for block in _blocks(entry) if entry.get("type") == "user" else []:
            real = results.get(block.get("tool_use_id", ""))
            if block.get("type") != "tool_result" or real is None:
                continue
            block.update(content=real["content"], is_error=real["is_error"])
            replaced.add(block["tool_use_id"])
            for k in _DENIAL_KEYS:
                entry.pop(k, None)
    if replaced != set(results):
        return None
    return "".join(json.dumps(e) + "\n" for e in entries)


def _write_private(path: Path, text: str) -> None:
    """Written 0600: a session holds the conversation and the account email."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as f:
        f.write(text)
