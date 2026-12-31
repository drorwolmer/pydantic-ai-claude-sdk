"""What the real Claude Code CLI (bundled with claude-agent-sdk) sends to the API: recorded by a
stand-in on 127.0.0.1, with no model and no login. The other tests fake the CLI, so a new CLI that
changes its requests fails only here: run these before widening the claude-agent-sdk pin."""

import asyncio
import json
from collections.abc import Generator
from pathlib import Path
from typing import Any

import pytest
from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelRequestPart,
    UserPromptPart,
)
from pydantic_ai.models import ModelRequestParameters

from pydantic_ai_claude_sdk import ClaudeCodeModel
from recorder import Recorder, recording, refuse, say, think
from test_claude_code import fresh_sessions  # noqa: F401 - autouse: each test its own store


@pytest.fixture
def api() -> Generator[Recorder]:
    with recording() as recorder:
        yield recorder


def _bare(value: Any) -> Any:
    """Without the cache's own marks, which move."""
    if isinstance(value, dict):
        return {k: _bare(v) for k, v in value.items() if k != "cache_control"}
    return [_bare(v) for v in value] if isinstance(value, list) else value


def _cached(body: dict[str, Any]) -> list[str]:
    """The request in the order the API caches it: tools (a deferred one isn't in the prompt; the
    first adds a text before it), system, messages."""
    tools = body.get("tools", [])
    said: list[Any] = [any(t.get("defer_loading") for t in tools)]
    said += [t for t in tools if not t.get("defer_loading")] + body["system"]
    for m in body["messages"]:
        content = m["content"]
        blocks = content if isinstance(content, list) else [say(content)]
        said += [[m["role"], b] for b in blocks]
    return [json.dumps(_bare(b), sort_keys=True) for b in said]


def _continues(before: dict[str, Any], after: dict[str, Any]) -> bool:
    """`after` starts with the whole of `before`: the cache is read, not written again."""
    a, b = _cached(before), _cached(after)
    return b[: len(a)] == a


class Chat:
    """A conversation, request by request, as pydantic-ai keeps it."""

    def __init__(self, model: ClaudeCodeModel) -> None:
        self.model = model
        self.messages: list[ModelMessage] = []

    def ask(
        self,
        *parts: ModelRequestPart | str,
        instructions: str | None = None,
        params: ModelRequestParameters | None = None,
    ) -> None:
        sent = [UserPromptPart(p) if isinstance(p, str) else p for p in parts]
        self.messages.append(ModelRequest(parts=sent, instructions=instructions))
        params = params or ModelRequestParameters()
        self.messages.append(asyncio.run(self.model.request(self.messages, None, params)))


def test_an_open_chat_gets_the_current_instructions(api: Recorder, tmp_path: Path) -> None:
    """The CLI goes on with a session's first system prompt unless told not to."""
    api.answers = [[think("a"), say("one")], [say("two")], [say("three")], [say("four")]]
    chat = Chat(api.model(tmp_path))
    for day in ("Monday", "Monday", "Tuesday", "Tuesday"):
        chat.ask("Which day?", instructions=f"Today is {day}.")
    told = [json.dumps(body["system"]) for body in api.bodies]
    assert ["Monday" in t for t in told] == [True, True, False, False]
    assert ["Tuesday" in t for t in told] == [False, False, True, True]
    # unchanged, the request starts with the one before, to the byte
    assert _continues(api.bodies[0], api.bodies[1])
    assert _continues(api.bodies[2], api.bodies[3])


def test_thinking_from_before_the_instructions_changed(api: Recorder, tmp_path: Path) -> None:
    """The API may refuse it (a 400: thinking is bound to what came before it). The CLI then sends
    the request again without it, and leaves it out from then on."""
    refused = refuse(
        400,
        "messages.1.content.0: Invalid `signature` in `thinking` block. "
        "The block is bound to a different conversation.",
    )
    api.answers = [[think("a"), say("one")], [refused], [think("b"), say("two")], [say("three")]]
    chat = Chat(api.model(tmp_path))
    for day in ("Monday", "Tuesday", "Tuesday"):
        chat.ask("Which day?", instructions=f"Today is {day}.")
    thought = [
        [b["thinking"] for m in body["messages"] for b in m["content"] if "thinking" in b]
        for body in api.bodies
    ]
    assert thought == [[], ["a"], [], ["b"]]
