"""Tools loaded in the middle of a conversation, by reference, so that the prompt cache holds.

The API caches a prompt in order: tools, system, messages. A tool added to `tools` writes all of
it again (Opus 5.6, live: 14,760 tokens at each load; by reference, 361). So a tool that a tool
return of the conversation loaded is sent with `defer_loading`, which keeps it out of the prompt,
and that return becomes a `tool_reference`, which the API replaces with the tool's definition
where it stands ("Custom tool search implementation" in Anthropic's docs). A return loads tools
when it is:

- pydantic-ai's own ToolSearch's;
- a `<functions>` block with a `<function>{"name": ...}</function>` for each and nothing around
  it, as Claude Code and claude.ai write loaded tools. With other text it stays as it is (a
  reference can't carry it), and the tools it loaded go up front, as any other.

Only tools the request offers are referred to: the API refuses a reference to any other (the CLI
takes those out of a session it resumes). The first deferred tool of a conversation also adds a
text before the whole prompt, so a request that may load tools later says so from the start, with
pydantic-ai's placeholder.

It takes the CLI's tool search: without it the CLI takes the references out of the messages, and
the model would never see the tools. The CLI offers its own `ToolSearch` then (it isn't sent:
CLAUDE_CODE_EXTRA_BODY's `tools` replace the CLI's), and lists it as it starts. When it isn't
there, that run is given up and the request made again with every tool up front, as are all after
it in this process (`Unsupported`, in _messages)."""

import json
import re
from collections.abc import Iterator, Sequence
from dataclasses import replace
from typing import Any

from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelRequestPart,
    ToolAvailabilityDeltaPart,
    ToolReturnPart,
    ToolSearchReturnPart,
)
from pydantic_ai.models import ModelRequestParameters
from pydantic_ai.toolsets._deferred_capability_loader import DEFERRED_TOOLS_PLACEHOLDER_NAME

from pydantic_ai_claude_sdk._mapping import PREFIX, Block, ClaudeRequest, tool_id, wire_name

BUILTIN = "ToolSearch"  # the CLI's own tool: offered when its tool search works
PLACEHOLDER: Block = {
    "name": DEFERRED_TOOLS_PLACEHOLDER_NAME,
    "description": "Placeholder that lets deferred tools be added later; never callable.",
    "input_schema": {"type": "object", "properties": {}},
    "defer_loading": True,
}
_FUNCTION = re.compile(r"<function>(.*?)</function>", re.DOTALL)
_FUNCTIONS = re.compile(rf"\s*<functions>(\s*{_FUNCTION.pattern})+\s*</functions>\s*", re.DOTALL)
# (the CLI binary, the model) whose CLI turned out to have no tool search, in this process
UNSUPPORTED: set[tuple[str | None, str]] = set()


class Unsupported(Exception):  # noqa: N818 - a signal, never seen by callers
    """The CLI has no tool search. It said so as it started: no answer has come yet."""


def refer(
    req: ClaudeRequest, messages: Sequence[ModelMessage], params: ModelRequestParameters
) -> None:
    """Make the request load its tools by reference, when it has any to load, now or later."""
    outputs = {t.name for t in params.output_tools}
    offered = {t.name for t in req.tools} - outputs
    loads = {
        tool_id(part.tool_call_id): names
        for part in _returns(messages)
        if (names := [n for n in _loaded(part) if n in offered])
    }
    deferred = {name for names in loads.values() for name in names}
    later = params.may_add_deferred_tools or any(
        params.visibility_of(t.name) == "withheld" for t in params.function_tools
    )
    # at least one tool must not be deferred: the API refuses the request otherwise
    if not (deferred or later) or not {t.name for t in req.tools} - deferred:
        return
    req.by_reference = True
    req.env["ENABLE_TOOL_SEARCH"] = "true"
    req.deferred = {PREFIX + wire_name(name) for name in deferred}
    results = [b for m in req.history for b in m["message"]["content"]]
    results += req.session.results.values() if req.session else []
    for block in results:
        if block["type"] == "tool_result" and (names := loads.get(block["tool_use_id"])):
            block["content"] = [
                {"type": "tool_reference", "tool_name": PREFIX + wire_name(n)} for n in names
            ]


def without_news(messages: list[ModelMessage]) -> list[ModelMessage]:
    """The messages without pydantic-ai's word that a tool a return loaded is now available: the
    reference says it. On a model without system turns it comes as `<system>` text, and the first
    of those adds an explanation to the system prompt: the whole prompt was written again."""
    loaded = {name for part in _returns(messages) for name in _loaded(part)}
    out: list[ModelMessage] = []
    for message in messages:
        if isinstance(message, ModelRequest) and loaded:
            parts = [_still_news(part, loaded) for part in message.parts]
            message = replace(message, parts=[p for p in parts if p is not None])  # noqa: PLW2901
        out.append(message)
    return out


def _still_news(part: ModelRequestPart, loaded: set[str]) -> ModelRequestPart | None:
    if not isinstance(part, ToolAvailabilityDeltaPart) or loaded.isdisjoint(part.tools_added):
        return part
    left = [name for name in part.tools_added if name not in loaded]
    return replace(part, tools_added=left) if left or part.tools_removed else None


def defer(tools: list[Block], deferred: set[str]) -> list[Block]:
    """The API's `tools`: those in the prompt, then the placeholder and the deferred ones."""
    late = [{**t, "defer_loading": True} for t in tools if t["name"] in deferred]
    return [*(t for t in tools if t["name"] not in deferred), PLACEHOLDER, *late]


def _returns(messages: Sequence[ModelMessage]) -> Iterator[ToolReturnPart]:
    for message in messages:
        if isinstance(message, ModelRequest):
            yield from (part for part in message.parts if isinstance(part, ToolReturnPart))


def _loaded(part: ToolReturnPart) -> list[str]:
    """The tools this return loaded."""
    names: list[Any] = []
    if part.outcome != "success":
        return []
    if isinstance(part, ToolSearchReturnPart):
        names = [match["name"] for match in part.discovered_tools]
    elif isinstance(part.content, str) and _FUNCTIONS.fullmatch(part.content):
        for definition in _FUNCTION.findall(part.content):
            try:
                names.append(json.loads(definition).get("name"))
            except ValueError, AttributeError:  # not a definition
                continue
    return [n for n in dict.fromkeys(names) if isinstance(n, str)]
