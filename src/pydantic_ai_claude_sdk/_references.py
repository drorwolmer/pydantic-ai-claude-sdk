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

The API refuses a reference to a tool that isn't in the request, and the CLI takes those out of a
session it resumes. So a loaded tool that the agent no longer has (its server is down, the person
turned it off) is still sent, as the conversation's session last had it: the cache holds, and the
model goes on knowing what it read (without it, it took back a right answer). Only to read: a call
to a tool the request didn't offer never gets the name pydantic-ai knows it by (_streaming), so it
is refused even when the agent still has the tool (a hook left it out). One that `tool_choice`
leaves out is not sent. Nor is one whose session is gone: its return then stays as the app wrote it.

The first deferred tool of a conversation also adds a text before the whole prompt, so a request
that may load tools later says so from the start, with pydantic-ai's placeholder.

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
from pydantic_ai.models import (
    TOOL_AVAILABILITY_ANNOUNCEMENT,
    ModelRequestParameters,
    _tool_change_announcement,
)
from pydantic_ai.toolsets._deferred_capability_loader import DEFERRED_TOOLS_PLACEHOLDER_NAME

from pydantic_ai_claude_sdk import _sessions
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
    offered = {t.name: t for t in req.tools if t.name not in outputs}
    plan = req.session
    before = _sessions.STORE.loaded(plan) if plan else None
    has = {wire_name(t.name) for t in [*params.function_tools, *params.output_tools]}
    gone = {name: t for name, t in (before or {}).items() if wire_name(name) not in has}
    known = offered | gone
    earlier = set(before or {})
    loads = {
        tool_id(part.tool_call_id): names
        for part in _returns(messages)
        if (names := [n for n in _loaded(part) if n in known])
        # its other tools' definitions are only in its text, unless the session has the references
        and (len(names) == len(_loaded(part)) or not earlier.isdisjoint(names))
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
    req.gone = [t for name, t in gone.items() if name in deferred]
    if plan:
        ids = [tool_id(part.tool_call_id) for part in _returns(messages[:-1])]
        if before is not None and not {n for i in ids for n in loads.get(i, ())} <= earlier:
            plan.lookup = before = None  # sent while a tool was gone, without its reference
        plan.loaded = (before or {}) | {name: known[name] for name in deferred}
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
    of those adds an explanation to the system prompt: the whole prompt was written again.
    That a tool is back after it was gone is news. It is put in words here, since pydantic-ai leaves
    it out again whenever the tool is gone once more."""
    loaded = {name for part in _returns(messages) for name in _loaded(part)}
    left: set[str] = set()  # the loaded tools that were gone at some time
    out: list[ModelMessage] = []
    for message in messages:
        if isinstance(message, ModelRequest) and loaded:
            parts = [p for part in message.parts for p in _news(part, loaded, left)]
            message = replace(message, parts=parts)  # noqa: PLW2901
        out.append(message)
    return out


def _news(part: ModelRequestPart, loaded: set[str], left: set[str]) -> Iterator[ModelRequestPart]:
    """What `part` says that a reference doesn't. Adds the tools it removes to `left`."""
    if not isinstance(part, ToolAvailabilityDeltaPart):
        yield part
        return
    back = [name for name in part.tools_added if name in loaded & left]
    yield from _tool_change_announcement(TOOL_AVAILABILITY_ANNOUNCEMENT, back)
    if (added := [n for n in part.tools_added if n not in loaded]) or part.tools_removed:
        yield replace(part, tools_added=added)
    left.update(part.tools_removed)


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
