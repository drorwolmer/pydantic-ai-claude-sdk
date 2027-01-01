"""pydantic-ai messages as a Claude Code run: a system prompt, and the conversation as
messages of Anthropic content blocks."""

import asyncio
import hashlib
import json
import re
import uuid
from collections.abc import AsyncIterator, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from claude_agent_sdk import ResultMessage
from pydantic_ai.exceptions import UnexpectedModelBehavior, UserError
from pydantic_ai.messages import (
    ERROR_OUTCOMES,
    BinaryContent,
    CachePoint,
    CompactionPart,
    DocumentUrl,
    FilePart,
    ImageUrl,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    NativeToolCallPart,
    NativeToolReturnPart,
    SpeechPart,
    SystemPromptPart,
    TextContent,
    TextPart,
    ThinkingPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.models import (
    _sendable_request_parts,  # pyright: ignore[reportPrivateUsage]
    _unprepared_part_error,  # pyright: ignore[reportPrivateUsage]
    _UnpreparedPart,  # pyright: ignore[reportPrivateUsage]
)
from pydantic_ai.models.anthropic._citations import citations_fit_text, map_citation_for_replay
from pydantic_ai.native_tools import WebSearchTool
from pydantic_ai.tools import ToolDefinition

if TYPE_CHECKING:
    from pydantic_ai_claude_sdk._sessions import Plan

SERVER = "pyai"
PREFIX = f"mcp__{SERVER}__"
STRUCTURED_OUTPUT = "StructuredOutput"  # Claude Code's own tool for --json-schema answers
# The prompt after tool results with no text, when the CLI's own session is resumed: they are
# already in it, and the CLI refuses a run without a prompt. (A history sent as messages needs
# none: its last message is the results.)
CONTINUE = "<system-reminder>The tool results are above. Continue.</system-reminder>"

Block = dict[str, Any]  # an Anthropic content block, as JSON
_ANTHROPIC = frozenset({"anthropic", "claude-code"})  # whose thinking signatures verify here
_THINKING = frozenset({"thinking", "redacted_thinking"})


@dataclass
class ClaudeRequest:
    """One request, in Claude Code's terms."""

    system: str
    history: list[Block]  # every turn, the last request's too, as messages (one turn: empty)
    prompt: str  # the last request's text, without its tool results (a resumed session has them)
    content: list[Block] | None = None  # the prompt as blocks, when it has more than text
    tools: list[ToolDefinition] = field(default_factory=list)
    env: dict[str, str] = field(default_factory=dict)  # this request's CLI env, from settings
    options: dict[str, Any] = field(default_factory=dict)  # ClaudeAgentOptions, from settings
    session: Plan | None = None  # the run's session file: resumed, kept (_sessions)
    by_reference: bool = False  # tools are loaded by reference (_references)...
    deferred: set[str] = field(default_factory=set)  # ...these, by their names on the wire
    # loaded earlier, and not the request's now: the model only reads their definitions
    gone: list[ToolDefinition] = field(default_factory=list)

    @property
    def names(self) -> dict[str, str]:
        """The offered tools, by the name Claude Code calls them: pydantic-ai's names. Not the
        gone ones: pydantic-ai may still have one, and would run a call to it by its name."""
        return {PREFIX + wire_name(t.name): t.name for t in self.tools}


# ------------------------------------------------------------------ names and schemas

_ID_OK = re.compile(r"[^a-zA-Z0-9_-]")


def _clean(value: str) -> str:
    """`value` as the API accepts ids and names (^[a-zA-Z0-9_-]+$), with a hash when it had to
    change, so two cleaned values never collide."""
    if not _ID_OK.search(value):
        return value
    digest = hashlib.sha256(value.encode()).hexdigest()[:8]
    return f"{_ID_OK.sub('_', value)}_{digest}"


def tool_id(tool_call_id: str) -> str:
    """Another provider's tool call ids (call_abc.123:xyz, functions.x:0) as Anthropic takes
    them: the API answers 400 to anything else."""
    return _clean(tool_call_id)


def wire_name(tool_name: str) -> str:
    """A tool's name as offered to Claude Code. The CLI rewrites an MCP tool's name to
    [a-zA-Z0-9_-] (geo.lookup comes back as geo_lookup), so it is cleaned here and mapped back."""
    return _clean(tool_name)


def sent_name(tool_name: str) -> str:
    """The name of a call in the history. One to a tool that wasn't offered kept the name Claude
    Code called it (_streaming)."""
    return tool_name if tool_name.startswith(PREFIX) else PREFIX + wire_name(tool_name)


def mcp_schema(schema: dict[str, Any]) -> dict[str, Any]:
    """A tool's JSON schema in the shape the SDK passes through untouched. It treats a dict
    without both "type" and "properties" as a {name: python type} map instead, so a bare
    {"type": "object"} became one string argument named "type", and a recursive model (a root
    "$ref") two string arguments "$defs" and "$ref"."""
    out = dict(schema)
    ref = out.get("$ref")
    defs = out.get("$defs") or {}
    if isinstance(ref, str) and ref.startswith("#/$defs/") and ref[8:] in defs:
        out = {**defs[ref[8:]], **{k: v for k, v in out.items() if k != "$ref"}}
    out.setdefault("type", "object")
    out.setdefault("properties", {})
    return out


# ------------------------------------------------------------------ messages -> blocks


def to_claude(
    messages: Sequence[ModelMessage], *, instructions: str | None, model: str
) -> ClaudeRequest:
    """The last message must be a request: it is what the model answers."""
    if not messages or not isinstance(messages[-1], ModelRequest):
        raise UnexpectedModelBehavior("the last message must be a ModelRequest")
    system, turns = conversation(messages)  # system: then the instructions
    history = turns[:-1] if turns and turns[-1][0] == "user" else turns
    last = turns[-1][1] if history is not turns else []
    rest = [b for b in last if b["type"] != "tool_result"]
    if instructions:
        system.append(instructions)
    return ClaudeRequest(
        system="\n\n".join(system),
        history=frames([*history, ("user", last or [text(CONTINUE)])], model) if history else [],
        prompt="\n\n".join(b["text"] for b in rest if b["type"] == "text") or CONTINUE,
        content=rest if any(b["type"] != "text" for b in rest) else None,
    )


def conversation(
    messages: Sequence[ModelMessage],
) -> tuple[list[str], list[tuple[str, list[Block]]]]:
    """The first request's system prompts, and the messages as alternating (role, content
    blocks) turns, as the model sees them."""
    system: list[str] = []
    turns: list[tuple[str, list[Block]]] = []
    for i, message in enumerate(messages):
        if isinstance(message, ModelRequest):
            role, blocks = "user", request_blocks(message, system if i == 0 else None)
        else:
            role, blocks = "assistant", response_blocks(message)
        if all(b["type"] in _THINKING for b in blocks):  # nothing the model said
            continue
        if turns and turns[-1][0] == role:  # alternate roles, as the API wants
            turns[-1][1].extend(blocks)
        else:
            turns.append((role, blocks))
    return system, turns


def request_blocks(message: ModelRequest, system: list[str] | None) -> list[Block]:
    """A request's content blocks. `system` (first request only) collects its system prompts;
    later ones become system reminders in the conversation. An agent's prepare_messages has
    already turned retries, availability deltas and the like into these parts."""
    blocks: list[Block] = []
    # as every pydantic-ai model: a request-side CompactionPart (a summarizing compaction)
    # becomes the text that frames its summary, a legacy RetryPromptPart a retry
    for part in _sendable_request_parts(message.parts):
        match part:
            case SystemPromptPart() if system is not None:
                system.append(part.content)
            case SystemPromptPart():
                blocks.append(text(f"<system-reminder>\n{part.content}\n</system-reminder>"))
            case UserPromptPart():
                blocks.extend(user_blocks(part))
            case ToolReturnPart():  # ToolSearch and capability returns too
                blocks.append(tool_result(part))
            case _ if isinstance(part, _UnpreparedPart):
                raise _unprepared_part_error(part)
            case _:
                raise UserError(
                    f"Claude Code can't take a {type(part).__name__}: run the model through an "
                    "agent, whose prepare_messages turns it into parts a model can send"
                )
    return blocks


def tool_result(part: ToolReturnPart) -> Block:
    """A tool return, with the images and PDFs it returned (model_response_str leaves files
    out). Its error flag is the API's own, so the content isn't wrapped as an error too."""
    content: str | list[Block]
    if part.files:
        items = part.content_items(mode="str", wrap_if_error=False)
        content = [b for item in items for b in content_blocks(item, where="a tool return")]
    else:
        content = part.model_response_str(wrap_if_error=False)
    return {
        "type": "tool_result",
        "tool_use_id": tool_id(part.tool_call_id),
        "content": content,
        "is_error": part.outcome in ERROR_OUTCOMES,  # as AnthropicModel: not denied ones
    }


def response_blocks(message: ModelResponse) -> list[Block]:
    """A response's thinking, text and tool calls. Thinking goes back signed when an Anthropic
    model made it (this one or AnthropicModel: canonical system "anthropic"), as AnthropicModel
    sends it, so the reasoning carries across tool turns; another vendor's is dropped (its
    signature means nothing here), as is what another model's own tools, files or compaction
    produced (nothing Claude Code can replay). A web search goes back with its results, which
    the citations in the text point into; one cut off before its results doesn't."""
    blocks: list[Block] = []
    anthropic = (message.canonical_system or message.provider_name) in _ANTHROPIC
    searched = _searches(message) if anthropic else set()
    for part in message.parts:
        match part:
            case ThinkingPart() if anthropic and part.signature:
                if part.id == "redacted_thinking":  # AnthropicModel's redacted block
                    blocks.append({"type": "redacted_thinking", "data": part.signature})
                else:
                    thinking = {"thinking": part.content, "signature": part.signature}
                    blocks.append({"type": "thinking", **thinking})
            case TextPart():
                if part.content:
                    cited = _citations(part) if searched else []
                    extra = {"citations": cited} if cited else {}
                    blocks.append({**text(part.content), **extra})
            case NativeToolCallPart() if part.tool_call_id in searched:
                use = {"id": part.tool_call_id, "name": "web_search", "input": part.args_as_dict()}
                blocks.append({"type": "server_tool_use", **use})
            case NativeToolReturnPart() if part.tool_call_id in searched:
                found = {"tool_use_id": part.tool_call_id, "content": part.content}
                blocks.append({"type": "web_search_tool_result", **found})
            case ToolCallPart():  # ToolSearch and capability calls too
                blocks.append(
                    {
                        "type": "tool_use",
                        "id": tool_id(part.tool_call_id),
                        "name": sent_name(part.tool_name),
                        "input": part.args_as_dict(),
                    }
                )
            case (
                ThinkingPart()
                | NativeToolCallPart()
                | NativeToolReturnPart()
                | FilePart()
                | CompactionPart()
                | SpeechPart()
            ):
                pass
            case _:
                raise UserError(f"Claude Code can't replay a {type(part).__name__}")
    return blocks


def _searches(message: ModelResponse) -> set[str]:
    """The ids of the response's web searches that have both their call and their results."""
    search = [
        p
        for p in message.parts
        if isinstance(p, NativeToolCallPart | NativeToolReturnPart)
        and p.tool_name == WebSearchTool.kind
    ]
    calls = {p.tool_call_id for p in search if isinstance(p, NativeToolCallPart)}
    found = {
        p.tool_call_id
        for p in search
        if isinstance(p, NativeToolReturnPart) and isinstance(p.content, dict | list)
    }
    return calls & found


def _citations(part: TextPart) -> list[Any]:
    raw = (part.provider_details or {}).get("citations")
    if not isinstance(raw, list) or not citations_fit_text(part):
        return []
    return [c for r in raw if isinstance(r, dict) and (c := map_citation_for_replay(r))]


def text(value: str) -> Block:
    return {"type": "text", "text": value}


def user_blocks(part: UserPromptPart) -> list[Block]:
    if isinstance(part.content, str):
        return [text(part.content)]
    return [b for item in part.content for b in content_blocks(item, where="a prompt")]


def content_blocks(item: object, *, where: str) -> list[Block]:  # noqa: PLR0911
    """Text, images, PDFs and text documents as Anthropic blocks; anything else is refused.
    (In an agent run, prepare_messages has already replaced the files the profile says can't
    be sent.)"""
    if isinstance(item, str):
        return [text(item)] if item else []
    if isinstance(item, TextContent):  # StructuredContent too: its text, as AnthropicModel
        return [text(item.content)] if item.content else []
    if isinstance(item, CachePoint):  # the CLI places its own cache breakpoints
        return []
    if isinstance(item, BinaryContent) and item.is_image:
        source = {"type": "base64", "media_type": item.media_type, "data": item.base64}
        return [{"type": "image", "source": source}]
    if isinstance(item, BinaryContent) and item.media_type == "application/pdf":
        source = {"type": "base64", "media_type": item.media_type, "data": item.base64}
        return [{"type": "document", "source": source}]
    if isinstance(item, BinaryContent) and item.media_type == "text/plain":
        source = {"type": "text", "media_type": "text/plain", "data": item.data.decode()}
        return [{"type": "document", "source": source}]
    if isinstance(item, ImageUrl | DocumentUrl):
        kind = "image" if isinstance(item, ImageUrl) else "document"
        return [{"type": kind, "source": {"type": "url", "url": item.url}}]
    kind = getattr(item, "media_type", None) or type(item).__name__
    raise UserError(
        f"Claude Code can't take {kind} in {where}: only text, images, PDFs and text files"
    )


def frames(turns: Sequence[tuple[str, list[Block]]], model: str) -> list[Block]:
    """The turns as the messages the SDK streams to the CLI. All but the last user turn are only
    recorded (`shouldQuery`: false). A response needs the API's fields around its content: from
    a message without a model the CLI drops the thinking."""
    out: list[Block] = []
    for role, blocks in turns:
        message: Block = {"role": role, "content": blocks}
        if role == "assistant":
            uses_tools = any(b["type"] == "tool_use" for b in blocks)
            message |= {
                "id": f"msg_{uuid.uuid4().hex[:24]}",
                "type": "message",
                "model": model,
                "stop_reason": "tool_use" if uses_tools else "end_turn",
                "stop_sequence": None,
                "usage": {"input_tokens": 0, "output_tokens": 0},
            }
        out.append({"type": role, "message": message, "parent_tool_use_id": None})
        if role == "user":
            out[-1]["shouldQuery"] = False
    out[-1].pop("shouldQuery", None)
    return out


class Input:
    """What a run is sent: the prompt alone (a first request, or one that resumes a session), or
    the whole conversation, message by message. The CLI answers a message it only records with
    a result of its own (`recorded` tells them from the run's), and the next one waits for it:
    sent together, the CLI merges them."""

    def __init__(self, req: ClaudeRequest, *, resumed: bool) -> None:
        self._history = [] if resumed else req.history
        self._waiting = 0
        self._ready = asyncio.Event()
        if self._history:
            self.prompt: str | AsyncIterator[Block] = self._messages()
        elif req.content is None:
            self.prompt = req.prompt
        else:
            message = {"role": "user", "content": req.content}
            self._history = [{"type": "user", "message": message, "parent_tool_use_id": None}]
            self.prompt = self._messages()

    async def _messages(self) -> AsyncIterator[Block]:
        for message in self._history:
            if waits := message.get("shouldQuery") is False:
                self._waiting += 1
                self._ready.clear()
            yield message
            if waits:
                await self._ready.wait()

    def recorded(self, result: ResultMessage) -> bool:
        """The result only says a message of the history was recorded (an error is the run's)."""
        if not self._waiting or result.is_error:
            return False
        self._waiting -= 1
        self._ready.set()
        return True


def dumps(req: ClaudeRequest) -> str:
    """For debugging: the request as Claude Code will see it."""
    return json.dumps(
        {"system": req.system, "history": req.history, "prompt": req.prompt}, indent=2
    )
