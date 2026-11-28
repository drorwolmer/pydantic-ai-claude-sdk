"""pydantic-ai messages as a Claude Code run: a system prompt, a session transcript to resume
(Anthropic content blocks, chained entries) and a prompt."""

import hashlib
import json
import re
import uuid
from collections.abc import AsyncIterator, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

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
from pydantic_ai.tools import ToolDefinition

if TYPE_CHECKING:
    from pydantic_ai_claude_sdk._sessions import Plan

SERVER = "pyai"
PREFIX = f"mcp__{SERVER}__"
STRUCTURED_OUTPUT = "StructuredOutput"  # Claude Code's own tool for --json-schema answers
# The prompt after tool results with no text: Claude Code needs a user message to answer (an
# exception to "no placeholder content": the CLI refuses a run without a prompt).
CONTINUE = "<system-reminder>The tool results are above. Continue.</system-reminder>"
# Resuming a session whose last entry is a user turn (tool results), Claude Code's loader takes
# the turn for an interrupted one and inserts an assistant turn "No response requested." before
# the prompt: the model took it for its own words (and apologised for it), and it broke the
# cached prefix on every request. What the CLI itself writes after a max_turns stop, last, makes
# the session one that ended, and nothing is inserted. It adds no text to the request.
ENDED = {"type": "max_turns_reached", "maxTurns": 1, "turnCount": 2, "exitCommitted": False}

Block = dict[str, Any]  # an Anthropic content block, as JSON
_ANTHROPIC = frozenset({"anthropic", "claude-code"})  # whose thinking signatures verify here
_THINKING = frozenset({"thinking", "redacted_thinking"})


@dataclass
class ClaudeRequest:
    """One request, in Claude Code's terms."""

    system: str
    transcript: list[dict[str, Any]]  # session entries to resume from (empty: a fresh session)
    prompt: str  # the last request's text (its tool results are in the transcript)
    content: list[Block] | None = None  # the prompt as blocks, when it has more than text
    tools: list[ToolDefinition] = field(default_factory=list)
    env: dict[str, str] = field(default_factory=dict)  # this request's CLI env, from settings
    options: dict[str, Any] = field(default_factory=dict)  # ClaudeAgentOptions, from settings
    session: Plan | None = None  # the run's session file: resumed, kept (_sessions)

    @property
    def names(self) -> dict[str, str]:
        """The offered tools, by the name Claude Code calls them: pydantic-ai's names."""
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
    messages: Sequence[ModelMessage], *, instructions: str | None, cwd: str, model: str
) -> ClaudeRequest:
    """The last message must be a request (it is what the model answers). Its blocks are the
    prompt; everything before it becomes the transcript."""
    if not messages or not isinstance(messages[-1], ModelRequest):
        raise UnexpectedModelBehavior("the last message must be a ModelRequest")
    system, turns = conversation(messages)  # system: then the instructions
    # The last request's tool results go into the transcript too: resuming, Claude Code marks
    # every tool_use the transcript leaves unanswered "[Tool call interrupted ...]", and the
    # model then calls the tool again. The rest (text, images) is the prompt.
    history = turns[:-1] if turns and turns[-1][0] == "user" else turns
    last = turns[-1][1] if history is not turns else []
    results = [b for b in last if b["type"] == "tool_result"]
    rest = [b for b in last if b["type"] != "tool_result"]
    if results:
        history.append(("user", results))
    if instructions:
        system.append(instructions)
    return ClaudeRequest(
        system="\n\n".join(system),
        transcript=transcript(history, cwd=cwd, model=model),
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
    produced (nothing Claude Code can replay)."""
    blocks: list[Block] = []
    anthropic = (message.canonical_system or message.provider_name) in _ANTHROPIC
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
                    blocks.append(text(part.content))
            case ToolCallPart():  # ToolSearch and capability calls too
                blocks.append(
                    {
                        "type": "tool_use",
                        "id": tool_id(part.tool_call_id),
                        "name": PREFIX + wire_name(part.tool_name),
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


def transcript(
    turns: list[tuple[str, list[Block]]], *, cwd: str, model: str
) -> list[dict[str, Any]]:
    """Claude Code session entries for these turns, chained by parentUuid."""
    if not turns:
        return []
    session_id = str(uuid.uuid4())
    now = datetime.now(UTC).isoformat().replace("+00:00", "Z")
    entries: list[dict[str, Any]] = []
    parent: str | None = None
    for role, blocks in turns:
        entry_id = str(uuid.uuid4())
        if role == "user":
            message: dict[str, Any] = {"role": "user", "content": blocks}
        else:
            uses_tools = any(b["type"] == "tool_use" for b in blocks)
            message = {
                "id": f"msg_{uuid.uuid4().hex[:24]}",
                "type": "message",
                "role": "assistant",
                "model": model,
                "content": blocks,
                "stop_reason": "tool_use" if uses_tools else "end_turn",
                "stop_sequence": None,
                "usage": {"input_tokens": 0, "output_tokens": 0},
            }
        entries.append(
            {
                "parentUuid": parent,
                "isSidechain": False,
                "type": role,
                "message": message,
                "uuid": entry_id,
                "timestamp": now,
                "userType": "external",
                "cwd": cwd,
                "sessionId": session_id,
            }
        )
        parent = entry_id
    if turns[-1][0] == "user":  # it ends on tool results: say the turn ended, see ENDED
        entries.append({**entries[-1], "parentUuid": parent, "uuid": str(uuid.uuid4())})
        del entries[-1]["message"]
        entries[-1].update(type="attachment", attachment=ENDED)
    return entries


def prompt(req: ClaudeRequest) -> str | AsyncIterator[dict[str, Any]]:
    """The prompt as `query` takes it: text, or one streamed user message of blocks."""
    if req.content is None:
        return req.prompt
    return _one_message(req.content)


async def _one_message(content: list[Block]) -> AsyncIterator[dict[str, Any]]:
    yield {
        "type": "user",
        "message": {"role": "user", "content": content},
        "parent_tool_use_id": None,
    }


def dumps(req: ClaudeRequest) -> str:
    """For debugging: the request as Claude Code will see it."""
    return json.dumps(
        {"system": req.system, "transcript": req.transcript, "prompt": req.prompt}, indent=2
    )
