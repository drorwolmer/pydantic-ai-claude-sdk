"""The first model call's raw Anthropic stream events (--include-partial-messages) as
pydantic-ai stream events. Non-streamed requests consume this same stream, so both paths map
every wire item in one place."""

import json
import math
from collections.abc import AsyncGenerator, AsyncIterator
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from typing import Any

import anyio
from anthropic.types.beta import (
    BetaServerToolUseBlock,
    BetaTextCitation,
    BetaWebSearchToolResultBlock,
)
from claude_agent_sdk import AssistantMessage, ResultMessage, StreamEvent
from pydantic import TypeAdapter
from pydantic_ai._genai_prices import best_effort_price
from pydantic_ai._parts_manager import ModelResponsePartsManager
from pydantic_ai.exceptions import ModelTimeoutError
from pydantic_ai.messages import ModelResponseStreamEvent, TextPart, ThinkingPart, ToolCallPart
from pydantic_ai.models import StreamedResponse
from pydantic_ai.models.anthropic._citations import citations_provider_details, map_citations
from pydantic_ai.models.anthropic._native_tools import (
    map_server_tool_use_block,
    map_web_search_tool_result_block,
)

from pydantic_ai_claude_sdk import _response
from pydantic_ai_claude_sdk._mapping import PREFIX, STRUCTURED_OUTPUT
from pydantic_ai_claude_sdk._provider import resolve_alias

Message = AssistantMessage | StreamEvent | ResultMessage
_CITATION: TypeAdapter[BetaTextCitation] = TypeAdapter(BetaTextCitation)


@dataclass
class Clock:
    """The `timeout` setting: it runs from when the CLI run starts, not while the request waits
    for a slot (max_concurrency): under load, requests timed out before they were ever sent."""

    timeout: float | None = None
    deadline: float = math.inf  # anyio's clock
    _scope: anyio.CancelScope | None = None  # of the message being waited for

    def start(self) -> None:
        if self.timeout is None:
            return
        self.deadline = anyio.current_time() + self.timeout
        if self._scope is not None:
            self._scope.deadline = self.deadline

    async def next(self, stream: AsyncGenerator[Message], model_name: str) -> Message:
        """The next message, within the deadline (a cancel scope per await: none may span the
        generator's yields)."""
        with anyio.CancelScope(deadline=self.deadline) as self._scope:
            return await anext(stream)
        raise ModelTimeoutError(model_name, "Claude Code timed out")


@dataclass
class ClaudeCodeStreamedResponse(StreamedResponse):
    _model_name: str
    _provider_name: str
    _provider_url: str
    _stream: AsyncGenerator[Message]
    _names: dict[str, str] = field(default_factory=dict)  # Claude Code's tool name -> ours
    _clock: Clock = field(default_factory=Clock)
    _timestamp: datetime = field(default_factory=lambda: datetime.now(UTC))
    _model_id: str | None = None  # the model that answered (an alias resolved)
    _native: set[int] = field(default_factory=set)  # StructuredOutput blocks: streamed as text
    _stop_reason: str | None = None
    _diagnostics: Any = None  # message_start's cache diagnostics, when sent
    _raw_usage: dict[str, Any] = field(default_factory=dict)  # merged across events
    _citations: dict[int, list[BetaTextCitation]] = field(default_factory=dict)  # by block
    _native_mode: bool = False  # NativeOutput: the answer is the StructuredOutput call

    async def _get_event_iterator(self) -> AsyncIterator[ModelResponseStreamEvent]:
        """One model call is the response. A run makes another only (max_turns=1) to retry a
        stream that broke, which replaces what came before, or to recover from hitting
        max_tokens, which isn't this response: the run is stopped there."""
        while True:
            try:
                msg = await self._clock.next(self._stream, self._model_name)
            except StopAsyncIteration:
                return
            if isinstance(msg, ResultMessage):
                for event in self._finish(msg):
                    yield event
            elif isinstance(msg, StreamEvent):
                if msg.event.get("type") == "message_start" and self.provider_response_id:
                    self._restart()
                for event in self._map(msg.event):
                    yield event
                if self._stop_reason == "max_tokens" and msg.event.get("type") == "message_delta":
                    # stopped here: waiting for the next message_start, the CLI's recovery
                    # call had already started (billed, outside this response's usage)
                    self._cut_off()
                    return

    def _restart(self) -> None:
        """A retried call: the broken one's parts, stop reason and usage are dropped."""
        old = self._parts_manager
        new = ModelResponsePartsManager(model_request_parameters=self.model_request_parameters)
        new.special_token_restorer = old.special_token_restorer
        self.__dict__["_parts_manager"] = new  # a cached_property on StreamedResponse
        self._native.clear()
        self._citations.clear()
        self._stop_reason = None
        self._raw_usage = {}

    def _cut_off(self) -> None:
        """The call stopped at max_tokens; Claude Code would go on with another. Its own
        events have the usage (the run's result would sum both)."""
        self._usage_received = True
        self._price()
        self.finish_reason = "length"
        self.provider_details = {"finish_reason": "max_tokens"}

    def _map(self, event: dict[str, Any]) -> list[ModelResponseStreamEvent]:  # noqa: PLR0911, PLR0912
        kind, index = event.get("type"), event.get("index", 0)
        if kind == "message_start":
            if not self.provider_response_id:  # when the answer starts, as AnthropicModel's
                self._timestamp = datetime.now(UTC)
            message = event.get("message", {})
            self.provider_response_id = message.get("id")
            self._model_id = message.get("model")
            self._diagnostics = message.get("diagnostics")
            self._set_usage(message.get("usage"))
            return []
        if kind == "message_delta":
            self._stop_reason = event.get("delta", {}).get("stop_reason") or self._stop_reason
            self._set_usage(event.get("usage"))
            return []
        if kind == "content_block_start":
            return self._start(event.get("content_block", {}), index)
        if kind == "content_block_stop":
            return self._cite(index)
        if kind != "content_block_delta":
            return []
        delta = event.get("delta", {})
        pm = self._parts_manager
        match delta.get("type"):
            case "text_delta" if delta.get("text") and not self._native_mode:
                return list(pm.handle_text_delta(vendor_part_id=index, content=delta["text"]))
            case "text_delta":  # NativeOutput answers through StructuredOutput: a preamble
                return []  # ("Here's the JSON:") would be read as part of the answer
            case "input_json_delta" if delta.get("partial_json") and index in self._native:
                content = delta["partial_json"]
                return list(pm.handle_text_delta(vendor_part_id=index, content=content))
            case "input_json_delta" if delta.get("partial_json"):
                args = delta["partial_json"]
                return list(
                    pm.handle_tool_call_delta_events(
                        vendor_part_id=index, tool_name=None, args=args
                    )
                )
            case "thinking_delta" if delta.get("thinking"):
                content = delta["thinking"]
                return list(pm.handle_thinking_delta(vendor_part_id=index, content=content))
            case "citations_delta" if delta.get("citation"):
                citation = _CITATION.validate_python(delta["citation"])
                self._citations.setdefault(index, []).append(citation)
            case "signature_delta" if delta.get("signature"):
                signature = delta["signature"]
                return list(
                    pm.handle_thinking_delta(
                        vendor_part_id=index, signature=signature, provider_name=self.provider_name
                    )
                )
        return []

    def _start(self, block: dict[str, Any], index: int) -> list[ModelResponseStreamEvent]:
        pm = self._parts_manager
        if block.get("type") == "thinking":  # the part starts with its block, as AnthropicModel's
            return list(
                pm.handle_thinking_delta(
                    vendor_part_id=index,
                    content=block.get("thinking", ""),
                    signature=block.get("signature") or None,
                    provider_name=self.provider_name,
                )
            )
        if block.get("type") == "server_tool_use":  # web search, run by the API in this call
            call = map_server_tool_use_block(
                BetaServerToolUseBlock.model_validate(block), self.provider_name
            )
            if not block.get("input"):  # its input comes in deltas
                call = replace(call, args=None)
            return [pm.handle_part(vendor_part_id=index, part=call)]
        if block.get("type") == "web_search_tool_result":
            found = map_web_search_tool_result_block(
                BetaWebSearchToolResultBlock.model_validate(block), self.provider_name
            )
            return [pm.handle_part(vendor_part_id=index, part=found)]
        if block.get("type") != "tool_use":
            return []
        name = str(block.get("name", ""))
        if name == STRUCTURED_OUTPUT:  # NativeOutput's JSON, as text
            self._native.add(index)
            return []
        # a tool the request didn't offer keeps its name on the wire, which no agent has: a hook or
        # `tool_choice` may have left out one that pydantic-ai still has, and would run
        name = name if name.startswith(PREFIX) else PREFIX + name
        tool_name = self._names.get(name, name)
        return list(
            self._parts_manager.handle_tool_call_delta_events(
                vendor_part_id=index, tool_name=tool_name, args=None, tool_call_id=block.get("id")
            )
        )

    def _cite(self, index: int) -> list[ModelResponseStreamEvent]:
        """A finished text block's citations, on its part."""
        raw = self._citations.pop(index, [])
        part = self._parts_manager.get_part_by_vendor_id(index)
        if not raw or not isinstance(part, TextPart):
            return []
        return list(
            self._parts_manager.handle_text_delta(
                vendor_part_id=index,
                content="",
                provider_name=self.provider_name,
                provider_details=citations_provider_details(raw),
                citations=map_citations(raw, part.content, []),
            )
        )

    def _set_usage(self, raw: dict[str, Any] | None) -> None:
        """Usage so far: the start event has the input, the delta events the output so far."""
        if not raw:
            return
        merged = {**self._raw_usage, **{k: v for k, v in raw.items() if v is not None}}
        self._raw_usage = merged
        self._usage = _response.usage(merged, model=self.model_name, provider_url=self.provider_url)

    def _price(self) -> None:
        """The cost at Anthropic's API list price, on every route: what the request would
        cost on the API (the subscription bills none of it, overage aside). Priced as the
        provider "claude-code" it was found only directly (by api.anthropic.com), not through
        a proxy, nor when the answer didn't name its model."""
        price = best_effort_price(
            self._usage,
            model_name=resolve_alias(self.model_name),
            provider_name="anthropic",
            genai_request_timestamp=self._timestamp,
        )
        if price is not None:
            self._usage.cost = price.total_price

    def _finish(self, result: ResultMessage) -> list[ModelResponseStreamEvent]:
        """The run's result: its error (raised), the run's usage, how the response ended."""
        length = _response.check(result, self._model_name)
        # the result's usage is the run's, what's billed; a run is this one model call
        if result.usage:
            self._usage = _response.usage(
                result.usage, model=self.model_name, provider_url=self.provider_url
            )
        self._usage_received = True
        self._price()
        events: list[ModelResponseStreamEvent] = []
        answered = any(not isinstance(p, ThinkingPart) for p in self._parts_manager.get_parts())
        if not answered and length is None:
            # no stream events for the answer (Claude Code didn't relay them): the result's
            if self._native_mode and result.structured_output is not None:
                text = json.dumps(result.structured_output)
            else:
                text = None if self._native_mode else result.result
            if text:
                events = list(
                    self._parts_manager.handle_text_delta(vendor_part_id="result", content=text)
                )
        stop = self._stop_reason or result.stop_reason
        calls = any(isinstance(p, ToolCallPart) for p in self._parts_manager.get_parts())
        if stop == "tool_use" and not calls:  # the StructuredOutput call: the answer, a turn's end
            stop = "end_turn"
        finish = length or _response.finish_reason(stop)
        if finish is None or (finish == "tool_call" and not calls):  # StructuredOutput: an answer
            finish = "tool_call" if calls else "stop"
        self.finish_reason = finish
        self.provider_details = _response.details(result, stop)
        if self._diagnostics:
            self.provider_details["cache_diagnostics"] = self._diagnostics
        return events

    async def close_stream(self) -> None:
        await self._stream.aclose()

    @property
    def model_name(self) -> str:
        return self._model_id or self._model_name

    @property
    def provider_name(self) -> str:
        return self._provider_name

    @property
    def provider_url(self) -> str:
        return self._provider_url

    @property
    def timestamp(self) -> datetime:
        return self._timestamp
