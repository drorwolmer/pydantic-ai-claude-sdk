"""The Claude Code model (pydantic_ai_claude_sdk): history mapping, and a full agent loop over a
fake Claude Code (no subprocess, no network)."""

import asyncio
import contextlib
import json
import re
import warnings
from dataclasses import replace
from pathlib import Path
from typing import Any, cast

import pytest
from claude_agent_sdk import (
    AssistantMessage,
    ClaudeAgentOptions,
    ClaudeSDKError,
    ResultMessage,
    StreamEvent,
    TextBlock,
    ThinkingBlock,
    ToolUseBlock,
    project_key_for_directory,
)
from pydantic import BaseModel
from pydantic_ai import Agent, BinaryContent, NativeOutput, ToolOutput
from pydantic_ai.capabilities import ToolSearch
from pydantic_ai.exceptions import (
    ModelAPIError,
    ModelAuthenticationError,
    ModelHTTPError,
    ModelRateLimitError,
    ModelTimeoutError,
)
from pydantic_ai.messages import (
    CachePoint,
    CompactionPart,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    RetryPromptPart,  # ty: ignore[deprecated]  # a legacy part, sent as other models send it
    SystemPromptPart,
    TextContent,
    TextPart,
    ThinkingPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.models import ModelRequestParameters
from pydantic_ai.models.fallback import FallbackModel
from pydantic_ai.models.function import FunctionModel

import pydantic_ai_claude_sdk as claude_sdk
from pydantic_ai_claude_sdk import (
    ISOLATE,
    ClaudeCode,
    ClaudeCodeModel,
    ClaudeCodeProvider,
    _sessions,
    gateway_env,
)
from pydantic_ai_claude_sdk._mapping import (
    CONTINUE,
    PREFIX,
    STRUCTURED_OUTPUT,
    mcp_schema,
    to_claude,
    tool_id,
    wire_name,
)
from pydantic_ai_claude_sdk._sessions import SessionStore

HISTORY = [
    ModelRequest(parts=[SystemPromptPart("You are Felipe."), UserPromptPart("Which city?")]),
    ModelResponse(
        parts=[TextPart("checking"), ToolCallPart("find_city", {"landmark": "Colosseum"}, "t1")]
    ),
    ModelRequest(parts=[ToolReturnPart("find_city", "Rome", tool_call_id="t1")]),
]


def test_a_history_is_sent_as_messages_ending_on_the_last_request() -> None:
    req = to_claude(HISTORY, instructions="Be terse.", model="haiku")
    assert req.system == "You are Felipe.\n\nBe terse."
    assert [m["type"] for m in req.history] == ["user", "assistant", "user"]
    # only the last is answered; the CLI drops the thinking of a response without a model
    assert [m.get("shouldQuery") for m in req.history] == [False, None, None]
    assert req.history[1]["message"]["model"] == "haiku"
    assert req.history[-1]["message"]["content"] == [
        {"type": "tool_result", "tool_use_id": "t1", "content": "Rome", "is_error": False}
    ]
    assert req.prompt == CONTINUE  # for the CLI's own session, which has the results


def test_tool_names_are_prefixed_in_the_history() -> None:
    req = to_claude(HISTORY, instructions=None, model="haiku")
    use = req.history[1]["message"]["content"][1]
    assert use == {
        "type": "tool_use",
        "id": "t1",
        "name": PREFIX + "find_city",
        "input": {"landmark": "Colosseum"},
    }


def test_a_first_request_has_no_history() -> None:
    req = to_claude([ModelRequest(parts=[UserPromptPart("hi")])], instructions=None, model="haiku")
    assert req.history == []
    assert req.prompt == "hi"


class FakeClaudeCode:
    """Stands in for `query`: answers each call with the next scripted response and records
    what it was given. Unless told --no-session-persistence, it saves the session as the CLI
    does (the prompt, the response, a denied tool_result per call), entries marked "fake"."""

    def __init__(self, responses: list[list[Any] | ResultMessage]) -> None:
        self.responses = responses
        self.calls: list[dict[str, Any]] = []
        self.delay = 0.0  # seconds between stream events
        self.result: ResultMessage | None = None  # the result of a successful run, if not _result
        self.incomplete = False  # save the session without its tool results (a CLI cut off)

    def __call__(self, *, prompt: Any, options: Any, transport: Any) -> Any:
        options = transport._options  # the CLI's command line; the query's differ in the prompt
        server = options.mcp_servers.get(claude_sdk.SERVER)
        tools = server["tools"] if server else []
        projects = Path(options.env["CLAUDE_CONFIG_DIR"]) / "projects"
        session = None
        if options.resume:  # the session file must exist while Claude Code runs
            session = next(projects.glob(f"*/{options.resume}.jsonl"), None)
        session_id = options.resume or options.extra_args.get("session-id")
        saved = None
        if session_id and "no-session-persistence" not in options.extra_args:
            saved = projects / project_key_for_directory(options.cwd) / f"{session_id}.jsonl"
        self.calls.append(
            {
                "prompt": prompt,
                "tools": sorted(t.name for t in tools),
                "schemas": {t.name: t.input_schema for t in tools},
                "resume": options.resume,
                "session_id": session_id,
                "session_file": session,
                "mode": session.stat().st_mode & 0o777 if session else None,
                "transcript": [json.loads(line) for line in session.read_text().splitlines()]
                if session
                else [],
                "options": options,
                # the system prompt comes in a file that exists while the CLI runs
                "system": Path(options.system_prompt["path"]).read_text(),
            }
        )
        response = self.responses[len(self.calls) - 1]
        return self._run(response, len(self.calls), saved, stream=options.include_partial_messages)

    def _save(self, path: Path, session_id: Any, prompt: Any, response: list[Any], n: int) -> None:
        def entry(kind: str, message: dict[str, Any], **extra: Any) -> dict[str, Any]:
            return {"type": kind, "message": message, "sessionId": session_id, "fake": n, **extra}

        content: list[dict[str, Any]] = []
        for b in response:
            if isinstance(b, TextBlock):
                content.append({"type": "text", "text": b.text})
            elif isinstance(b, ThinkingBlock):
                content.append(
                    {"type": "thinking", "thinking": b.thinking, "signature": b.signature}
                )
            else:
                content.append({"type": "tool_use", "id": b.id, "name": b.name, "input": b.input})
        entries = [entry("user", {"role": "user", "content": prompt})]
        if not isinstance(prompt, str):  # already there, as it was sent
            entries = []
        entries += [
            entry("assistant", {"id": f"msg_{n}", "role": "assistant", "content": content}),
        ]
        for b in response:
            if isinstance(b, ToolUseBlock) and not self.incomplete:
                denied = {"type": "tool_result", "tool_use_id": b.id, "content": "denied"}
                message = {"role": "user", "content": [{**denied, "is_error": True}]}
                entries.append(entry("user", message, toolUseResult="x", toolDenialKind="hook"))
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a") as f:
            f.writelines(json.dumps(e) + "\n" for e in entries)

    async def _run(
        self, response: list[Any] | ResultMessage, n: int, saved: Path | None, *, stream: bool
    ) -> Any:
        call = self.calls[n - 1]
        prompt = call["prompt"]
        if not isinstance(prompt, str):  # messages: each but the last is only recorded
            async for message in prompt:
                call["prompt"] = message["message"]["content"]
                call["transcript"].append(message)
                if message.get("shouldQuery") is False:
                    yield replace(_result("success", is_error=False), num_turns=0)
            if saved is not None:
                saved.parent.mkdir(parents=True, exist_ok=True)
                sent = [{**m, "sessionId": call["session_id"]} for m in call["transcript"]]
                saved.write_text("".join(json.dumps(e) + "\n" for e in sent))
        if saved is not None and not isinstance(response, ResultMessage):
            self._save(saved, call["session_id"], prompt, response, n)
        if isinstance(response, ResultMessage):  # an error result, then the SDK raises
            yield response
            raise ClaudeSDKError(response.result or "error")
        if stream:
            for event in _stream_events(response, n):
                yield StreamEvent(uuid="u", session_id="s", event=event)
                await asyncio.sleep(self.delay)
        yield AssistantMessage(content=response, model="claude-haiku-5-5", message_id=f"msg_{n}")
        # StructuredOutput is the answer (the run succeeds); other calls end it on max_turns
        uses_tools = any(
            isinstance(b, ToolUseBlock) and b.name != STRUCTURED_OUTPUT for b in response
        )
        if uses_tools:
            yield _result("error_max_turns", is_error=True)
        else:
            yield self.result or _result("success", is_error=False)
        if uses_tools:  # what the SDK does after a max_turns result
            raise ClaudeSDKError("Reached maximum number of turns (1)")


def _result(subtype: str, *, is_error: bool, text: str | None = None, status: int | None = None):
    return ResultMessage(
        subtype=subtype,
        duration_ms=1,
        duration_api_ms=1,
        is_error=is_error,
        num_turns=1,
        session_id="s",
        usage={"input_tokens": 10, "cache_read_input_tokens": 90, "output_tokens": 5},
        result=text,
        api_error_status=status,
    )


def _stream_events(blocks: list[Any], n: int) -> list[dict[str, Any]]:
    """The raw Anthropic events Claude Code relays with --include-partial-messages."""
    events: list[dict[str, Any]] = [
        {"type": "message_start", "message": {"id": f"msg_{n}", "model": "claude-haiku-5-5"}}
    ]
    for i, block in enumerate(blocks):
        if isinstance(block, TextBlock):
            events.append(
                {"type": "content_block_start", "index": i, "content_block": {"type": "text"}}
            )
            for word in re.split(r"(?<= )", block.text):  # words, spaces kept
                delta = {"type": "text_delta", "text": word}
                events.append({"type": "content_block_delta", "index": i, "delta": delta})
        elif isinstance(block, ThinkingBlock):
            events.append(
                {"type": "content_block_start", "index": i, "content_block": {"type": "thinking"}}
            )
            thinking = {"type": "thinking_delta", "thinking": block.thinking}
            signature = {"type": "signature_delta", "signature": block.signature}
            events += [
                {"type": "content_block_delta", "index": i, "delta": d}
                for d in (thinking, signature)
            ]
        else:
            start = {"type": "tool_use", "id": block.id, "name": block.name}
            events.append({"type": "content_block_start", "index": i, "content_block": start})
            delta = {"type": "input_json_delta", "partial_json": json.dumps(block.input)}
            events.append({"type": "content_block_delta", "index": i, "delta": delta})
        events.append({"type": "content_block_stop", "index": i})
    return [*events, {"type": "message_stop"}]


@pytest.fixture(autouse=True, name="sessions")
def fresh_sessions(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> SessionStore:
    """Each test its own store of saved sessions (keyed by conversation: tests would share)."""
    store = SessionStore(directory=tmp_path / "store")
    monkeypatch.setattr(_sessions, "STORE", store)
    return store


@pytest.fixture
def fake(monkeypatch: pytest.MonkeyPatch, tmp_path: Any) -> FakeClaudeCode:
    fake = FakeClaudeCode(
        [
            [ToolUseBlock(id="t1", name=PREFIX + "find_city", input={"landmark": "Colosseum"})],
            [TextBlock("It's in Rome.")],
        ]
    )
    monkeypatch.setattr(claude_sdk, "query", fake)
    monkeypatch.setattr(claude_sdk, "create_sdk_mcp_server", lambda name, tools: {"tools": tools})
    return fake


def _model(tmp_path: Path, name: str = "haiku", **settings: Any) -> ClaudeCodeModel:
    config = tmp_path / "config"
    provider = ClaudeCodeProvider(cwd=tmp_path / "cwd", env={"CLAUDE_CONFIG_DIR": str(config)})
    return ClaudeCodeModel(name, provider=provider, settings=cast("Any", settings or None))


def test_agent_loop_runs_the_tools_itself(fake: FakeClaudeCode, tmp_path: Any) -> None:
    ran: list[str] = []
    agent = Agent(_model(tmp_path), instructions="Be terse.")

    @agent.tool_plain
    def find_city(landmark: str) -> str:
        """Which city a landmark is in."""
        ran.append(landmark)
        return "Rome"

    result = asyncio.run(agent.run("Where is the Colosseum?"))
    assert result.output == "It's in Rome."
    assert ran == ["Colosseum"]  # pydantic-ai ran it, once
    assert fake.calls[0]["tools"] == ["find_city"]
    assert fake.calls[0]["resume"] is None
    assert fake.calls[1]["resume"] is not None  # the history is a resumed session
    assert fake.calls[1]["prompt"] == CONTINUE
    assert result.usage.input_tokens == 200
    assert result.usage.cache_read_tokens == 180


def test_tools_a_tool_search_withholds_are_not_offered(fake: FakeClaudeCode, tmp_path: Any) -> None:
    """Offering every deferred tool sent ~114k tokens a request with a large toolset."""
    agent = Agent(_model(tmp_path), capabilities=[ToolSearch()])

    @agent.tool_plain
    def find_city(landmark: str) -> str:
        """Which city a landmark is in."""
        return "Rome"

    @agent.tool_plain(defer_loading=True)
    def rare_tool(x: int) -> int:
        """Rarely needed."""
        return x

    asyncio.run(agent.run("Where is the Colosseum?"))
    assert "rare_tool" not in fake.calls[0]["tools"]
    assert "find_city" in fake.calls[0]["tools"]


def _city_agent(model: ClaudeCodeModel, **kw: Any) -> Agent:
    agent = Agent(model, **kw)

    @agent.tool_plain
    def find_city(landmark: str) -> str:
        """Which city a landmark is in."""
        return "Rome"

    return agent


def test_the_history_resumes_from_a_session_file_deleted_after(
    fake: FakeClaudeCode, tmp_path: Path
) -> None:
    """Not the SDK's session_store: with ANTHROPIC_API_KEY in the parent env, its resume copied
    no login into its temp config, and every request after a tool call said "Not logged in".
    And no request may leave a session behind (they piled up, prompts included)."""
    asyncio.run(_city_agent(_model(tmp_path)).run("Where is the Colosseum?"))
    second = fake.calls[1]
    assert second["session_file"] is not None  # there while Claude Code ran
    assert not second["session_file"].exists()  # gone after (kept privately: _sessions)
    assert second["options"].session_store is None
    assert second["options"].env["ANTHROPIC_API_KEY"] == ""
    assert second["options"].env["ANTHROPIC_AUTH_TOKEN"] == ""


@pytest.mark.parametrize(
    ("result", "error"),
    [
        (_result("success", is_error=True, text="model not found", status=404), ModelHTTPError),
        (_result("success", is_error=True, text="Not logged in"), ModelAuthenticationError),
        (_result("error_during_execution", is_error=True), ModelAPIError),
    ],
)
def test_error_results_are_model_api_errors(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, result: ResultMessage, error: type[Exception]
) -> None:
    """They escaped as the SDK's ResultError, so FallbackModel never fell back."""
    monkeypatch.setattr(claude_sdk, "query", FakeClaudeCode([result]))
    with pytest.raises(error):
        asyncio.run(Agent(_model(tmp_path)).run("hi"))


def test_an_api_error_falls_back(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    error = _result("success", is_error=True, text="model not found", status=404)
    monkeypatch.setattr(claude_sdk, "query", FakeClaudeCode([error]))
    backup = FunctionModel(lambda _m, _i: ModelResponse(parts=[TextPart("backup")]))
    result = asyncio.run(Agent(FallbackModel(_model(tmp_path), backup)).run("hi"))
    assert result.output == "backup"


def test_streaming_text_and_tool_calls(fake: FakeClaudeCode, tmp_path: Path) -> None:
    async def run() -> tuple[list[str], str]:
        agent = _city_agent(_model(tmp_path))
        async with agent.run_stream("Where is the Colosseum?") as stream:
            chunks = [c async for c in stream.stream_text(delta=True, debounce_by=None)]
        return chunks, await stream.get_output()

    chunks, output = asyncio.run(run())
    assert len(chunks) > 1  # it streamed
    assert "".join(chunks).strip() == output.strip() == "It's in Rome."
    assert fake.calls[0]["options"].include_partial_messages


@pytest.mark.parametrize(
    ("schema", "expected"),
    [
        # a bare object became one string argument named "type"
        ({"type": "object"}, {"type": "object", "properties": {}}),
        # a recursive model (root $ref) became string arguments "$defs" and "$ref"
        (
            {
                "$defs": {"Node": {"type": "object", "properties": {"n": {"type": "string"}}}},
                "$ref": "#/$defs/Node",
            },
            {
                "type": "object",
                "properties": {"n": {"type": "string"}},
                "$defs": {"Node": {"type": "object", "properties": {"n": {"type": "string"}}}},
            },
        ),
    ],
)
def test_schemas_reach_claude_as_object_schemas(schema: dict, expected: dict) -> None:
    assert mcp_schema(schema) == expected
    assert {"type", "properties"} <= mcp_schema(schema).keys()  # what the SDK passes through


def test_foreign_tool_call_ids_are_cleaned_the_same_way_on_both_sides() -> None:
    """call_abc.123:xyz got HTTP 400 (ids must match ^[a-zA-Z0-9_-]+$)."""
    history = [
        ModelRequest(parts=[UserPromptPart("Which city?")]),
        ModelResponse(parts=[ToolCallPart("find_city", {}, "call_abc.123:xyz")]),
        ModelRequest(parts=[ToolReturnPart("find_city", "Rome", tool_call_id="call_abc.123:xyz")]),
    ]
    req = to_claude(history, instructions=None, model="haiku")
    use = req.history[1]["message"]["content"][0]["id"]
    result = req.history[2]["message"]["content"][0]["tool_use_id"]
    assert use == result == tool_id("call_abc.123:xyz")
    assert re.fullmatch(r"[a-zA-Z0-9_-]+", use)
    assert tool_id("toolu_01ABC") == "toolu_01ABC"  # Anthropic's own ids are kept


@pytest.mark.parametrize("system", ["claude-code", "anthropic"])
def test_an_anthropic_models_thinking_goes_back_signed(system: str) -> None:
    """It was dropped, though the history says Anthropic (canonical system): the reasoning
    didn't carry across tool turns, unlike AnthropicModel's own replay."""
    thought = ThinkingPart("which city?", signature="sig", provider_name=system)
    redacted = ThinkingPart("", id="redacted_thinking", signature="data", provider_name=system)
    call = ToolCallPart("find_city", {"landmark": "Colosseum"}, "t1")
    response = ModelResponse(parts=[thought, redacted, call], provider_name=system)
    history = [ModelRequest(parts=[UserPromptPart("where?")]), response, HISTORY[-1]]
    req = to_claude(history, instructions=None, model="haiku")
    content = req.history[1]["message"]["content"]
    assert content[:2] == [
        {"type": "thinking", "thinking": "which city?", "signature": "sig"},
        {"type": "redacted_thinking", "data": "data"},
    ]
    assert content[2]["type"] == "tool_use"


def test_another_vendors_thinking_is_not_sent_back() -> None:
    """Its signature means nothing to Anthropic's API."""
    thought = ThinkingPart("hmm", signature="enc", provider_name="openai")
    response = ModelResponse(parts=[thought, TextPart("Rome")], provider_name="openai")
    history = [ModelRequest(parts=[UserPromptPart("where?")]), response, HISTORY[-1]]
    req = to_claude(history, instructions=None, model="haiku")
    assert [b["type"] for b in req.history[1]["message"]["content"]] == ["text"]


def test_a_thinking_only_response_is_not_replayed_as_words() -> None:
    """It became the text "(no response)", which the model then quoted as its own."""
    history = [
        ModelRequest(parts=[UserPromptPart("hi")]),
        ModelResponse(
            parts=[ThinkingPart("hmm", signature="s", provider_name="claude-code")],
            provider_name="claude-code",
        ),
        ModelRequest(parts=[UserPromptPart("what did you say?")]),
        ModelResponse(parts=[TextPart("nothing yet")]),
        ModelRequest(parts=[UserPromptPart("ok")]),
    ]
    req = to_claude(history, instructions=None, model="haiku")
    # the empty turn is dropped and the user turns around it merge (roles must alternate)
    assert [e["type"] for e in req.history] == ["user", "assistant", "user"]
    assert [b["text"] for b in req.history[0]["message"]["content"]] == [
        "hi",
        "what did you say?",
    ]
    assert "(no response)" not in json.dumps(req.history)
    assert req.prompt == "ok"


def test_tool_choice_none_offers_no_function_tools(fake: FakeClaudeCode, tmp_path: Path) -> None:
    asyncio.run(_city_agent(_model(tmp_path)).run("hi", model_settings={"tool_choice": "none"}))
    assert fake.calls[0]["tools"] == []


def test_structured_output_says_a_tool_call_is_required(
    fake: FakeClaudeCode, tmp_path: Path
) -> None:
    """Claude Code can't force a call; unsaid, Haiku answered in text and the run failed."""
    fake.responses = [[ToolUseBlock(id="t1", name=PREFIX + "final_result", input={"city": "Rome"})]]

    class Answer(BaseModel):
        city: str

    agent = Agent(_model(tmp_path), output_type=ToolOutput(Answer))
    result = asyncio.run(agent.run("Which city?"))
    assert result.output == Answer(city="Rome")
    system = fake.calls[0]["system"]
    assert "Answer only by calling a tool (final_result)" in system


def test_isolation_note_leads_the_system_prompt(fake: FakeClaudeCode, tmp_path: Path) -> None:
    """Claude Code adds the real date, its cwd and the account email to every request."""
    fake.responses = [[TextBlock("hey")], [TextBlock("hey")]]
    asyncio.run(_city_agent(_model(tmp_path), instructions="You are Felipe.").run("hi"))
    assert fake.calls[0]["system"].startswith(ISOLATE)
    asyncio.run(
        _city_agent(_model(tmp_path, claude_code_isolate=False), instructions="Felipe").run("hi")
    )
    assert not fake.calls[1]["system"].startswith(ISOLATE)


def test_thinking_maps_to_claude_code_options(fake: FakeClaudeCode, tmp_path: Path) -> None:
    agent = _city_agent(_model(tmp_path))
    asyncio.run(agent.run("hi", model_settings={"thinking": "high", "max_tokens": 100}))
    options = fake.calls[0]["options"]
    assert options.thinking == {"type": "adaptive", "display": "summarized"}
    assert options.effort == "high"
    assert options.env["CLAUDE_CODE_MAX_OUTPUT_TOKENS"] == "100"


def test_gateway_env_puts_the_key_in_the_litellm_header(monkeypatch: pytest.MonkeyPatch) -> None:
    """Root URL, key in x-litellm-api-key, never in the auth vars (the login rides in
    Authorization and the proxy forwards it)."""
    monkeypatch.setenv("CLAUDE_SDK_GATEWAY_KEY", "sk-test")
    monkeypatch.setenv("CLAUDE_SDK_GATEWAY_URL", "https://gw.example/v1")
    env = ClaudeCodeProvider(gateway=True, tags={"run": "r1"}).client.env
    assert env["ANTHROPIC_BASE_URL"] == "https://gw.example"
    assert env["ANTHROPIC_CUSTOM_HEADERS"].splitlines() == [
        "x-litellm-api-key: Bearer sk-test",
        "x-litellm-tags: harness:pydantic-ai-claude-sdk,run:r1",
    ]
    assert env["ANTHROPIC_API_KEY"] == env["ANTHROPIC_AUTH_TOKEN"] == ""
    extra = gateway_env(base_url="https://p.example", api_key="k", headers={"X-A": "1"})
    assert extra["ANTHROPIC_CUSTOM_HEADERS"].splitlines()[1] == "X-A: 1"
    monkeypatch.delenv("CLAUDE_SDK_GATEWAY_KEY")
    with pytest.raises(RuntimeError, match="CLAUDE_SDK_GATEWAY_KEY"):
        ClaudeCodeProvider(gateway=True)


class City(BaseModel):
    city: str
    temperature_c: int


def _native(fake: FakeClaudeCode) -> None:
    answer = {"city": "Rome", "temperature_c": 19}
    fake.responses = [[ToolUseBlock(id="s1", name=STRUCTURED_OUTPUT, input=answer)]]


def test_native_output_is_claude_codes_json_schema_answer(
    fake: FakeClaudeCode, tmp_path: Path
) -> None:
    _native(fake)
    agent = Agent(_model(tmp_path), output_type=NativeOutput(City))
    result = asyncio.run(agent.run("How warm is Rome?"))
    assert result.output == City(city="Rome", temperature_c=19)
    output_format = fake.calls[0]["options"].output_format
    assert output_format["type"] == "json_schema"
    assert output_format["schema"]["properties"].keys() == {"city", "temperature_c"}


def test_native_output_streams(fake: FakeClaudeCode, tmp_path: Path) -> None:
    _native(fake)

    async def run() -> City:
        agent = Agent(_model(tmp_path), output_type=NativeOutput(City))
        async with agent.run_stream("How warm is Rome?") as stream:
            return await stream.get_output()

    assert asyncio.run(run()) == City(city="Rome", temperature_c=19)


def test_the_hook_lets_only_structured_output_through() -> None:
    def hook(tool: str) -> Any:
        hook_input: Any = {"tool_name": tool}
        return asyncio.run(claude_sdk._defer(hook_input, None, cast("Any", {})))

    assert hook(STRUCTURED_OUTPUT) == {}
    assert hook(PREFIX + "x")["hookSpecificOutput"]["permissionDecision"] == "deny"


def test_count_tokens_is_the_request_cut_off_at_one_token(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    cut = _result("success", is_error=True, text="exceeded the 1 output token maximum")
    fake = FakeClaudeCode([cut])
    monkeypatch.setattr(claude_sdk, "query", fake)
    msgs: list[ModelMessage] = [ModelRequest(parts=[UserPromptPart("hi")])]
    usage = asyncio.run(_model(tmp_path).count_tokens(msgs, None, ModelRequestParameters()))
    assert usage.input_tokens == 100  # 10 + 90 cache read
    assert usage.output_tokens == 0
    options = fake.calls[0]["options"]
    assert options.env["CLAUDE_CODE_MAX_OUTPUT_TOKENS"] == "1"
    assert options.thinking == {"type": "disabled"}


def test_a_stream_times_out(fake: FakeClaudeCode, tmp_path: Path) -> None:
    fake.responses = [[TextBlock("one two three four five six")]]
    fake.delay = 0.2

    async def run() -> None:
        agent = Agent(_model(tmp_path))
        async with agent.run_stream("hi", model_settings={"timeout": 0.3}) as stream:
            async for _ in stream.stream_text():
                pass

    with pytest.raises(ModelTimeoutError, match="timed out"):
        asyncio.run(run())


def test_close_terminates_a_cli_still_running() -> None:
    """The SDK waited 5 s for the CLI to exit by itself before SIGTERM: a 2 s timeout
    took 7.5 s."""

    class Process:
        returncode = None
        terminated = False

        def terminate(self) -> None:
            self.terminated = True

    async def run() -> Process:
        transport = claude_sdk._Transport(prompt="hi", options=ClaudeAgentOptions())
        process = Process()
        transport._process = cast("Any", process)
        with contextlib.suppress(Exception):  # the rest of close() wants a real process
            await transport.close()
        return process

    assert asyncio.run(run()).terminated


def test_a_tool_returned_image_reaches_the_model() -> None:
    """model_response_str() leaves files out: Haiku got an empty tool_result ("NO IMAGE")."""
    png = BinaryContent(b"\x89PNG fake", media_type="image/png")
    history = [
        ModelRequest(parts=[UserPromptPart("What color is the wall?")]),
        ModelResponse(parts=[ToolCallPart("photo", {}, "t1")]),
        ModelRequest(parts=[ToolReturnPart("photo", ["the wall:", png], tool_call_id="t1")]),
    ]
    req = to_claude(history, instructions=None, model="haiku")
    content = req.history[-1]["message"]["content"][0]["content"]
    assert [b["type"] for b in content] == ["text", "image"]
    assert content[1]["source"]["media_type"] == "image/png"


def test_a_failed_tool_is_flagged_once() -> None:
    """The content was wrapped as an error on top of the API's own is_error flag."""
    failed = ToolReturnPart("find_city", "disk full", tool_call_id="t1", outcome="failed")
    req = to_claude([*HISTORY[:2], ModelRequest(parts=[failed])], instructions=None, model="h")
    result = req.history[-1]["message"]["content"][0]
    assert (result["is_error"], result["content"]) == (True, "disk full")


def test_a_denied_tool_is_not_an_error() -> None:
    """Every outcome but success was flagged is_error; AnthropicModel flags failed and retried."""
    denied = ToolReturnPart("find_city", "not approved", tool_call_id="t1", outcome="denied")
    req = to_claude([*HISTORY[:2], ModelRequest(parts=[denied])], instructions=None, model="h")
    assert req.history[-1]["message"]["content"][0]["is_error"] is False


def test_a_mid_conversation_system_prompt_is_pydantic_ais_system_text(tmp_path: Path) -> None:
    """Opus's profile said the API takes system prompts inline (true of the Messages API, not
    of a Claude Code transcript), so they went as an ad hoc <system-reminder>."""
    profile = _model(tmp_path, name="opus").profile
    assert profile["supports_inline_system_prompts"] is False
    assert profile["supports_request_scoped_system_prompts"] is False


def test_a_dotted_tool_name_comes_back_as_itself(fake: FakeClaudeCode, tmp_path: Path) -> None:
    """Claude Code renames geo.lookup to geo_lookup; the call failed as an unknown tool."""
    offered = PREFIX + wire_name("geo.lookup")
    fake.responses = [
        [ToolUseBlock(id="t1", name=offered, input={"q": "Colosseum"})],
        [TextBlock("Rome")],
    ]
    ran: list[str] = []
    agent = Agent(_model(tmp_path))

    @agent.tool_plain(name="geo.lookup")
    def lookup(q: str) -> str:
        ran.append(q)
        return "Rome"

    assert asyncio.run(agent.run("where?")).output == "Rome"
    assert ran == ["Colosseum"]
    assert fake.calls[0]["tools"] == [wire_name("geo.lookup")]
    assert fake.calls[1]["transcript"][1]["message"]["content"][0]["name"] == offered


def test_streamed_thinking_keeps_its_signature(fake: FakeClaudeCode, tmp_path: Path) -> None:
    fake.responses = [[ThinkingBlock("2+3 is 5", signature="sig"), TextBlock("5")]]
    result = asyncio.run(Agent(_model(tmp_path)).run("2+3?", model_settings={"thinking": True}))
    thinking = result.all_messages()[-1].parts[0]
    assert isinstance(thinking, ThinkingPart)
    assert (thinking.content, thinking.signature) == ("2+3 is 5", "sig")


def test_a_rate_limit_is_a_rate_limit_error(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    body = '{"type":"error","error":{"type":"rate_limit_error","message":"slow down"}}'
    error = _result("success", is_error=True, text=f"API Error: 429 {body}", status=429)
    monkeypatch.setattr(claude_sdk, "query", FakeClaudeCode([error]))
    with pytest.raises(ModelRateLimitError) as raised:
        asyncio.run(Agent(_model(tmp_path)).run("hi"))
    assert isinstance(raised.value, ModelHTTPError)
    assert raised.value.status_code == 429


def test_the_response_names_claude_code_and_maps_usage_and_finish(
    fake: FakeClaudeCode, tmp_path: Path
) -> None:
    """system said "anthropic" (so model_id pointed at AnthropicModel), responses said
    "claude-agent-sdk"; one-hour cache writes and thinking tokens were dropped."""
    fake.responses = [[TextBlock("no")]]
    fake.result = _result("success", is_error=False)
    fake.result.stop_reason = "refusal"
    fake.result.usage = {
        "input_tokens": 10,
        "output_tokens": 7,
        "cache_creation_input_tokens": 40,
        "cache_creation": {"ephemeral_1h_input_tokens": 40},
        "output_tokens_details": {"thinking_tokens": 3},
    }
    model = _model(tmp_path)
    assert model.model_id == "claude-code:haiku"
    response = asyncio.run(Agent(model).run("hi")).all_messages()[-1]
    assert isinstance(response, ModelResponse)
    assert (response.provider_name, response.provider_url) == (
        "claude-code",
        "https://api.anthropic.com",
    )
    assert response.finish_reason == "content_filter"
    assert response.provider_details is not None
    assert response.provider_details["finish_reason"] == "refusal"
    assert response.usage.input_tokens == 50
    assert response.usage.cache_write_tokens == 40
    assert response.usage.details["ephemeral_1h_input_tokens"] == 40
    assert response.usage.output_reasoning_tokens == 3


def test_an_agent_names_the_model_with_the_capability(fake: FakeClaudeCode, tmp_path: Path) -> None:
    fake.responses = [[TextBlock("hi")]]
    config = {"CLAUDE_CONFIG_DIR": str(tmp_path / "config")}
    provider = ClaudeCodeProvider(cwd=tmp_path / "cwd", env=config)
    agent = Agent("claude-code:sonnet", capabilities=[ClaudeCode(provider=provider)])
    assert asyncio.run(agent.run("hi")).output == "hi"
    assert fake.calls[0]["options"].model == "sonnet"


def test_extra_headers_reach_the_cli(fake: FakeClaudeCode, tmp_path: Path) -> None:
    fake.responses = [[TextBlock("hi")]]
    settings: Any = {"extra_headers": {"x-a": "1"}}
    asyncio.run(Agent(_model(tmp_path)).run("hi", model_settings=settings))
    assert fake.calls[0]["options"].env["ANTHROPIC_CUSTOM_HEADERS"] == "x-a: 1"


def test_a_legacy_retry_is_sent_as_other_models_send_it() -> None:
    """A RetryPromptPart sent straight to the model was dropped, leaving an unanswered call;
    then refused. pydantic-ai's models send it as a failed tool result."""
    with warnings.catch_warnings(action="ignore"):  # deprecated, still public
        retry = RetryPromptPart("bad args", tool_name="find_city", tool_call_id="t1")  # ty: ignore[deprecated]
    req = to_claude([*HISTORY[:2], ModelRequest(parts=[retry])], instructions=None, model="h")
    result = req.history[-1]["message"]["content"][0]
    assert (result["type"], result["tool_use_id"], result["is_error"]) == (
        "tool_result",
        "t1",
        True,
    )


def test_a_summarizing_compaction_is_sent_as_its_summary() -> None:
    """A request-side CompactionPart (pydantic-ai-harness's SummarizingCompaction) raised."""
    summary = CompactionPart(content="They asked about Rome; it is 19C there.")
    req = to_claude(
        [ModelRequest(parts=[summary]), ModelRequest(parts=[UserPromptPart("and now?")])],
        instructions=None,
        model="h",
    )
    assert "it is 19C there" in req.prompt


def test_text_content_text_files_and_cache_points_in_a_prompt() -> None:
    """TextContent, CachePoint and text/plain raised UserError; AnthropicModel takes them."""
    note = BinaryContent(b"PELICAN-42", media_type="text/plain")
    content: list[Any] = [TextContent("the code:"), CachePoint(), note]
    req = to_claude([ModelRequest(parts=[UserPromptPart(content)])], instructions=None, model="h")
    source = {"type": "text", "media_type": "text/plain", "data": "PELICAN-42"}
    assert req.content == [
        {"type": "text", "text": "the code:"},
        {"type": "document", "source": source},
    ]
