"""The Claude Code model against exact message sequences the real CLI emitted (found by a red
team with the bundled CLI against a recording mock of the Anthropic API): retries, recovery
after max_tokens, early closes, and the AnthropicModel rules for thinking and errors."""

import asyncio
import json
import time
import warnings
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

import pytest
from claude_agent_sdk import (
    AssistantMessage,
    RateLimitEvent,
    RateLimitInfo,
    StreamEvent,
    TextBlock,
    ToolUseBlock,
)
from pydantic import BaseModel
from pydantic_ai import Agent, NativeOutput
from pydantic_ai.exceptions import (
    ModelAuthenticationError,
    ModelContextWindowExceededError,
    ModelRateLimitError,
    UserError,
)
from pydantic_ai.messages import (
    ModelRequest,
    ModelResponse,
    TextPart,
    ThinkingPart,
    ToolCallPart,
    UserPromptPart,
)
from pydantic_ai.models import ModelRequestParameters
from pydantic_ai.settings import ModelSettings
from pydantic_ai.tools import ToolDefinition

import pydantic_ai_claude_sdk as claude_code
from pydantic_ai_claude_sdk import ClaudeCodeModel, ClaudeCodeProvider
from pydantic_ai_claude_sdk._mapping import PREFIX, STRUCTURED_OUTPUT
from pydantic_ai_claude_sdk._sessions import SessionStore
from test_claude_code import FakeClaudeCode, _model, _result, fresh_sessions  # noqa: F401


@pytest.fixture
def fake(monkeypatch: pytest.MonkeyPatch) -> FakeClaudeCode:
    fake = FakeClaudeCode([])
    monkeypatch.setattr(claude_code, "query", fake)
    monkeypatch.setattr(claude_code, "create_sdk_mcp_server", lambda name, tools: {"tools": tools})
    return fake


class Scripted:
    """`query` replaced by an exact message script."""

    def __init__(self, messages: list[Any]) -> None:
        self.messages = messages
        self.closed = False
        self.sent = 0  # messages handed out before the run was closed

    def __call__(self, *, prompt: Any, options: Any, transport: Any = None) -> Any:
        return self._run()

    async def _run(self) -> Any:
        try:
            for message in self.messages:
                self.sent += 1
                yield message
                await asyncio.sleep(0)
        finally:
            self.closed = True


def _events(*events: dict[str, Any]) -> list[StreamEvent]:
    return [StreamEvent(uuid="u", session_id="s", event=e) for e in events]


def _start(message_id: str, usage: dict[str, int] | None = None) -> dict[str, Any]:
    message = {"id": message_id, "model": "claude-haiku-5-5", "usage": usage or {}}
    return {"type": "message_start", "message": message}


def _text(index: int, text: str) -> list[dict[str, Any]]:
    return [
        {"type": "content_block_start", "index": index, "content_block": {"type": "text"}},
        {
            "type": "content_block_delta",
            "index": index,
            "delta": {"type": "text_delta", "text": text},
        },
    ]


def _stop(reason: str | None = None) -> list[dict[str, Any]]:
    delta = [{"type": "message_delta", "delta": {"stop_reason": reason}}] if reason else []
    return [{"type": "content_block_stop", "index": 0}, *delta, {"type": "message_stop"}]


def _request(model: Any) -> Any:
    msgs: list[Any] = [ModelRequest(parts=[UserPromptPart("hi")])]
    return asyncio.run(model.request(msgs, None, ModelRequestParameters()))


def test_a_retried_stream_is_the_answer(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """A broken stream is closed by the CLI (content_block_stop, message_stop) and sent again.
    The first message_stop locked the response: "Let me look", and the tool never ran."""
    call = {"landmark": "Colosseum"}
    start = {"type": "tool_use", "id": "toolu_1", "name": PREFIX + "find_city"}
    args = {"type": "input_json_delta", "partial_json": json.dumps(call)}
    script = Scripted(
        [
            *_events(_start("msg_0"), *_text(0, "Let me look"), *_stop()),
            *_events(
                _start("msg_1"),
                {"type": "content_block_start", "index": 0, "content_block": start},
                {"type": "content_block_delta", "index": 0, "delta": args},
            ),
            AssistantMessage(
                content=[ToolUseBlock(id="toolu_1", name=PREFIX + "find_city", input=call)],
                model="m",
                message_id="msg_1",
            ),
            *_events(*_stop("tool_use")),
            _result("error_max_turns", is_error=True),
        ]
    )
    monkeypatch.setattr(claude_code, "query", script)
    response = _request(_model(tmp_path))
    assert [type(p) for p in response.parts] == [ToolCallPart]
    assert (response.provider_response_id, response.finish_reason) == ("msg_1", "tool_call")


def test_max_tokens_stops_the_run_before_its_recovery_call(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """At max_tokens Claude Code goes on ("Output token limit hit. Resume directly..."); the
    second call was billed into usage and its text thrown away."""
    script = Scripted(
        [
            *_events(
                _start("msg_0", {"input_tokens": 11, "output_tokens": 1}), *_text(0, "cut off he")
            ),
            *_events(
                {
                    "type": "message_delta",
                    "delta": {"stop_reason": "max_tokens"},
                    "usage": {"output_tokens": 3},
                },
                {"type": "message_stop"},
            ),
            *_events(
                _start("msg_1", {"input_tokens": 11, "output_tokens": 1}),
                *_text(0, "re is the rest."),
            ),
            _result("success", is_error=False),
        ]
    )
    monkeypatch.setattr(claude_code, "query", script)
    response = _request(_model(tmp_path))
    assert response.parts == [TextPart("cut off he")]
    assert response.finish_reason == "length"
    assert (response.usage.input_tokens, response.usage.output_tokens) == (11, 3)
    assert script.closed
    # closed at the stopping call's message_delta: by the next message_start, the CLI had
    # already sent the recovery call (781 more input tokens, live)
    assert script.sent == 1 + len(_text(0, "cut off he")) + 1


def test_count_tokens_reads_the_first_call_and_stops(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A 1-token cap made Claude Code recover with 3 more calls; the count was 4x the input."""
    usage = {"input_tokens": 11, "cache_read_input_tokens": 89, "output_tokens": 1}
    script = Scripted([*_events(_start("msg_0", usage)), *_events(_start("msg_1", usage))])
    monkeypatch.setattr(claude_code, "query", script)
    msgs: list[Any] = [ModelRequest(parts=[UserPromptPart("hi")])]
    counted = asyncio.run(_model(tmp_path).count_tokens(msgs, None, ModelRequestParameters()))
    assert (counted.input_tokens, counted.cache_read_tokens) == (100, 89)
    assert script.closed
    assert script.sent == 1


def test_leaving_a_stream_early_ends_the_cli_run(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """query() was iterated bare: the CLI ran on until garbage collection."""
    script = Scripted(
        [*_events(_start("m"), *_text(0, "one two"), *_stop()), _result("success", is_error=False)]
    )
    monkeypatch.setattr(claude_code, "query", script)
    model = _model(tmp_path)

    async def run() -> bool:
        msgs: list[Any] = [ModelRequest(parts=[UserPromptPart("hi")])]
        async with model.request_stream(msgs, None, ModelRequestParameters()) as stream:
            async for _ in stream:
                break
        return script.closed

    assert asyncio.run(run())


class City(BaseModel):
    city: str


def test_native_output_ignores_a_preamble(fake: FakeClaudeCode, tmp_path: Path) -> None:
    """Text before the StructuredOutput call joined the JSON, which then didn't parse."""
    answer = ToolUseBlock(id="s1", name=STRUCTURED_OUTPUT, input={"city": "Rome"})
    fake.responses = [[TextBlock("Here you go."), answer]]
    agent = Agent(_model(tmp_path), output_type=NativeOutput(City))
    assert asyncio.run(agent.run("Which city?")).output == City(city="Rome")


def test_extra_headers_keep_the_request_env_headers(fake: FakeClaudeCode, tmp_path: Path) -> None:
    fake.responses = [[TextBlock("hi")]]
    settings: Any = {
        "claude_code_env": {"ANTHROPIC_CUSTOM_HEADERS": "x-tenant: acme"},
        "extra_headers": {"x-a": "1"},
    }
    asyncio.run(Agent(_model(tmp_path)).run("hi", model_settings=settings))
    headers = fake.calls[0]["options"].env["ANTHROPIC_CUSTOM_HEADERS"].splitlines()
    assert headers == ["x-tenant: acme", "x-a: 1"]


def test_thinking_off_on_a_model_that_always_thinks(fake: FakeClaudeCode, tmp_path: Path) -> None:
    """As AnthropicModel: adaptive at effort low. The CLI turned `disabled` into effort medium."""
    fake.responses = [[TextBlock("hi")]]
    model = _model(tmp_path, name="opus")
    assert model.profile.get("thinking_always_enabled")
    asyncio.run(Agent(model).run("hi", model_settings={"thinking": False}))
    options = fake.calls[0]["options"]
    assert (options.thinking, options.effort) == ({"type": "adaptive"}, "low")


def test_a_thinking_level_on_a_budget_model_is_its_budget(
    fake: FakeClaudeCode, tmp_path: Path
) -> None:
    """Without adaptive thinking the CLI gave every level budget_tokens=31999."""
    fake.responses = [[TextBlock("hi")]]
    model = _model(tmp_path, name="claude-sonnet-4-5")
    agent = Agent(model)
    with pytest.warns(Warning, match="deprecat"):  # pydantic-ai: claude-sonnet-4-5 is
        asyncio.run(agent.run("hi", model_settings={"thinking": "low"}))
    thinking = fake.calls[0]["options"].thinking
    assert (thinking["type"], thinking["budget_tokens"]) == ("enabled", 2048)


@pytest.mark.parametrize(
    ("name", "settings", "thinking", "effort"),
    [
        ("haiku", {"thinking_summary": True}, {"type": "adaptive", "display": "summarized"}, None),
        ("haiku", {"thinking_summary": False}, {"type": "adaptive", "display": "omitted"}, None),
        (
            "haiku",
            {"thinking": "low", "thinking_summary": False},
            {"type": "adaptive", "display": "omitted"},
            "low",
        ),
        ("haiku", {"thinking": False, "thinking_summary": True}, {"type": "disabled"}, None),
        (
            "opus",  # always thinks
            {"thinking": False, "thinking_summary": True},
            {"type": "adaptive", "display": "summarized"},
            "low",
        ),
    ],
)
def test_thinking_summary_is_the_display(  # noqa: PLR0913, PLR0917
    fake: FakeClaudeCode, tmp_path: Path, name: str, settings: Any, thinking: Any, effort: Any
) -> None:
    """As AnthropicModel; it never turns thinking on or off."""
    fake.responses = [[TextBlock("hi")]]
    asyncio.run(Agent(_model(tmp_path, name=name)).run("hi", model_settings=settings))
    options = fake.calls[0]["options"]
    assert (options.thinking, options.effort) == (thinking, effort)


def test_a_thinking_config_overriding_the_summary_warns(
    fake: FakeClaudeCode, tmp_path: Path
) -> None:
    fake.responses = [[TextBlock("hi")]]
    model = _model(tmp_path, claude_code_thinking={"type": "adaptive"})
    msgs: list[Any] = [ModelRequest(parts=[UserPromptPart("hi")])]
    with pytest.warns(UserWarning, match="claude_code_thinking"):
        asyncio.run(model.request(msgs, {"thinking_summary": True}, ModelRequestParameters()))


def test_a_too_long_prompt_is_a_context_window_error(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The CLI rewrites the API's 400 and drops its body: it came back a plain rejection."""
    text = (
        "Prompt is too long · the request is ~210000 tokens (limit 200000) but this "
        "conversation is only ~312 tokens"
    )
    error = _result("success", is_error=True, text=text, status=400)
    monkeypatch.setattr(claude_code, "query", FakeClaudeCode([error]))
    with pytest.raises(ModelContextWindowExceededError):
        asyncio.run(Agent(_model(tmp_path)).run("hi"))


def test_an_effort_override_warns_like_anthropic(fake: FakeClaudeCode, tmp_path: Path) -> None:
    fake.responses = [[TextBlock("hi")]]
    model = _model(tmp_path, claude_code_effort="max")
    msgs: list[Any] = [ModelRequest(parts=[UserPromptPart("hi")])]
    with pytest.warns(UserWarning, match="claude_code_effort"):
        asyncio.run(model.request(msgs, {"thinking": "low"}, ModelRequestParameters()))


def test_the_system_prompt_goes_in_a_file_for_the_run(fake: FakeClaudeCode, tmp_path: Path) -> None:
    """As an argument, a 1.2 MB system prompt failed: "Argument list too long"."""
    fake.responses = [[TextBlock("hi")]]
    big = "x" * 1_200_000
    asyncio.run(Agent(_model(tmp_path), instructions=big).run("hi"))
    system = fake.calls[0]["options"].system_prompt
    assert system["type"] == "file"
    assert fake.calls[0]["system"].endswith(big)
    assert not Path(system["path"]).exists()


def test_the_cli_makes_no_side_calls(fake: FakeClaudeCode, tmp_path: Path) -> None:
    """Each first request also named the session with a hidden, billed model call."""
    fake.responses = [[TextBlock("hi")]]
    asyncio.run(Agent(_model(tmp_path)).run("hi"))
    assert fake.calls[0]["options"].env["CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC"] == "1"


def test_without_a_saved_session_the_history_is_sent_as_messages(
    fake: FakeClaudeCode, tmp_path: Path, sessions: SessionStore
) -> None:
    """Not as a session file of ours: that format is the CLI's own, and changes with it."""
    sessions.limit = 0
    fake.responses = [
        [ToolUseBlock(id="t1", name=PREFIX + "find_city", input={"landmark": "Colosseum"})],
        [TextBlock("Rome")],
    ]
    agent = Agent(_model(tmp_path))

    @agent.tool_plain
    def find_city(landmark: str) -> str:
        return "Rome"

    assert asyncio.run(agent.run("where?")).output == "Rome"
    first, second = fake.calls
    assert second["resume"] is None
    assert [e["type"] for e in second["transcript"]] == ["user", "assistant", "user"]
    assert [b["type"] for b in second["prompt"]] == ["tool_result"]  # and no CONTINUE
    assert first["system"] == second["system"]  # cached across the run


@pytest.mark.parametrize(("name", "off"), [("haiku", "disabled"), ("sonnet", "between_tools")])
def test_thinking_off_goes_in_the_request_body(
    fake: FakeClaudeCode, tmp_path: Path, name: str, off: str
) -> None:
    """The CLI rewrites `--thinking disabled` to adaptive on haiku and sonnet 5.5: with
    thinking=False they still thought (72-83 thinking tokens, 5 of 5 live)."""
    fake.responses = [[TextBlock("hi")]]
    settings: Any = {"thinking": False, "claude_code_env": {"CLAUDE_CODE_EXTRA_BODY": '{"a": 1}'}}
    asyncio.run(Agent(_model(tmp_path, name=name)).run("hi", model_settings=settings))
    body = json.loads(fake.calls[0]["options"].env["CLAUDE_CODE_EXTRA_BODY"])
    assert body == {"a": 1, "thinking": {"type": off}, "context_management": {"edits": []}}


def test_a_per_request_config_dir_holds_the_session(fake: FakeClaudeCode, tmp_path: Path) -> None:
    """The session file went to the provider's config dir; the CLI looked in the request's:
    "No conversation found with session ID"."""
    fake.responses = [[TextBlock("again")]] * 2
    other = tmp_path / "other-config"
    settings: Any = {"claude_code_env": {"CLAUDE_CONFIG_DIR": str(other)}}
    history: list[Any] = [
        ModelRequest(parts=[UserPromptPart("hi")]),
        ModelResponse(parts=[TextPart("hello")]),
    ]
    agent = Agent(_model(tmp_path))
    run = asyncio.run(agent.run("again", message_history=history, model_settings=settings))
    asyncio.run(agent.run("again", message_history=run.all_messages(), model_settings=settings))
    assert fake.calls[1]["session_file"] is not None
    assert other in fake.calls[1]["session_file"].parents


def test_extra_body_and_stop_sequences_reach_the_request(
    fake: FakeClaudeCode, tmp_path: Path
) -> None:
    """Both were dropped as unsupported; the CLI merges CLAUDE_CODE_EXTRA_BODY into its request
    (live: stop_sequences ["seven"] stopped at "six", stop reason stop_sequence)."""
    fake.responses = [[TextBlock("hi")]]
    settings: Any = {
        "extra_body": {"metadata": {"user_id": "u1"}},
        "stop_sequences": ["seven"],
        "claude_code_env": {"CLAUDE_CODE_EXTRA_BODY": '{"a": 1}'},
    }
    asyncio.run(Agent(_model(tmp_path)).run("hi", model_settings=settings))
    body = json.loads(fake.calls[0]["options"].env["CLAUDE_CODE_EXTRA_BODY"])
    assert body == {"a": 1, "metadata": {"user_id": "u1"}, "stop_sequences": ["seven"]}


def test_cache_false_turns_the_cli_caching_off(fake: FakeClaudeCode, tmp_path: Path) -> None:
    """cache=False was ignored: the CLI cached anyway (live: 0 reads, 0 writes with the env)."""
    fake.responses = [[TextBlock("hi")], [TextBlock("hi")]]
    agent = Agent(_model(tmp_path))
    asyncio.run(agent.run("hi", model_settings={"cache": False}))
    asyncio.run(agent.run("hi"))
    assert fake.calls[0]["options"].env["DISABLE_PROMPT_CACHING"] == "1"
    assert "DISABLE_PROMPT_CACHING" not in fake.calls[1]["options"].env


def test_an_explicit_forced_tool_choice_raises(fake: FakeClaudeCode, tmp_path: Path) -> None:
    """tool_choice='required' was quietly narrowed; pydantic-ai's contract is a UserError."""
    tool = ToolDefinition(name="find_city", parameters_json_schema={"type": "object"})
    params = ModelRequestParameters(function_tools=[tool], allow_text_output=False)
    msgs: list[Any] = [ModelRequest(parts=[UserPromptPart("where?")])]
    with pytest.raises(UserError, match="does not support forcing tool use"):
        asyncio.run(_model(tmp_path).request(msgs, {"tool_choice": "required"}, params))


def test_the_profile_has_the_context_window(tmp_path: Path) -> None:
    """None under claude-code: context_window_fraction (history trimming) never applied."""
    assert _model(tmp_path).profile.get("context_window")


def test_a_thinking_part_starts_with_its_block(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """With display omitted the block start carries the signature and no delta follows: the
    part was never made. As AnthropicModel's, it starts with the block."""
    block = {"type": "thinking", "thinking": "", "signature": "sig"}
    script = Scripted(
        [
            *_events(
                _start("msg_0"),
                {"type": "content_block_start", "index": 0, "content_block": block},
                {"type": "content_block_stop", "index": 0},
                *_text(1, "hi"),
                *_stop("end_turn"),
            ),
            _result("success", is_error=False),
        ]
    )
    monkeypatch.setattr(claude_code, "query", script)
    response = _request(_model(tmp_path))
    assert isinstance(response.parts[0], ThinkingPart)
    assert response.parts[0].signature == "sig"


def test_the_response_time_is_when_the_answer_starts(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """It was when the stream object was made, before the CLI started (latency read as ~0)."""

    class Slow(Scripted):
        async def _run(self) -> Any:
            await asyncio.sleep(0.2)
            async for message in super()._run():
                yield message

    events = _events(_start("msg_0"), *_text(0, "hi"), *_stop("end_turn"))
    script = Slow([*events, _result("success", is_error=False)])
    monkeypatch.setattr(claude_code, "query", script)
    asked = datetime.now(UTC)
    response = _request(_model(tmp_path))
    assert (response.timestamp - asked).total_seconds() >= 0.2


def test_max_retries_bounds_the_cli_retries(fake: FakeClaudeCode, tmp_path: Path) -> None:
    """With the network down the CLI retried for 3 minutes, silent; max_retries was ignored
    (live: CLAUDE_CODE_MAX_RETRIES=0 failed in 0.6 s)."""
    fake.responses = [[TextBlock("hi")]]
    asyncio.run(Agent(_model(tmp_path)).run("hi", model_settings={"max_retries": 0}))
    assert fake.calls[0]["options"].env["CLAUDE_CODE_MAX_RETRIES"] == "0"


def test_the_cli_stderr_goes_to_logging(fake: FakeClaudeCode, tmp_path: Path) -> None:
    """The CLI's errors ("[claude-code:unrecognized_model] ...") went to the user's terminal."""
    fake.responses = [[TextBlock("hi")]]
    asyncio.run(Agent(_model(tmp_path)).run("hi"))
    assert fake.calls[0]["options"].stderr is not None


@pytest.mark.parametrize("name", ["claude-code:haiku", "anthropic:haiku"])
def test_a_prefixed_model_name_is_the_model(tmp_path: Path, name: str) -> None:
    """The prefix went to the CLI as part of the name: a 404 after a second and a half."""
    assert _model(tmp_path, name=name).model_name == "haiku"


def test_another_providers_model_name_is_refused_up_front(tmp_path: Path) -> None:
    with pytest.raises(UserError, match="isn't a Claude Code model"):
        _model(tmp_path, name="openai:gpt-5")


def test_no_repr_shows_the_gateway_key(tmp_path: Path) -> None:
    """ClaudeCodeConfig's default repr printed its env: the gateway key and other secrets."""
    secret = "sk-not-a-real-key"  # noqa: S105
    provider = ClaudeCodeProvider(cwd=tmp_path, env={"ANTHROPIC_CUSTOM_HEADERS": secret})
    model = ClaudeCodeModel("haiku", provider=provider)
    for thing in (provider.client, provider, model):
        assert secret not in repr(thing)


def test_caching_is_never_reported_as_off(tmp_path: Path) -> None:
    """The CLI caches by itself; prompt-cache health told users to turn caching on."""
    assert not _model(tmp_path)._caching_not_enabled(None)


def _limit(status: str, *, overage: str | None = None) -> RateLimitEvent:
    resets = int(time.time()) + 3600
    info = RateLimitInfo(
        status=cast("Any", status),
        resets_at=resets,
        rate_limit_type="five_hour",
        overage_status=cast("Any", overage),
        raw={"status": status},
    )
    return RateLimitEvent(rate_limit_info=info, uuid="u", session_id="s")


def test_a_hit_subscription_limit_is_a_rate_limit(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The CLI's rate limit event was dropped: the run's error came as a plain ModelAPIError,
    with no wait time, so nothing knew to back off or fall back."""
    failed = _result("error_during_execution", is_error=True, text="Claude AI usage limit reached")
    script = Scripted([_limit("rejected"), failed])
    monkeypatch.setattr(claude_code, "query", script)
    with pytest.raises(ModelRateLimitError) as caught:
        _request(_model(tmp_path))
    assert caught.value.retry_after is not None
    assert 3500 < caught.value.retry_after <= 3600
    assert script.closed


@pytest.mark.parametrize(
    ("status", "overage"), [("allowed_warning", None), ("rejected", "allowed")]
)
def test_a_limit_the_request_still_runs_under_is_no_error(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, status: str, overage: str | None
) -> None:
    """Near the limit, or past it with overage (extra usage) taking the request."""
    events = _events(_start("msg_0"), *_text(0, "hi"), *_stop("end_turn"))
    ok = _result("success", is_error=False)
    monkeypatch.setattr(
        claude_code, "query", Scripted([_limit(status, overage=overage), *events, ok])
    )
    assert _request(_model(tmp_path)).parts == [TextPart("hi")]


def test_the_cost_is_the_api_list_price_on_every_route(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Priced as provider "claude-code", the cost was found directly (by api.anthropic.com)
    but None through a proxy: the same request, two answers."""
    costs = []
    for base_url in (None, "https://proxy.example"):
        events = _events(_start("msg_0"), *_text(0, "hi"), *_stop("end_turn"))
        ok = _result("success", is_error=False)
        monkeypatch.setattr(claude_code, "query", Scripted([*events, ok]))
        env = {"CLAUDE_CONFIG_DIR": str(tmp_path / "c")}
        if base_url:
            env["ANTHROPIC_BASE_URL"] = base_url
        provider = ClaudeCodeProvider(cwd=tmp_path / "cwd", env=env)
        msgs: list[Any] = [ModelRequest(parts=[UserPromptPart("hi")])]
        model = ClaudeCodeModel("haiku", provider=provider)
        response = asyncio.run(model.request(msgs, None, ModelRequestParameters()))
        costs.append(response.usage.cost)
    assert costs[0] is not None
    assert costs[0] > 0
    assert costs[0] == costs[1]


def test_cli_runs_are_capped_across_models(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Nothing capped the Node processes: 20 agents meant 20 CLIs at once. The cap is the
    process's, across models each with its own provider."""
    running, peak = 0, 0

    class Counting(Scripted):
        async def _run(self) -> Any:
            nonlocal running, peak
            running += 1
            peak = max(peak, running)
            try:
                await asyncio.sleep(0.02)
                async for message in super()._run():
                    yield message
            finally:
                running -= 1

    def query(**kwargs: Any) -> Any:
        events = _events(_start("msg_0"), *_text(0, "hi"), *_stop("end_turn"))
        return Counting([*events, _result("success", is_error=False)])(**kwargs)

    monkeypatch.setattr(claude_code, "query", query)

    def model() -> ClaudeCodeModel:
        provider = ClaudeCodeProvider(cwd=tmp_path, max_concurrency=2)
        return ClaudeCodeModel("haiku", provider=provider)

    async def many() -> None:
        msgs: list[Any] = [ModelRequest(parts=[UserPromptPart("hi")])]
        params = ModelRequestParameters()
        await asyncio.gather(*(model().request(msgs, None, params) for _ in range(6)))

    asyncio.run(many())
    asyncio.run(many())  # a new event loop gets its own limiter
    assert peak == 2


def test_an_oauth_token_logs_the_cli_in(tmp_path: Path) -> None:
    token = "sk-ant-oat-not-real"  # noqa: S105
    provider = ClaudeCodeProvider(cwd=tmp_path, oauth_token=token)
    assert provider.client.env["CLAUDE_CODE_OAUTH_TOKEN"] == token
    assert token not in repr(provider.client)


def test_not_logged_in_says_how_to_log_in(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """The CLI's advice, "Please run /login", is for its REPL, not for code calling it."""
    failed = _result("success", is_error=True, text="Not logged in · Please run /login")
    monkeypatch.setattr(claude_code, "query", Scripted([failed]))
    with pytest.raises(ModelAuthenticationError, match="CLAUDE_CODE_OAUTH_TOKEN"):
        _request(_model(tmp_path))


def test_a_rejected_token_says_how_to_log_in(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Live, a bad oauth_token: "401 OAuth access token is invalid", with no way forward."""
    text = "Failed to authenticate. API Error: 401 OAuth access token is invalid."
    failed = _result("success", is_error=True, text=text, status=401)
    monkeypatch.setattr(claude_code, "query", Scripted([failed]))
    with pytest.raises(ModelAuthenticationError, match="claude setup-token"):
        _request(_model(tmp_path))


# Settings this model sends, each with a value that must change what reaches the CLI
_FORWARDED: dict[str, Any] = {
    "max_tokens": 100,
    "max_retries": 0,
    "stop_sequences": ["seven"],
    "extra_body": {"metadata": {"user_id": "u1"}},
    "extra_headers": {"x-probe": "1"},
    "thinking": "low",
    "thinking_summary": True,
    "parallel_tool_calls": False,
    "temperature": 0.5,
    "top_p": 0.9,
    "top_k": 5,
    "cache": False,
    "tool_choice": "none",
}
# Enforced outside the request: by pydantic-ai, or by this model on the stream (timeout)
_ELSEWHERE = {"request_timeout", "first_event_timeout", "framing_announcement", "timeout"}
_ELSEWHERE |= {"citations"}  # web search always cites
# Claude's current models refuse sampling settings; this one takes them
_SAMPLING_MODEL = "claude-haiku-4-5"


def _sent(call: dict[str, Any]) -> tuple[Any, ...]:
    options = call["options"]
    return (
        sorted(options.env.items()),
        options.thinking,
        options.effort,
        sorted(call["tools"]),
        sorted(options.extra_args.items()),
    )


def test_every_setting_is_sent_or_declared(fake: FakeClaudeCode, tmp_path: Path) -> None:
    """Each of pydantic-ai's settings changes the CLI run, or is declared unsupported, or is
    enforced elsewhere. A setting a pydantic-ai upgrade adds fails here until it's decided (as
    pydantic-ai's own test_model_settings_support does for its models)."""
    unsupported = set(ClaudeCodeModel.unsupported_settings)
    keys = set(ModelSettings.__annotations__)
    assert keys == set(_FORWARDED) | unsupported | _ELSEWHERE
    assert not set(_FORWARDED) & unsupported

    def run(settings: Any, name: str = "haiku") -> tuple[Any, ...]:
        fake.responses.append([TextBlock("hi")])  # the fake answers by call number
        agent = Agent(_model(tmp_path, name=name))

        @agent.tool_plain
        def find_city(landmark: str) -> str:
            return "Rome"

        asyncio.run(agent.run("hi", model_settings=settings))
        return _sent(fake.calls[-1])

    baseline = run(None)
    sampling = {"temperature", "top_p", "top_k"}
    for key, value in _FORWARDED.items():
        if key not in sampling:
            assert run({key: value}) != baseline, f"{key} changed nothing the CLI gets"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # an older model's deprecation
        baseline = run(None, _SAMPLING_MODEL)
        for key in sampling:
            assert run({key: _FORWARDED[key]}, _SAMPLING_MODEL) != baseline, key


def test_a_streamed_tool_loop_runs_under_the_cap(fake: FakeClaudeCode, tmp_path: Path) -> None:
    """Live: run_stream through a tool call failed with "this borrower isn't holding any of
    this CapacityLimiter's tokens" (the stream is closed from another task than took the slot)."""
    fake.responses = [
        [ToolUseBlock(id="t1", name=PREFIX + "find_city", input={"landmark": "Colosseum"})],
        [TextBlock("It is Rome.")],
    ]
    agent = Agent(_model(tmp_path))

    @agent.tool_plain
    def find_city(landmark: str) -> str:
        return "Rome"

    async def main() -> str:
        async with agent.run_stream("where?") as run:
            return "".join([t async for t in run.stream_text(delta=True)])

    assert asyncio.run(main()) == "It is Rome."
