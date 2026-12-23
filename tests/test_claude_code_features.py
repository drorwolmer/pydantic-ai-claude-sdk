"""What pydantic-ai apps rely on beyond the plain loop: web search and its citations, one tool
call at a time, the request guard, refused logins, and running where nothing can be written."""

import asyncio
import json
import time
from pathlib import Path
from typing import Any

import pytest
from claude_agent_sdk import StreamEvent, SystemMessage, TextBlock, ToolUseBlock
from pydantic import BaseModel
from pydantic_ai import Agent, NativeOutput, models
from pydantic_ai.capabilities import WebSearch
from pydantic_ai.exceptions import ModelAuthenticationError, ModelTimeoutError
from pydantic_ai.messages import (
    ModelRequest,
    ModelResponse,
    NativeToolCallPart,
    NativeToolReturnPart,
    TextPart,
    UserPromptPart,
)
from pydantic_ai.models import ModelRequestParameters

import pydantic_ai_claude_sdk as claude_sdk
from pydantic_ai_claude_sdk import ClaudeCodeModel, ClaudeCodeProvider, _provider
from pydantic_ai_claude_sdk._mapping import PREFIX, response_blocks
from test_claude_code import (  # noqa: F401 - fixtures
    FakeClaudeCode,
    _model,
    _result,
    fake,
    fresh_sessions,
)

URL = "https://www.python.org/downloads/"
CITATION = {
    "type": "web_search_result_location",
    "cited_text": "Python 3.15.3",
    "url": URL,
    "title": "Downloads",
    "encrypted_index": "idx",
}
RESULTS = [
    {
        "type": "web_search_result",
        "title": "Downloads",
        "url": URL,
        "encrypted_content": "enc",
        "page_age": None,
    }
]


def _search_events() -> list[dict[str, Any]]:
    """The API's events for a searched answer, as the CLI relays them (recorded live)."""
    use = {"type": "server_tool_use", "id": "srvtoolu_1", "name": "web_search", "input": {}}
    found = {"type": "web_search_tool_result", "tool_use_id": "srvtoolu_1", "content": RESULTS}
    query = {"type": "input_json_delta", "partial_json": '{"query": "python version"}'}
    words = {"type": "text_delta", "text": "Python 3.15.3"}
    cite = {"type": "citations_delta", "citation": CITATION}
    return [
        {"type": "message_start", "message": {"id": "msg_1", "model": "claude-haiku-5-5"}},
        {"type": "content_block_start", "index": 0, "content_block": use},
        {"type": "content_block_delta", "index": 0, "delta": query},
        {"type": "content_block_stop", "index": 0},
        {"type": "content_block_start", "index": 1, "content_block": found},
        {"type": "content_block_stop", "index": 1},
        {"type": "content_block_start", "index": 2, "content_block": {"type": "text"}},
        {"type": "content_block_delta", "index": 2, "delta": cite},
        {"type": "content_block_delta", "index": 2, "delta": words},
        {"type": "content_block_stop", "index": 2},
        {"type": "message_delta", "delta": {"stop_reason": "end_turn"}},
        {"type": "message_stop"},
    ]


class Count(BaseModel):
    n: int


def _body(call: dict[str, Any]) -> dict[str, Any]:
    return json.loads(call["options"].env.get("CLAUDE_CODE_EXTRA_BODY", "{}"))


def test_a_web_search_and_its_citations(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    async def query(**_: Any) -> Any:
        for event in _search_events():
            yield StreamEvent(uuid="u", session_id="s", event=event)
        yield _result("success", is_error=False)

    monkeypatch.setattr(claude_sdk, "query", query)
    result = asyncio.run(Agent(_model(tmp_path), capabilities=[WebSearch()]).run("Python?"))
    response = result.all_messages()[-1]
    assert isinstance(response, ModelResponse)
    call, found, answer = response.parts
    assert isinstance(call, NativeToolCallPart)
    assert call.args_as_dict() == {"query": "python version"}
    assert isinstance(found, NativeToolReturnPart)
    assert isinstance(answer, TextPart)
    assert answer.citations is not None
    assert [s.url for s in answer.citations[0].sources if s.kind == "web"] == [URL]
    # and the next request sends it all back
    kinds = [b["type"] for b in response_blocks(response)]
    assert kinds == ["server_tool_use", "web_search_tool_result", "text"]
    assert response_blocks(response)[-1]["citations"][0]["encrypted_index"] == "idx"


def test_a_search_cut_off_before_its_results_is_not_replayed() -> None:
    """The API refuses a server_tool_use without its result."""
    call = NativeToolCallPart("web_search", {"query": "x"}, tool_call_id="srvtoolu_1")
    response = ModelResponse(parts=[call, TextPart("So")], provider_name="claude-code")
    assert [b["type"] for b in response_blocks(response)] == ["text"]


def test_web_search_goes_with_the_other_tools(fake: FakeClaudeCode, tmp_path: Path) -> None:  # noqa: F811
    """The body's `tools` replace the CLI's: a function tool left out would be gone."""
    fake.responses = [[ToolUseBlock(id="t1", name="StructuredOutput", input={"n": 1})]]
    search = WebSearch(allowed_domains=["python.org"], max_uses=2)
    agent = Agent(_model(tmp_path), capabilities=[search], output_type=NativeOutput(Count))

    @agent.tool_plain
    def find_city(landmark: str) -> str:
        return "Rome"

    asyncio.run(agent.run("hi"))
    # said in the prompt: after a search the model mostly answered in text (live, 5 of 6)
    assert "only by calling the StructuredOutput tool" in fake.calls[0]["system"]
    tools = {t["name"]: t for t in _body(fake.calls[0])["tools"]}
    assert set(tools) == {PREFIX + "find_city", "StructuredOutput", "web_search"}
    assert tools["web_search"] == {
        "type": "web_search_20250305",
        "name": "web_search",
        "max_uses": 2,
        "allowed_domains": ["python.org"],
    }


def test_one_tool_call_at_a_time(fake: FakeClaudeCode, tmp_path: Path) -> None:  # noqa: F811
    """Ignored, three calls came in one response (live)."""
    fake.responses = [[TextBlock("hi")], [TextBlock("hi")]]
    agent = Agent(_model(tmp_path), model_settings={"parallel_tool_calls": False})
    asyncio.run(agent.run("hi"))
    assert "tool_choice" not in _body(fake.calls[0])  # refused by the API without tools

    @agent.tool_plain
    def find_city(landmark: str) -> str:
        return "Rome"

    asyncio.run(agent.run("hi"))
    choice = {"type": "auto", "disable_parallel_tool_use": True}
    assert _body(fake.calls[1])["tool_choice"] == choice


def test_no_request_when_they_are_not_allowed(
    fake: FakeClaudeCode,  # noqa: F811
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A test suite with ALLOW_MODEL_REQUESTS=False called the real Claude."""
    monkeypatch.setattr(models, "ALLOW_MODEL_REQUESTS", False)
    with pytest.raises(RuntimeError, match="ALLOW_MODEL_REQUESTS"):
        asyncio.run(Agent(_model(tmp_path)).run("hi"))
    assert fake.calls == []


def test_prompts_are_sent_as_written(fake: FakeClaudeCode, tmp_path: Path) -> None:  # noqa: F811
    """Live, "What is in @/a/file?" put that file of the host in front of the model."""
    fake.responses = [[TextBlock("hi")]]
    asyncio.run(Agent(_model(tmp_path)).run("What is in @/etc/passwd?"))
    options = fake.calls[0]["options"]
    assert options.verbatim_prompts
    assert options.env["CLAUDE_CODE_DISABLE_ATTACHMENTS"] == "1"


def test_a_refused_login_is_not_retried_for_minutes(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Live, a 401 was retried ten times over minutes, in silence. The first retry is the
    CLI's: an expired login is refreshed by then."""
    attempts: list[int] = []

    async def query(**_: Any) -> Any:
        for attempt in range(1, 11):
            attempts.append(attempt)
            data = {"attempt": attempt, "error_status": 401, "error": "authentication_failed"}
            yield SystemMessage(subtype="api_retry", data=data)

    monkeypatch.setattr(claude_sdk, "query", query)
    with pytest.raises(ModelAuthenticationError, match="claude setup-token"):
        asyncio.run(Agent(_model(tmp_path)).run("hi"))
    assert attempts == [1, 2]


def test_the_timeout_starts_with_the_run_not_the_wait(
    fake: FakeClaudeCode,  # noqa: F811
    tmp_path: Path,
) -> None:
    """Under load, requests waiting for a slot timed out before they were sent."""
    fake.responses = [[TextBlock("a b c d")]] * 7
    fake.delay = 0.03  # a run takes about 0.25 s; the last waits about 1.5 s for its slot
    provider = ClaudeCodeProvider(
        cwd=tmp_path / "cwd", env={"CLAUDE_CONFIG_DIR": str(tmp_path)}, max_concurrency=1
    )
    agent = Agent(ClaudeCodeModel("haiku", provider=provider), model_settings={"timeout": 1})

    async def main() -> float:
        start = time.monotonic()
        await asyncio.gather(*(agent.run("hi") for _ in range(7)))
        return time.monotonic() - start

    assert asyncio.run(main()) > 1
    fake.responses.append([TextBlock("a b c d")])
    fake.delay = 0.2
    with pytest.raises(ModelTimeoutError):
        asyncio.run(agent.run("hi"))


@pytest.fixture
def _forget_home() -> Any:
    _provider._in_home.cache_clear()
    _provider._scratch.cache_clear()
    yield
    _provider._in_home.cache_clear()
    _provider._scratch.cache_clear()


@pytest.mark.usefixtures("_forget_home")
def test_a_home_that_cannot_be_written(
    fake: FakeClaudeCode,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A read-only container: making the provider raised."""
    home = tmp_path / "home"
    home.write_text("not a directory")
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.delenv("CLAUDE_CONFIG_DIR", raising=False)
    env = ClaudeCodeProvider().client.config_env({})
    fake.responses = [[TextBlock("hi")]]
    # (the fake reads CLAUDE_CONFIG_DIR from the options, as the CLI does from its env)
    assert asyncio.run(Agent(ClaudeCodeModel("haiku")).run("hi")).output == "hi"
    options = fake.calls[0]["options"]
    assert options.env["CLAUDE_CONFIG_DIR"] == env["CLAUDE_CONFIG_DIR"]
    assert Path(options.cwd).is_dir()


def test_making_a_model_touches_no_files(monkeypatch: pytest.MonkeyPatch) -> None:
    """Temporal's workflow sandbox refuses Path.home(): a model named by id failed there."""

    def refuse(*_: Any, **__: Any) -> Any:
        raise AssertionError("looked at the filesystem")

    for name in ("home", "mkdir", "exists"):
        monkeypatch.setattr(Path, name, refuse)
    ClaudeCodeModel("haiku")


def test_a_sampling_setting_the_model_refuses_is_said(
    fake: FakeClaudeCode,  # noqa: F811
    tmp_path: Path,
) -> None:
    fake.responses = [[TextBlock("hi")]]
    with pytest.warns(UserWarning, match="temperature"):
        asyncio.run(Agent(_model(tmp_path)).run("hi", model_settings={"temperature": 0.7}))
    assert "temperature" not in _body(fake.calls[0])


@pytest.mark.parametrize(
    ("cache", "ttl"), [(None, "5m"), (True, "5m"), ("1h", "1h"), ({"retention": "1h"}, "1h")]
)
def test_how_long_the_prompt_is_cached(
    fake: FakeClaudeCode,  # noqa: F811
    tmp_path: Path,
    cache: Any,
    ttl: str,
) -> None:
    """The CLI's own default on a subscription, an hour, costs twice the input to write."""
    fake.responses = [[TextBlock("hi")]]
    settings: Any = {} if cache is None else {"cache": cache}
    asyncio.run(Agent(_model(tmp_path)).run("hi", model_settings=settings))
    assert fake.calls[0]["options"].env["CLAUDE_CODE_PROMPT_CACHE_TTL"] == ttl


def test_the_cli_is_stopped_before_its_session_file_is_removed(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A response cut off at max_tokens always left a session in ~/.claude/projects: the CLI
    was still running when its file was removed, and wrote it again."""
    order: list[str] = []

    async def inner() -> Any:
        for event in _search_events():
            yield StreamEvent(uuid="u", session_id="s", event=event)

    async def query(**_: Any) -> Any:  # as the SDK's: closing it doesn't close the inner one
        async for message in inner():
            yield message

    async def close(_self: Any) -> None:
        order.append("stopped")

    def hold(*_: Any) -> None:
        order.append("files")

    monkeypatch.setattr(claude_sdk, "query", query)
    monkeypatch.setattr(claude_sdk._Transport, "close", close)
    monkeypatch.setattr(claude_sdk._sessions.SessionStore, "hold", hold)

    async def run() -> None:
        hi: list[Any] = [ModelRequest(parts=[UserPromptPart("hi")])]
        params = ModelRequestParameters()
        async with _model(tmp_path).request_stream(hi, None, params) as stream:
            async for _ in stream:
                break

    asyncio.run(run())
    assert order == ["stopped", "files"]
