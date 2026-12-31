"""Prompt caching across requests (pydantic_ai_claude_sdk._sessions): a request resumes the
CLI's own saved session of the request before it. The history sent as messages lacks
what the CLI had added (its reminders, a tail system message, the prompt), so the cached prefix
broke after the system prompt and every request wrote the whole history to the cache again
(live, a 5-request Haiku loop: 32k read / 38k written; resumed, 61k / 10k)."""

import asyncio
import errno
from pathlib import Path
from typing import Any

import pytest
from claude_agent_sdk import TextBlock, ThinkingBlock, ToolUseBlock
from pydantic import BaseModel
from pydantic_ai import Agent, NativeOutput
from pydantic_ai.exceptions import ModelAPIError
from pydantic_ai.messages import ModelRequest, ModelResponse, TextPart, UserPromptPart
from pydantic_ai.models import ModelRequestParameters

import pydantic_ai_claude_sdk as claude_code
from pydantic_ai_claude_sdk import _sessions
from pydantic_ai_claude_sdk._mapping import PREFIX, STRUCTURED_OUTPUT
from pydantic_ai_claude_sdk._sessions import SessionStore
from test_claude_code import (
    FakeClaudeCode,
    _city_agent,
    _model,
    _result,
    fresh_sessions,  # noqa: F401 - autouse: each test its own store
)

CALL = ToolUseBlock(id="t1", name=PREFIX + "find_city", input={"landmark": "Colosseum"})


@pytest.fixture
def fake(monkeypatch: pytest.MonkeyPatch) -> FakeClaudeCode:
    fake = FakeClaudeCode([[CALL], [TextBlock("It's in Rome.")], [TextBlock("Sure.")]])
    monkeypatch.setattr(claude_code, "query", fake)
    monkeypatch.setattr(claude_code, "create_sdk_mcp_server", lambda name, tools: {"tools": tools})
    return fake


def _left_in_projects(tmp_path: Path) -> list[Path]:
    return [p for p in (tmp_path / "config" / "projects").rglob("*") if p.is_file()]


def _ids(transcript: list[dict[str, Any]]) -> set[Any]:
    return {e.get("fake") for e in transcript}


def test_the_next_request_resumes_the_clis_own_session(
    fake: FakeClaudeCode, tmp_path: Path
) -> None:
    asyncio.run(_city_agent(_model(tmp_path)).run("Where is the Colosseum?"))
    first, second = fake.calls[:2]
    assert "no-session-persistence" not in first["options"].extra_args
    assert first["session_id"] is not None  # --session-id: ours, to find the file
    transcript = second["transcript"]
    assert _ids(transcript) == {1}  # what the CLI saved, not the history as messages
    assert transcript[0]["message"]["content"] == "Where is the Colosseum?"
    *_, result = transcript
    assert result["message"]["content"] == [
        {"type": "tool_result", "tool_use_id": "t1", "content": "Rome", "is_error": False}
    ]
    assert "toolUseResult" not in result
    assert "toolDenialKind" not in result
    # a copy, under this run's own id
    assert second["resume"] != first["session_id"]
    assert {e["sessionId"] for e in transcript} == {second["resume"]}
    assert not any(e["type"] == "attachment" for e in transcript)
    assert "no-session-persistence" not in second["options"].extra_args


def test_a_miss_persists_its_session_for_the_next_request(
    fake: FakeClaudeCode, tmp_path: Path
) -> None:
    """A history from elsewhere (another process): sent as messages, and persisted."""
    fake.responses = [[TextBlock("Rome.")], [TextBlock("Yes.")]]
    history: list[Any] = [
        ModelRequest(parts=[UserPromptPart("Which city?")]),
        ModelResponse(parts=[TextPart("Rome, I think.")]),
    ]
    agent = Agent(_model(tmp_path))
    run = asyncio.run(agent.run("Sure?", message_history=history))
    first = fake.calls[0]
    assert _ids(first["transcript"]) == {None}  # the history, as messages
    assert "no-session-persistence" not in first["options"].extra_args
    asyncio.run(agent.run("Really?", message_history=run.all_messages()))
    assert _ids(fake.calls[1]["transcript"]) == {None, 1}  # the first run's own session


def test_a_thinking_response_is_found_again(fake: FakeClaudeCode, tmp_path: Path) -> None:
    """The key is the conversation as pydantic-ai sends it back: thinking included."""
    fake.responses = [
        [ThinkingBlock("Colosseum: Rome", signature="sig"), CALL],
        [TextBlock("Rome")],
    ]
    agent = _city_agent(_model(tmp_path))
    asyncio.run(agent.run("Where?", model_settings={"thinking": True}))
    assert _ids(fake.calls[1]["transcript"]) == {1}


def test_the_store_keeps_the_last_sessions(
    fake: FakeClaudeCode, tmp_path: Path, sessions: SessionStore
) -> None:
    sessions.limit = 2
    fake.responses = [[TextBlock("a")], [TextBlock("b")], [TextBlock("c")]]
    agent = Agent(_model(tmp_path))
    for question in ("one", "two", "three"):
        asyncio.run(agent.run(question))
    assert len(sessions) == 2
    assert len(list(sessions.directory.iterdir())) == 2


def _files(sessions: SessionStore) -> int:
    count = len(list(sessions.directory.iterdir()))
    assert count == len(sessions)
    return count


def test_a_chat_keeps_its_latest_session_and_its_last_questions(
    fake: FakeClaudeCode, tmp_path: Path, sessions: SessionStore
) -> None:
    """One for each request of each chat filled the store: with 15 people half the follow-ups
    missed, and each holds the whole conversation (13 MB with a 10 MB PDF)."""
    answers = [[CALL], [TextBlock("Rome.")]]
    fake.responses = [*answers, *answers, *answers, [TextBlock("Rome!")]]
    agent = _city_agent(_model(tmp_path))
    asked: list[Any] = [[]]
    kept: list[int] = []
    for question in ("One?", "Two?", "Three?"):
        run = asyncio.run(agent.run(question, message_history=asked[-1]))
        asked.append(run.all_messages())
        kept.append(_files(sessions))
    assert kept == [1, 2, 2]
    assert all(call["resume"] for call in fake.calls[1:])
    # "Try again": the last question, from where it started
    asyncio.run(agent.run("Three?", message_history=asked[-2]))
    assert _ids(fake.calls[-1]["transcript"]) == {1, 2, 3, 4}
    # an older question isn't kept: its history is sent
    fake.responses.append([TextBlock("Rome?")])
    asyncio.run(agent.run("Two?", message_history=asked[-3]))
    assert _ids(fake.calls[-1]["transcript"]) == {None}


def test_a_failed_request_drops_nothing(
    fake: FakeClaudeCode, tmp_path: Path, sessions: SessionStore
) -> None:
    fake.responses = [[TextBlock("a")], _result("error", is_error=True), [TextBlock("b")]]
    agent = Agent(_model(tmp_path))
    history = asyncio.run(agent.run("One?")).all_messages()
    with pytest.raises(ModelAPIError):
        asyncio.run(agent.run("Two?", message_history=history))
    assert _files(sessions) == 1
    asyncio.run(agent.run("Two?", message_history=history))
    assert _ids(fake.calls[-1]["transcript"]) == {1}


def test_a_full_disk_is_a_miss(
    fake: FakeClaudeCode,
    tmp_path: Path,
    sessions: SessionStore,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The session's copy couldn't be written, and the answer failed: no model was asked."""
    write = _sessions._write_private

    def full(path: Path, text: str) -> None:
        write(path, text[:10])
        raise OSError(errno.ENOSPC, "No space left on device")

    fake.responses = [[TextBlock("a")], [TextBlock("b")], [TextBlock("c")]]
    agent = Agent(_model(tmp_path))
    history = asyncio.run(agent.run("One?")).all_messages()
    monkeypatch.setattr(_sessions, "_write_private", full)
    run = asyncio.run(agent.run("Two?", message_history=history))
    assert run.output == "b"
    second = fake.calls[1]
    assert second["resume"] is None
    assert [e["message"]["content"][0]["text"] for e in second["transcript"]] == [
        "One?",
        "a",
        "Two?",
    ]
    assert _left_in_projects(tmp_path) == []
    assert _files(sessions) == 1  # the run's own; the one that didn't fit made room


def test_a_full_store_drops_what_is_kept_for_try_again_first(
    fake: FakeClaudeCode, tmp_path: Path, sessions: SessionStore
) -> None:
    sessions.limit = 2
    fake.responses = [[TextBlock(str(n))] for n in range(4)]
    agent = Agent(_model(tmp_path))
    other = asyncio.run(agent.run("Another chat")).all_messages()
    chat = asyncio.run(agent.run("One?")).all_messages()
    asyncio.run(agent.run("Two?", message_history=chat))
    assert _files(sessions) == 2
    asyncio.run(agent.run("More", message_history=other))  # the least recently used, still there
    assert _ids(fake.calls[-1]["transcript"]) == {1}


def test_count_tokens_keeps_no_session(
    fake: FakeClaudeCode, tmp_path: Path, sessions: SessionStore
) -> None:
    """It stops the CLI at its first event: a partial session."""
    fake.responses = [
        [TextBlock("Rome.")],
        _result("success", is_error=True, text="exceeded the 1 output token maximum"),
    ]
    model = _model(tmp_path)
    run = asyncio.run(Agent(model).run("Which city?"))
    assert len(sessions) == 1
    messages = [*run.all_messages(), ModelRequest(parts=[UserPromptPart("Sure?")])]
    asyncio.run(model.count_tokens(messages, None, ModelRequestParameters()))
    counted = fake.calls[1]
    assert _ids(counted["transcript"]) == {1}  # counted as it will be sent: resumed
    assert "no-session-persistence" in counted["options"].extra_args
    assert len(sessions) == 1
    assert len(list(sessions.directory.iterdir())) == 1
    assert _left_in_projects(tmp_path) == []


def test_an_incomplete_session_is_not_kept(fake: FakeClaudeCode, tmp_path: Path) -> None:
    """The CLI is stopped right after its result: a session without the tool results isn't
    the conversation."""
    fake.incomplete = True
    asyncio.run(_city_agent(_model(tmp_path)).run("Where is the Colosseum?"))
    transcript = fake.calls[1]["transcript"]
    assert _ids(transcript) == {None}  # the history, as messages
    assert transcript[-1]["message"]["content"][0]["type"] == "tool_result"


def test_branches_from_one_history_resume_their_own_copies(
    fake: FakeClaudeCode, tmp_path: Path
) -> None:
    fake.responses = [[TextBlock("Rome.")], [TextBlock("a")], [TextBlock("b")]]
    agent = Agent(_model(tmp_path))
    run = asyncio.run(agent.run("Which city?"))

    async def branches() -> None:
        history = run.all_messages()
        await asyncio.gather(
            agent.run("Sure?", message_history=history),
            agent.run("Why?", message_history=history),
        )

    asyncio.run(branches())
    a, b = fake.calls[1:]
    assert _ids(a["transcript"]) == _ids(b["transcript"]) == {1}
    assert a["resume"] != b["resume"]
    assert a["session_file"] != b["session_file"]


def test_runs_leave_nothing_in_the_cli_projects_folder(
    fake: FakeClaudeCode, tmp_path: Path
) -> None:
    agent = _city_agent(_model(tmp_path))
    run = asyncio.run(agent.run("Where is the Colosseum?"))
    asyncio.run(agent.run("Sure?", message_history=run.all_messages()))
    assert len(fake.calls) == 3
    assert _left_in_projects(tmp_path) == []


def test_kept_sessions_are_private(
    fake: FakeClaudeCode, tmp_path: Path, sessions: SessionStore
) -> None:
    """They hold the conversation and the account email."""
    asyncio.run(_city_agent(_model(tmp_path)).run("Where is the Colosseum?"))
    assert sessions.directory.stat().st_mode & 0o777 == 0o700
    modes = {p.stat().st_mode & 0o777 for p in sessions.directory.iterdir()}
    assert (len(sessions), modes) == (1, {0o600})
    assert fake.calls[1]["mode"] == 0o600  # the copy resumed
    assert SessionStore().directory.stat().st_mode & 0o777 == 0o700


class City(BaseModel):
    city: str


def test_native_output_keeps_no_session(
    fake: FakeClaudeCode, tmp_path: Path, sessions: SessionStore
) -> None:
    """The answer is a StructuredOutput call the CLI ran, not the text pydantic-ai replays."""
    fake.responses = [[ToolUseBlock(id="s1", name=STRUCTURED_OUTPUT, input={"city": "Rome"})]]
    agent = Agent(_model(tmp_path), output_type=NativeOutput(City))
    assert asyncio.run(agent.run("Which city?")).output == City(city="Rome")
    assert "no-session-persistence" in fake.calls[0]["options"].extra_args
    assert len(sessions) == 0


def test_a_stream_left_early_is_not_kept(
    fake: FakeClaudeCode, tmp_path: Path, sessions: SessionStore
) -> None:
    """pydantic-ai keeps the response as far as it was read; the CLI's session may hold more."""
    fake.responses = [[TextBlock("one two three four")]]
    model = _model(tmp_path)

    async def run() -> None:
        msgs: list[Any] = [ModelRequest(parts=[UserPromptPart("hi")])]
        async with model.request_stream(msgs, None, ModelRequestParameters()) as stream:
            async for _ in stream:
                break

    asyncio.run(run())
    assert len(sessions) == 0
    assert list(sessions.directory.iterdir()) == []
    assert _left_in_projects(tmp_path) == []
