"""What the real Claude Code CLI (bundled with claude-agent-sdk) sends to the API: recorded by a
stand-in on 127.0.0.1, with no model and no login. The other tests fake the CLI, so a new CLI that
changes its requests fails only here: run these before widening the claude-agent-sdk pin."""

import asyncio
import json
from collections.abc import Generator
from dataclasses import replace
from pathlib import Path
from typing import Any

import claude_agent_sdk
import pytest
from pydantic_ai import Agent, RunContext, Tool
from pydantic_ai.capabilities import Hooks, ToolSearch
from pydantic_ai.messages import (
    InstructionPart,
    ModelMessage,
    ModelRequest,
    ModelRequestPart,
    ModelResponse,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.models import ModelRequestContext, ModelRequestParameters
from pydantic_ai.tools import ToolDefinition
from pydantic_ai.toolsets import FunctionToolset

from pydantic_ai_claude_sdk import BOUNDARY, ClaudeCodeModel, _references
from pydantic_ai_claude_sdk._mapping import PREFIX
from pydantic_ai_claude_sdk._sessions import SessionStore
from recorder import Block, Recorder, call, recording, refuse, say, think
from test_claude_code import fresh_sessions  # noqa: F401 - autouse: each test its own store

LOAD = "Load"  # an app's own tool that loads others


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


# --- tools loaded in the middle of a conversation (_references)


@pytest.fixture(autouse=True)
def _supported(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_references, "UNSUPPORTED", set())


def _params(*names: str) -> ModelRequestParameters:
    """An app that sends a tool once the model has loaded it with `Load`."""
    tools = [ToolDefinition(name=n, description=f"About {n}.") for n in sorted([*names, LOAD])]
    return ModelRequestParameters(function_tools=tools, may_add_deferred_tools=True)


def _definitions(*names: str) -> str:
    said = [json.dumps({"description": f"About {n}.", "name": n, "parameters": {}}) for n in names]
    return "\n".join(["<functions>", *(f"<function>{d}</function>" for d in said), "</functions>"])


def _returned(chat: Chat, content: str) -> ToolReturnPart:
    response = chat.messages[-1]
    assert isinstance(response, ModelResponse)
    (made,) = response.tool_calls
    return ToolReturnPart(made.tool_name, content, tool_call_id=made.tool_call_id)


def _offered(body: dict[str, Any]) -> tuple[list[str], list[str]]:
    """The tools in the prompt, and the deferred ones but the placeholder."""
    tools = [(t["name"].removeprefix(PREFIX), t.get("defer_loading", False)) for t in body["tools"]]
    late = [n for n, deferred in tools if deferred and n != _references.PLACEHOLDER["name"]]
    return [n for n, deferred in tools if not deferred], late


def _results(body: dict[str, Any]) -> list[Any]:
    blocks: list[Block] = [b for m in body["messages"] for b in m["content"] if type(b) is dict]
    return [b["content"] for b in blocks if b["type"] == "tool_result"]


def _reference(name: str) -> list[Block]:
    return [{"type": "tool_reference", "tool_name": PREFIX + name}]


def _load(api: Recorder, chat: Chat) -> None:
    """The model loads `stock`, calls it, and answers: three requests."""
    api.answers = [[call(PREFIX + LOAD)], [call(PREFIX + "stock")], [say("12")]]
    chat.ask("How many?", params=_params())
    chat.ask(_returned(chat, _definitions("stock")), params=_params("stock"))
    chat.ask(_returned(chat, "12 units"), params=_params("stock"))


def test_loaded_tools_leave_the_prompt_as_it_was(api: Recorder, tmp_path: Path) -> None:
    chat = Chat(api.model(tmp_path))
    _load(api, chat)
    api.answers = [[call(PREFIX + LOAD)], [say("5")]]
    chat.ask("And the balance?", params=_params("stock"))
    chat.ask(_returned(chat, _definitions("balance")), params=_params("balance", "stock"))
    bodies = api.bodies
    assert all(map(_continues, bodies[:-1], bodies[1:], strict=True))
    assert [_offered(b) for b in bodies] == [
        ([LOAD], []),
        ([LOAD], ["stock"]),
        ([LOAD], ["stock"]),
        ([LOAD], ["stock"]),
        ([LOAD], ["balance", "stock"]),
    ]
    assert all(_references.PLACEHOLDER in b["tools"] for b in bodies)
    assert _results(bodies[-1]) == [_reference("stock"), "12 units", _reference("balance")]
    # without the beta the API doesn't take them; the CLI's own ToolSearch isn't sent
    assert all("advanced-tool-use" in beta for beta in api.betas)


def test_a_history_sent_as_messages_keeps_its_references(
    api: Recorder, tmp_path: Path, sessions: SessionStore
) -> None:
    chat = Chat(api.model(tmp_path))
    _load(api, chat)
    sessions._sessions.clear()  # another process
    chat.ask("Sure?", params=_params("stock"))
    assert _offered(api.bodies[-1]) == ([LOAD], ["stock"])
    assert _results(api.bodies[-1]) == [_reference("stock"), "12 units"]


@pytest.mark.parametrize("lost", [False, True])
def test_a_tool_that_is_gone_is_not_referred_to(
    api: Recorder,
    tmp_path: Path,
    sessions: SessionStore,
    lost: bool,
) -> None:
    """Its server is down: the API refuses a request that refers to a tool it doesn't have."""
    chat = Chat(api.model(tmp_path))
    _load(api, chat)
    if lost:
        sessions._sessions.clear()
    chat.ask("Sure?", params=_params())
    chat.ask("And now?", params=_params("stock"))
    gone, back = api.bodies[-2:]
    assert _offered(gone) == ([LOAD], [])
    assert "tool_reference" not in json.dumps(gone["messages"])
    assert _offered(back) == ([LOAD], ["stock"])


def test_without_tools_there_is_nothing_to_refer_to(api: Recorder, tmp_path: Path) -> None:
    chat = Chat(api.model(tmp_path))
    _load(api, chat)
    chat.ask("Sum it up.", params=ModelRequestParameters())
    assert "tool_reference" not in json.dumps(api.bodies[-1])


def test_a_cli_without_tool_search_gets_every_tool_up_front(api: Recorder, tmp_path: Path) -> None:
    """It takes the references out, so the model would never see the tools."""
    chat = Chat(api.model(tmp_path, env={"CLAUDE_CODE_DISABLE_EXPERIMENTAL_BETAS": "1"}))
    Chat(chat.model).ask("Hi", params=_params())  # finds out; its first run is given up
    assert len(_references.UNSUPPORTED) == 1
    api.bodies.clear()
    _load(api, chat)
    assert [t.get("defer_loading") for b in api.bodies for t in b["tools"]] == [None] * 5
    assert [_offered(b)[0] for b in api.bodies] == [[LOAD], [LOAD, "stock"], [LOAD, "stock"]]
    assert _results(api.bodies[-1]) == [_definitions("stock"), "12 units"]


def test_a_return_that_says_more_stays_as_it_is(api: Recorder, tmp_path: Path) -> None:
    api.answers = [[call(PREFIX + LOAD)], [say("ok")]]
    chat = Chat(api.model(tmp_path))
    chat.ask("How many?", params=_params())
    said = _definitions("stock") + "\nNo tool named: price"
    chat.ask(_returned(chat, said), params=_params("stock"))
    assert _results(api.bodies[-1]) == [said]
    assert _offered(api.bodies[-1]) == ([LOAD, "stock"], [])


def test_nothing_changes_for_an_agent_that_loads_no_tool(api: Recorder, tmp_path: Path) -> None:
    params = ModelRequestParameters(function_tools=[ToolDefinition(name="stock")])
    Chat(api.model(tmp_path)).ask("Hi", params=params)
    (tool,) = api.bodies[0]["tools"]
    assert tool["name"] == PREFIX + "stock"
    assert "defer_loading" not in tool


def test_pydantic_ais_tool_search_loads_by_reference(api: Recorder, tmp_path: Path) -> None:
    agent = Agent(api.model(tmp_path), capabilities=[ToolSearch()])

    @agent.tool_plain(defer_loading=True)
    def stock() -> str:
        """Units on the shelf."""
        return "12 units"

    search = call(PREFIX + "search_tools", queries=["units on the shelf"])
    api.answers = [[search], [call(PREFIX + "stock")], [say("12")]]
    assert asyncio.run(agent.run("How many?")).output == "12"
    assert [_offered(b)[1] for b in api.bodies] == [[], ["stock"], ["stock"]]
    assert _results(api.bodies[-1]) == [_reference("stock"), "12 units"]
    assert all(map(_continues, api.bodies[:-1], api.bodies[1:], strict=True))


def test_an_agent_whose_tools_and_date_change_keeps_its_cache(
    api: Recorder, tmp_path: Path
) -> None:
    """pydantic-ai says both in the conversation, as `<system>` text. The first such text added an
    explanation to the system prompt, and a loaded tool needs none at all."""
    loaded: set[str] = set()
    tools = FunctionToolset()

    @tools.tool_plain
    def stock() -> str:
        """Units on the shelf."""
        return "12 units"

    def load() -> str:
        """Loads a tool."""
        loaded.add("stock")
        return _definitions("stock")

    def later(_ctx: RunContext[Any], request: ModelRequestContext) -> ModelRequestContext:
        params = replace(request.model_request_parameters, may_add_deferred_tools=True)
        return replace(request, model_request_parameters=params)

    api.answers = [[call(PREFIX + "load")], [call(PREFIX + "stock")], [say("12")], [say("Yes")]]
    history: list[ModelMessage] = []
    for day in ("Monday", "Tuesday"):
        today = InstructionPart(f"Today is {day}.", name="today", dynamic=True, on_change="append")
        agent = Agent(
            api.model(tmp_path),
            instructions=[InstructionPart("The rules."), today],
            toolsets=[tools.filtered(lambda _ctx, tool: tool.name in loaded)],
            tools=[Tool(load, takes_ctx=False)],
            capabilities=[Hooks(before_model_request=later)],
        )
        history = asyncio.run(agent.run("How many?", message_history=history)).all_messages()
    assert all(map(_continues, api.bodies[:-1], api.bodies[1:], strict=True))
    assert [_offered(b)[1] for b in api.bodies] == [[], ["stock"], ["stock"], ["stock"]]
    said = json.dumps(api.bodies[-1]["messages"])
    assert "Today is Tuesday." in said
    assert "now available" not in said


# --- what conversations share


def _told(api: Recorder, tmp_path: Path, shared: str, **kw: Any) -> list[list[Block]]:
    """Two people's system prompts."""
    model = api.model(tmp_path, **kw)
    for person in ("Ana", "Eli"):
        parts = [InstructionPart(shared), InstructionPart(f"For {person}.", dynamic=True)]
        Chat(model).ask("Hi", params=ModelRequestParameters(instruction_parts=parts))
    return [body["system"] for body in api.bodies]


def test_static_instructions_are_cached_apart(api: Recorder, tmp_path: Path) -> None:
    ana, eli = _told(api, tmp_path, "The rules.")
    assert ana[:-1] == eli[:-1]
    assert "The rules." in ana[-2]["text"]
    assert "cache_control" in ana[-2]
    assert [s[-1]["text"].strip() for s in (ana, eli)] == ["For Ana.", "For Eli."]
    assert BOUNDARY not in json.dumps([ana, eli])


def test_an_unknown_cli_is_not_sent_the_boundary(api: Recorder, tmp_path: Path) -> None:
    """One older than 2.1.275 would show the model the line."""
    bundled = Path(claude_agent_sdk.__file__).parent / "_bundled" / "claude"
    path = tmp_path / "claude"
    path.symlink_to(bundled)
    ana, _ = _told(api, tmp_path, "The rules.", cli_path=str(path))
    assert ana[-1]["text"].endswith("The rules.\n\nFor Ana.")


def test_instructions_with_a_boundary_of_their_own_keep_it(api: Recorder, tmp_path: Path) -> None:
    ana, eli = _told(api, tmp_path, f"The rules.\n{BOUNDARY}\nToday's.")
    assert ana[:-1] == eli[:-1]
    assert ana[-1]["text"].strip() == "Today's.\n\nFor Ana."
