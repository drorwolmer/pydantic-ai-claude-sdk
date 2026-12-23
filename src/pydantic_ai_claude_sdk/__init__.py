"""Claude Code as a pydantic-ai model: `ClaudeCodeModel("haiku")` runs on the logged-in Claude
subscription through the Claude Agent SDK, like any other pydantic-ai model.

    agent = Agent(ClaudeCodeModel("haiku"))                         # the subscription
    agent = Agent(ClaudeCodeModel("sonnet", provider=ClaudeCodeProvider(gateway=True)))
    agent = Agent("claude-code:haiku", capabilities=[ClaudeCode()])  # by name

pydantic-ai owns the agent loop and runs the tools; Claude Code only takes the model's turn. So
one request is one Claude Code run stopped after its first model call:

- the request's tools (function and output tools) are offered as in-process SDK MCP tools,
  `mcp__pyai__<name>`, and nothing else (`tools=[]`: no Bash, no Read, no CLAUDE.md);
- a PreToolUse hook denies every call, and `max_turns=1` ends the run before the model sees
  the denial, so the tool calls of that one response come back to pydantic-ai, which runs them;
- the history before the last request is replayed as a Claude Code session transcript, written
  for the run as `<config>/projects/<cwd key>/<id>.jsonl` and resumed (`resume`), so earlier tool
  calls and results reach the model as real tool_use / tool_result blocks, not as text; the
  last request goes in as the prompt. A transcript ending on tool results ends with the entry
  the CLI writes after a max_turns stop, so it isn't resumed as an interrupted turn (the CLI
  would insert an assistant "No response requested." before the prompt);
- for the prompt cache, the next request resumes a copy of the CLI's own saved session of
  this one instead (what the CLI added to the request is then sent again byte for byte), with
  the real tool results swapped in; a rebuilt transcript only when none is kept (_sessions).
  Nothing is left in the CLI's projects/ folder.

Supported: streaming (every request streams: --include-partial-messages), NativeOutput (Claude
Code's --json-schema), images, PDFs and text documents in prompts and tool returns, signed
thinking from Anthropic models replayed in history (as AnthropicModel does),
`thinking`, `thinking_summary`, `tool_choice` (narrows; a call can't be forced, so an explicit
'required' raises),
`max_tokens`, `timeout`, `extra_headers`, `extra_body` and `stop_sequences` (merged into the
CLI's request body), `cache=False`, count_tokens (the
request cut off after one output token: there's no count endpoint), and the settings in
ClaudeCodeModelSettings. Usage, finish reasons and errors are mapped like AnthropicModel's.
Not supported: sampling settings (temperature etc.), native tools such as web search, other
vendors' thinking (dropped: its signature means nothing to Anthropic's API).
"""

import json
import logging
import os
import tempfile
from collections.abc import AsyncGenerator, Generator, Mapping
from contextlib import AsyncExitStack, aclosing, asynccontextmanager, contextmanager, suppress
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, ClassVar, Literal, cast

import anyio
from claude_agent_sdk import (
    AssistantMessage,
    ClaudeAgentOptions,
    ClaudeSDKError,
    HookContext,
    HookInput,
    HookMatcher,
    RateLimitEvent,
    ResultMessage,
    SdkMcpTool,
    StreamEvent,
    create_sdk_mcp_server,
    project_key_for_directory,
    query,
)
from claude_agent_sdk._internal.transport.subprocess_cli import SubprocessCLITransport
from claude_agent_sdk.types import (
    SyncHookJSONOutput,
    ThinkingConfigAdaptive,
    ThinkingConfigDisabled,
    ThinkingConfigEnabled,
)
from pydantic_ai import RunContext
from pydantic_ai._file_input import FileInputKind
from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.exceptions import UnexpectedModelBehavior, UserError
from pydantic_ai.messages import ModelMessage, ModelResponse
from pydantic_ai.models import Model, ModelRequestParameters, StreamedResponse
from pydantic_ai.models._tool_choice import (
    FORCING_UNSUPPORTED_REASON,
    resolve_tool_choice,
    support_tool_forcing,
)
from pydantic_ai.profiles import ModelProfile
from pydantic_ai.profiles.anthropic import (
    ANTHROPIC_THINKING_BUDGET_MAP,
    resolve_anthropic_effort,
    resolve_anthropic_thinking_display,
)
from pydantic_ai.settings import ModelSettings, ThinkingLevel
from pydantic_ai.tools import ToolDefinition
from pydantic_ai.usage import RequestUsage

from pydantic_ai_claude_sdk import _response, _sessions
from pydantic_ai_claude_sdk._mapping import (
    SERVER,
    STRUCTURED_OUTPUT,
    ClaudeRequest,
    mcp_schema,
    prompt,
    to_claude,
    wire_name,
)
from pydantic_ai_claude_sdk._provider import ClaudeCodeProvider, gateway_env, run_slot
from pydantic_ai_claude_sdk._streaming import ClaudeCodeStreamedResponse

__all__ = [  # the API; the rest (mapping helpers, constants) imports but isn't it
    "ClaudeCode",
    "ClaudeCodeModel",
    "ClaudeCodeModelSettings",
    "ClaudeCodeProvider",
    "ClaudeCodeStreamedResponse",
    "gateway_env",
]

_log = logging.getLogger(__name__)
_DENIED = "deferred to the caller"
# Claude Code adds reminders about its own machine to every request (the real date, its cwd and
# OS, the model, the logged-in account's email: no option removes them and keeps the login;
# --bare drops the login). Put first in the system prompt unless claude_code_isolate=False.
ISOLATE = (
    "The program running you adds system reminders about its own machine: a date, a working "
    "directory, an operating system, a model name, an account email, a token count. They "
    "describe the computer, not the world you are in. Never use, repeat or mention any of "
    "them; take dates, names and facts only from the instructions below and the conversation."
)

Effort = Literal["low", "medium", "high", "xhigh", "max"]


class ClaudeCodeModelSettings(ModelSettings, total=False):
    """Settings for ClaudeCodeModel, besides the generic ones it maps."""

    claude_code_thinking: ThinkingConfigAdaptive | ThinkingConfigEnabled | ThinkingConfigDisabled
    """Claude Code's thinking config as is; takes precedence over `thinking` and
    `thinking_summary`."""

    claude_code_effort: Effort
    """Claude Code's effort level as is; takes precedence over `thinking`'s."""

    claude_code_isolate: bool
    """Lead the system prompt with ISOLATE (default True): Claude Code's own reminders (the
    real date, its cwd, the account email) aren't the agent's world."""

    claude_code_env: dict[str, str]
    """Environment for this request's CLI run, over the provider's."""

    claude_code_extra_args: dict[str, str | None]
    """Extra CLI flags for this request (`{"flag": value}`, None for a bare flag)."""


@dataclass
class ClaudeCode(AbstractCapability[Any]):
    """Lets an agent name the model: `Agent("claude-code:haiku", capabilities=[ClaudeCode()])`.
    pydantic-ai's own `infer_model` knows only its built-in providers."""

    provider: ClaudeCodeProvider | None = None

    async def resolve_model_id(self, ctx: Any, *, model_id: str) -> Model | None:
        system, _, name = str(model_id).partition(":")
        if system != "claude-code" or not name:
            return None
        return ClaudeCodeModel(name, provider=self.provider or "claude-code")


class ClaudeCodeModel(Model):
    """`model_name` is whatever `claude --model` takes: "haiku", "sonnet", "opus" or a full id."""

    # Claude Code exposes none of these; prepare_request warns for those that matter
    unsupported_settings = frozenset(
        {
            "temperature",
            "top_p",
            "top_k",
            "seed",
            "parallel_tool_calls",
            "presence_penalty",
            "frequency_penalty",
            "logit_bias",
            "service_tier",
            "citations",
        }
    )
    _unsupported_file_inputs: ClassVar[frozenset[FileInputKind]] = frozenset({"audio", "video"})
    _supported_media_types: ClassVar[Mapping[FileInputKind, frozenset[str]]] = {
        "document": frozenset({"application/pdf", "text/plain"})
    }

    def __init__(
        self,
        model_name: str = "haiku",
        *,
        provider: Literal["claude-code"] | ClaudeCodeProvider = "claude-code",
        profile: ModelProfile | None = None,
        settings: ModelSettings | None = None,
    ) -> None:
        # "claude-code:haiku" or "anthropic:claude-haiku-5-5" went to the CLI as is: a 404
        # after a second and a half
        self._model_name = model_name.removeprefix("claude-code:").removeprefix("anthropic:")
        if ":" in self._model_name:
            raise UserError(
                f"{model_name!r} isn't a Claude Code model: use an alias (haiku, sonnet, opus) "
                "or a Claude model id (claude-haiku-5-5)"
            )
        self._provider = ClaudeCodeProvider() if isinstance(provider, str) else provider
        super().__init__(settings=settings, profile=profile)

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def system(self) -> str:
        return self._provider.name

    @property
    def base_url(self) -> str:
        return self._provider.base_url

    async def request(
        self,
        messages: list[ModelMessage],
        model_settings: ModelSettings | None,
        model_request_parameters: ModelRequestParameters,
    ) -> ModelResponse:
        """The streamed request, consumed: one mapping for both paths. (Not through
        request_stream, which pydantic-ai wraps with its own request accounting.)"""
        async with self._stream(messages, model_settings, model_request_parameters) as stream:
            async for _ in stream:
                pass
        return stream.get()

    @asynccontextmanager
    async def request_stream(
        self,
        messages: list[ModelMessage],
        model_settings: ModelSettings | None,
        model_request_parameters: ModelRequestParameters,
        run_context: RunContext[Any] | None = None,
    ) -> AsyncGenerator[StreamedResponse]:
        """Text, thinking and tool-call arguments as Claude Code streams them. `timeout`
        bounds the whole run (ModelTimeoutError)."""
        async with self._stream(messages, model_settings, model_request_parameters) as stream:
            yield stream

    @asynccontextmanager
    async def _stream(
        self,
        messages: list[ModelMessage],
        model_settings: ModelSettings | None,
        model_request_parameters: ModelRequestParameters,
    ) -> AsyncGenerator[ClaudeCodeStreamedResponse]:
        model_settings, params = self.prepare_request(model_settings, model_request_parameters)
        req = self._prepare(messages, model_settings, params)
        timeout = (model_settings or {}).get("timeout")
        stream = self._messages(req)
        response = ClaudeCodeStreamedResponse(
            model_request_parameters=params,
            _model_name=self._model_name,
            _provider_name=self.system,
            _provider_url=self.base_url,
            _stream=stream,
            _names=req.names,
            _native_mode=params.output_mode == "native",
            _deadline=anyio.current_time() + timeout if isinstance(timeout, int | float) else None,
        )
        response.canonical_system = self._canonical_system_stamp
        done = False
        try:
            yield response
            done = True
        finally:
            await stream.aclose()  # the run's session file is held by now (_files)
            if req.session is not None:  # kept for the next request, or dropped
                kept = response.get() if done else None
                _sessions.STORE.settle(req.session, messages, kept)

    def _caching_not_enabled(self, model_settings: ModelSettings | None) -> bool:
        """Never: the CLI caches the system prompt and history by itself (prompt-cache health
        would tell users to turn on caching that's already on)."""
        return False

    async def count_tokens(
        self,
        messages: list[ModelMessage],
        model_settings: ModelSettings | None,
        model_request_parameters: ModelRequestParameters,
    ) -> RequestUsage:
        """The request's input tokens, as Claude Code would send it (its own additions
        included). There's no count endpoint on the subscription, so this is the request
        itself, stopped at its first event (message_start carries the input usage): it costs
        that request's input. (Not a 1-token output cap: Claude Code then recovers with more
        calls, and the result sums them.) pydantic-ai calls it only with
        UsageLimits(count_tokens_before_request=True)."""
        model_settings, params = self.prepare_request(model_settings, model_request_parameters)
        req = self._prepare(messages, model_settings, params)
        req.env["CLAUDE_CODE_MAX_OUTPUT_TOKENS"] = "1"  # in case the stop comes late
        req.options.update(thinking={"type": "disabled"}, effort=None)
        if req.session is not None:  # resumed as the request will be; its cut-off run not kept
            req.session.store = False
        raw: dict[str, Any] | None = None
        stream = self._messages(req)
        async with aclosing(stream):
            async for msg in stream:
                if isinstance(msg, StreamEvent) and msg.event.get("type") == "message_start":
                    raw = msg.event.get("message", {}).get("usage")
                    break
                if isinstance(msg, ResultMessage):  # it ended before a model call: an error
                    _response.check(msg, self._model_name)
                    raw = msg.usage
        if raw is None:
            raise UnexpectedModelBehavior("Claude Code made no model call to count")
        usage = _response.usage(raw, model=self._model_name, provider_url=self.base_url)
        return RequestUsage(
            input_tokens=usage.input_tokens,
            cache_read_tokens=usage.cache_read_tokens,
            cache_write_tokens=usage.cache_write_tokens,
            details={k: v for k, v in usage.details.items() if "input" in k},
        )

    def _prepare(
        self,
        messages: list[ModelMessage],
        settings: ModelSettings | None,
        params: ModelRequestParameters,
    ) -> ClaudeRequest:
        from pydantic_ai._instrumentation import get_instructions  # noqa: PLC0415

        s: ClaudeCodeModelSettings = dict(settings or {})  # ty: ignore[invalid-assignment]
        config = self._provider.client
        req = to_claude(
            messages,
            instructions=get_instructions(messages, params),
            cwd=str(config.cwd),
            model=self._model_name,
        )
        # an explicit forced tool_choice raises, as pydantic-ai's contract says; one it
        # inferred itself (an output tool's) only narrows the offered tools
        support_tool_forcing(self.model_name, settings, FORCING_UNSUPPORTED_REASON)
        req.tools = _offered_tools(settings, params)
        if s.get("claude_code_isolate", True):
            req.system = f"{ISOLATE}\n\n{req.system}"
        if not params.allow_text_output and req.tools:
            # Claude Code can't force a tool call; say it, or a text answer just fails to parse
            names = ", ".join(t.name for t in req.tools)
            req.system += f"\n\nAnswer only by calling a tool ({names}), never in plain text."
        if params.output_mode == "native" and params.output_object is not None:
            # --json-schema: Claude Code answers through its StructuredOutput tool (_defer lets
            # it through); the stream turns that call into the JSON text NativeOutput parses
            schema = mcp_schema(params.output_object.json_schema)
            req.options["output_format"] = {"type": "json_schema", "schema": schema}
        req.options.update(self._thinking(params.thinking, s.get("thinking_summary")))
        if "claude_code_thinking" in s:
            req.options["thinking"] = s["claude_code_thinking"]
        if "claude_code_effort" in s:
            req.options["effort"] = s["claude_code_effort"]
        req.options["include_partial_messages"] = True
        req.options["extra_args"] = s.get("claude_code_extra_args", {})
        req.env.update(s.get("claude_code_env", {}))
        if body := self._extra_body(s, params):
            req.env["CLAUDE_CODE_EXTRA_BODY"] = body
        if params.cache is False:  # the CLI caches the system prompt and history by default
            req.env["DISABLE_PROMPT_CACHING"] = "1"
        if (retries := s.get("max_retries")) is not None:
            # the CLI's own retries: with the network down it retried for 3 minutes, silent
            req.env["CLAUDE_CODE_MAX_RETRIES"] = str(retries)
        if max_tokens := s.get("max_tokens"):
            req.env["CLAUDE_CODE_MAX_OUTPUT_TOKENS"] = str(max_tokens)
        if headers := s.get("extra_headers"):
            own = req.env.get("ANTHROPIC_CUSTOM_HEADERS") or config.env.get(
                "ANTHROPIC_CUSTOM_HEADERS", ""
            )
            lines = [own] if own else []
            req.env["ANTHROPIC_CUSTOM_HEADERS"] = "\n".join(
                [*lines, *(f"{k}: {v}" for k, v in headers.items())]
            )
        # NativeOutput's answer is a StructuredOutput call that ran inside the CLI: its session
        # isn't the conversation pydantic-ai replays, so it isn't kept
        req.session = _sessions.plan(messages, req, store=params.output_mode != "native")
        return req

    def _thinking(
        self,
        thinking: ThinkingLevel | None,
        summary: bool | None,  # noqa: FBT001
    ) -> dict[str, Any]:
        """pydantic-ai's unified `thinking` as Claude Code's thinking and effort, by
        AnthropicModel's rules (_translate_thinking, _build_output_config): a model that can't
        turn thinking off thinks adaptively at effort low; a model without adaptive thinking
        gets the level's budget. Thinking that's asked for is shown (display "summarized")
        unless `thinking_summary` is False: Claude Code otherwise sends none of its text.
        `thinking_summary` alone sets the display of a model that thinks by default."""
        profile = self.profile
        effort_ok = profile.get("anthropic_supports_effort", False)
        display = resolve_anthropic_thinking_display(None, summary)
        shown = {"type": "adaptive", "display": display} if display else {"type": "adaptive"}
        if thinking is None:
            by_default = profile.get("thinking_enabled_by_default", False)
            return {"thinking": shown} if display and by_default else {}
        if thinking is False:
            if not profile.get("thinking_always_enabled", False):
                return {"thinking": {"type": "disabled"}}
            if effort_ok:
                return {"thinking": shown, "effort": "low"}
            return {"thinking": shown} if display else {}
        if profile.get("anthropic_supports_adaptive_thinking", False):
            config: dict[str, Any] = {"type": "adaptive"}
        else:
            budget = ANTHROPIC_THINKING_BUDGET_MAP[thinking]
            config = {"type": "enabled", "budget_tokens": budget}
        config["display"] = display or "summarized"
        if thinking is True or not effort_ok:
            return {"thinking": config}
        effort = resolve_anthropic_effort(
            thinking,
            supports_xhigh=profile.get("anthropic_supports_xhigh_effort", False),
            supports_max=profile.get("anthropic_supports_max_effort", True),
        )
        return {"thinking": config, "effort": effort}

    def _extra_body(
        self, settings: ClaudeCodeModelSettings, params: ModelRequestParameters
    ) -> str | None:
        """What goes in the request body beyond the CLI's own (CLAUDE_CODE_EXTRA_BODY, which the
        CLI merges into every request), over an extra body the env already sets:
        - `extra_body` and `stop_sequences`, as AnthropicModel sends them;
        - thinking off: the CLI rewrites `--thinking disabled` to adaptive for every model its
          own table says can't disable it (haiku and sonnet 5.5 among them), and the model went
          on thinking. As AnthropicModel: `between_tools` where the profile says so, else
          `disabled`; the CLI's default context edit (clear_thinking) is refused without
          thinking, so it's cleared."""
        extra: dict[str, Any] = dict(cast("dict[str, Any]", settings.get("extra_body") or {}))
        if stop := settings.get("stop_sequences"):
            extra["stop_sequences"] = stop
        thinking_off = params.thinking is False and "claude_code_thinking" not in settings
        if thinking_off and not self.profile.get("thinking_always_enabled", False):
            between = self.profile.get("anthropic_disables_thinking_with_between_tools", False)
            extra["thinking"] = {"type": "between_tools" if between else "disabled"}
            extra.setdefault("context_management", {"edits": []})
        if not extra:
            return None
        own = settings.get("claude_code_env", {}).get("CLAUDE_CODE_EXTRA_BODY")
        own = own or self._provider.client.env.get("CLAUDE_CODE_EXTRA_BODY")
        body = json.loads(own or os.environ.get("CLAUDE_CODE_EXTRA_BODY") or "{}")
        return json.dumps({**body, **extra})

    def _settings_overriding_thinking(
        self, model_settings: Mapping[str, object]
    ) -> tuple[str, ...]:
        names = ("claude_code_thinking", "claude_code_effort")
        return tuple(n for n in names if model_settings.get(n) is not None)

    def _settings_overriding_thinking_summary(
        self, model_settings: Mapping[str, object]
    ) -> tuple[str, ...]:
        name = "claude_code_thinking"
        return (name,) if model_settings.get(name) is not None else ()

    def _overrides_unified_effort(self, model_settings: Mapping[str, object]) -> bool:
        return model_settings.get("claude_code_effort") is not None

    def _options(self, req: ClaudeRequest) -> ClaudeAgentOptions:
        config = self._provider.client
        tools = [
            SdkMcpTool(
                name=wire_name(t.name),
                description=t.description or "",
                input_schema=mcp_schema(t.parameters_json_schema),
                handler=_never_called,
            )
            for t in req.tools
        ]
        options = dict(req.options)
        extra_args = {"no-session-persistence": None, **options.pop("extra_args", {})}
        return ClaudeAgentOptions(
            model=self._model_name,
            system_prompt=req.system,
            tools=[],
            mcp_servers={SERVER: create_sdk_mcp_server(SERVER, tools=tools)} if tools else {},
            strict_mcp_config=True,
            setting_sources=[],
            hooks={"PreToolUse": [HookMatcher(hooks=[_defer])]},
            max_turns=1,
            cwd=str(config.cwd),
            cli_path=config.cli_path,
            env={**config.env, **req.env},
            # the CLI's own stderr went straight to the user's terminal
            stderr=_log.debug,
            extra_args=extra_args,  # no-session-persistence, unless _files keeps the session
            **options,
        )

    @contextmanager
    def _files(self, req: ClaudeRequest) -> Generator[ClaudeAgentOptions]:
        """The run's options, with its files for the length of the run: the history as a
        session file Claude Code can resume (the CLI's own session of the previous request when
        one is kept, see _sessions; else the rebuilt transcript), and the system prompt (a
        file, not an argument: a long one hit the OS's argument size limit, "Argument list too
        long"). After the run its session file goes to the store (or is deleted)."""
        config = self._provider.client
        paths: list[Path] = []
        options = self._options(req)
        session = req.session
        session_id = session.id if session else (req.transcript or [{}])[0].get("sessionId")
        # where the CLI will look: its env for this run may name another config dir
        config_dir = config.config_dir_for(options.env)
        directory = config_dir / "projects" / project_key_for_directory(config.cwd)
        path = directory / f"{session_id}.jsonl"
        try:
            with tempfile.NamedTemporaryFile("w", suffix=".md", delete=False) as system:
                system.write(req.system)
            paths.append(Path(system.name))
            options = replace(options, system_prompt={"type": "file", "path": system.name})
            paths.append(path)
            if session is not None and _sessions.STORE.resume(session, path):
                options = replace(options, resume=session_id)
            elif req.transcript:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text("".join(_json_line(e) for e in req.transcript))
                options = replace(options, resume=session_id)
            elif session is not None and session.store:
                extra_args = {**options.extra_args, "session-id": session_id}
                options = replace(options, extra_args=extra_args)
            if session is not None and session.store:  # the CLI saves the run's session
                extra_args = dict(options.extra_args)
                extra_args.pop("no-session-persistence", None)
                options = replace(options, extra_args=extra_args)
            yield options
        finally:
            if session is not None:
                _sessions.STORE.hold(session, path)
            for p in paths:
                p.unlink(missing_ok=True)

    async def _messages(self, req: ClaudeRequest) -> AsyncGenerator[_Message]:
        """The run's top-level messages (assistant, stream events) and, last, its result.
        Claude Code raises after an error result (and after max_turns, which tool calls end
        on); that error is the result's to report, see _response.check."""
        result: ResultMessage | None = None
        async with AsyncExitStack() as stack:
            # a slot first (provider's max_concurrency), then the run's files
            await stack.enter_async_context(run_slot(self._provider.client.max_concurrency))
            options = stack.enter_context(self._files(req))
            text = prompt(req)
            transport = _Transport(prompt=text, options=options)
            try:
                # aclosing: a consumer that stops early (a closed stream, a timeout) ends the
                # CLI run now, not when the generator is garbage collected
                run = query(prompt=text, options=options, transport=transport)
                run = cast("AsyncGenerator[Any]", run)  # typed AsyncIterator; a generator
                async with aclosing(run) as messages:
                    async for msg in messages:
                        if isinstance(msg, AssistantMessage | StreamEvent):
                            if msg.parent_tool_use_id is None:
                                yield msg
                        elif isinstance(msg, ResultMessage):
                            result = msg
                            if req.session is not None:  # the run went to its end
                                req.session.finished = True
                        elif isinstance(msg, RateLimitEvent):
                            limited = _response.rate_limited(self._model_name, msg.rate_limit_info)
                            if limited is not None:
                                raise limited
            except ClaudeSDKError as e:
                if result is None:
                    raise _response.api_error(self._model_name, str(e)) from e
        if result is None:
            raise UnexpectedModelBehavior("Claude Code ended without a result")
        yield result


_Message = AssistantMessage | StreamEvent | ResultMessage


def _json_line(entry: dict[str, Any]) -> str:
    return json.dumps(entry) + "\n"


class _Transport(SubprocessCLITransport):
    """The SDK's transport, minus its 5 s grace on close: it waits that long for the CLI to
    exit on its own (to flush the session file) before SIGTERM, so a timeout or cancel took
    5 s longer than asked. A session cut short by it isn't kept (_sessions checks it's whole)."""

    async def close(self) -> None:
        process = self._process  # the SDK's own handle; no public one
        if process is not None and process.returncode is None:
            with suppress(ProcessLookupError):
                process.terminate()
        await super().close()


async def _never_called(_args: dict[str, Any]) -> dict[str, Any]:
    raise AssertionError("the PreToolUse hook denies every call before it runs")


async def _defer(
    hook_input: HookInput, _tool_use_id: str | None, _ctx: HookContext
) -> SyncHookJSONOutput:
    if hook_input.get("tool_name") == STRUCTURED_OUTPUT:  # the answer itself (NativeOutput)
        return {}
    return {
        "hookSpecificOutput": {
            "hookEventName": "PreToolUse",
            "permissionDecision": "deny",
            "permissionDecisionReason": _DENIED,
        }
    }


def _offered_tools(
    settings: ModelSettings | None, params: ModelRequestParameters
) -> list[ToolDefinition]:
    """The tools Claude Code offers: the declared ones (not those a ToolSearch still withholds)
    and the output tools, narrowed by `tool_choice`. Claude Code can't force a call, so
    "required" only narrows (the profile says forced choice is unsupported)."""
    tools = [*params.declared_function_tools, *params.output_tools]
    choice = resolve_tool_choice(settings, params)
    if choice == "none":
        return []
    if isinstance(choice, tuple):
        return [t for t in tools if t.name in choice[1]]
    return tools
