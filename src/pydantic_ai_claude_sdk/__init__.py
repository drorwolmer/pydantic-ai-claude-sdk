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
- the history goes in as messages over the SDK, each only recorded but the last, so earlier
  tool calls and results reach the model as real tool_use / tool_result blocks, not as text;
- for the prompt cache, the next request resumes a copy of the CLI's own saved session of
  this one instead (what the CLI added to the request is then sent again byte for byte), with
  the real tool results swapped in (_sessions). Nothing is left in the CLI's projects/ folder;
- also for the cache, a tool the conversation loaded goes by reference, not at the front of the
  prompt (_references), and static instructions are cached apart from dynamic ones (BOUNDARY).

Supported: streaming (every request streams: --include-partial-messages), NativeOutput (Claude
Code's --json-schema), images, PDFs and text documents in prompts and tool returns, signed
thinking from Anthropic models replayed in history (as AnthropicModel does),
`thinking`, `thinking_summary`, `tool_choice` (narrows; a call can't be forced, so an explicit
'required' raises),
`parallel_tool_calls`, web search (Anthropic's server tool, with citations),
`max_tokens`, `timeout`, `extra_headers`, `extra_body` and `stop_sequences` (merged into the
CLI's request body), `cache` (off, "5m" or "1h"), count_tokens (the
request cut off after one output token: there's no count endpoint), and the settings in
ClaudeCodeModelSettings. Usage, finish reasons and errors are mapped like AnthropicModel's.
Not supported: sampling settings (current models refuse them), other native tools, other
vendors' thinking (dropped: its signature means nothing to Anthropic's API).
"""

import json
import logging
import os
import tempfile
import warnings
from collections.abc import AsyncGenerator, Callable, Generator, Mapping
from contextlib import AsyncExitStack, aclosing, asynccontextmanager, contextmanager, suppress
from dataclasses import dataclass, replace
from functools import partial
from itertools import takewhile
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
    SystemMessage,
    create_sdk_mcp_server,
    project_key_for_directory,
    query,
)
from claude_agent_sdk._internal.transport.subprocess_cli import SubprocessCLITransport
from claude_agent_sdk.types import (
    SyncHookJSONOutput,
    SystemPromptCustom,
    ThinkingConfigAdaptive,
    ThinkingConfigDisabled,
    ThinkingConfigEnabled,
)
from pydantic_ai import RunContext
from pydantic_ai._file_input import FileInputKind
from pydantic_ai._framing import noting_transport_tags
from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.exceptions import (
    UnexpectedModelBehavior,
    UnsupportedSettingWarning,
    UserError,
)
from pydantic_ai.messages import InstructionPart, ModelMessage, ModelResponse
from pydantic_ai.models import (
    Model,
    ModelRequestParameters,
    StreamedResponse,
    _instruction_parts_of,  # pyright: ignore[reportPrivateUsage]
    check_allow_model_requests,
)
from pydantic_ai.models._anthropic_sampling import drop_conflicting_sampling_settings
from pydantic_ai.models._tool_choice import (
    FORCING_UNSUPPORTED_REASON,
    resolve_tool_choice,
    support_tool_forcing,
)
from pydantic_ai.native_tools import AbstractNativeTool, WebSearchTool
from pydantic_ai.profiles import ModelProfile
from pydantic_ai.profiles.anthropic import (
    ANTHROPIC_THINKING_BUDGET_MAP,
    resolve_anthropic_effort,
    resolve_anthropic_thinking_display,
)
from pydantic_ai.settings import CacheSetting, ModelSettings, ThinkingLevel
from pydantic_ai.tools import ToolDefinition
from pydantic_ai.usage import RequestUsage

from pydantic_ai_claude_sdk import _references, _response, _sessions
from pydantic_ai_claude_sdk._mapping import (
    PREFIX,
    SERVER,
    STRUCTURED_OUTPUT,
    ClaudeRequest,
    Input,
    mcp_schema,
    to_claude,
    wire_name,
)
from pydantic_ai_claude_sdk._provider import ClaudeCodeProvider, gateway_env, run_slot
from pydantic_ai_claude_sdk._streaming import ClaudeCodeStreamedResponse, Clock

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

# A line that splits the system prompt in two, each part cached on its own ("Cache the static part
# of a custom prompt" in the Agent SDK's docs; from 2.1.275). The CLI takes the line out.
BOUNDARY = "__SYSTEM_PROMPT_DYNAMIC_BOUNDARY__"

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
            "seed",
            "presence_penalty",
            "frequency_penalty",
            "logit_bias",
            "service_tier",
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

    @classmethod
    def supported_native_tools(cls) -> frozenset[type[AbstractNativeTool]]:
        """Web search, Anthropic's own: the API runs it inside the one model call."""
        return frozenset({WebSearchTool})

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def system(self) -> str:
        return self._provider.name

    @property
    def base_url(self) -> str:
        return self._provider.base_url

    def prepare_messages(
        self,
        messages: list[ModelMessage],
        model_request_parameters: ModelRequestParameters | None = None,
    ) -> list[ModelMessage]:
        """A `<system-reminder>` that a user, a tool or a file wrote gets pydantic-ai's note
        saying who wrote it: the CLI adds its own, which the model takes as the client's. A tool
        loaded by reference needs no announcement (_references)."""
        if self._takes_references:
            messages = _references.without_news(messages)
        with noting_transport_tags(("system-reminder",)):
            return super().prepare_messages(messages, model_request_parameters)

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
        check_allow_model_requests()
        model_settings, params = self.prepare_request(model_settings, model_request_parameters)
        prepare = partial(self._prepare, messages, model_settings, params)
        req = prepare()
        timeout = (model_settings or {}).get("timeout")
        clock = Clock(timeout if isinstance(timeout, int | float) else None)
        stream = self._messages(req, prepare, clock)
        response = ClaudeCodeStreamedResponse(
            model_request_parameters=params,
            _model_name=self._model_name,
            _provider_name=self.system,
            _provider_url=self.base_url,
            _stream=stream,
            _names=req.names,
            _native_mode=params.output_mode == "native",
            _clock=clock,
        )
        response.canonical_system = self._canonical_system_stamp
        done = False
        try:
            yield response
            done = True
        finally:
            try:  # an anyio scope that was cancelled raises here
                await stream.aclose()
            finally:  # the run's session file is held by now (_files)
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
        check_allow_model_requests()
        model_settings, params = self.prepare_request(model_settings, model_request_parameters)

        def prepare() -> ClaudeRequest:
            req = self._prepare(messages, model_settings, params)
            req.env["CLAUDE_CODE_MAX_OUTPUT_TOKENS"] = "1"  # in case the stop comes late
            req.options.update(thinking={"type": "disabled"}, effort=None)
            if req.session is not None:  # resumed as the request will be; its cut-off run not kept
                req.session.store = False
            return req

        raw: dict[str, Any] | None = None
        stream = self._messages(prepare(), prepare)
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
        s: ClaudeCodeModelSettings = dict(settings or {})  # ty: ignore[invalid-assignment]
        config = self._provider.client
        req = self._request(messages, params)
        # an explicit forced tool_choice raises, as pydantic-ai's contract says; one it
        # inferred itself (an output tool's) only narrows the offered tools
        support_tool_forcing(self.model_name, settings, FORCING_UNSUPPORTED_REASON)
        req.tools = _offered_tools(settings, params)
        # NativeOutput's answer is a StructuredOutput call that ran inside the CLI: its session
        # isn't the conversation pydantic-ai replays, so it isn't kept
        req.session = _sessions.plan(messages, store=params.output_mode != "native")
        req.session.loaded = _sessions.STORE.loaded(req.session) or {}
        if self._loads_by_reference(s):
            _references.refer(req, messages, params)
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
            # the CLI only asks for the call on a second turn, which max_turns=1 never reaches:
            # after a web search 5 answers in 6 came as text, and the run failed
            req.system += (
                f"\n\nGive your final answer only by calling the {STRUCTURED_OUTPUT} tool, "
                "never in plain text."
            )
        req.options.update(self._thinking(params.thinking, s.get("thinking_summary")))
        if "claude_code_thinking" in s:
            req.options["thinking"] = s["claude_code_thinking"]
        if "claude_code_effort" in s:
            req.options["effort"] = s["claude_code_effort"]
        req.options["include_partial_messages"] = True
        req.options["extra_args"] = s.get("claude_code_extra_args", {})
        req.env.update(s.get("claude_code_env", {}))
        if body := self._extra_body(s, params, req):
            req.env["CLAUDE_CODE_EXTRA_BODY"] = body
        if params.cache is False:  # the CLI caches the system prompt and history by default
            req.env["DISABLE_PROMPT_CACHING"] = "1"
        elif retention := _retention(params.cache):  # else the provider's default
            req.env["CLAUDE_CODE_PROMPT_CACHE_TTL"] = retention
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
        return req

    def _request(
        self, messages: list[ModelMessage], params: ModelRequestParameters
    ) -> ClaudeRequest:
        """The messages and the system prompt: what every conversation of the agent shares (its
        literal instructions, which pydantic-ai puts first), then the rest (the person, the
        date), apart when the CLI can."""
        parts = _instruction_parts_of(messages, params) or []
        shared = list(takewhile(lambda part: not part.dynamic, parts))
        own = InstructionPart.join(parts[len(shared) :])
        req = to_claude(messages, instructions=InstructionPart.join(shared), model=self._model_name)
        if own:
            apart = req.system and self._provider.client.bundled and BOUNDARY not in req.system
            req.system = "\n\n".join(p for p in (req.system, BOUNDARY if apart else "", own) if p)
        return req

    def _loads_by_reference(self, settings: ClaudeCodeModelSettings) -> bool:
        """Unless the caller sets the request's `tools` itself."""
        body = cast("dict[str, Any]", settings.get("extra_body") or {})
        return self._takes_references and "tools" not in body

    @property
    def _takes_references(self) -> bool:
        """The model takes tools by reference (those AnthropicModel sends them to), and the CLI
        hasn't said it can't."""
        by_reference = self.profile.get("tool_addition_mode") == "by_reference"
        return by_reference and self._cli not in _references.UNSUPPORTED

    @property
    def _cli(self) -> tuple[str | None, str]:
        return self._provider.client.cli_path, self._model_name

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
        self, settings: ClaudeCodeModelSettings, params: ModelRequestParameters, req: ClaudeRequest
    ) -> str | None:
        """What goes in the request body beyond the CLI's own (CLAUDE_CODE_EXTRA_BODY, which the
        CLI merges into every request), over an extra body the env already sets:
        - `extra_body` and `stop_sequences`, as AnthropicModel sends them;
        - thinking off: the CLI rewrites `--thinking disabled` to adaptive for every model its
          own table says can't disable it (haiku and sonnet 5.5 among them), and the model went
          on thinking. As AnthropicModel: `between_tools` where the profile says so, else
          `disabled`; the CLI's default context edit (clear_thinking) is refused without
          thinking, so it's cleared;
        - `parallel_tool_calls=False`, as the API's tool_choice;
        - web search: the API's own server tool. The body's `tools` replace the CLI's, so its
          tools are listed with it;
        - tools loaded by reference (_references), marked so;
        - temperature, top_p and top_k, for the older models that still take them.
        A field of the caller's own `extra_body` wins."""
        extra: dict[str, Any] = {}
        search = [t for t in params.native_tools if isinstance(t, WebSearchTool)]
        if resolve_tool_choice(settings, params) == "none":
            search = []
        if search or req.by_reference:
            tools = [*_api_tools(req), *(_api_search(t) for t in search)]
            extra["tools"] = _references.defer(tools, req.deferred) if req.by_reference else tools
        if settings.get("parallel_tool_calls") is False and (req.tools or search):
            extra["tool_choice"] = {"type": "auto", "disable_parallel_tool_use": True}
        sampling = self._sampling(settings, params)
        extra |= sampling
        if stop := settings.get("stop_sequences"):
            extra["stop_sequences"] = stop
        # (the CLI thinks unless told not to, and with thinking no sampling setting is taken)
        off = params.thinking is False or (params.thinking is None and bool(sampling))
        thinking_off = off and "claude_code_thinking" not in settings
        if thinking_off and not self.profile.get("thinking_always_enabled", False):
            between = self.profile.get("anthropic_disables_thinking_with_between_tools", False)
            extra["thinking"] = {"type": "between_tools" if between else "disabled"}
            extra["context_management"] = {"edits": []}
        extra |= cast("dict[str, Any]", settings.get("extra_body") or {})
        if not extra:
            return None
        own = settings.get("claude_code_env", {}).get("CLAUDE_CODE_EXTRA_BODY")
        own = own or self._provider.client.env.get("CLAUDE_CODE_EXTRA_BODY")
        body = json.loads(own or os.environ.get("CLAUDE_CODE_EXTRA_BODY") or "{}")
        return json.dumps({**body, **extra})

    def _sampling(
        self, settings: ClaudeCodeModelSettings, params: ModelRequestParameters
    ) -> dict[str, Any]:
        """The sampling settings the model takes. Claude's current models refuse them all (a
        400): dropped with a warning, as AnthropicModel does."""
        names = ("temperature", "top_p", "top_k")
        given = {n: settings[n] for n in names if settings.get(n) is not None}
        if given and self.profile.get("anthropic_disallows_sampling_settings", False):
            warnings.warn(
                f"{', '.join(given)}: {self._model_name!r} doesn't take sampling settings, so "
                "they are ignored",
                UnsupportedSettingWarning,
                stacklevel=2,
            )
            return {}
        thinking = bool(params.thinking) or "claude_code_thinking" in settings
        kept = drop_conflicting_sampling_settings(
            cast("ModelSettings", given), self.profile, thinking=thinking
        )
        return dict(kept)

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
            for t in [*req.tools, *req.gone]
        ]
        options = dict(req.options)
        extra_args = {"no-session-persistence": None, **options.pop("extra_args", {})}
        return ClaudeAgentOptions(
            model=self._model_name,
            system_prompt=req.system,
            tools=[_references.BUILTIN] if req.by_reference else [],
            mcp_servers={SERVER: create_sdk_mcp_server(SERVER, tools=tools)} if tools else {},
            strict_mcp_config=True,
            # prompts as written: the CLI otherwise expands `@/a/path` in one into that file's
            # contents (any user of an app could read its files) and runs its slash commands
            verbatim_prompts=True,
            setting_sources=[],
            hooks={"PreToolUse": [HookMatcher(hooks=[_defer])]},
            max_turns=1,
            cwd=str(config.cwd),
            cli_path=config.cli_path,
            env={**config.env, **req.env, **config.config_env({**config.env, **req.env})},
            # the CLI's own stderr went straight to the user's terminal
            stderr=_log.debug,
            extra_args=extra_args,  # no-session-persistence, unless _files keeps the session
            **options,
        )

    @contextmanager
    def _files(self, req: ClaudeRequest) -> Generator[ClaudeAgentOptions]:
        """The run's options, with its files for the length of the run: the CLI's own session of
        the previous request to resume, when one is kept (_sessions), and the system prompt (a
        file, not an argument: a long one hit the OS's argument size limit, "Argument list too
        long"). After the run its session file goes to the store (or is deleted)."""
        config = self._provider.client
        paths: list[Path] = []
        options = self._options(req)
        session = req.session
        session_id = session.id if session else None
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

    async def _messages(
        self,
        req: ClaudeRequest,
        prepare: Callable[[], ClaudeRequest],
        clock: Clock | None = None,
    ) -> AsyncGenerator[_Message]:
        """The run's messages (_run). A CLI that can't load tools by reference says so before any
        answer: the request is then prepared again (`req` becomes it), as are all after it, with
        every tool up front."""
        try:
            async with aclosing(self._run(req, clock)) as run:
                async for message in run:
                    yield message
        except _references.Unsupported:
            _log.warning("This Claude Code has no tool search: each loaded tool is sent up front")
            _references.UNSUPPORTED.add(self._cli)
            vars(req).update(vars(prepare()))
            async with aclosing(self._run(req, clock)) as run:
                async for message in run:
                    yield message

    async def _run(  # noqa: PLR0912
        self, req: ClaudeRequest, clock: Clock | None = None
    ) -> AsyncGenerator[_Message]:
        """The run's top-level messages (assistant, stream events) and, last, its result.
        Claude Code raises after an error result (and after max_turns, which tool calls end
        on); that error is the result's to report, see _response.check."""
        result: ResultMessage | None = None
        async with AsyncExitStack() as stack:
            # a slot first (provider's max_concurrency), then the run's files
            await stack.enter_async_context(run_slot(self._provider.client.max_concurrency))
            if clock is not None:
                clock.start()
            options = stack.enter_context(self._files(req))
            sent = Input(req, resumed=options.resume is not None)
            transport = _Transport(prompt=sent.prompt, options=options)
            # before the files go and the slot is free: a run left early (a cut-off response)
            # closes `query`, but the generator inside it, which stops the CLI, only when it's
            # garbage collected, and the CLI wrote its session file again after it was removed
            stack.push_async_callback(transport.close)
            try:
                # aclosing: a consumer that stops early (a closed stream, a timeout) ends the
                # CLI run now, not when the generator is garbage collected
                # snapshot=False: a resumed session otherwise keeps the system prompt of its first
                # request, so an open chat never saw a new date, notice or tool name. The query's
                # own option: the transport has the prompt itself, in a file, which can't say it.
                fresh = replace(options, system_prompt=_NOT_RECORDED)
                run = query(prompt=sent.prompt, options=fresh, transport=transport)
                run = cast("AsyncGenerator[Any]", run)  # typed AsyncIterator; a generator
                async with aclosing(run) as messages:
                    async for msg in messages:
                        if isinstance(msg, AssistantMessage | StreamEvent):
                            if msg.parent_tool_use_id is None:
                                yield msg
                        elif isinstance(msg, ResultMessage):
                            if sent.recorded(msg):
                                continue
                            result = msg
                            if req.session is not None:  # the run went to its end
                                req.session.finished = True
                        elif isinstance(msg, SystemMessage):
                            offered = msg.data.get("tools") or []
                            lacks = msg.subtype == "init" and _references.BUILTIN not in offered
                            if req.by_reference and lacks:
                                if req.session is not None:  # nothing to keep of this run
                                    req.session.store = False
                                raise _references.Unsupported
                            refused = _response.login_refused(self._model_name, msg)
                            if refused is not None:
                                raise refused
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
_NOT_RECORDED: SystemPromptCustom = {"type": "custom", "prompt": "", "snapshot": False}


class _Transport(SubprocessCLITransport):
    """The SDK's transport, minus its 5 s grace on close: it waits that long for the CLI to
    exit on its own (to flush the session file) before SIGTERM, so a timeout or cancel took
    5 s longer than asked. A session cut short by it isn't kept (_sessions checks it's whole)."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._closing = anyio.Lock()

    async def close(self) -> None:
        async with self._closing:  # closed twice (see _messages): the SDK's breaks on overlap
            process = self._process  # the SDK's own handle; no public one
            if process is not None and process.returncode is None:
                with suppress(ProcessLookupError):
                    process.terminate()
            await super().close()


def _retention(cache: CacheSetting | None) -> str | None:
    """How long the `cache` setting asks to cache for ("5m", "1h"), when it says."""
    value = cache.get("retention") if isinstance(cache, dict) else cache
    return value if isinstance(value, str) else None


def _api_tools(req: ClaudeRequest) -> list[dict[str, Any]]:
    """The request's tools as the CLI sends them to the API."""
    tools = [
        {
            "name": PREFIX + wire_name(t.name),
            "description": t.description or "",
            "input_schema": mcp_schema(t.parameters_json_schema),
        }
        for t in [*req.tools, *req.gone]
    ]
    if output := req.options.get("output_format"):  # NativeOutput's
        description = "Return the final response as structured JSON. Call it once, at the end."
        schema = {"name": STRUCTURED_OUTPUT, "input_schema": output["schema"]}
        tools.append({**schema, "description": description})
    return tools


def _api_search(tool: WebSearchTool) -> dict[str, Any]:
    """Anthropic's web search, the version the model calls directly: its results are cited (the
    newer ones filter them in code execution, and lose the citations)."""
    options = {
        "max_uses": tool.max_uses,
        "allowed_domains": tool.allowed_domains,
        "blocked_domains": tool.blocked_domains,
        "user_location": {"type": "approximate", **tool.user_location}
        if tool.user_location
        else None,
    }
    named = {"type": "web_search_20250305", "name": "web_search"}
    return {**named, **{k: v for k, v in options.items() if v is not None}}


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
