"""ClaudeCodeProvider: where the Claude Code CLI runs and how it authenticates."""

import asyncio
import atexit
import os
import shutil
import sys
import tempfile
import weakref
from contextlib import AbstractAsyncContextManager, nullcontext
from dataclasses import dataclass, field
from functools import cache
from pathlib import Path

import anyio
import claude_agent_sdk
from pydantic_ai._genai_prices import lookup_context_window
from pydantic_ai.profiles import ModelProfile, merge_profile
from pydantic_ai.providers import Provider
from pydantic_ai.providers.anthropic import AnthropicProvider

ANTHROPIC_URL = "https://api.anthropic.com"
# `claude --model` aliases and the models they stand for. Only the profile uses this: the CLI
# is given the alias itself, and responses carry the model that answered.
ALIASES = {
    "haiku": "claude-haiku-5-5",
    "sonnet": "claude-sonnet-5-5",
    "opus": "claude-opus-5-5",
    "fable": "claude-fable-5-2",
}


# What the CLI prefers to the login: a key, another cloud, a profile. Blanked on a subscription
# (not the base URL or custom headers: a gateway's, which the login goes through).
OTHER_LOGINS = (
    "ANTHROPIC_API_KEY",
    "ANTHROPIC_AUTH_TOKEN",
    "CLAUDE_CODE_API_KEY_FILE_DESCRIPTOR",
    "ANTHROPIC_PROFILE",
    "ANTHROPIC_IDENTITY_TOKEN",
    "ANTHROPIC_IDENTITY_TOKEN_FILE",
    "ANTHROPIC_FEDERATION_RULE_ID",
    "CLAUDE_CODE_USE_BEDROCK",
    "CLAUDE_CODE_USE_VERTEX",
    "CLAUDE_CODE_USE_FOUNDRY",
    "CLAUDE_CODE_USE_GATEWAY",
    "CLAUDE_CODE_USE_MANTLE",
    "CLAUDE_CODE_USE_ANTHROPIC_AWS",
    "CLAUDE_CODE_USE_ANTHROPIC_GOOGLE_CLOUD",
)
# Nothing of the CLI's own in a request, and no change to it behind pydantic-ai's back.
QUIET = {
    # no side calls: the CLI otherwise names each new session with another model call (billed,
    # rate limited, sent the prompt, outside the response's usage)
    "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1",
    "DISABLE_TELEMETRY": "1",
    "CLAUDE_CODE_DISABLE_ATTACHMENTS": "1",  # nor `@file` in a prompt read from the disk
    "CLAUDE_CODE_DISABLE_CLAUDE_MDS": "1",
    "CLAUDE_CODE_DISABLE_AUTO_MEMORY": "1",
    "DISABLE_AUTO_COMPACT": "1",  # a long history is the caller's to trim
    "DISABLE_COMPACT": "1",
    "CLAUDE_CODE_DISABLE_REFUSAL_FALLBACK": "1",  # to another model
    # as AnthropicModel; the CLI's default on a subscription is 1h, whose writes cost 2x the
    # input, not 1.25x: more than they save an agent (the setting cache="1h" asks for it)
    "CLAUDE_CODE_PROMPT_CACHE_TTL": "5m",
}


def resolve_alias(model_name: str) -> str:
    """The model an alias stands for ("sonnet[1m]" too); a full id as is."""
    base = model_name.split("[", 1)[0]
    return ALIASES.get(base, base)


def gateway_env(
    tags: dict[str, str] | None = None,
    *,
    base_url: str | None = None,
    api_key: str | None = None,
    headers: dict[str, str] | None = None,
) -> dict[str, str]:
    """The env that sends Claude Code through a LiteLLM proxy while staying on the
    subscription: the root URL (Claude Code appends /v1/messages) and the proxy key in
    `x-litellm-api-key`, never in ANTHROPIC_API_KEY / ANTHROPIC_AUTH_TOKEN (those would replace
    the login the proxy forwards). The proxy must allow `anthropic/*` and forward the
    Authorization header.

    base_url: else $CLAUDE_SDK_GATEWAY_URL. api_key: else $CLAUDE_SDK_GATEWAY_KEY.
    headers: extra request headers (e.g. Cloudflare Access service-token headers).
    tags: sent as `x-litellm-tags` (k:v,...), to label the proxy's traces."""
    key = api_key or os.environ.get("CLAUDE_SDK_GATEWAY_KEY")
    base = base_url or os.environ.get("CLAUDE_SDK_GATEWAY_URL")
    if not key or not base:
        raise RuntimeError(
            "gateway: pass base_url and api_key, or set CLAUDE_SDK_GATEWAY_URL and "
            "CLAUDE_SDK_GATEWAY_KEY"
        )
    lines = [f"x-litellm-api-key: Bearer {key}"]
    lines += [f"{k}: {v}" for k, v in (headers or {}).items()]
    tags = {"harness": "pydantic-ai-claude-sdk", **(tags or {})}
    lines.append("x-litellm-tags: " + ",".join(f"{k}:{v}" for k, v in tags.items()))
    return {
        "ANTHROPIC_BASE_URL": base.rstrip("/").removesuffix("/v1"),
        "ANTHROPIC_CUSTOM_HEADERS": "\n".join(lines),
    }


@cache
def _scratch() -> Path:
    """This process's own directory for a machine whose home can't be written (a container with
    a read-only filesystem and no home): private, deleted at exit."""
    path = Path(tempfile.mkdtemp(prefix="pydantic-ai-claude-sdk-"))
    atexit.register(shutil.rmtree, path, ignore_errors=True)
    return path


@cache
def _in_home(name: str, fallback: str) -> tuple[Path, bool]:
    """`~/name`, made if missing, and True; where it can't be written, a scratch directory and
    False. Asked on a run, never when a provider is made: Temporal's workflow sandbox refuses
    any look at the filesystem, and a model named by id is made there too."""
    try:
        path = Path.home() / name
        path.mkdir(parents=True, exist_ok=True)
        if os.access(path, os.W_OK):
            return path, True
    except OSError, RuntimeError:  # RuntimeError: no home at all
        pass
    path = _scratch() / fallback
    path.mkdir(mode=0o700, exist_ok=True)
    return path, False


@dataclass(frozen=True)
class ClaudeCodeConfig:
    """What every run of the CLI shares: its working directory, environment and binary."""

    directory: Path | None = None  # where the CLI runs, when told
    env: dict[str, str] = field(default_factory=dict, repr=False)  # gateway key, tokens
    cli_path: str | None = None  # None: the CLI bundled with claude-agent-sdk
    max_concurrency: int | None = None  # CLI runs at once in this process; None: no limit

    @property
    def cwd(self) -> Path:
        """Where the CLI runs (made if missing): out of any project, so no CLAUDE.md is read."""
        if self.directory is None:
            return _in_home(".cache/pydantic-ai-claude-sdk", "cwd")[0]
        self.directory.mkdir(parents=True, exist_ok=True)
        return self.directory

    @property
    def bundled(self) -> bool:
        """The CLI is the one that came with claude-agent-sdk, so of a version these tests ran
        on; any other (a path, the one on PATH) may be older."""
        name = "claude.exe" if sys.platform == "win32" else "claude"
        path = Path(claude_agent_sdk.__file__).parent / "_bundled" / name
        return self.cli_path is None and path.is_file()

    @property
    def config_dir(self) -> Path:
        """Where the CLI keeps its sessions (CLAUDE_CONFIG_DIR, else ~/.claude)."""
        return self.config_dir_for(self.env)

    @staticmethod
    def config_dir_for(env: dict[str, str]) -> Path:
        """The config dir of a CLI run with this env (over the process's)."""
        config = env.get("CLAUDE_CONFIG_DIR") or os.environ.get("CLAUDE_CONFIG_DIR")
        return Path(config) if config else _in_home(".claude", "config")[0]

    @staticmethod
    def config_env(env: dict[str, str]) -> dict[str, str]:
        """CLAUDE_CONFIG_DIR, only when ~/.claude can't be written and nothing names another.
        (Never ~/.claude itself: naming it makes the CLI look for another keychain login.)"""
        if env.get("CLAUDE_CONFIG_DIR") or os.environ.get("CLAUDE_CONFIG_DIR"):
            return {}
        path, home = _in_home(".claude", "config")
        return {} if home else {"CLAUDE_CONFIG_DIR": str(path)}


# one limiter per event loop and limit: shared by every model in the process (each model makes
# its own provider by default), and never awaited from a loop it wasn't made in. A semaphore,
# not a CapacityLimiter: that ties a slot to the task that took it, and a stream is closed from
# another task (run_stream: "this borrower isn't holding any of this CapacityLimiter's tokens")
_LIMITERS: weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, dict[int, anyio.Semaphore]]
_LIMITERS = weakref.WeakKeyDictionary()


def run_slot(limit: int | None) -> AbstractAsyncContextManager[object]:
    """A slot for one CLI run, waited for when `limit` runs are going already."""
    if limit is None:
        return nullcontext()
    limiters = _LIMITERS.setdefault(asyncio.get_running_loop(), {})
    return limiters.setdefault(limit, anyio.Semaphore(limit))


class ClaudeCodeProvider(Provider[ClaudeCodeConfig]):
    """Claude Code, on the logged-in `claude` account (`claude /login`), so on a subscription.

    - `subscription` (default): ANTHROPIC_API_KEY, ANTHROPIC_AUTH_TOKEN and the switches to
      other clouds are blanked for the CLI, so a key in the environment never bills the API instead.
    - `gateway=True`: through a LiteLLM proxy, still on the subscription (gateway_env, from
      $CLAUDE_SDK_GATEWAY_URL / $CLAUDE_SDK_GATEWAY_KEY); `tags` label its traces. For other
      proxy settings pass `env=gateway_env(base_url=..., api_key=..., headers=...)`.
    - `oauth_token`: a long-lived login token (`claude setup-token`) instead of the keychain's;
      default $CLAUDE_CODE_OAUTH_TOKEN, which the CLI reads anyway. For unattended and parallel
      runs: many processes refreshing one keychain login near its expiry can race.
    - `max_concurrency`: how many CLI runs (one Node process each) this process runs at once,
      across every model on a provider with the same limit; the rest wait. Default 8.
    - `env` is merged last, for anything else the CLI reads.
    - `cwd`: where the CLI runs; kept out of any project so no CLAUDE.md is read. Default
      ~/.cache/pydantic-ai-claude-sdk, or a temporary directory where home can't be written.

    Making a provider reads and writes no files (Temporal's workflow sandbox allows neither)."""

    def __init__(  # noqa: PLR0913 - keyword-only configuration
        self,
        *,
        cwd: str | Path | None = None,
        subscription: bool = True,
        gateway: bool = False,
        tags: dict[str, str] | None = None,
        env: dict[str, str] | None = None,
        cli_path: str | None = None,
        oauth_token: str | None = None,
        max_concurrency: int | None = 8,
    ) -> None:
        self._client = ClaudeCodeConfig(
            directory=Path(cwd) if cwd else None,
            max_concurrency=max_concurrency,
            env={
                **(dict.fromkeys(OTHER_LOGINS, "") if subscription else {}),
                **({"CLAUDE_CODE_OAUTH_TOKEN": oauth_token} if oauth_token else {}),
                **(gateway_env(tags) if gateway else {}),
                "ENABLE_TOOL_SEARCH": "false",  # pydantic-ai does search; see _references
                **QUIET,
                **(env or {}),
            },
            cli_path=cli_path,
        )

    @property
    def name(self) -> str:
        return "claude-code"

    @property
    def canonical_system(self) -> str:
        return "anthropic"  # the Messages API behind it: thinking signatures etc. are Anthropic's

    @property
    def base_url(self) -> str:
        env = self._client.env
        return (
            env.get("ANTHROPIC_BASE_URL") or os.environ.get("ANTHROPIC_BASE_URL") or ANTHROPIC_URL
        )

    @property
    def client(self) -> ClaudeCodeConfig:
        return self._client

    @staticmethod
    def model_profile(model_name: str) -> ModelProfile | None:
        """The Anthropic profile of the model an alias stands for, with what Claude Code changes:
        any model answers to --json-schema, and no tool call can be forced."""
        model = resolve_alias(model_name)
        return merge_profile(
            AnthropicProvider.model_profile(model),
            ModelProfile(
                supports_json_schema_output=True,
                supports_forced_tool_choice=False,
                # the Messages API's, not the CLI's: it takes no system turns, so a
                # mid-conversation system prompt goes as pydantic-ai's own <system> user text
                supports_inline_system_prompts=False,
                supports_request_scoped_system_prompts=False,
                # what such text means is said from the first request on: said when the first one
                # comes, it changed the system prompt, and the whole prompt was cached again
                default_framing_announcement="always",
                # looked up as Anthropic's: under claude-code nothing is found, and
                # context_window_fraction (history trimming, FallbackModel) went unset
                context_window=lookup_context_window(model, provider_name="anthropic"),
            ),
        )
