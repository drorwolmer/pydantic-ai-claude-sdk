"""Every configuration knob in one place (read it; run it to see two answers).

uv run examples/configure.py
"""

import os

from pydantic_ai import Agent

from pydantic_ai_claude_sdk import (
    ClaudeCode,
    ClaudeCodeModel,
    ClaudeCodeModelSettings,
    ClaudeCodeProvider,
    gateway_env,
)

# Provider: how the `claude` CLI runs. One per process is enough; models can share it.
provider = ClaudeCodeProvider(
    subscription=True,  # blank ANTHROPIC_API_KEY/AUTH_TOKEN so a key never bills the API
    oauth_token=os.environ.get("CLAUDE_CODE_OAUTH_TOKEN"),  # `claude setup-token`; else keychain
    max_concurrency=4,  # CLI processes at once in this process (default 8)
    cwd=None,  # where the CLI runs (default ~/.cache/pydantic-ai-claude-sdk, no CLAUDE.md)
    cli_path=None,  # default: the CLI bundled with claude-agent-sdk
    env={},  # anything else the CLI reads, e.g. {"CLAUDE_CONFIG_DIR": "/tmp/claude"}
)

# Through a LiteLLM proxy (still on the subscription): set CLAUDE_SDK_GATEWAY_URL and
# CLAUDE_SDK_GATEWAY_KEY and pass gateway=True, or build the env yourself:
if os.environ.get("CLAUDE_SDK_GATEWAY_URL"):
    provider = ClaudeCodeProvider(
        env=gateway_env(
            {"app": "example"},  # x-litellm-tags
            headers={"X-Team": "research"},  # any extra headers
        )
    )

# Settings: the generic pydantic-ai ones that map, plus claude_code_* ones.
settings = ClaudeCodeModelSettings(
    max_tokens=400,
    timeout=120,  # seconds for the whole CLI run
    thinking="low",  # pydantic-ai's unified thinking -> Claude Code thinking + effort
    stop_sequences=["THE END"],  # the API refuses whitespace-only sequences
    max_retries=2,  # the CLI's own API retries
    claude_code_isolate=True,  # tell the model the CLI's machine reminders aren't its world
    claude_code_env={},  # env for one request
    claude_code_extra_args={},  # extra CLI flags, {"flag": value or None}
)

model = ClaudeCodeModel("sonnet", provider=provider, settings=settings)
print(Agent(model).run_sync("One word: the opposite of 'cold'?").output)

# By name: `claude-code:<alias or model id>` with the ClaudeCode capability
agent = Agent("claude-code:haiku", capabilities=[ClaudeCode(provider=provider)])
print(agent.run_sync("One word: the opposite of 'up'?").output)
