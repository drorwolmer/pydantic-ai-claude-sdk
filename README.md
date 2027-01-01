# pydantic-ai-claude-sdk

Run [pydantic-ai](https://ai.pydantic.dev) agents on **Claude Code**: your logged-in Claude
subscription (Pro / Max / Team), through the
[Claude Agent SDK](https://github.com/anthropics/claude-agent-sdk-python), instead of a paid
API key.

```python
from pydantic_ai import Agent
from pydantic_ai_claude_sdk import ClaudeCodeModel

agent = Agent(ClaudeCodeModel("haiku"))
print(agent.run_sync("What is the capital of Portugal?").output)
```

`ClaudeCodeModel` is an ordinary pydantic-ai `Model`, so agents, tools, typed output, streaming,
message history and usage all work as with any other model.

## How it works

pydantic-ai keeps the agent loop and runs your tools. Each model request is one `claude` CLI run
that stops after the model's first turn:

- Your tools (function and output tools) are offered to the CLI as in-process MCP tools, and
  only those: Claude Code's own tools (Bash, Read, ...), `CLAUDE.md` files and settings are off.
- A hook denies every tool call and `max_turns=1` ends the run, so the calls come back to
  pydantic-ai, which runs them and sends the results on the next request.
- Earlier turns go to the CLI as messages over the SDK, so tool calls and results reach
  the model as real `tool_use` / `tool_result` blocks. The CLI's own saved session is resumed
  where possible, so the prompt cache hits from one request to the next.
- Nothing is left behind in `~/.claude/projects`.

## Whose subscription

For your own use. Anthropic lets you sign in to Claude Code with your own subscription; it doesn't
let a developer offer subscription login in a product, or send other people's requests through a
subscription ([pydantic-ai's docs](https://pydantic.dev/docs/ai/models/claude-agent/) say the same
of its `claude-agent` provider). An app that serves other people needs an API key:
`ClaudeCodeProvider(subscription=False)`, or pydantic-ai's own `anthropic` provider.

## Requirements

- Python 3.14+
- A Claude login: run `claude` once and `/login` (any machine with Claude Code), or set
  `CLAUDE_CODE_OAUTH_TOKEN` from `claude setup-token`. The CLI itself comes bundled with
  `claude-agent-sdk`; no separate install needed.

## Install

```bash
# in your project
uv add git+https://github.com/drorwolmer/pydantic-ai-claude-sdk

# or from a local checkout
uv add --editable ../pydantic-ai-claude-sdk

# pip works too
pip install git+https://github.com/drorwolmer/pydantic-ai-claude-sdk
```

## Run the examples

```bash
git clone https://github.com/drorwolmer/pydantic-ai-claude-sdk && cd pydantic-ai-claude-sdk
uv sync
uv run examples/hello.py              # one prompt, prints the answer and usage
uv run examples/tools_and_output.py   # tools, a typed answer, NativeOutput, streaming
uv run examples/configure.py          # every provider option and setting
```

Set `PYDANTIC_AI_NO_BANNER=1` to hide pydantic-ai's startup banner.

## Configure

### Models

`ClaudeCodeModel(name)` takes whatever `claude --model` takes: an alias (`haiku`, `sonnet`,
`opus`, `fable`, `sonnet[1m]`) or a full model id (`claude-sonnet-5-5`).

By name, like pydantic-ai's built-in providers:

```python
from pydantic_ai_claude_sdk import ClaudeCode

agent = Agent("claude-code:sonnet", capabilities=[ClaudeCode()])
```

### Provider: how the CLI runs

```python
from pydantic_ai_claude_sdk import ClaudeCodeModel, ClaudeCodeProvider

provider = ClaudeCodeProvider(
    subscription=True,  # blank ANTHROPIC_API_KEY / ANTHROPIC_AUTH_TOKEN for the CLI (default)
    oauth_token=None,  # a `claude setup-token` token; default: $CLAUDE_CODE_OAUTH_TOKEN or the keychain
    max_concurrency=8,  # CLI processes at once in this Python process; the rest wait
    cwd=None,  # where the CLI runs; default ~/.cache/pydantic-ai-claude-sdk
    cli_path=None,  # a different `claude` binary; default the bundled one
    env={},  # anything else the CLI reads (CLAUDE_CONFIG_DIR, ...)
)
model = ClaudeCodeModel("sonnet", provider=provider)
```

- **Unattended or parallel runs:** use `oauth_token` (or `CLAUDE_CODE_OAUTH_TOKEN`). Many
  processes refreshing one keychain login near its expiry can race.
- **Read-only containers:** where home can't be written, the CLI's files go to a temporary
  directory (so `/tmp` must be writable), and the login must come from `oauth_token`.
- **Prompts are sent as written:** the CLI doesn't expand `@/path` or run slash commands in them.
  With your own `cli_path`, use Claude Code 2.1.248 or later: an older one ignores this, and a
  prompt could then read the machine's files.
- **What the CLI adds to a request:** the account's email address, the working directory, platform
  and date. `NativeOutput`'s schema goes on its command line, which other users of the machine can
  see: keep secrets out of it.
- **`subscription=False`** leaves `ANTHROPIC_API_KEY` in place, so the CLI bills the API.

### Through a LiteLLM proxy

The login stays the subscription. The proxy key goes in `x-litellm-api-key`, and the proxy
must allow `anthropic/*` and forward the `Authorization` header.

```python
# from the environment: CLAUDE_SDK_GATEWAY_URL, CLAUDE_SDK_GATEWAY_KEY
provider = ClaudeCodeProvider(gateway=True, tags={"app": "mine"})  # tags -> x-litellm-tags

# or explicitly, with extra headers (e.g. Cloudflare Access)
from pydantic_ai_claude_sdk import gateway_env

provider = ClaudeCodeProvider(
    env=gateway_env(
        base_url="https://llm.example.com",
        api_key=key,
        headers={"CF-Access-Client-Id": cf_id, "CF-Access-Client-Secret": cf_secret},
    )
)
```

### Settings

Generic pydantic-ai settings that apply, plus `claude_code_*` ones:

```python
from pydantic_ai_claude_sdk import ClaudeCodeModelSettings

settings = ClaudeCodeModelSettings(
    max_tokens=1000,
    timeout=120,  # seconds, the whole CLI run, not the wait for a slot (ModelTimeoutError)
    parallel_tool_calls=False,  # one tool call per response
    thinking="high",  # True/False or a level -> Claude Code thinking + effort
    thinking_summary=True,  # False: it thinks, but its text isn't returned
    stop_sequences=["END"],
    max_retries=2,  # the CLI's own API retries
    extra_headers={"X-Trace": "abc"},
    extra_body={"metadata": {"user_id": "u1"}},
    claude_code_effort="medium",  # Claude Code's effort as is (over `thinking`'s)
    claude_code_thinking={"type": "adaptive"},  # Claude Code's thinking config as is
    claude_code_isolate=True,  # see below
    claude_code_env={},  # CLI env for this request only
    claude_code_extra_args={},  # extra CLI flags: {"flag": "value"} or {"flag": None}
)
agent = Agent(ClaudeCodeModel("sonnet"), model_settings=settings)
```

`claude_code_isolate` (on by default) starts the system prompt with a note telling the model to
ignore what Claude Code adds to every request: the machine's real date, working directory, OS
and the account's email. Turn it off when your agent should see them.

### Environment variables

| Variable | Used for |
|---|---|
| `CLAUDE_CODE_OAUTH_TOKEN` | Login token instead of the keychain (`claude setup-token`) |
| `CLAUDE_SDK_GATEWAY_URL`, `CLAUDE_SDK_GATEWAY_KEY` | `ClaudeCodeProvider(gateway=True)` |
| `CLAUDE_CONFIG_DIR` | Where the CLI keeps its login and sessions (default `~/.claude`) |
| `PYDANTIC_AI_NO_BANNER` | `1` hides pydantic-ai's banner |

## WORKING vs NOT WORKING

### Working

| Feature | Notes |
|---|---|
| `run`, `run_sync`, `run_stream`, `iter` | Every request streams: text, thinking and tool-call arguments arrive as deltas |
| Function tools | Run by pydantic-ai, many calls per response, retries, failures and denials (`is_error` as the Anthropic API sets it) |
| Typed output (tool output) | The default `output_type=MyModel` |
| `NativeOutput` | Through Claude Code's `--json-schema` |
| Message history | Earlier tool calls and results replayed as real blocks; history from other Anthropic models works |
| Prompt caching | On by default and carried across requests, for 5 minutes; `cache="1h"` keeps it an hour (better for a person who answers slowly; writes cost more), `cache=False` turns it off |
| Tools loaded mid-conversation | Sent by reference, so the cached prompt stays: those `ToolSearch` found, or that a tool of yours returned as a `<functions>` block (`_references.py`). With such a tool, set `may_add_deferred_tools` on the request parameters, or the first load writes the prompt again. One the agent no longer has (its server is down) stays known to the model from the saved session; a call to it is refused, never run (by pydantic-ai, as an unknown tool: each refusal uses one of the run's retries). On a CLI without tool search, sent up front |
| Changing instructions | Every request gets the current ones. Literal instructions are cached apart from dynamic ones, so conversations share them; `InstructionPart(..., on_change="append")` says a change in the conversation, and the cache holds |
| Images, PDFs, text files | In prompts and in tool returns |
| Thinking | `thinking=` levels mapped like pydantic-ai's Anthropic model; signed thinking replayed in history; `thinking=False` really disables it; `thinking_summary` shows or hides its text |
| `max_tokens`, `timeout`, `stop_sequences`, `extra_headers`, `extra_body`, `max_retries` | Mapped to the CLI's env or request body |
| Web search | `WebSearch()`: Anthropic's own, run inside the model call, with citations, domain filters, `max_uses` and `user_location` |
| MCP servers | `MCPToolset`, a gateway's combined `/mcp` too, also with `ToolSearch`. Give it `max_retries=3`: a refused or failed call counts as a retry, and the default of 1 ends the run on the second |
| `parallel_tool_calls=False` | One tool call per response |
| `tool_choice` | `"none"`, `"auto"` and a list of names narrow the tools offered |
| Usage and cost | Tokens, cache reads and writes, thinking tokens; cost at Anthropic's API list price (the subscription itself bills nothing) |
| Temporal | A model named by id can be made inside a sandboxed workflow; requests run in activities |
| `ALLOW_MODEL_REQUESTS = False` | Refuses to call Claude, as other models do |
| Errors | A refused login or key fails within seconds. Rate limits, overload, auth, context length and timeouts raise pydantic-ai's usual exceptions, so `FallbackModel` and retries work |
| `count_tokens` | Exact, but it runs the request's input (no free count endpoint on a subscription) |
| Concurrency | Many agents in one process, capped by `max_concurrency` |
| `UsageLimits`, `FallbackModel`, `ToolSearch` (local), instrumentation | As with any model |

### Not working

| Feature | What happens |
|---|---|
| Forcing a tool call (`tool_choice="required"` or one named tool) | Raises `UserError`: Claude Code can't force a call. An output tool the agent needs is still offered, with an instruction to answer through a tool |
| `temperature`, `top_p`, `top_k` | Current Claude models refuse them: ignored with a warning. Sent to the older ones that take them (with thinking off, unless you ask for it) |
| `seed`, penalties, `logit_bias`, `service_tier` | Ignored (Claude Code exposes none of them) |
| Confidence scores (decision and classifier models) | Claude returns none |
| Other native (provider-run) tools: web fetch, code execution, ... | `UserError: Native tool(s) [...] not supported`. Use your own tools, or `NativeOrLocalTool` with a local fallback |
| Audio and video input | `UserError`: only text, images, PDFs and text files |
| Thinking from other vendors in the history | Dropped (its signature means nothing to Anthropic's API) |
| A free `count_tokens` | Costs the request's input tokens |
| Claude Code's own tools, MCP servers, `CLAUDE.md`, skills | Off by design: the agent only sees your tools |
| Python < 3.14 | Not supported |

Each request starts a Node process (the CLI): a one-line Haiku answer takes about 3 s end to
end, the same as `claude -p` itself.

## Development

```bash
uv sync
uv run pytest              # no network, no login (~25 s)
uv run ruff check . && uv run ruff format --check . && uv run ty check
```

`claude-agent-sdk` and `pydantic-ai-slim` are pinned to narrow ranges because a few of their
private modules are used. Widen a pin only after the tests pass on the new version:
`tests/test_cli_requests.py` records what the real, bundled CLI sends, and is the only one to
notice a CLI that changed its requests.

## License

MIT
