"""A Claude Code result in pydantic-ai's terms: usage, finish reason, details and errors, mapped
with pydantic-ai's own Anthropic helpers (Claude Code relays the Messages API's shapes)."""

import json
import re
import time
from typing import Any

from anthropic.types.beta import BetaUsage
from claude_agent_sdk import RateLimitInfo, ResultMessage, SystemMessage
from pydantic import ValidationError
from pydantic_ai._model_errors import http_status_category
from pydantic_ai.exceptions import (
    ModelAPIError,
    ModelAuthenticationError,
    ModelHTTPError,
    ModelRateLimitError,
)
from pydantic_ai.messages import FinishReason
from pydantic_ai.models.anthropic._errors import error_category
from pydantic_ai.models.anthropic._response import (
    FINISH_REASON_MAP,
    extract_usage_details,
    usage_to_extract,
)
from pydantic_ai.usage import RequestUsage

# what the CLI says when it has no usable login
_NO_LOGIN = re.compile(r"not logged in|/login|invalid api key|oauth token", re.IGNORECASE)
# the CLI's own advice ("Please run /login") is for its REPL, not for code calling it
_LOGIN_HINT = (
    "Log in with `claude /login` in a terminal, or pass ClaudeCodeProvider(oauth_token=...) / "
    "set CLAUDE_CODE_OAUTH_TOKEN (from `claude setup-token`). The subscription is used, not "
    "ANTHROPIC_API_KEY: ClaudeCodeProvider(subscription=False) bills the API key instead"
)


def usage(raw: dict[str, Any] | None, *, model: str, provider_url: str) -> RequestUsage:
    """Anthropic usage (a message's, an event's, or a result's) as AnthropicModel maps it: cache
    reads and writes, one-hour cache writes and thinking tokens in `details`."""
    response_usage = _beta_usage(raw or {})
    details = extract_usage_details(response_usage)
    request_usage = RequestUsage.extract(
        {"model": model, "usage": usage_to_extract(details, response_usage)},
        provider="anthropic",
        provider_url=provider_url,
        provider_fallback="anthropic",
        details=details,
    )
    if thinking_tokens := details.get("thinking_tokens"):  # already inside output_tokens
        request_usage.output_reasoning_tokens = thinking_tokens
    return request_usage


def _beta_usage(raw: dict[str, Any]) -> BetaUsage:
    """The usage as the anthropic SDK's model. A part it can't read (a cache split with one
    TTL only, a field of a newer API) costs that detail, never the response."""
    usage = {"input_tokens": 0, "output_tokens": 0, **raw}
    if isinstance(split := usage.get("cache_creation"), dict):
        usage["cache_creation"] = {
            "ephemeral_5m_input_tokens": 0,
            "ephemeral_1h_input_tokens": 0,
            **split,
        }
    try:
        return BetaUsage.model_validate(usage)
    except ValidationError:
        totals = ("input_tokens", "output_tokens", *_CACHE_TOTALS)
        return BetaUsage.model_validate(
            {k: usage[k] for k in totals if isinstance(usage.get(k), int)}
        )


_CACHE_TOTALS = ("cache_creation_input_tokens", "cache_read_input_tokens")


def finish_reason(stop_reason: str | None) -> FinishReason | None:
    return FINISH_REASON_MAP.get(stop_reason) if stop_reason else None


def details(result: ResultMessage, stop_reason: str | None) -> dict[str, Any]:
    out: dict[str, Any] = {"finish_reason": stop_reason} if stop_reason else {}
    return {
        **out,
        "session_id": result.session_id,
        "cost_usd": result.total_cost_usd,  # list price: notional on a subscription
        "duration_ms": result.duration_ms,
    }


def check(result: ResultMessage, model_name: str) -> FinishReason | None:
    """Raise for an error result; "length" when it only hit the output token cap. A run that
    tool calls end (max_turns) is not an error: that's every tool-calling response."""
    if not result.is_error or result.subtype == "error_max_turns":
        return None
    detail = result.result or "; ".join(result.errors or []) or result.subtype
    if result.stop_reason == "max_tokens" or "output token maximum" in detail:
        return "length"
    raise api_error(model_name, detail, result.api_error_status)


def api_error(model_name: str, detail: str, status: int | None = None) -> ModelAPIError:
    """The error categories AnthropicModel raises: rate limit, overloaded, quota, context window,
    authentication... from the status and the API's error body inside the CLI's message."""
    if status:
        body = _body(detail)
        error = body.get("error") if isinstance(body, dict) else None
        category = None
        if isinstance(error, dict):
            extra = error.get("details")
            code = extra.get("error_code") if isinstance(extra, dict) else None
            category = error_category(error.get("type"), error.get("message"), code)
        elif status == 400:  # the CLI rewrites some ("Prompt is too long · ...") and drops the body
            category = error_category("invalid_request_error", detail, None)
        return ModelHTTPError.for_category(
            category or http_status_category(status, detail),
            status_code=status,
            model_name=model_name,
            body=body if body is not None else detail,
            hint=_LOGIN_HINT if status == 401 else None,  # a bad or expired token, a lost login
        )
    if _NO_LOGIN.search(detail):
        return ModelAuthenticationError(model_name, f"Claude Code: {detail}. {_LOGIN_HINT}")
    return ModelAPIError(model_name, f"Claude Code: {detail}")


def login_refused(model_name: str, msg: SystemMessage) -> ModelAPIError | None:
    """The API (or a proxy) refusing the login or key for the second time. The CLI goes on
    retrying a 401 like an outage, ten times, silent for minutes; its first retry is left to
    it, as a login that had expired is refreshed by then."""
    data = msg.data
    if msg.subtype != "api_retry" or data.get("error_status") not in (401, 403):
        return None
    if data.get("attempt", 0) < 2:
        return None
    status = int(data["error_status"])
    detail = f"API Error: {status} {data.get('error') or 'refused'}"
    return api_error(model_name, detail, status)


def rate_limited(model_name: str, info: RateLimitInfo) -> ModelHTTPError | None:
    """The subscription's limit, when the CLI says it's hit and no overage takes the request: a
    rate limit (it resets: five hours, a week), retry_after until it does. It came as a plain
    ModelAPIError, so nothing knew to wait or fall back."""
    if info.status != "rejected" or info.overage_status in ("allowed", "allowed_warning"):
        return None
    wait = max(info.resets_at - time.time(), 0) if info.resets_at else None
    window = info.rate_limit_type or "usage"
    return ModelHTTPError.for_category(
        ModelRateLimitError,
        status_code=429,
        model_name=model_name,
        body=info.raw or None,
        provider_error_type=f"{window}_limit",
        retry_after=wait,
    )


def _body(detail: str) -> object | None:
    """The JSON error body in a message like `API Error: 429 {"type":"error",...}`."""
    start = detail.find("{")
    if start < 0:
        return None
    try:
        return json.loads(detail[start:])
    except ValueError:
        return None
