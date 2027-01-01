"""A stand-in for Anthropic's Messages API on 127.0.0.1: it records what the real Claude Code CLI
(the one bundled with claude-agent-sdk) sends, and answers from a script. No model, no login."""

import json
import threading
from collections.abc import Generator
from contextlib import contextmanager
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from pydantic_ai_claude_sdk import ClaudeCodeModel, ClaudeCodeProvider

Block = dict[str, Any]


def say(text: str) -> Block:
    return {"type": "text", "text": text}


def think(text: str) -> Block:
    return {"type": "thinking", "thinking": text, "signature": "c2ln"}


def call(tool: str, **args: Any) -> Block:
    """A call of the tool named `tool` on the wire (`mcp__pyai__...`)."""
    return {"type": "tool_use", "name": tool, "input": args}


def refuse(status: int, message: str) -> Block:
    """Not an answer: the API's error."""
    return {"type": "refusal", "status": status, "message": message}


@dataclass
class Recorder:
    """`bodies`: each request's JSON, in order. `answers`: one list of blocks per request."""

    url: str = ""
    bodies: list[dict[str, Any]] = field(default_factory=list)
    betas: list[str] = field(default_factory=list)
    answers: list[list[Block]] = field(default_factory=list)

    def model(self, tmp_path: Path, name: str = "claude-opus-5-6", **kw: Any) -> ClaudeCodeModel:
        env = {"ANTHROPIC_BASE_URL": self.url, "CLAUDE_CONFIG_DIR": str(tmp_path / "config")}
        env["CLAUDE_CODE_OAUTH_TOKEN"] = "none"  # noqa: S105 - over the developer's own
        env |= kw.pop("env", {})
        provider = ClaudeCodeProvider(cwd=tmp_path / "cwd", env=env, **kw)
        return ClaudeCodeModel(name, provider=provider, settings={"max_retries": 0, "timeout": 60})


def _events(blocks: list[Block], n: int, model: str) -> list[dict[str, Any]]:
    usage = {"input_tokens": 1, "output_tokens": 1}
    message: Block = {"id": f"msg_{n}", "type": "message", "role": "assistant", "model": model}
    message |= {"content": [], "stop_reason": None, "stop_sequence": None, "usage": usage}
    events: list[dict[str, Any]] = [{"type": "message_start", "message": message}]
    for i, b in enumerate(blocks):
        if b["type"] == "text":
            start, deltas = {**b, "text": ""}, [{"type": "text_delta", "text": b["text"]}]
        elif b["type"] == "thinking":
            start = {**b, "thinking": "", "signature": ""}
            deltas = [
                {"type": "thinking_delta", "thinking": b["thinking"]},
                {"type": "signature_delta", "signature": b["signature"]},
            ]
        else:
            start = {**b, "id": f"toolu_{n}_{i}", "input": {}}
            deltas = [{"type": "input_json_delta", "partial_json": json.dumps(b["input"])}]
        events.append({"type": "content_block_start", "index": i, "content_block": start})
        events += [{"type": "content_block_delta", "index": i, "delta": d} for d in deltas]
        events.append({"type": "content_block_stop", "index": i})
    stop = "tool_use" if any(b["type"] == "tool_use" for b in blocks) else "end_turn"
    delta = {"stop_reason": stop, "stop_sequence": None}
    events.append({"type": "message_delta", "delta": delta, "usage": {"output_tokens": 1}})
    return [*events, {"type": "message_stop"}]


@contextmanager
def recording() -> Generator[Recorder]:
    recorder = Recorder()
    lock = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            body = json.loads(self.rfile.read(int(self.headers["content-length"])))
            with lock:
                recorder.bodies.append(body)
                recorder.betas.append(self.headers.get("anthropic-beta", ""))
                n = len(recorder.bodies)
                blocks = recorder.answers.pop(0) if recorder.answers else [say("ok")]
            if blocks[0]["type"] == "refusal":
                error = {"type": "invalid_request_error", "message": blocks[0]["message"]}
                sent = json.dumps({"type": "error", "error": error}).encode()
                self._send(blocks[0]["status"], "application/json", sent)
                return
            events = _events(blocks, n, body["model"])
            lines = [f"event: {e['type']}\ndata: {json.dumps(e)}\n\n" for e in events]
            self._send(200, "text/event-stream", "".join(lines).encode())

        def _send(self, status: int, kind: str, sent: bytes) -> None:
            self.send_response(status)
            self.send_header("content-type", kind)
            self.send_header("content-length", str(len(sent)))
            self.end_headers()
            self.wfile.write(sent)

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    recorder.url = f"http://127.0.0.1:{server.server_address[1]}"
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield recorder
    finally:
        server.shutdown()
        server.server_close()
