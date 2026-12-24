"""Run the agent on a local model through Ollama: free, no API key, nothing leaves the machine.

OllamaClient has the same `messages.create(...)` shape as the Anthropic client, so the
loop in agent.py doesn't care which one it talks to. It uses Ollama's native /api/chat
because that lets us set the context size; Ollama's default can be too small for our tool
descriptions plus results, and it drops the oldest text without an error.
"""
from __future__ import annotations

import json
import uuid
from types import SimpleNamespace
from typing import Any

import requests

from . import config


MAX_RESULT_CHARS = 6000  # keep one tool result from pushing the question out of the context


class OllamaError(RuntimeError):
    """Ollama isn't running, the model isn't installed, or the request failed."""


def _get(block: Any, key: str) -> Any:
    return block.get(key) if isinstance(block, dict) else getattr(block, key, None)


def to_ollama_messages(system: str, messages: list[dict]) -> list[dict]:
    """Translate Claude-style messages (content blocks) into Ollama's flat chat format."""
    out: list[dict] = [{"role": "system", "content": system}]
    tool_names: dict[str, str] = {}  # tool_use id -> tool name; Ollama matches results by name
    for m in messages:
        if isinstance(m["content"], str):
            out.append({"role": m["role"], "content": m["content"]})
            continue
        text, calls = "", []
        for b in m["content"]:
            kind = _get(b, "type")
            if kind == "text":
                text += _get(b, "text")
            elif kind == "tool_use":
                tool_names[_get(b, "id")] = _get(b, "name")
                calls.append({"function": {"name": _get(b, "name"), "arguments": _get(b, "input")}})
            elif kind == "tool_result":
                result = _get(b, "content")
                if len(result) > MAX_RESULT_CHARS:
                    result = result[:MAX_RESULT_CHARS] + " ... [cut off: too long. Ask for fewer rows or an aggregate.]"
                out.append({"role": "tool", "tool_name": tool_names.get(_get(b, "tool_use_id"), ""), "content": result})
        if text or calls:
            out.append({"role": m["role"], "content": text, **({"tool_calls": calls} if calls else {})})
    return out


class OllamaClient:
    def __init__(self) -> None:
        self.messages = self  # so client.messages.create(...) works, as in the Anthropic SDK

    def create(self, *, system: str, tools: list[dict], messages: list[dict], max_tokens: int, **_: Any) -> SimpleNamespace:
        body = {
            "model": config.OLLAMA_MODEL,
            "messages": to_ollama_messages(system, messages),
            "tools": [
                {"type": "function", "function": {"name": t["name"], "description": t["description"], "parameters": t["input_schema"]}}
                for t in tools
            ],
            "stream": False,
            "think": config.OLLAMA_THINK,
            "options": {"num_ctx": config.OLLAMA_NUM_CTX, "num_predict": max_tokens, "temperature": 0},
        }
        try:
            r = requests.post(f"{config.OLLAMA_HOST}/api/chat", json=body, timeout=300)
        except requests.ConnectionError as exc:
            raise OllamaError(f"Can't reach Ollama at {config.OLLAMA_HOST}. Start the Ollama app and try again.") from exc
        except requests.Timeout as exc:
            raise OllamaError("The local model took over 5 minutes to answer. Try a smaller OLLAMA_MODEL in .env.") from exc
        if r.status_code == 404:
            raise OllamaError(f"Model '{config.OLLAMA_MODEL}' isn't installed. Run: ollama pull {config.OLLAMA_MODEL}")
        if not r.ok:
            raise OllamaError(f"Ollama returned an error ({r.status_code}): {r.text[:300]}")
        return _to_response(r.json())


def _to_response(data: dict) -> SimpleNamespace:
    """Translate Ollama's reply into the parts of a Claude response that agent.py reads."""
    msg = data["message"]
    content = []
    if msg.get("content"):
        content.append(SimpleNamespace(type="text", text=msg["content"]))
    for call in msg.get("tool_calls") or []:
        args = call["function"].get("arguments") or {}
        if isinstance(args, str):
            args = json.loads(args)
        content.append(SimpleNamespace(type="tool_use", id=f"call_{uuid.uuid4().hex[:12]}", name=call["function"]["name"], input=args))
    if data.get("done_reason") == "length":
        stop = "max_tokens"
    else:
        stop = "tool_use" if msg.get("tool_calls") else "end_turn"
    usage = SimpleNamespace(input_tokens=data.get("prompt_eval_count", 0), output_tokens=data.get("eval_count", 0))
    return SimpleNamespace(content=content, stop_reason=stop, usage=usage)
