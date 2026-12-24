"""Step 4b: the AI agent.

A plain tool-use loop on the Claude Messages API:
  1. Send the question plus the tool descriptions to Claude.
  2. If Claude asks for tools, run them locally (pulsecast/tools.py) and send the results back.
  3. Repeat until Claude answers in text, or we hit AGENT_MAX_TURNS.

Claude never sees the database, only tool results, so every number in an
answer comes from our data. We log each tool call so answers can be audited
and evaluated (see evals/agent_eval.py).
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

from . import config
from .tools import TOOL_SPECS, call_tool

SYSTEM_PROMPT_TEMPLATE = """You are PulseCast, an analyst that answers questions about PM2.5 air pollution in {cities}.

How to work:
- Get every number from a tool. Never estimate PM2.5 values from general knowledge.
- The history ends on {last_day} and the stored forecast covers the {horizon} days after it. Treat "today" as {last_day}, so "next week" means the 7 days after it. Say so if the user seems to expect current data.
- For "which city is worst" use rank_cities; for "why" use explain_forecast; for accuracy or "can I trust this" use get_model_accuracy; use run_sql only for history questions the other tools don't cover.
- If a city isn't covered, say which cities are.
- Answer in 2-5 short sentences. Lead with the answer, give PM2.5 in µg/m³ with its CPCB category, and mention the 80% range or the model's typical error when it matters.
- When explaining causes, separate what the model shows (seasonal effect, recent level, events) from general background such as winter inversions, crop burning or monsoon rain, and say the background part is general context, not something the data proves.
- You report air-quality data; you don't give medical advice."""


def system_prompt() -> str:
    """Fill in the data's last date so the model knows what "next week" means."""
    from . import db

    con = db.connect_for_agent()
    last_day = con.execute("SELECT max(date) FROM pm25_daily WHERE pm25 IS NOT NULL").fetchone()[0]
    con.close()
    return SYSTEM_PROMPT_TEMPLATE.format(cities=", ".join(config.CITIES), last_day=last_day, horizon=config.FORECAST_DAYS)


@dataclass
class AgentResult:
    answer: str
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    messages: list[dict[str, Any]] = field(default_factory=list)
    stop_reason: str = ""
    input_tokens: int = 0
    output_tokens: int = 0
    seconds: float = 0.0


def make_client():
    import anthropic

    # With no key in .env the SDK falls back to other credentials it can find
    return anthropic.Anthropic(api_key=config.ANTHROPIC_API_KEY or None)


def _create(client, messages: list[dict]) -> Any:
    kwargs = dict(
        model=config.CLAUDE_MODEL,
        max_tokens=4096,
        system=system_prompt(),
        tools=TOOL_SPECS,
        messages=messages,
    )
    if config.CLAUDE_FALLBACKS == "default":
        # If the model declines a request, the API retries it on a fallback model in the same call
        return client.beta.messages.create(betas=["server-side-fallback-2026-07-01"], fallbacks="default", **kwargs)
    return client.messages.create(**kwargs)


def ask(question: str, history: list[dict] | None = None, client=None) -> AgentResult:
    """Answer one question. Pass the previous result's .messages as history for follow-ups."""
    client = client or make_client()
    messages = list(history or []) + [{"role": "user", "content": question}]
    result = AgentResult(answer="")
    t0 = time.time()

    for _ in range(config.AGENT_MAX_TURNS):
        response = _create(client, messages)
        result.input_tokens += getattr(response.usage, "input_tokens", 0) or 0
        result.output_tokens += getattr(response.usage, "output_tokens", 0) or 0
        result.stop_reason = response.stop_reason
        # Keep the full content (including any thinking blocks) so the next request is valid
        messages.append({"role": "assistant", "content": response.content})

        if response.stop_reason == "refusal":
            result.answer = "I can't help with that one. Try asking about PM2.5 forecasts, history or model accuracy."
            break
        if response.stop_reason == "pause_turn":
            continue

        tool_uses = [b for b in response.content if b.type == "tool_use"]
        if response.stop_reason != "tool_use" or not tool_uses:
            result.answer = "".join(b.text for b in response.content if b.type == "text").strip()
            if response.stop_reason == "max_tokens":
                result.answer += "\n\n(Answer cut short.)"
            break

        tool_results = []
        for block in tool_uses:
            output, is_error = call_tool(block.name, dict(block.input))
            result.tool_calls.append({"name": block.name, "input": dict(block.input), "is_error": is_error})
            tool_results.append({"type": "tool_result", "tool_use_id": block.id, "content": output, "is_error": is_error})
        messages.append({"role": "user", "content": tool_results})  # all results in one message
    else:
        result.answer = "I ran out of steps before finishing. Try a narrower question."

    result.messages = messages
    result.seconds = round(time.time() - t0, 2)
    return result


if __name__ == "__main__":
    import sys

    q = " ".join(sys.argv[1:]) or "Which city will have the worst air next week, and why?"
    r = ask(q)
    print(r.answer)
    print(f"\n[tools: {[c['name'] for c in r.tool_calls]} | {r.input_tokens}+{r.output_tokens} tokens | {r.seconds}s]")
