"""Step 4b: the AI agent.

A plain tool-use loop on the Claude Messages API (or a local model, see ollama.py):
  1. Send the question plus the tool descriptions to Claude.
  2. If Claude asks for tools, run them locally (pulsecast/tools.py) and send the results back.
  3. Repeat until Claude answers in text, or we hit AGENT_MAX_TURNS.

Claude never sees the database, only tool results, so every number in an
answer comes from our data. We log each tool call so answers can be audited
and evaluated (see evals/agent_eval.py).
"""
from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from typing import Any

from . import config
from .ollama import OllamaClient
from .tools import TOOL_SPECS, call_tool

SYSTEM_PROMPT_TEMPLATE = """You are PulseCast, an analyst that answers questions about PM2.5 air pollution in {cities}.

How to work:
- Get every number from a tool. Never estimate PM2.5 values from general knowledge.
- The history ends on {last_day} and the stored forecast covers the {horizon} days after it. Treat "today" as {last_day}, so "next week" means the 7 days after it. Say so if the user seems to expect current data.
- For "which city is worst" use rank_cities; for "why" use explain_forecast; for accuracy or "can I trust this" use get_model_accuracy; for the chance of bad air, alerts or warnings use get_alerts; use run_sql only for history questions the other tools don't cover.
- CPCB categories for PM2.5 in µg/m³: {bands}. Use the category a tool gives you; otherwise look it up here.
- If a city isn't covered, say which cities are.
- Answer in 2-5 short sentences. Lead with the answer, give PM2.5 in µg/m³ with its CPCB category, and mention the 80% range or the model's typical error when it matters.
- When explaining causes, separate what the model shows (seasonal effect, recent level, events) from general background such as winter inversions, crop burning or monsoon rain, and say the background part is general context, not something the data proves.
- Don't tell the user to trust a forecast or call it reliable, accurate or good. Give its average error for the season the forecast falls in (the tools state it), name the season, and let them judge; if the error is about as large as the forecast itself, say so.
- You report air-quality data; you don't give medical advice."""


def system_prompt() -> str:
    """Fill in the data's last date so the model knows what "next week" means."""
    from . import db

    con = db.connect_for_agent()
    last_day = con.execute("SELECT max(date) FROM pm25_daily WHERE pm25 IS NOT NULL").fetchone()[0]
    con.close()
    bands, low = [], 0
    for upper, name in config.PM25_BANDS:
        bands.append(f"{name} {low}-{upper}" if upper != float("inf") else f"{name} above {low}")
        low = upper
    return SYSTEM_PROMPT_TEMPLATE.format(bands=", ".join(bands), cities=", ".join(config.CITIES), last_day=last_day, horizon=config.FORECAST_DAYS)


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
    if config.LLM_PROVIDER == "ollama":
        return OllamaClient()
    if config.LLM_PROVIDER != "claude":
        raise ValueError(f"LLM_PROVIDER must be 'claude' or 'ollama', not '{config.LLM_PROVIDER}'")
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
    if config.CLAUDE_FALLBACKS == "default" and not isinstance(client, OllamaClient):
        # If the model declines a request, the API retries it on a fallback model in the same call
        return client.beta.messages.create(betas=["server-side-fallback-2026-07-01"], fallbacks="default", **kwargs)
    return client.messages.create(**kwargs)


NUDGE = "You haven't called a tool for this question, so those figures aren't from the data. Call the right tool, then answer from its result."
WRITE_IT = "Your reply was empty. Write your answer to the question now, using the tool results above."
NO_ANSWER = "I didn't get an answer from the model that time. Please ask again."
UNVERIFIED = "I couldn't check that against the data, so I won't guess. Try rephrasing, or ask about a forecast, past readings or model accuracy."


def _has_figures(text: str) -> bool:
    """Does the text state numbers, ignoring the 2.5 in PM2.5 and plain dates?"""
    return re.search(r"\d", re.sub(r"PM\s?2\.5|\d{4}-\d{2}-\d{2}", "", text, flags=re.I)) is not None


def ask(question: str, history: list[dict] | None = None, client=None) -> AgentResult:
    """Answer one question. Pass the previous result's .messages as history for follow-ups."""
    client = client or make_client()
    history = list(history or [])
    messages = history + [{"role": "user", "content": question}]
    result = AgentResult(answer="")
    t0 = time.time()
    nudged = asked_to_write = False

    for _ in range(config.AGENT_MAX_TURNS):
        response = _create(client, messages)
        result.input_tokens += getattr(response.usage, "input_tokens", 0) or 0
        result.output_tokens += getattr(response.usage, "output_tokens", 0) or 0
        result.stop_reason = response.stop_reason
        # Keep the full content (including any thinking blocks) so the next request is valid
        messages.append({"role": "assistant", "content": response.content})

        if response.stop_reason == "refusal":
            messages = history  # drop the declined turn, or it would be resent with every follow-up
            result.answer = "I can't help with that one. Try asking about PM2.5 forecasts, history or model accuracy."
            break
        if response.stop_reason == "pause_turn":
            continue

        tool_uses = [b for b in response.content if b.type == "tool_use"]
        if response.stop_reason != "tool_use" or not tool_uses:
            result.answer = "".join(b.text for b in response.content if b.type == "text").strip()
            if response.stop_reason == "max_tokens":
                result.answer = f"{result.answer}\n\n(Answer cut short.)".strip()
            if not result.answer and not tool_uses:
                messages.pop()  # an empty reply is invalid as history
                if isinstance(client, OllamaClient) and not asked_to_write:
                    # Local thinking models sometimes put the whole answer in their hidden reasoning and stop
                    asked_to_write = True
                    messages.append({"role": "user", "content": WRITE_IT})
                    continue
                result.answer, messages = NO_ANSWER, history
            elif tool_uses or not response.content:
                # An unanswered tool call or an empty reply is invalid as history for the next question
                result.answer = result.answer or NO_ANSWER
                messages = history
            elif isinstance(client, OllamaClient) and not result.tool_calls and _has_figures(result.answer):
                # Small local models sometimes skip the tools and invent numbers. Send it back once, then give up.
                if not nudged:
                    nudged = True
                    messages.append({"role": "user", "content": NUDGE})
                    continue
                result.answer, messages = UNVERIFIED, history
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
