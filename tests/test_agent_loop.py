"""Tests the agent loop with a fake client, so no API key or network is needed."""
from types import SimpleNamespace as NS

from pulsecast import agent, config


def block_text(t):
    return NS(type="text", text=t)


def block_tool(i, name, args):
    return NS(type="tool_use", id=i, name=name, input=args)


class FakeClient:
    """Replays scripted responses and records what the agent sent."""

    def __init__(self, responses):
        self.responses = list(responses)
        self.sent = []
        self.messages = self
        self.beta = NS(messages=self)

    def create(self, **kwargs):
        self.sent.append({**kwargs, "messages": list(kwargs["messages"])})  # snapshot: the agent keeps appending
        content, stop = self.responses.pop(0)
        return NS(content=content, stop_reason=stop, usage=NS(input_tokens=100, output_tokens=20))


def test_tool_round_trip(monkeypatch):
    monkeypatch.setattr(config, "CLAUDE_FALLBACKS", "off")
    client = FakeClient([
        ([block_tool("t1", "rank_cities", {"days": 7}), block_tool("t2", "explain_forecast", {"city": "Delhi", "days": 7})], "tool_use"),
        ([block_text("Delhi is worst next week.")], "end_turn"),
    ])
    r = agent.ask("Which city is worst next week?", client=client)
    assert r.answer == "Delhi is worst next week."
    assert [c["name"] for c in r.tool_calls] == ["rank_cities", "explain_forecast"]
    # both tool results go back in ONE user message, matched by id
    last_user = client.sent[1]["messages"][-1]
    assert last_user["role"] == "user" and [b["tool_use_id"] for b in last_user["content"]] == ["t1", "t2"]
    assert '"Delhi"' in last_user["content"][1]["content"]
    assert r.input_tokens == 200


def test_tool_error_is_reported_not_raised(monkeypatch):
    monkeypatch.setattr(config, "CLAUDE_FALLBACKS", "off")
    client = FakeClient([
        ([block_tool("t1", "get_forecast", {"city": "Mumbai", "days": 3})], "tool_use"),
        ([block_text("PulseCast doesn't cover Mumbai.")], "end_turn"),
    ])
    r = agent.ask("Mumbai next week?", client=client)
    assert r.tool_calls[0]["is_error"] is True
    assert client.sent[1]["messages"][-1]["content"][0]["is_error"] is True


def test_refusal_and_turn_limit(monkeypatch):
    monkeypatch.setattr(config, "CLAUDE_FALLBACKS", "off")
    r = agent.ask("x", client=FakeClient([([], "refusal")]))
    assert "can't help" in r.answer
    monkeypatch.setattr(config, "AGENT_MAX_TURNS", 2)
    loop = [([block_tool(f"t{i}", "list_cities", {})], "tool_use") for i in range(2)]
    r = agent.ask("x", client=FakeClient(loop))
    assert "ran out of steps" in r.answer


def test_fallbacks_use_beta_endpoint(monkeypatch):
    monkeypatch.setattr(config, "CLAUDE_FALLBACKS", "default")
    client = FakeClient([([block_text("ok")], "end_turn")])
    agent.ask("hi", client=client)
    assert client.sent[0]["fallbacks"] == "default"
    assert client.sent[0]["model"] == config.CLAUDE_MODEL


def test_history_stays_valid_after_an_unfinished_turn(monkeypatch):
    monkeypatch.setattr(config, "CLAUDE_FALLBACKS", "off")
    earlier = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": [block_text("hello")]}]
    unfinished = [
        ([], "refusal"),
        ([block_tool("t1", "run_sql", {"query": "sel"})], "max_tokens"),  # cut off mid tool call
        ([], "end_turn"),
    ]
    for response in unfinished:
        r = agent.ask("x", history=earlier, client=FakeClient([response]))
        assert r.messages == earlier, response
    # a text answer that was cut short is still valid history
    r = agent.ask("x", history=earlier, client=FakeClient([([block_text("Delhi is")], "max_tokens")]))
    assert len(r.messages) == 4 and "cut short" in r.answer
