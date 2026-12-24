"""Tests the Ollama adapter with a fake HTTP reply, so no local model is needed."""
import pytest
import requests

from pulsecast import agent, config, ollama


class FakeReply:
    def __init__(self, message, done_reason="stop", status=200):
        self.status_code, self.ok, self.text = status, status < 400, ""
        self._data = {"message": message, "done_reason": done_reason, "prompt_eval_count": 100, "eval_count": 20}

    def json(self):
        return self._data


def fake_post(monkeypatch, replies):
    sent = []

    def post(url, json, timeout):
        sent.append(json)
        return replies.pop(0)

    monkeypatch.setattr(ollama.requests, "post", post)
    monkeypatch.setattr(config, "LLM_PROVIDER", "ollama")
    return sent


def test_tool_round_trip_and_follow_up(monkeypatch):
    call = {"function": {"name": "rank_cities", "arguments": {"days": 7}}}
    sent = fake_post(monkeypatch, [
        FakeReply({"content": "", "tool_calls": [call]}),
        FakeReply({"content": "Delhi is worst."}),
        FakeReply({"content": "Because of the season."}),
    ])
    r = agent.ask("Which city is worst next week?")
    assert r.answer == "Delhi is worst." and r.input_tokens == 200
    assert [c["name"] for c in r.tool_calls] == ["rank_cities"]
    assistant, tool = sent[1]["messages"][-2:]
    assert assistant["tool_calls"] == [call]
    assert tool["role"] == "tool" and tool["tool_name"] == "rank_cities" and "Delhi" in tool["content"]
    assert {t["function"]["name"] for t in sent[0]["tools"]} >= {"rank_cities", "run_sql"}

    agent.ask("Why?", history=r.messages)
    assert [m["role"] for m in sent[2]["messages"]] == ["system", "user", "assistant", "tool", "assistant", "user"]


def test_cut_off_reply_is_marked(monkeypatch):
    fake_post(monkeypatch, [FakeReply({"content": "Delhi is"}, done_reason="length")])
    assert "cut short" in agent.ask("x").answer


def test_problems_have_readable_errors(monkeypatch):
    fake_post(monkeypatch, [FakeReply({}, status=404)])
    with pytest.raises(ollama.OllamaError, match="ollama pull"):
        agent.ask("x")

    def refuse(*args, **kwargs):
        raise requests.ConnectionError

    monkeypatch.setattr(ollama.requests, "post", refuse)
    with pytest.raises(ollama.OllamaError, match="Start the Ollama app"):
        agent.ask("x")


def test_figures_without_a_tool_call_are_sent_back_then_withheld(monkeypatch):
    made_up = {"content": "Delhi will be about 130 µg/m³."}
    call = {"content": "", "tool_calls": [{"function": {"name": "rank_cities", "arguments": {"days": 7}}}]}
    sent = fake_post(monkeypatch, [FakeReply(made_up), FakeReply(call), FakeReply({"content": "Delhi, about 37 µg/m³."})])
    r = agent.ask("Which city is worst?")
    assert "37" in r.answer and sent[1]["messages"][-1]["content"] == agent.NUDGE

    fake_post(monkeypatch, [FakeReply(made_up), FakeReply(made_up)])
    r = agent.ask("Which city is worst?")
    assert r.answer == agent.UNVERIFIED and r.messages == []

    # no figures: nothing to verify, so no second request
    fake_post(monkeypatch, [FakeReply({"content": "PulseCast covers Delhi, not Mumbai, for PM2.5."})])
    assert "Mumbai" in agent.ask("Mumbai?").answer


def test_long_tool_results_are_cut():
    messages = [{"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t", "content": "x" * 50_000}]}]
    result = ollama.to_ollama_messages("s", messages)[-1]["content"]
    assert len(result) < 7_000 and "cut off" in result


def test_an_empty_reply_is_retried_once_then_explained(monkeypatch):
    call = {"content": "", "tool_calls": [{"function": {"name": "rank_cities", "arguments": {"days": 7}}}]}
    empty = {"content": "", "thinking": "Delhi is worst."}  # the answer went into the hidden reasoning
    sent = fake_post(monkeypatch, [FakeReply(call), FakeReply(empty), FakeReply({"content": "Delhi is worst."})])
    r = agent.ask("Which city is worst?")
    assert r.answer == "Delhi is worst." and sent[2]["messages"][-1]["content"] == agent.WRITE_IT
    assert all(m["content"] for m in r.messages)

    fake_post(monkeypatch, [FakeReply(call), FakeReply(empty), FakeReply(empty)])
    r = agent.ask("Which city is worst?")
    assert r.answer == agent.NO_ANSWER and r.messages == []

    fake_post(monkeypatch, [FakeReply(empty, done_reason="length")])
    assert agent.ask("x").messages == []
