"""The Claude adapters against a fake client: request shape, stop_reason handling, tool loop."""

import json
from types import SimpleNamespace as NS
from typing import Any

import pytest

from aml.domain import TurnInput
from aml.llm.claude import FALLBACK_BETA, ClaudeAssistant, ClaudeExtractor
from aml.llm.errors import ModelRefusal, ModelTruncated
from aml.tools import MemoryTools


class FakeMessages:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def create(self, **kw):
        self.calls.append({**kw, "messages": list(kw.get("messages", []))})
        return self.responses.pop(0)


def client(responses):
    msgs = FakeMessages(responses)
    return NS(beta=NS(messages=msgs)), msgs


def text_resp(text, stop="end_turn"):
    return NS(stop_reason=stop, content=[NS(type="text", text=text)], usage=NS(input_tokens=10, output_tokens=5))


def assert_conventions(kw):
    assert kw["model"] == "claude-opus-5-5"
    assert kw["thinking"] == {"type": "adaptive"}
    assert kw["betas"] == [FALLBACK_BETA] and kw["fallbacks"] == "default"
    assert "effort" in kw["output_config"]
    assert kw["system"][0]["cache_control"] == {"type": "ephemeral"}
    for banned in ("temperature", "top_p", "top_k", "budget_tokens"):
        assert banned not in kw
    assert kw["messages"][-1]["role"] == "user"  # no assistant prefill


def test_extractor_structured_output():
    payload = {"memories": [{"text": "User lives in Pune.", "kind": "semantic", "category": "fact",
                             "slot": "home_city", "value": "Pune", "importance": 1.7, "pii_tags": []},
                            {"text": "bad", "kind": "nonsense", "category": "fact", "slot": "", "value": "",
                             "importance": 0.1, "pii_tags": []}],
               "forget": [{"slot": "", "query": "my ex"}]}
    c, msgs = client([text_resp(json.dumps(payload))])
    ex = ClaudeExtractor("claude-opus-5-5", "low", 1000, client=c)
    out = ex.extract(TurnInput(user_id="u", session_id="s", user_text="I live in Pune"), ["home_city"])
    kw = msgs.calls[0]
    assert_conventions(kw)
    assert kw["output_config"]["format"]["type"] == "json_schema"
    assert "home_city" in kw["messages"][0]["content"]
    assert len(out.memories) == 1 and out.memories[0].importance == 1.0 and out.memories[0].slot == "home_city"
    assert out.forget[0].query == "my ex" and out.forget[0].slot is None


@pytest.mark.parametrize("stop,exc", [("refusal", ModelRefusal), ("max_tokens", ModelTruncated)])
def test_stop_reasons_checked_before_content(stop, exc):
    c, _ = client([text_resp("{}", stop=stop)])
    with pytest.raises(exc):
        ClaudeExtractor("claude-opus-5-5", "low", 1000, client=c).extract(
            TurnInput(user_id="u", session_id="s", user_text="x"), [])


def test_tool_loop_passes_content_back_unchanged(env):
    thinking = NS(type="thinking", thinking="...", signature="sig")
    call = NS(type="tool_use", id="tu_1", name="search_memory", input={"query": "where do I live",
                                                                       "include_history": False})
    first = NS(stop_reason="tool_use", content=[thinking, call], usage=None)
    paused = NS(stop_reason="pause_turn", content=[NS(type="text", text="")], usage=None)
    c, msgs = client([first, paused, text_resp("You live in Pune.")])
    bot = ClaudeAssistant("claude-opus-5-5", "medium", 1000, client=c)
    messages: list[dict[str, Any]] = [{"role": "user", "content": "Where do I live?"}]
    reply = bot.respond(messages, MemoryTools(env.service, "u"))
    assert reply == "You live in Pune."
    assert messages[1] == {"role": "assistant", "content": first.content}  # thinking block preserved
    assert messages[2]["content"][0]["tool_use_id"] == "tu_1"
    kw = msgs.calls[0]
    assert_conventions(kw)
    assert kw["tool_choice"] == {"type": "auto"}
    assert all(t["strict"] for t in kw["tools"]) and "cache_control" in kw["tools"][-1]
    assert len(msgs.calls) == 3


def test_truncated_tool_turn_is_not_executed(env):
    call = NS(type="tool_use", id="tu_1", name="forget", input={"memory_id": "", "query": "everything"})
    c, _ = client([NS(stop_reason="max_tokens", content=[call], usage=None)])
    with pytest.raises(ModelTruncated):
        ClaudeAssistant("claude-opus-5-5", "medium", 1000, client=c).respond(
            [{"role": "user", "content": "hi"}], MemoryTools(env.service, "u"))
