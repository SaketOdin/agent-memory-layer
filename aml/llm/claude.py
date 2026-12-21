"""Claude adapters (official ``anthropic`` SDK): the write-path extractor and the demo assistant.

Conventions on every request:

* ``client.beta.messages.create`` with ``betas=["server-side-fallback-2026-07-01"]`` and
  ``fallbacks="default"``.
* ``model="claude-opus-5-5"``, ``thinking={"type": "adaptive"}``, explicit
  ``output_config={"effort": ...}``. No ``budget_tokens``, no sampling parameters, no
  assistant prefill; ``tool_choice`` is left on ``auto`` and tools use ``strict: true``.
* The system prompt carries ``cache_control`` (and so does the last tool, which caches tools +
  system together in the chat loop).
* ``stop_reason`` is checked before content is used: ``refusal`` -> ``ModelRefusal``;
  ``max_tokens``/``model_context_window_exceeded`` -> ``ModelTruncated`` (a truncated turn's tool
  calls are never executed); ``pause_turn`` -> the turn is resent to let the model continue.
* In the tool loop the assistant content (thinking blocks included) is appended back unchanged.

Tests never reach this module's network path: they pass a fake ``client``.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from typing import Any

import structlog
from pydantic import ValidationError

from aml.domain import CandidateMemory, Extraction, ForgetRequest, TurnInput
from aml.llm import prompts
from aml.llm.errors import ModelError, ModelRefusal, ModelTruncated
from aml.observability import LLM_TOKENS
from aml.tools import TOOL_SPECS, MemoryTools

log = structlog.get_logger(__name__)

FALLBACK_BETA = "server-side-fallback-2026-07-01"
_TRUNCATED = ("max_tokens", "model_context_window_exceeded")


def cached_system(text: str) -> list[dict[str, Any]]:
    return [{"type": "text", "text": text, "cache_control": {"type": "ephemeral"}}]


def check_stop(resp: Any) -> None:
    if resp.stop_reason == "refusal":
        details = getattr(resp, "stop_details", None)
        raise ModelRefusal(getattr(details, "category", None) if details else None)
    if resp.stop_reason in _TRUNCATED:
        raise ModelTruncated(f"output truncated (stop_reason={resp.stop_reason})")


def text_of(resp: Any) -> str:
    return "".join(b.text for b in resp.content if getattr(b, "type", None) == "text")


def record_usage(phase: str, usage: Any) -> None:
    if usage is None:
        return
    for kind in ("input_tokens", "output_tokens", "cache_creation_input_tokens", "cache_read_input_tokens"):
        value = getattr(usage, kind, None)
        if isinstance(value, int) and value:
            LLM_TOKENS.labels(phase=phase, kind=kind).inc(value)


class _ClaudeBase:
    def __init__(self, model: str, effort: str, max_tokens: int, fallbacks: bool = True,
                 client: Any = None) -> None:
        if client is None:
            from anthropic import Anthropic

            client = Anthropic()  # zero-arg: ANTHROPIC_API_KEY or an `ant auth login` profile
        self._client = client
        self.model = model
        self.effort = effort
        self.max_tokens = max_tokens
        self._fallbacks = fallbacks

    def common_kwargs(self) -> dict[str, Any]:
        kw: dict[str, Any] = {"model": self.model, "thinking": {"type": "adaptive"},
                              "max_tokens": self.max_tokens}
        if self._fallbacks:
            kw["betas"] = [FALLBACK_BETA]
            kw["fallbacks"] = "default"
        return kw


class ClaudeExtractor(_ClaudeBase):
    """Write path: one structured-output call per turn (``output_config.format`` JSON schema)."""

    def extract(self, turn: TurnInput, known_slots: Sequence[str]) -> Extraction:
        resp = self._client.beta.messages.create(
            **self.common_kwargs(),
            output_config={"effort": self.effort,
                           "format": {"type": "json_schema", "schema": prompts.EXTRACTION_SCHEMA}},
            system=cached_system(prompts.EXTRACT_SYSTEM),
            messages=[{"role": "user", "content": prompts.render_extract_prompt(turn, known_slots)}],
        )
        record_usage("extract", getattr(resp, "usage", None))
        check_stop(resp)
        try:
            data = json.loads(text_of(resp))
        except json.JSONDecodeError as exc:
            raise ModelError("extraction was not valid JSON") from exc
        return parse_extraction(data)


def parse_extraction(data: Any) -> Extraction:
    if not isinstance(data, dict):
        raise ModelError("extraction must be a JSON object")
    memories: list[CandidateMemory] = []
    for raw in data.get("memories", []):
        try:
            memories.append(CandidateMemory(
                text=str(raw["text"]).strip(), kind=raw["kind"], category=raw["category"],
                slot=(raw.get("slot") or "").strip() or None, value=(raw.get("value") or "").strip() or None,
                importance=min(1.0, max(0.0, float(raw.get("importance", 0.5)))),
                pii_tags=[str(t) for t in raw.get("pii_tags", [])],
            ))
        except (KeyError, TypeError, ValueError, ValidationError) as exc:
            log.warning("extraction_item_dropped", error=type(exc).__name__)
    forget = [
        ForgetRequest(slot=(f.get("slot") or None), query=(f.get("query") or None))
        for f in data.get("forget", []) if isinstance(f, dict)
    ]
    return Extraction(memories=[m for m in memories if m.text], forget=forget)


class ClaudeAssistant(_ClaudeBase):
    """Demo chat assistant: a manual tool loop over the memory tools."""

    def __init__(self, model: str, effort: str, max_tokens: int, max_steps: int = 6,
                 fallbacks: bool = True, client: Any = None) -> None:
        super().__init__(model, effort, max_tokens, fallbacks, client)
        self.max_steps = max_steps
        self.tools: list[dict[str, Any]] = [dict(t) for t in TOOL_SPECS]
        self.tools[-1]["cache_control"] = {"type": "ephemeral"}

    def respond(self, messages: list[dict[str, Any]], tools: MemoryTools) -> str:
        """``messages`` ends with the new user message; it is extended in place with the loop."""
        for _ in range(self.max_steps):
            resp = self._client.beta.messages.create(
                **self.common_kwargs(),
                output_config={"effort": self.effort},
                system=cached_system(prompts.CHAT_SYSTEM),
                tools=self.tools,
                tool_choice={"type": "auto"},
                messages=messages,
            )
            record_usage("chat", getattr(resp, "usage", None))
            check_stop(resp)
            messages.append({"role": "assistant", "content": resp.content})  # unchanged, thinking included
            if resp.stop_reason == "pause_turn":
                continue
            if resp.stop_reason != "tool_use":
                return text_of(resp)
            results = []
            for block in resp.content:
                if getattr(block, "type", None) != "tool_use":
                    continue
                content, is_error = tools.execute(block.name, dict(block.input))
                results.append({"type": "tool_result", "tool_use_id": block.id, "content": content,
                                "is_error": is_error})
            messages.append({"role": "user", "content": results})
        raise ModelError(f"tool loop did not finish within {self.max_steps} steps")
