"""Memory tools exposed to the assistant: ``search_memory``, ``save_memory``, ``forget``.

The user id is **never** a tool parameter. A ``MemoryTools`` instance is bound to the
authenticated principal of the conversation, schemas set ``additionalProperties: false`` with
``strict: true``, and the executor re-validates inputs and rejects unknown keys. A prompt-injected
``{"user_id": "alice"}`` therefore has nowhere to go.
"""

from __future__ import annotations

import json
from typing import Any

from aml.domain import CandidateMemory, Category, MemoryKind
from aml.observability import TOOL_CALLS
from aml.service import MemoryService

TOOL_SPECS: list[dict[str, Any]] = [
    {
        "name": "search_memory",
        "description": (
            "Search the user's long-term memory (facts, preferences, events, relationships from earlier "
            "conversations). Call this before answering anything that may depend on what the user told you "
            "before. Set include_history to true for questions about the past or about changes "
            "('where did I live before?'). Returns memories with ids and dates, or found=false."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "What to look for, in natural language."},
                "include_history": {"type": "boolean",
                                    "description": "Also return superseded (older) versions of facts."},
            },
            "required": ["query", "include_history"],
            "additionalProperties": False,
        },
        "strict": True,
    },
    {
        "name": "save_memory",
        "description": (
            "Save something the user explicitly asked you to remember. Ordinary facts are captured "
            "automatically after each turn, so only use this for explicit requests. Use a short "
            "third-person sentence. slot is a stable snake_case key for single-valued facts "
            "(home_city, employer, diet) or an empty string."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "text": {"type": "string"},
                "category": {"type": "string", "enum": [c.value for c in Category]},
                "kind": {"type": "string", "enum": [k.value for k in MemoryKind]},
                "slot": {"type": "string"},
                "value": {"type": "string"},
            },
            "required": ["text", "category", "kind", "slot", "value"],
            "additionalProperties": False,
        },
        "strict": True,
    },
    {
        "name": "forget",
        "description": (
            "Permanently delete a memory (and its older versions) when the user asks you to forget "
            "something. Pass memory_id from a search result if you have one, otherwise an empty string "
            "and a query describing what to forget."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "memory_id": {"type": "string"},
                "query": {"type": "string"},
            },
            "required": ["memory_id", "query"],
            "additionalProperties": False,
        },
        "strict": True,
    },
]

_SPECS = {s["name"]: s for s in TOOL_SPECS}


class ToolInputError(ValueError):
    pass


def _validate(name: str, args: dict[str, Any]) -> None:
    schema = _SPECS[name]["input_schema"]
    unknown = set(args) - set(schema["properties"])
    if unknown:
        raise ToolInputError(f"unknown argument(s): {sorted(unknown)}")
    for key in schema["required"]:
        if key not in args:
            raise ToolInputError(f"missing argument: {key}")
    for key, prop in schema["properties"].items():
        want = {"string": str, "boolean": bool}[prop["type"]]
        if not isinstance(args[key], want):
            raise ToolInputError(f"{key} must be a {prop['type']}")
        if "enum" in prop and args[key] not in prop["enum"]:
            raise ToolInputError(f"{key} must be one of {prop['enum']}")


class MemoryTools:
    def __init__(self, service: MemoryService, user_id: str, token_budget: int | None = None) -> None:
        self._service = service
        self.user_id = user_id
        self._budget = token_budget

    def execute(self, name: str, args: dict[str, Any]) -> tuple[str, bool]:
        """Returns (content, is_error). Errors are reported to the model, not raised."""
        if name not in _SPECS:
            TOOL_CALLS.labels(tool="unknown", status="error").inc()
            return f"unknown tool {name!r}", True
        try:
            _validate(name, args)
            out = getattr(self, f"_{name}")(args)
        except ToolInputError as exc:
            TOOL_CALLS.labels(tool=name, status="invalid").inc()
            return f"invalid input: {exc}", True
        TOOL_CALLS.labels(tool=name, status="ok").inc()
        return json.dumps(out), False

    def _search_memory(self, args: dict[str, Any]) -> dict[str, Any]:
        res = self._service.search(self.user_id, args["query"],
                                   include_history=args["include_history"] or None, token_budget=self._budget)
        return {
            "found": res.found,
            "memories": [
                {"id": s.memory.id, "text": s.memory.text, "category": str(s.memory.category),
                 "status": str(s.memory.status), "valid_from": s.memory.valid_from.date().isoformat(),
                 "valid_to": s.memory.valid_to.date().isoformat() if s.memory.valid_to else None}
                for s in res.items
            ],
            "context_tokens": res.tokens,
        }

    def _save_memory(self, args: dict[str, Any]) -> dict[str, Any]:
        cand = CandidateMemory(
            text=args["text"], category=Category(args["category"]), kind=MemoryKind(args["kind"]),
            slot=args["slot"] or None, value=args["value"] or None, importance=0.8,
        )
        out = self._service.save(self.user_id, cand, source="tool", actor="assistant")
        return out.model_dump()

    def _forget(self, args: dict[str, Any]) -> dict[str, Any]:
        ids = self._service.forget(self.user_id, memory_id=args["memory_id"] or None,
                                   query=args["query"] or None, actor="assistant")
        return {"deleted": len(ids), "memory_ids": ids}
