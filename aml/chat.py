"""A conversation: the assistant answers (read path via tools), then the write path runs."""

from __future__ import annotations

from typing import Any, Protocol

from pydantic import BaseModel

from aml.domain import TurnInput, WriteOutcome, new_id
from aml.service import MemoryService
from aml.tools import MemoryTools


class Assistant(Protocol):
    def respond(self, messages: list[dict[str, Any]], tools: MemoryTools) -> str: ...


class ChatReply(BaseModel):
    reply: str
    writes: list[WriteOutcome]


class ChatSession:
    def __init__(self, service: MemoryService, assistant: Assistant, user_id: str,
                 session_id: str | None = None, token_budget: int | None = None) -> None:
        self.service = service
        self.assistant = assistant
        self.user_id = user_id
        self.session_id = session_id or new_id()
        self.tools = MemoryTools(service, user_id, token_budget)
        self.messages: list[dict[str, Any]] = []

    def send(self, text: str) -> ChatReply:
        self.messages.append({"role": "user", "content": text})
        reply = self.assistant.respond(self.messages, self.tools)
        if not self.messages or self.messages[-1].get("role") != "assistant":
            self.messages.append({"role": "assistant", "content": reply})
        writes = self.service.remember_turn(TurnInput(
            user_id=self.user_id, session_id=self.session_id, user_text=text, assistant_text=reply,
        ))
        return ChatReply(reply=reply, writes=writes)
