"""Python SDK for the memory service.

    from aml.sdk import MemoryClient
    with MemoryClient("http://localhost:8000", api_key="...") as mem:
        mem.add_turn("s1", "I just moved to Bangalore")
        print(mem.search("where do I live?").context)

``client`` accepts any ``httpx.Client`` (e.g. FastAPI's ``TestClient``) for testing.
"""

from __future__ import annotations

from types import TracebackType
from typing import Any

import httpx
from pydantic import BaseModel


class MemoryAPIError(RuntimeError):
    def __init__(self, status: int, detail: Any) -> None:
        super().__init__(f"HTTP {status}: {detail}")
        self.status = status
        self.detail = detail


class SearchHit(BaseModel):
    memory: dict[str, Any]
    score: float
    components: dict[str, float]


class SearchResponse(BaseModel):
    found: bool
    temporal: bool
    context: str
    tokens: int
    items: list[SearchHit]


class MemoryClient:
    def __init__(self, base_url: str = "http://localhost:8000", api_key: str = "", *,
                 timeout: float = 30.0, client: httpx.Client | None = None) -> None:
        self._owns = client is None
        self._http = client or httpx.Client(base_url=base_url, timeout=timeout)
        self._headers = {"X-API-Key": api_key}

    def __enter__(self) -> MemoryClient:
        return self

    def __exit__(self, exc_type: type[BaseException] | None, exc: BaseException | None,
                 tb: TracebackType | None) -> None:
        self.close()

    def close(self) -> None:
        if self._owns:
            self._http.close()

    def _req(self, method: str, path: str, **kw: Any) -> Any:
        resp = self._http.request(method, path, headers=self._headers, **kw)
        if resp.status_code >= 400:
            try:
                detail = resp.json().get("detail")
            except ValueError:
                detail = resp.text
            raise MemoryAPIError(resp.status_code, detail)
        return resp.json()

    def add_turn(self, session_id: str, user_text: str, assistant_text: str = "") -> list[dict[str, Any]]:
        body = {"session_id": session_id, "user_text": user_text, "assistant_text": assistant_text}
        result: list[dict[str, Any]] = self._req("POST", "/v1/turns", json=body)
        return result

    def search(self, query: str, *, include_history: bool | None = None, top_k: int | None = None,
               token_budget: int | None = None) -> SearchResponse:
        body = {"query": query, "include_history": include_history, "top_k": top_k,
                "token_budget": token_budget}
        return SearchResponse.model_validate(self._req("POST", "/v1/search", json=body))

    def save(self, text: str, *, category: str = "fact", kind: str = "semantic", slot: str | None = None,
             value: str | None = None, importance: float = 0.7) -> dict[str, Any]:
        body = {"text": text, "category": category, "kind": kind, "slot": slot, "value": value,
                "importance": importance}
        result: dict[str, Any] = self._req("POST", "/v1/memories", json=body)
        return result

    def list_memories(self, include_inactive: bool = True) -> list[dict[str, Any]]:
        result: list[dict[str, Any]] = self._req(
            "GET", "/v1/memories", params={"include_inactive": str(include_inactive).lower()})
        return result

    def history(self, memory_id: str) -> list[dict[str, Any]]:
        result: list[dict[str, Any]] = self._req("GET", f"/v1/memories/{memory_id}/history")
        return result

    def delete(self, memory_id: str, *, cascade: bool = True) -> list[str]:
        out = self._req("DELETE", f"/v1/memories/{memory_id}", params={"cascade": str(cascade).lower()})
        return list(out["deleted"])

    def forget(self, *, query: str | None = None, memory_id: str | None = None) -> list[str]:
        out = self._req("POST", "/v1/forget", json={"query": query, "memory_id": memory_id})
        return list(out["deleted"])

    def audit(self) -> list[dict[str, Any]]:
        result: list[dict[str, Any]] = self._req("GET", "/v1/audit")
        return result

    def tombstones(self) -> list[dict[str, Any]]:
        result: list[dict[str, Any]] = self._req("GET", "/v1/tombstones")
        return result

    def purge(self) -> int:
        return int(self._req("DELETE", "/v1/me")["deleted"])

    def tool(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        result: dict[str, Any] = self._req("POST", f"/v1/tools/{name}", json=args)
        return result

    def chat(self, message: str, session_id: str | None = None) -> dict[str, Any]:
        result: dict[str, Any] = self._req("POST", "/v1/chat", json={"message": message,
                                                                       "session_id": session_id})
        return result
