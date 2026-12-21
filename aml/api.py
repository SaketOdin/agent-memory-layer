"""FastAPI service. The user is always derived from the API key - never from a path or body."""

from __future__ import annotations

import time
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from typing import Annotated, Any

from fastapi import Depends, FastAPI, Header, HTTPException, Request, Response
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from pydantic import BaseModel, Field

from aml.chat import ChatSession
from aml.container import Container
from aml.domain import CandidateMemory, Category, MemoryKind, TurnInput, WriteOutcome
from aml.observability import HTTP_LATENCY, HTTP_REQUESTS
from aml.tools import MemoryTools


class TurnRequest(BaseModel):
    session_id: str = Field(min_length=1, max_length=128)
    user_text: str = Field(min_length=1, max_length=20_000)
    assistant_text: str = Field(default="", max_length=50_000)


class SearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=2_000)
    include_history: bool | None = None
    top_k: int | None = Field(default=None, ge=1, le=50)
    token_budget: int | None = Field(default=None, ge=16, le=8_000)


class SaveRequest(BaseModel):
    text: str = Field(min_length=1, max_length=2_000)
    category: Category = Category.FACT
    kind: MemoryKind = MemoryKind.SEMANTIC
    slot: str | None = Field(default=None, max_length=128)
    value: str | None = Field(default=None, max_length=1_000)
    importance: float = Field(default=0.7, ge=0, le=1)


class ForgetBody(BaseModel):
    memory_id: str | None = None
    query: str | None = Field(default=None, max_length=2_000)


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=20_000)
    session_id: str | None = None


def current_user(request: Request, x_api_key: Annotated[str | None, Header()] = None) -> str:
    user = request.app.state.principals.get(x_api_key or "")
    if user is None:
        raise HTTPException(status_code=401, detail="invalid or missing X-API-Key")
    return str(user)


def require_admin(request: Request, x_admin_key: Annotated[str | None, Header()] = None) -> None:
    if not x_admin_key or x_admin_key != request.app.state.container.settings.admin_key:
        raise HTTPException(status_code=403, detail="admin key required")


User = Annotated[str, Depends(current_user)]


def create_app(container: Container) -> FastAPI:
    service = container.service
    sessions: dict[tuple[str, str], ChatSession] = {}

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        container.start()
        yield
        container.close()

    app = FastAPI(title="agent-memory-layer", version="0.1.0", lifespan=lifespan)
    app.state.container = container
    app.state.principals = container.settings.principals()

    @app.middleware("http")
    async def metrics_mw(request: Request, call_next: Callable[[Request], Awaitable[Response]]) -> Response:
        start = time.perf_counter()
        response = await call_next(request)
        route = request.scope.get("route")
        path = getattr(route, "path", "unmatched")
        HTTP_REQUESTS.labels(route=path, method=request.method, status=str(response.status_code)).inc()
        HTTP_LATENCY.labels(route=path).observe(time.perf_counter() - start)
        return response

    @app.get("/healthz")
    def healthz() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/readyz")
    def readyz() -> dict[str, str]:
        container.store.users()  # touches the store (DB round-trip for Postgres)
        return {"status": "ready"}

    @app.get("/metrics")
    def metrics() -> Response:
        return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)

    @app.post("/v1/turns")
    def ingest_turn(body: TurnRequest, user: User) -> list[WriteOutcome]:
        return service.remember_turn(TurnInput(user_id=user, **body.model_dump()))

    @app.post("/v1/search")
    def search(body: SearchRequest, user: User) -> dict[str, Any]:
        res = service.search(user, body.query, include_history=body.include_history, top_k=body.top_k,
                             token_budget=body.token_budget, actor="api")
        return {
            "found": res.found, "temporal": res.temporal, "context": res.context, "tokens": res.tokens,
            "items": [{"memory": s.memory.public(), "score": s.score, "components": s.components}
                      for s in res.items],
        }

    @app.get("/v1/memories")
    def list_memories(user: User, include_inactive: bool = True) -> list[dict[str, Any]]:
        return [m.public() for m in service.list_memories(user, include_inactive)]

    @app.post("/v1/memories", status_code=201)
    def save_memory(body: SaveRequest, user: User) -> WriteOutcome:
        return service.save(user, CandidateMemory(**body.model_dump()), source="api", actor="user")

    @app.get("/v1/memories/{memory_id}/history")
    def memory_history(memory_id: str, user: User) -> list[dict[str, Any]]:
        chain = service.history(user, memory_id)
        if not chain:
            raise HTTPException(status_code=404, detail="memory not found")
        return [m.public() for m in chain]

    @app.delete("/v1/memories/{memory_id}")
    def delete_memory(memory_id: str, user: User, cascade: bool = True) -> dict[str, Any]:
        ids = (service.forget(user, memory_id=memory_id, actor="user") if cascade
               else service.delete_memory(user, memory_id))
        if not ids:
            raise HTTPException(status_code=404, detail="memory not found")
        return {"deleted": ids}

    @app.post("/v1/forget")
    def forget(body: ForgetBody, user: User) -> dict[str, Any]:
        if not body.memory_id and not body.query:
            raise HTTPException(status_code=422, detail="memory_id or query required")
        return {"deleted": service.forget(user, memory_id=body.memory_id, query=body.query, actor="user")}

    @app.get("/v1/audit")
    def audit(user: User) -> list[dict[str, Any]]:
        return [e.model_dump(mode="json") for e in service.audit_log(user)]

    @app.get("/v1/tombstones")
    def tombstones(user: User) -> list[dict[str, Any]]:
        return [t.model_dump(mode="json") for t in service.tombstones(user)]

    @app.delete("/v1/me")
    def purge(user: User) -> dict[str, int]:
        for key in [k for k in sessions if k[0] == user]:
            del sessions[key]
        return {"deleted": service.purge_user(user)}

    @app.post("/v1/tools/{name}")
    def run_tool(name: str, args: dict[str, Any], user: User) -> dict[str, Any]:
        content, is_error = MemoryTools(service, user).execute(name, args)
        return {"content": content, "is_error": is_error}

    @app.post("/v1/chat")
    def chat(body: ChatRequest, user: User) -> dict[str, Any]:
        sid = body.session_id or "default"
        session = sessions.get((user, sid))
        if session is None:
            session = sessions[(user, sid)] = ChatSession(service, container.assistant, user, sid)
        out = session.send(body.message)
        return {"session_id": sid, "reply": out.reply, "writes": [w.model_dump() for w in out.writes]}

    @app.post("/admin/maintenance", dependencies=[Depends(require_admin)])
    def maintenance() -> dict[str, int]:
        return service.run_maintenance().model_dump()

    return app
