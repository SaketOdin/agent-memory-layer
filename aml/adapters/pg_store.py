"""Postgres + pgvector ``MemoryStore`` (SQLAlchemy Core, psycopg 3).

Candidate generation runs in the database: an HNSW cosine top-N on ``embedding`` unioned with a
``tsvector`` keyword match. Final scoring happens in ``aml.core.retrieval`` so both adapters
rank identically (docs/adr/0003-retrieval-scoring.md). Every statement filters on ``user_id``.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import Any

from pgvector.sqlalchemy import Vector
from sqlalchemy import (
    JSON,
    BigInteger,
    Column,
    DateTime,
    Engine,
    Float,
    Index,
    Integer,
    MetaData,
    String,
    Table,
    Text,
    and_,
    create_engine,
    delete,
    func,
    insert,
    select,
    text,
    update,
)
from sqlalchemy.dialects.postgresql import JSONB

from aml.domain import AuditEvent, Category, Memory, MemoryKind, Status, Tombstone


def build_tables(dim: int) -> tuple[MetaData, Table, Table, Table]:
    md = MetaData()
    memories = Table(
        "aml_memories", md,
        Column("id", String(32), primary_key=True),
        Column("user_id", String(128), nullable=False),
        Column("text", Text, nullable=False),
        Column("kind", String(16), nullable=False),
        Column("category", String(16), nullable=False),
        Column("slot", String(128)),
        Column("value", Text),
        Column("importance", Float, nullable=False),
        Column("pii_tags", JSON().with_variant(JSONB(), "postgresql"), nullable=False),
        Column("status", String(16), nullable=False),
        Column("created_at", DateTime(timezone=True), nullable=False),
        Column("valid_from", DateTime(timezone=True), nullable=False),
        Column("valid_to", DateTime(timezone=True)),
        Column("last_seen_at", DateTime(timezone=True), nullable=False),
        Column("last_accessed_at", DateTime(timezone=True)),
        Column("access_count", Integer, nullable=False, default=0),
        Column("reinforcement", Integer, nullable=False, default=0),
        Column("supersedes", String(32)),
        Column("superseded_by", String(32)),
        Column("source", String(32), nullable=False),
        Column("session_id", String(128)),
        Column("embedding", Vector(dim), nullable=False),
        Index("ix_aml_mem_user_status", "user_id", "status"),
        Index("ix_aml_mem_user_slot", "user_id", "slot"),
        Index(
            "ix_aml_mem_embedding", "embedding", postgresql_using="hnsw",
            postgresql_ops={"embedding": "vector_cosine_ops"},
        ),
        Index(
            "ix_aml_mem_fts",
            text("to_tsvector('simple', text || ' ' || replace(coalesce(slot, ''), '_', ' '))"),
            postgresql_using="gin",
        ),
    )
    tombstones = Table(
        "aml_tombstones", md,
        Column("user_id", String(128), primary_key=True),
        Column("memory_id", String(32), primary_key=True),
        Column("content_hash", String(64), nullable=False, index=True),
        Column("deleted_at", DateTime(timezone=True), nullable=False),
        Column("reason", String(64), nullable=False),
    )
    audit = Table(
        "aml_audit", md,
        Column("seq", BigInteger().with_variant(Integer, "sqlite"), primary_key=True, autoincrement=True),
        Column("id", String(32), nullable=False, unique=True),
        Column("user_id", String(128), nullable=False, index=True),
        Column("action", String(64), nullable=False),
        Column("memory_id", String(32)),
        Column("actor", String(128), nullable=False),
        Column("at", DateTime(timezone=True), nullable=False),
        Column("detail", JSON().with_variant(JSONB(), "postgresql"), nullable=False),
    )
    return md, memories, tombstones, audit


def _sqlalchemy_url(url: str) -> str:
    if url.startswith("postgresql://"):
        return "postgresql+psycopg://" + url[len("postgresql://"):]
    return url


def _row_to_memory(row: Any) -> Memory:
    m = row._mapping
    return Memory(
        id=m["id"], user_id=m["user_id"], text=m["text"], kind=MemoryKind(m["kind"]),
        category=Category(m["category"]), slot=m["slot"], value=m["value"],
        importance=m["importance"], pii_tags=list(m["pii_tags"] or []), status=Status(m["status"]),
        created_at=m["created_at"], valid_from=m["valid_from"], valid_to=m["valid_to"],
        last_seen_at=m["last_seen_at"], last_accessed_at=m["last_accessed_at"],
        access_count=m["access_count"], reinforcement=m["reinforcement"], supersedes=m["supersedes"],
        superseded_by=m["superseded_by"], source=m["source"], session_id=m["session_id"],
        embedding=[float(x) for x in m["embedding"]],
    )


def _memory_row(memory: Memory) -> dict[str, Any]:
    row = memory.model_dump(mode="python")
    for key in ("kind", "category", "status"):
        row[key] = str(row[key])
    return row


class PostgresStore:
    def __init__(self, database_url: str, dim: int, engine: Engine | None = None) -> None:
        self._engine = engine or create_engine(_sqlalchemy_url(database_url), pool_pre_ping=True)
        self.dim = dim
        self.metadata, self.memories, self.tombstones, self.audit = build_tables(dim)

    def start(self) -> None:
        with self._engine.begin() as conn:
            conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
        self.metadata.create_all(self._engine)

    def close(self) -> None:
        self._engine.dispose()

    def drop_all(self) -> None:  # test helper
        self.metadata.drop_all(self._engine)

    # --- memories -------------------------------------------------------------------------
    def add(self, memory: Memory) -> None:
        with self._engine.begin() as conn:
            conn.execute(insert(self.memories).values(**_memory_row(memory)))

    def update(self, memory: Memory) -> None:
        t = self.memories
        row = _memory_row(memory)
        row.pop("id")
        row.pop("user_id")
        with self._engine.begin() as conn:
            res = conn.execute(
                update(t).where(and_(t.c.id == memory.id, t.c.user_id == memory.user_id)).values(**row)
            )
            if res.rowcount == 0:
                raise KeyError(memory.id)

    def get(self, user_id: str, memory_id: str) -> Memory | None:
        t = self.memories
        with self._engine.connect() as conn:
            row = conn.execute(select(t).where(and_(t.c.user_id == user_id, t.c.id == memory_id))).first()
        return _row_to_memory(row) if row else None

    def list_memories(self, user_id: str, statuses: Iterable[Status] | None = None) -> list[Memory]:
        t = self.memories
        stmt = select(t).where(t.c.user_id == user_id)
        if statuses is not None:
            stmt = stmt.where(t.c.status.in_([str(s) for s in statuses]))
        with self._engine.connect() as conn:
            rows = conn.execute(stmt.order_by(t.c.created_at)).all()
        return [_row_to_memory(r) for r in rows]

    def find_by_slot(self, user_id: str, slot: str, statuses: Iterable[Status]) -> list[Memory]:
        t = self.memories
        stmt = select(t).where(
            and_(t.c.user_id == user_id, t.c.slot == slot, t.c.status.in_([str(s) for s in statuses]))
        )
        with self._engine.connect() as conn:
            return [_row_to_memory(r) for r in conn.execute(stmt.order_by(t.c.created_at)).all()]

    def vector_stmt(self, user_id: str, query_vec: Sequence[float], limit: int,
                    statuses: Iterable[Status]) -> Any:
        t = self.memories
        return (
            select(t)
            .where(and_(t.c.user_id == user_id, t.c.status.in_([str(s) for s in statuses])))
            .order_by(t.c.embedding.cosine_distance(list(query_vec)))
            .limit(limit)
        )

    def keyword_stmt(self, user_id: str, query_terms: Sequence[str], limit: int,
                     statuses: Iterable[Status]) -> Any:
        t = self.memories
        # Terms are already alphanumeric stems; prefix-match them so "liv" finds "lives".
        query = " | ".join(f"{term}:*" for term in query_terms)
        tsq = func.to_tsquery("simple", query)
        searchable = t.c.text + " " + func.replace(func.coalesce(t.c.slot, ""), "_", " ")
        tsv = func.to_tsvector("simple", searchable)  # matches the GIN expression index
        return (
            select(t)
            .where(and_(t.c.user_id == user_id, t.c.status.in_([str(s) for s in statuses]), tsv.op("@@")(tsq)))
            .order_by(func.ts_rank(tsv, tsq).desc())
            .limit(limit)
        )

    def candidates(
        self,
        user_id: str,
        query_vec: Sequence[float],
        query_terms: Sequence[str],
        limit: int,
        statuses: Iterable[Status],
    ) -> list[Memory]:
        statuses = list(statuses)
        out: dict[str, Memory] = {}
        with self._engine.connect() as conn:
            for row in conn.execute(self.vector_stmt(user_id, query_vec, limit, statuses)).all():
                m = _row_to_memory(row)
                out[m.id] = m
            if query_terms:
                for row in conn.execute(self.keyword_stmt(user_id, query_terms, limit, statuses)).all():
                    m = _row_to_memory(row)
                    out.setdefault(m.id, m)
        return list(out.values())

    def hard_delete(self, user_id: str, memory_id: str) -> bool:
        t = self.memories
        with self._engine.begin() as conn:
            res = conn.execute(delete(t).where(and_(t.c.user_id == user_id, t.c.id == memory_id)))
        return bool(res.rowcount)

    # --- tombstones -----------------------------------------------------------------------
    def add_tombstone(self, tombstone: Tombstone) -> None:
        with self._engine.begin() as conn:
            conn.execute(insert(self.tombstones).values(**tombstone.model_dump()))

    def find_tombstone(self, user_id: str, content_hash: str) -> Tombstone | None:
        t = self.tombstones
        with self._engine.connect() as conn:
            row = conn.execute(
                select(t).where(and_(t.c.user_id == user_id, t.c.content_hash == content_hash))
                .order_by(t.c.deleted_at.desc()).limit(1)
            ).first()
        return Tombstone(**dict(row._mapping)) if row else None

    def list_tombstones(self, user_id: str) -> list[Tombstone]:
        t = self.tombstones
        with self._engine.connect() as conn:
            rows = conn.execute(select(t).where(t.c.user_id == user_id).order_by(t.c.deleted_at)).all()
        return [Tombstone(**dict(r._mapping)) for r in rows]

    # --- audit ----------------------------------------------------------------------------
    def append_audit(self, event: AuditEvent) -> None:
        with self._engine.begin() as conn:
            conn.execute(insert(self.audit).values(**event.model_dump(mode="json") | {"at": event.at}))

    def list_audit(self, user_id: str) -> list[AuditEvent]:
        t = self.audit
        with self._engine.connect() as conn:
            rows = conn.execute(select(t).where(t.c.user_id == user_id).order_by(t.c.seq)).all()
        out = []
        for r in rows:
            m = dict(r._mapping)
            m.pop("seq", None)
            out.append(AuditEvent(**m))
        return out

    def users(self) -> list[str]:
        t = self.memories
        with self._engine.connect() as conn:
            return [r[0] for r in conn.execute(select(t.c.user_id).distinct().order_by(t.c.user_id)).all()]

