"""Postgres adapter: SQL shape (always) and a real round-trip (needs AML_TEST_DATABASE_URL)."""

import os
from datetime import UTC, datetime, timedelta

import pytest
from sqlalchemy.dialects import postgresql
from sqlalchemy.schema import CreateIndex, CreateTable

from aml.adapters.pg_store import PostgresStore, _sqlalchemy_url
from aml.domain import Status

DB_URL = os.environ.get("AML_TEST_DATABASE_URL")


def _compile(stmt) -> str:
    return str(stmt.compile(dialect=postgresql.dialect()))


def test_url_uses_psycopg3():
    assert _sqlalchemy_url("postgresql://u:p@h/db").startswith("postgresql+psycopg://")


def test_ddl_has_vector_hnsw_and_fts_indexes():
    store = PostgresStore("postgresql://x:y@localhost/none", dim=8)
    ddl = _compile(CreateTable(store.memories))
    assert "VECTOR(8)" in ddl
    idx = {str(i.name): _compile(CreateIndex(i)) for i in store.memories.indexes}
    assert "hnsw" in idx["ix_aml_mem_embedding"] and "vector_cosine_ops" in idx["ix_aml_mem_embedding"]
    assert "to_tsvector" in idx["ix_aml_mem_fts"]


def test_queries_always_filter_by_user():
    store = PostgresStore("postgresql://x:y@localhost/none", dim=4)
    v = _compile(store.vector_stmt("alice", [0.1, 0.2, 0.3, 0.4], 5, [Status.ACTIVE]))
    k = _compile(store.keyword_stmt("alice", ["liv", "pune"], 5, [Status.ACTIVE]))
    for sql in (v, k):
        assert "aml_memories.user_id = %(user_id_1)s" in sql
    assert "<=>" in v and "to_tsquery" in k


@pytest.fixture
def pg():
    if not DB_URL:
        if os.environ.get("AML_REQUIRE_PG") == "1":
            pytest.fail("AML_REQUIRE_PG=1 but AML_TEST_DATABASE_URL is not set")
        pytest.skip("AML_TEST_DATABASE_URL not set")
    store = PostgresStore(DB_URL, dim=256)
    store.start()
    store.drop_all()
    store.start()
    yield store
    store.drop_all()
    store.close()


def test_pg_roundtrip_through_service(pg, settings):
    from aml.adapters.embeddings import HashingEmbedder
    from aml.clock import FakeClock
    from aml.container import build_service
    from aml.domain import CandidateMemory
    from aml.llm.fake import RuleBasedExtractor

    clock = FakeClock(datetime(2026, 1, 1, tzinfo=UTC))
    svc = build_service(settings, pg, HashingEmbedder(256), RuleBasedExtractor(), clock)
    svc.save("alice", CandidateMemory(text="User lives in Pune.", slot="home_city", value="Pune"))
    clock.set(clock.now() + timedelta(days=5))
    out = svc.save("alice", CandidateMemory(text="User lives in Bangalore.", slot="home_city", value="Bangalore"))
    assert out.action == "superseded"
    assert svc.search("alice", "where do I live?").items[0].memory.value == "Bangalore"
    assert svc.search("alice", "where did I live before?").items[0].memory.value == "Pune"
    assert not svc.search("bob", "where do I live?").found
    deleted = svc.forget("alice", memory_id=out.memory_id)
    assert len(deleted) == 2 and svc.list_memories("alice") == []
    assert len(pg.list_tombstones("alice")) == 2
    assert pg.find_tombstone("alice", pg.list_tombstones("alice")[0].content_hash) is not None
    assert [e.action for e in pg.list_audit("alice")][-1] == "memory.deleted"
