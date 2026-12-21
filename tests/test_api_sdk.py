import pytest
from fastapi.testclient import TestClient

from aml.api import create_app
from aml.clock import FakeClock
from aml.config import Settings
from aml.container import build_container
from aml.sdk import MemoryAPIError, MemoryClient


@pytest.fixture
def clients():
    settings = Settings(_env_file=None, api_keys="k-alice:alice,k-bob:bob", admin_key="adm")  # type: ignore[call-arg]
    clock = FakeClock()
    app = create_app(build_container(settings, clock=clock))
    with TestClient(app) as http:
        yield (MemoryClient(api_key="k-alice", client=http),  # type: ignore[arg-type]
               MemoryClient(api_key="k-bob", client=http), http, clock)  # type: ignore[arg-type]


def test_auth_required(clients):
    _, _, http, _ = clients
    assert http.get("/v1/memories").status_code == 401
    assert http.get("/healthz").json() == {"status": "ok"}
    assert http.get("/readyz").status_code == 200
    assert "aml_" in http.get("/metrics").text


def test_turns_search_update_history(clients):
    alice, _, _, clock = clients
    alice.add_turn("s1", "I live in Pune.")
    clock.advance(days=10)
    out = alice.add_turn("s2", "I just moved to Bangalore.")
    assert out[0]["action"] == "superseded"
    res = alice.search("where do I live?")
    assert res.found and "Bangalore" in res.context and "Pune" not in res.context
    hist = alice.history(res.items[0].memory["id"])
    assert [h["value"] for h in hist] == ["Pune", "Bangalore"]
    assert "embedding" not in hist[0]


def test_isolation_between_api_keys(clients):
    alice, bob, _, _ = clients
    saved = alice.save("User's secret project is Falcon.", slot="secret_project", value="Falcon")
    assert not bob.search("secret project Falcon").found
    assert bob.list_memories() == []
    with pytest.raises(MemoryAPIError) as e:
        bob.delete(saved["memory_id"])
    assert e.value.status == 404
    assert len(alice.list_memories()) == 1


def test_delete_audit_tombstones_purge(clients):
    alice, _, _, _ = clients
    alice.add_turn("s1", "My phone number is 98200 11111.")
    [m] = alice.list_memories()
    assert m["pii_tags"] == ["phone"]
    assert alice.delete(m["id"]) == [m["id"]]
    assert alice.list_memories() == []
    assert alice.tombstones()[0]["memory_id"] == m["id"]
    actions = [e["action"] for e in alice.audit()]
    assert "memory.created" in actions and "memory.deleted" in actions
    assert all("98200" not in str(e["detail"]) for e in alice.audit())
    alice.add_turn("s2", "I work at Initech.")
    assert alice.purge() == 1 and alice.list_memories() == []


def test_forget_endpoint_and_tools(clients):
    alice, _, http, _ = clients
    alice.add_turn("s1", "My sister's name is Priya.")
    assert len(alice.forget(query="my sister")) == 1
    r = alice.tool("search_memory", {"query": "sister", "include_history": False, "user_id": "bob"})
    assert r["is_error"] is True
    assert http.post("/v1/forget", json={}, headers={"X-API-Key": "k-alice"}).status_code == 422


def test_chat_and_admin_maintenance(clients):
    alice, _, http, _ = clients
    alice.chat("I live in Lisbon.", session_id="a")
    reply = alice.chat("Where do I live?", session_id="b")["reply"]
    assert "Lisbon" in reply
    assert http.post("/admin/maintenance").status_code == 403
    assert http.post("/admin/maintenance", headers={"X-Admin-Key": "adm"}).json()["users"] >= 1
