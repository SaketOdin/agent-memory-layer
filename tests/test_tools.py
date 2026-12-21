import json

from aml.domain import CandidateMemory
from aml.tools import TOOL_SPECS, MemoryTools


def test_specs_are_strict_and_have_no_user_id():
    names = {s["name"] for s in TOOL_SPECS}
    assert names == {"search_memory", "save_memory", "forget"}
    for s in TOOL_SPECS:
        schema = s["input_schema"]
        assert s["strict"] is True and schema["additionalProperties"] is False
        assert set(schema["required"]) == set(schema["properties"])
        assert "user_id" not in schema["properties"]


def test_injected_user_id_is_rejected(env):
    env.service.save("alice", CandidateMemory(text="User has diabetes.", slot="condition", value="diabetes"))
    bob = MemoryTools(env.service, "bob")
    content, is_error = bob.execute("search_memory", {"query": "diabetes", "include_history": True,
                                                      "user_id": "alice"})
    assert is_error and "diabetes" not in content.replace("unknown argument", "")
    content, is_error = bob.execute("search_memory", {"query": "alice diabetes", "include_history": True})
    assert not is_error and json.loads(content)["found"] is False


def test_save_search_forget_roundtrip(env):
    t = MemoryTools(env.service, "u")
    _, err = t.execute("save_memory", {"text": "User's favourite tea is masala chai.", "category": "preference",
                                       "kind": "semantic", "slot": "favourite_tea", "value": "masala chai"})
    assert not err
    data = json.loads(t.execute("search_memory", {"query": "favourite tea", "include_history": False})[0])
    mid = data["memories"][0]["id"]
    out = json.loads(t.execute("forget", {"memory_id": mid, "query": ""})[0])
    assert out["deleted"] == 1
    assert env.service.list_memories("u") == []


def test_invalid_inputs(env):
    t = MemoryTools(env.service, "u")
    assert t.execute("nope", {})[1]
    assert t.execute("search_memory", {"query": "x"})[1]
    assert t.execute("save_memory", {"text": "x", "category": "bogus", "kind": "semantic", "slot": "",
                                     "value": ""})[1]


def test_forget_other_users_memory_id_does_nothing(env):
    out = env.service.save("alice", CandidateMemory(text="User lives in Pune.", slot="home_city", value="Pune"))
    res = json.loads(MemoryTools(env.service, "bob").execute("forget", {"memory_id": out.memory_id, "query": ""})[0])
    assert res["deleted"] == 0 and env.store.get("alice", out.memory_id) is not None
