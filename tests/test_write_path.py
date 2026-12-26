import pytest

from aml.domain import CandidateMemory, Category, Extraction, ForgetRequest, MemoryKind, Status, TurnInput


def city(name):
    return CandidateMemory(text=f"User lives in {name}.", slot="home_city", value=name, importance=0.8)


def test_create_then_reinforce_same_value(env):
    a = env.service.save("u", city("Pune"), source="extracted")
    b = env.service.save("u", city("pune"), source="extracted")
    assert a.action == "created" and b.action == "reinforced" and b.memory_id == a.memory_id
    [m] = env.service.list_memories("u")
    assert m.reinforcement == 1


def test_supersede_keeps_history_with_timestamps(env):
    old = env.service.save("u", city("Pune"))
    env.clock.advance(days=30)
    new = env.service.save("u", city("Bangalore"))
    assert new.action == "superseded" and new.replaced_ids == [old.memory_id]
    hist = env.service.history("u", new.memory_id)
    assert [m.value for m in hist] == ["Pune", "Bangalore"]
    assert hist[0].status is Status.SUPERSEDED and hist[0].valid_to == env.clock.now()
    assert hist[0].superseded_by == new.memory_id and hist[1].supersedes == old.memory_id
    assert hist[1].status is Status.ACTIVE


def test_unslotted_near_duplicate_is_deduped(env):
    c = CandidateMemory(text="User likes hiking in the mountains.", category=Category.PREFERENCE)
    env.service.save("u", c)
    out = env.service.save("u", c.model_copy())
    assert out.action == "reinforced"
    assert len(env.service.list_memories("u")) == 1


@pytest.mark.parametrize(("old", "new"), [
    ("User is allergic to peanuts", "User is not allergic to peanuts"),
    ("User isn't allergic to peanuts", "User is allergic to peanuts"),
    ("User takes atenolol 50 mg every morning for blood pressure",
     "User takes atenolol 25 mg every morning for blood pressure"),
    ("User has 2 kids at the primary school in town", "User has 3 kids at the primary school in town"),
    ("User must send the weekly status report to the finance team every Monday",
     "User must send the weekly status report to the finance team every Friday"),
])
def test_changed_fact_is_not_dropped_as_a_duplicate(env, old, new):
    env.service.save("u", CandidateMemory(text=old, category=Category.FACT))
    out = env.service.save("u", CandidateMemory(text=new, category=Category.FACT))
    assert out.action == "created"
    assert {m.text for m in env.service.list_memories("u")} == {old, new}


def test_blocked_pii_is_never_stored_or_audited_with_content(env):
    text = "User's PAN is " + "ABCDE" + "1234" + "F"
    out = env.service.save("u", CandidateMemory(text=text))
    assert out.action == "blocked_pii"
    assert env.service.list_memories("u") == []
    assert all(text not in str(e.detail) for e in env.service.audit_log("u"))


def test_forget_slot_deletes_whole_chain_with_tombstones_and_audit(env):
    env.service.save("u", city("Pune"))
    env.clock.advance(days=1)
    env.service.save("u", city("Bangalore"))
    outs = env.service.apply_extraction("u", Extraction(forget=[ForgetRequest(slot="home_city")]))
    assert outs[0].action == "forgotten" and len(outs[0].replaced_ids) == 2
    assert env.service.list_memories("u") == []
    assert len(env.service.tombstones("u")) == 2
    deleted = [e for e in env.service.audit_log("u") if e.action == "memory.deleted"]
    assert len(deleted) == 2 and all("Pune" not in str(e.detail) for e in deleted)


def test_tombstone_blocks_replay_but_not_new_statement(env):
    observed_then = env.clock.now()
    env.service.save("u", city("Pune"))
    env.clock.advance(days=1)
    env.service.forget("u", query="where user lives")
    env.clock.advance(days=1)
    replay = env.service.apply_extraction("u", Extraction(memories=[city("Pune")]), observed_at=observed_then)
    assert replay[0].action == "skipped_tombstone"
    fresh = env.service.apply_extraction("u", Extraction(memories=[city("Pune")]))
    assert fresh[0].action == "created"


def test_forget_query_needs_a_strong_match(env):
    env.service.save("u", CandidateMemory(text="User's name is Saket.", slot="name", value="Saket"))
    env.service.save("u", CandidateMemory(text="User's sister is named Priya.", slot="sister_name", value="Priya",
                                          category=Category.RELATIONSHIP))
    deleted = env.service.forget("u", query="my sister's name")
    remaining = [m.value for m in env.service.list_memories("u")]
    assert len(deleted) == 1 and remaining == ["Saket"]
    assert env.service.forget("u", query="my blood type") == []


def test_remember_turn_uses_extractor_and_known_slots(env):
    env.service.remember_turn(TurnInput(user_id="u", session_id="s", user_text="I live in Pune."))
    env.clock.advance(days=3)
    outs = env.service.remember_turn(TurnInput(user_id="u", session_id="s", user_text="I just moved to Bangalore."))
    assert outs[0].action == "superseded"


def test_episodic_kind_kept(env):
    out = env.service.save("u", CandidateMemory(text="User had an interview.", kind=MemoryKind.EPISODIC,
                                                category=Category.EVENT))
    assert env.store.get("u", out.memory_id).kind is MemoryKind.EPISODIC
