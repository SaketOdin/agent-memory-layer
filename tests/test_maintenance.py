from aml.domain import CandidateMemory, Category, MemoryKind, Status


def test_unreinforced_episodic_memory_decays_to_archived(env):
    ev = env.service.save("u", CandidateMemory(text="User made pancakes.", kind=MemoryKind.EPISODIC,
                                               category=Category.EVENT, importance=0.2))
    fact = env.service.save("u", CandidateMemory(text="User lives in Pune.", slot="home_city", value="Pune",
                                                 importance=0.2))
    env.clock.advance(days=200)
    report = env.service.run_maintenance()
    assert report.archived == 1
    assert env.store.get("u", ev.memory_id).status is Status.ARCHIVED
    assert env.store.get("u", fact.memory_id).status is Status.ACTIVE  # semantic memories don't decay
    assert not env.service.search("u", "pancakes").found


def test_reinforcement_revives_archived_memory(env):
    c = CandidateMemory(text="User made pancakes.", kind=MemoryKind.EPISODIC, category=Category.EVENT,
                        importance=0.2)
    out = env.service.save("u", c)
    env.clock.advance(days=200)
    env.service.run_maintenance()
    again = env.service.save("u", c.model_copy())
    assert again.memory_id == out.memory_id
    assert env.store.get("u", out.memory_id).status is Status.ACTIVE


def test_retention_by_pii_tag_hard_deletes_with_tombstone(env):
    out = env.service.save("u", CandidateMemory(text="User has asthma.", slot="condition", value="asthma",
                                                importance=0.9))
    env.clock.advance(days=89)
    assert env.service.run_maintenance().deleted_retention == 0
    env.clock.advance(days=2)
    assert env.service.run_maintenance().deleted_retention == 1  # health:90
    assert env.store.get("u", out.memory_id) is None
    assert env.service.tombstones("u")[0].reason == "retention"
