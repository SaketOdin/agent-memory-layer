from aml.core.retrieval import temporal_intent
from aml.domain import CandidateMemory, Category


def city(name):
    return CandidateMemory(text=f"User lives in {name}.", slot="home_city", value=name, importance=0.8)


def seed(env):
    env.service.save("alice", city("Pune"))
    env.clock.advance(days=30)
    env.service.save("alice", city("Bangalore"))
    env.service.save("alice", CandidateMemory(text="User is vegan.", slot="diet", value="vegan",
                                              category=Category.PREFERENCE))


def test_current_value_only_for_present_tense(env):
    seed(env)
    res = env.service.search("alice", "Where do I live?")
    texts = [s.memory.text for s in res.items]
    assert texts[0] == "User lives in Bangalore." and all("Pune" not in t for t in texts)


def test_past_question_returns_previous_version_first(env):
    seed(env)
    res = env.service.search("alice", "Where did I live before Bangalore?")
    assert res.temporal and res.items[0].memory.value == "Pune"


def test_slot_words_are_searchable(env):
    seed(env)
    assert env.service.search("alice", "What's my diet?").items[0].memory.value == "vegan"


def test_abstains_when_nothing_relevant(env):
    seed(env)
    res = env.service.search("alice", "What is my blood type?")
    assert not res.found and res.context == "" and res.tokens == 0


def test_per_user_isolation(env):
    seed(env)
    assert not env.service.search("bob", "Where do I live?").found


def test_token_budget_limits_context(env):
    places = ["Lonavala", "Matheran", "Rajmachi", "Harishchandragad", "Kalsubai", "Sinhagad", "Torna",
              "Rajgad", "Lohagad", "Visapur", "Korigad", "Tikona"]
    for p in places:
        env.service.save("u", CandidateMemory(text=f"User likes the hiking trail at {p} near the lake.",
                                              category=Category.PREFERENCE))
    small = env.service.search("u", "hiking trail lake", token_budget=40)
    big = env.service.search("u", "hiking trail lake", token_budget=1000, top_k=20)
    assert 1 <= len(small.items) < len(big.items)
    assert small.tokens <= 40


def test_search_tracks_access_and_audits(env):
    seed(env)
    res = env.service.search("alice", "Where do I live?")
    m = env.store.get("alice", res.items[0].memory.id)
    assert m.access_count == 1
    assert env.service.audit_log("alice")[-1].action == "memory.read"


def test_temporal_intent():
    assert temporal_intent("where did I live before?") == (True, True)
    assert temporal_intent("when did I move?") == (True, False)
    assert temporal_intent("where do I live?") == (False, False)
