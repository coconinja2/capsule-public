from capsule.cognitive import CognitiveMemoryEngine
from capsule.events import EventStore


def test_surprise_does_not_retrieve_unrelated_episode():
    with EventStore() as store:
        memory = CognitiveMemoryEngine(store)
        memory.observe(agent_id="a", session_id="s", text="astronomy telescope", prediction_error=1)
        assert not memory.recall("banana", agent_id="a", session_id="s").episodes


def test_associative_expansion_reaches_episode_without_query_overlap():
    with EventStore() as store:
        memory = CognitiveMemoryEngine(store)
        first = memory.observe(agent_id="a", session_id="s", text="telescope", entities=["observatory"], goal="research")
        second = memory.observe(agent_id="a", session_id="s", text="calibration", entities=["observatory"], goal="research")
        direct = memory.recall("telescope", agent_id="a", session_id="s", max_iterations=1)
        expanded = memory.recall("telescope", agent_id="a", session_id="s", max_iterations=3)
        assert [e.episode_id for e in direct.episodes] == [first.episode_id]
        assert second.episode_id in {e.episode_id for e in expanded.episodes}


def test_event_boundaries_and_surprise_are_recorded():
    store = EventStore(); memory = CognitiveMemoryEngine(store)
    first = memory.observe(
        agent_id="a", session_id="s", text="Return the blue shirt",
        goal="returns", entities=["shirt"], event_time="2024-01-01",
    )
    second = memory.observe(
        agent_id="a", session_id="s", text="Prepare the Python deployment",
        goal="deployment", entities=["service"], event_time="2024-01-02",
        prediction_error=0.8,
    )
    assert first.boundary_reasons == ["stream_start"]
    assert {"goal_change", "entity_change", "context_change", "time_change", "prediction_error"} <= set(second.boundary_reasons)
    assert second.surprise >= 0.8


def test_pattern_separated_binding_resolves_exact_key():
    store = EventStore(); memory = CognitiveMemoryEngine(store)
    memory.observe(agent_id="a", session_id="s", text="magic key one", bindings={"lying-egghead": "2891524"})
    memory.observe(agent_id="a", session_id="s", text="magic key two", bindings={"target-key": "c2baf0e0"})
    trace = memory.recall("What is the value for target-key?", agent_id="a", session_id="s")
    answer = memory.answer(trace)
    assert answer.operation == "binding"
    assert answer.answer == "c2baf0e0"


def test_multi_episode_count_uses_structured_workspace():
    store = EventStore(); memory = CognitiveMemoryEngine(store)
    for item in ("shirt", "headphones", "shoes"):
        memory.observe(
            agent_id="a", session_id="s", text=f"I need to return my {item}",
            goal="returns", entities=[item], facts=[{"subject": "user", "relation": "return_item", "value": item}],
        )
    trace = memory.recall("How many return items did I have?", agent_id="a", session_id="s")
    answer = memory.answer(trace)
    assert answer.operation == "count"
    assert answer.answer == 3
    assert len(answer.evidence_episode_ids) == 3


def test_consolidation_tracks_current_and_superseded_state():
    store = EventStore(); memory = CognitiveMemoryEngine(store)
    memory.observe(
        agent_id="a", session_id="s", text="I lead five engineers", event_time="2024-01-01",
        facts=[{"subject": "user", "relation": "team_size", "value": 5, "valid_at": "2024-01-01"}],
    )
    memory.observe(
        agent_id="a", session_id="s", text="The team is now two", event_time="2024-03-01",
        facts=[{"subject": "user", "relation": "team_size", "value": 2, "valid_at": "2024-03-01"}],
    )
    consolidated = memory.consolidate(agent_id="a", session_id="s")
    assert consolidated[0].value == 2
    assert consolidated[0].superseded_values == [5]
    answer = memory.answer(memory.recall("What is my team size?", agent_id="a", session_id="s"))
    assert answer.answer == 2
    assert answer.operation == "current_state"


def test_temporal_difference_and_personal_best_operators():
    store = EventStore(); memory = CognitiveMemoryEngine(store)
    memory.observe(agent_id="a", session_id="s", text="Visited MoMA", entities=["museum"], event_time="2023-01-15")
    memory.observe(agent_id="a", session_id="s", text="Visited the Met", entities=["museum"], event_time="2023-01-22")
    elapsed = memory.answer(memory.recall("How many days passed between the museum visits?", agent_id="a", session_id="s"))
    assert elapsed.operation == "date_difference"
    assert elapsed.answer == 7

    memory.observe(
        agent_id="a", session_id="run", text="My 5K took 27:10", goal="running",
        facts=[{"subject": "user", "relation": "5k_time", "value": "27:10"}],
    )
    memory.observe(
        agent_id="a", session_id="run", text="My new 5K time is 25:50", goal="running",
        facts=[{"subject": "user", "relation": "5k_time", "value": "25:50"}],
    )
    best = memory.answer(memory.recall("What was my best 5K time?", agent_id="a", session_id="run"))
    assert best.operation == "minimum"
    assert best.answer == "25:50"


def test_retrieval_feedback_is_append_only_and_replayed():
    store = EventStore(); memory = CognitiveMemoryEngine(store)
    episode = memory.observe(agent_id="a", session_id="s", text="I prefer Sony cameras", entities=["Sony"])
    trace = memory.recall("Which camera brand do I prefer?", agent_id="a", session_id="s")
    memory.record_feedback(trace, agent_id="a", session_id="s", used_episode_ids=[episode.episode_id], success=True)
    replayed = memory.recall("Which camera brand do I prefer?", agent_id="a", session_id="s")
    assert replayed.episodes[0].access_count == 1
    assert replayed.episodes[0].success_count == 1
    assert store.query(event_type="retrieval_feedback")
