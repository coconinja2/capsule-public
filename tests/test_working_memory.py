from capsule.working_memory import MemorySource, pack_working_memory


def words(text):
    return len(text.split())


def test_salient_user_fact_survives_long_advice_and_has_exact_offsets():
    text = "user: I inherited an antique clock from my grandfather.\nassistant: " + ("Antique appraisal advice is available. " * 400)
    source = MemorySource("a", text, "2025-01-01")
    result = pack_working_memory("Which antique did I inherit?", [source], max_tokens=65, count_tokens=words)
    assert "grandfather" in result.text
    assert result.token_count <= 65
    assert all(text[s.start:s.end] == s.text for s in result.spans)
    assert all(s.timestamp == "2025-01-01" for s in result.spans)


def test_similar_objects_from_different_sources_keep_distinct_bindings():
    sources = [MemorySource("a", "user: I inherited a clock from my aunt.", "2024-01-01"),
               MemorySource("b", "user: I inherited a clock from my grandfather.", "2025-01-01")]
    result = pack_working_memory("What clocks did I inherit?", sources, max_tokens=100, count_tokens=words)
    assert {s.source_id for s in result.spans} == {"a", "b"}
    assert "aunt" in result.text and "grandfather" in result.text


def test_reference_date_does_not_make_irrelevant_memories_relevant():
    result = pack_working_memory("Question date: 2023/05/30\nWhich antiques did I inherit?",
        [MemorySource("a", "user: My appointment is on 2023/05/30.")], max_tokens=100, count_tokens=words)
    assert not result.spans


def test_duplicate_words_do_not_destroy_distinct_source_provenance():
    sources = [MemorySource("a", "user: I acquired a chair."), MemorySource("b", "user: I acquired a chair.")]
    result = pack_working_memory("What did I acquire?", sources, max_tokens=100, count_tokens=words)
    assert {s.source_id for s in result.spans} == {"a", "b"}


def test_personal_memory_does_not_promote_assistant_speculation_to_user_facts():
    source = MemorySource("a", "user: I inherited a clock.\nassistant: You might inherit an antique necklace someday.")
    result = pack_working_memory("What did I inherit?", [source], max_tokens=100, count_tokens=words)
    assert "clock" in result.text
    assert "someday" not in result.text


def test_short_reply_keeps_antecedent_context():
    source = MemorySource("a", "assistant: Did you inherit this clock?\nuser: Yes, it belonged to my grandmother.")
    result = pack_working_memory("What did I inherit?", [source], max_tokens=100, count_tokens=words)
    assert "clock" in result.text and "grandmother" in result.text
    assert all(source.text[s.start:s.end] == s.text for s in result.spans)


def test_balanced_policy_preserves_assistant_answer_to_first_person_query():
    from capsule.working_memory import MemorySource, pack_working_memory
    source = MemorySource('neutral-1', 'user: I asked about local companies.\nassistant: River Rugs employs 40,000 people.\nuser: Thanks for the company examples.')
    packed = pack_working_memory('Can you remind me of the company that employs 40,000 people?', [source],
                                max_tokens=500, count_tokens=lambda s:len(s.split()), role_policy='balanced')
    assert 'River Rugs employs 40,000 people.' in packed.text
    assert any(span.role == 'assistant' for span in packed.spans)
    for span in packed.spans:
        assert source.text[span.start:span.end] == span.text
