from capsule.research_benchmarks import chunks, extract_choice, query_terms, token_f1


def test_query_terms_removes_stopwords():
    terms = query_terms("What was the project Atlas deployment region for Atlas?")
    assert "what" not in terms
    assert terms.split()[0] == "atlas"


def test_chunks_overlap_and_preserve_text():
    parts = list(chunks("word " * 1000, size=200, overlap=20))
    assert len(parts) > 10
    assert all(parts)


def test_choice_extraction():
    assert extract_choice("The correct answer is (C).") == "C"
    assert extract_choice("Answer: B") == "B"
    assert extract_choice("unclear") is None


def test_token_f1():
    assert token_f1("Business Administration", "Business Administration") == 1
    assert 0 < token_f1("a degree in business administration", "Business Administration") < 1
    assert token_f1("physics", "business") == 0
    assert token_f1("There were 3", 3) > 0

