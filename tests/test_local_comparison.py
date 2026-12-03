from scripts.local_match import score, source_timestamp


def test_smoke_numeric_equivalence_does_not_accept_wrong_count():
    assert score("smoke", "I lead 2 engineers.", "two")["expected_fact_present"]
    assert not score("smoke", "I lead 12 engineers.", "two")["expected_fact_present"]


def test_ruler_partial_recall_is_not_full_credit():
    assert score("ruler", "alpha", ["alpha", "beta"])["reference_substring_recall"] == 0.5


def test_multiple_choice_unparseable_answer_is_not_correct():
    assert not score("longbench", "I do not know.", "A")["correct"]
    assert score("longbench", "The correct answer is (C).", "C")["correct"]


def test_source_dates_survive_ingestion_normalization():
    assert source_timestamp("[2023/05/20 (Sat) 02:21]\nuser: hello") == "2023-05-20T02:21:00+00:00"
    assert source_timestamp("No supplied date") is None
