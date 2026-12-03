from scripts.judge_longmemeval import rubric


def test_official_rubric_preserves_temporal_and_abstention_rules():
    prompt = rubric()
    temporal = prompt('temporal-reasoning','When?','18 days','19 days')
    assert 'do not penalize off-by-one errors' in temporal
    assert 'Correct Answer: 18 days' in temporal
    abstention = prompt('multi-session','When?','not stated','I do not know',abstention=True)
    assert 'unanswerable' in abstention and 'Explanation: not stated' in abstention
