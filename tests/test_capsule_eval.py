from scripts.capsule_eval import official_choice, prompt_for, ruler_score, summarize


def test_official_ruler_qa_accepts_alternative_answers_not_fractional_credit():
    assert ruler_score('qa_1', 'France', ['France', 'French Republic']) == 1
    assert ruler_score('niah_multivalue', '123', ['123', '456']) == 0.5


def test_longbench_official_parser_requires_answer_phrase():
    assert official_choice('The correct answer is (C).') == 'C'
    assert official_choice('C') is None


def test_source_cannot_inject_prompt_placeholders():
    item = {f'choice_{c}': c for c in 'ABCD'}
    prompt = prompt_for('longbench', item, 'literal $Q$ and $C_A$', 'actual question')
    assert 'literal $Q$ and $C_A$' in prompt
    assert 'actual question' in prompt


def test_errors_reported_separately_from_answer_accuracy():
    rows = [{'suite':'longbench', 'variant':'raw', 'stratum':'x', 'status':'completed', 'score':1},
            {'suite':'longbench', 'variant':'raw', 'stratum':'x', 'status':'infrastructure_error'}]
    report = summarize(rows)['longbench/raw']
    assert report['attempted'] == 2 and report['completed'] == 1 and report['errors'] == 1
    assert report['mean_on_completed'] == 1


def test_longmemeval_source_labels_never_enter_model_evidence():
    from scripts.capsule_eval import prepare
    item = {'haystack_session_ids':['answer_secret_label','ordinary-id'],
            'haystack_dates':['2025-01-01','2025-01-02'],
            'haystack_sessions':[[{'role':'user','content':'I own a red bicycle.'}],
                                 [{'role':'user','content':'Today was sunny.'}]],
            'question':'What bicycle do I own?', 'answer':'red bicycle'}
    sources,query,_ = prepare('longmemeval',item)
    assert [s.source_id for s in sources] == ['source-0000','source-0001']
    evidence = '\n'.join(f'{s.source_id}: {s.text}' for s in sources)
    prompt = prompt_for('longmemeval',item,evidence,query)
    assert 'answer_secret_label' not in prompt and 'ordinary-id' not in prompt
    assert 'red bicycle' in prompt
