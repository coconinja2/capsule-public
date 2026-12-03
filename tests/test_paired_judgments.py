from scripts.compare_judged import compare


def test_partial_variants_cannot_gain_accuracy_from_different_case_coverage():
    rows=[{'variant':'raw','id':'a','correct':False}, {'variant':'raw','id':'b','correct':True},
          {'variant':'candidate','id':'a','correct':True}, {'variant':'candidate','id':'c','correct':True}]
    result=compare(rows)['candidate']
    assert result['matched_to_baseline']==1
    assert result['wins']==1 and result['losses']==0
    assert result['missing_candidate_ids']==['b'] and result['missing_baseline_ids']==['c']


def test_improvements_do_not_hide_regressions():
    rows=[{'variant':'raw','id':'a','correct':False}, {'variant':'raw','id':'b','correct':True},
          {'variant':'candidate','id':'a','correct':True}, {'variant':'candidate','id':'b','correct':False}]
    result=compare(rows)['candidate']
    assert result['wins']==result['losses']==1
    assert result['accuracy_delta_matched']==0
