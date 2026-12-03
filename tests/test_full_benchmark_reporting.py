import importlib
import json
from pathlib import Path


def test_full_report_counts_missing_and_repeated_attempts(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / 'scripts'))
    report=importlib.import_module('full_longmemeval').report
    rows=[{'id':'a','status':'completed'},{'id':'a','status':'completed'}]
    judgments=[{'id':'a','correct':True},{'id':'a','correct':True}]
    result=report(tmp_path,rows,judgments,{'a':'temporal','b':'temporal'})
    assert result['answered']==1
    assert result['judged']==1
    assert result['accuracy_over_all_questions']==0.5
    assert result['complete'] is False
    assert result['by_type']['temporal']=={'total':2,'answered':1,'judged':1,'correct':1}
    assert json.loads((tmp_path/'full-summary.json').read_text())==result
