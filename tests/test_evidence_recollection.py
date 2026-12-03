import importlib
from pathlib import Path
from capsule.working_memory import MemorySource


def test_recollection_rejects_invented_quotes_and_restores_speaker(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/'scripts'))
    validate=importlib.import_module('evidence_recollection').validate_recollections
    source=MemorySource('source-0000','user: I donated 15 dollars yesterday.\nassistant: Good job!','2024/03/02')
    text,spans,invalid=validate({'excerpts':[{'source_id':'source-0000','quote':'15 dollars'},
        {'source_id':'source-0000','quote':'150 dollars'},{'source_id':'invented','quote':'15 dollars'}]},[source])
    assert invalid==2
    assert 'user: I donated 15 dollars yesterday.' in text
    assert 'date=2024/03/02' in text
    assert '150 dollars' not in text
    assert len(spans)==1
    assert spans[0]['text']==source.text[spans[0]['start']:spans[0]['end']]


def test_recollection_restores_cross_turn_episode_attributes(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/'scripts'))
    validate=importlib.import_module('evidence_recollection_v2').validate_recollections
    source=MemorySource('source-0000','user: I shopped at Store A.\nassistant: What did you buy?\nuser: I redeemed a coupon for coffee creamer.','2024/03/02')
    text,spans,invalid=validate({'excerpts':[{'source_id':'source-0000','quote':'I redeemed a coupon for coffee creamer.'}]},[source])
    assert invalid==0
    assert 'I shopped at Store A.' in text
    assert 'I redeemed a coupon for coffee creamer.' in text
    assert all(s['text']==source.text[s['start']:s['end']] for s in spans)
