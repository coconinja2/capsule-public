import importlib
from pathlib import Path
import tiktoken
from capsule.working_memory import MemorySource


def test_replay_keeps_unretrieved_fact_and_assistant_context(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/'scripts'))
    replay=importlib.import_module('episodic_replay').replay_evidence
    sources=[MemorySource('source-0000','user: Can you name the company?\nassistant: Company A.','2024-01-01'),
             MemorySource('source-0001','user: I donated 15 dollars.\nassistant: Great!','2024-02-01')]
    enc=tiktoken.get_encoding('o200k_base')
    text,meta=replay('How much did I donate?',sources,sources[:1],encoding=enc,max_tokens=1000)
    assert '15 dollars' in text
    assert 'assistant: Company A.' in text
    assert 'date=2024-02-01' in text
    assert meta['complete_user_replay']
    assert len(enc.encode(text))<=1000


def test_compact_replay_sorts_dates_without_rewriting_event_claims(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/'scripts'))
    replay=importlib.import_module('episodic_replay_v2').replay_evidence
    sources=[MemorySource('new','user: My count is 25.\nassistant: OK.\nuser: I visited two weeks ago.','2024/02/01'),
             MemorySource('old','user: My count is 20.','2024/01/01')]
    enc=tiktoken.get_encoding('o200k_base')
    text,meta=replay('What is my count?',sources,[],encoding=enc,max_tokens=1000)
    assert text.index('count is 20')<text.index('count is 25')
    assert 'I visited two weeks ago.' in text
    assert text.count('[source=new;')==1
    assert meta['complete_user_replay']
    for span in meta['span_provenance']:
        original=next(s for s in sources if s.source_id==span['source_id'])
        assert original.text[span['start']:span['end']].rstrip() in text
    assert len(enc.encode(text))<=1000
