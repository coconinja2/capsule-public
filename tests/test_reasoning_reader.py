import importlib
import json
from pathlib import Path
from unittest.mock import patch


def test_reasoning_reader_uses_completion_budget_and_caches(tmp_path,monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/'scripts'))
    Reader=importlib.import_module('reasoning_reader').OpenAIReader
    key=tmp_path/'key';key.write_text('test-only-key')
    class Response:
        def __enter__(self):return self
        def __exit__(self,*args):pass
        def read(self):return json.dumps({'model':'gpt-5.4-2026-03-05','choices':[{'message':{'content':'42'},'finish_reason':'stop'}],
            'usage':{'prompt_tokens':10,'completion_tokens':100,'completion_tokens_details':{'reasoning_tokens':99}}}).encode()
    def request(req,timeout):
        body=json.loads(req.data)
        assert body['reasoning_effort']=='medium'
        assert body['max_completion_tokens']==8192
        assert 'temperature' not in body and 'max_tokens' not in body
        return Response()
    with patch('urllib.request.urlopen',side_effect=request):
        reader=Reader(key_path=key,cache_path=tmp_path/'cache.sqlite')
        answer=reader.generate('Calculate six times seven.',max_tokens=8192,context_tokens=65536)
    with patch('urllib.request.urlopen',side_effect=AssertionError('Duplicate request')):
        cached=reader.generate('Calculate six times seven.',max_tokens=8192,context_tokens=65536)
    assert answer['text']=='42'
    assert answer['usage']['completion_tokens_details']['reasoning_tokens']==99
    assert cached['cache_hit'] and cached['model_calls']==0
