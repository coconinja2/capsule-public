import json
from unittest.mock import patch
from capsule.openai_reader import OpenAIReader


def test_reader_uses_openai_endpoint_and_records_usage(tmp_path):
    key=tmp_path/'key';key.write_text('test-only-key')
    class Encoding:
        def encode(self,text,**kwargs):return list(range(len(text)))
    class Response:
        def __enter__(self):return self
        def __exit__(self,*args):pass
        def read(self):return json.dumps({'model':'pinned-model','choices':[{'message':{'content':'answer'},'finish_reason':'stop'}],
            'usage':{'prompt_tokens':4,'completion_tokens':1}}).encode()
    def request(req,timeout):
        assert req.full_url=='https://api.openai.com/v1/chat/completions'
        body=json.loads(req.data)
        assert body['model']=='pinned-model' and body['temperature']==0
        return Response()
    with patch('tiktoken.encoding_for_model',return_value=Encoding()),patch('urllib.request.urlopen',side_effect=request):
        reader=OpenAIReader('pinned-model',key,cache_path=tmp_path/'cache.sqlite')
        result=reader.generate('test',max_tokens=10,context_tokens=100)
        with patch('urllib.request.urlopen',side_effect=AssertionError('Duplicate API call')):
            cached=reader.generate('test',max_tokens=10,context_tokens=100)
        assert cached['cache_hit'] and cached['model_calls']==0 and cached['text']==result['text']
    assert result['text']=='answer' and result['provider']=='openai'
    assert result['prompt_tokens']==4 and result['response_model']=='pinned-model'
