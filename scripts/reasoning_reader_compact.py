"""API-only answer generation with explicit budgets and secret-safe failures."""
import json
import hashlib
import sqlite3
from pathlib import Path
import os
import time
import threading

_PACE_LOCK=threading.Lock()
_NEXT_SLOT=0.0
import urllib.error
import urllib.request
import tiktoken


class OpenAIReader:
    def __init__(self, model='gpt-5.4-2026-03-05', key_path='.secrets/openai_api_key', cache_path='benchmark_results/capsule-eval/openai-response-cache.sqlite'):
        self.cache_path = cache_path
        self.model = model
        self.key = Path(key_path).read_text().strip()
        if not self.key:
            raise ValueError('OpenAI key file is empty')
        self.encoding = tiktoken.encoding_for_model(model)

    def generate(self, prompt, *, max_tokens=2048, context_tokens=32768):
        if len(self.encoding.encode(prompt, disallowed_special=())) + max_tokens + 32 > context_tokens:
            raise ValueError('Prompt and output exceed configured context budget')
        body = {'model':self.model,'messages':[{'role':'user','content':prompt}],
                'reasoning_effort':'medium','max_completion_tokens':max_tokens}
        cache_key = hashlib.sha256(json.dumps(body,sort_keys=True).encode()).hexdigest()
        if self.cache_path:
            with sqlite3.connect(self.cache_path) as cache:
                cache.execute('CREATE TABLE IF NOT EXISTS responses (key TEXT PRIMARY KEY, response TEXT)')
                saved = cache.execute('SELECT response FROM responses WHERE key=?',(cache_key,)).fetchone()
            if saved:
                result = json.loads(saved[0])
                return {**result, 'cache_hit':True,'model_calls':0,'source_usage':result.get('usage'),
                        'prompt_tokens':0,'completion_tokens':0,'usage':{},'latency_seconds':0.0}
        # Verified account limit for this model is 1M tokens/minute.
        global _NEXT_SLOT
        reserved=len(self.encoding.encode(prompt,disallowed_special=()))+max_tokens+32
        rate=210000
        rate_file=os.environ.get('CAPSULE_RATE_FILE')
        if rate_file:
            rate=int(json.loads(Path(rate_file).read_text())['tokens_per_minute'])
        if not 1000<=rate<=660000:raise ValueError('Invalid scheduling rate')
        with _PACE_LOCK:
            slot=max(time.monotonic(),_NEXT_SLOT)
            _NEXT_SLOT=slot+reserved/(rate/60)

        delay=slot-time.monotonic()
        if delay>0:time.sleep(delay)
        from capsule.api_access import require_api_enabled
        require_api_enabled()
        request = urllib.request.Request('https://api.openai.com/v1/chat/completions',
            data=json.dumps(body).encode(),headers={'Authorization':'Bearer '+self.key,'Content-Type':'application/json'})
        started = time.perf_counter()
        for attempt in range(3):
            try:
                with urllib.request.urlopen(request,timeout=120) as response:
                    result = json.load(response)
                break
            except urllib.error.HTTPError as error:
                if error.code in (429,500,502,503,504) and attempt < 2:
                    time.sleep(2 ** (attempt+1));continue
                raise RuntimeError(f'OpenAI reader HTTP {error.code}; response body withheld') from None
        choice = result['choices'][0];usage=result.get('usage',{})
        output = {'text':choice['message'].get('content') or '', 'response_model':result['model'],
                'latency_seconds':time.perf_counter()-started,'prompt_tokens':usage.get('prompt_tokens'),
                'completion_tokens':usage.get('completion_tokens'),'usage':usage,
                'done_reason':choice['finish_reason'],'output_truncated':choice['finish_reason']=='length',
                'provider':'openai','model_calls':1,'cache_hit':False}
        if self.cache_path:
            with sqlite3.connect(self.cache_path) as cache:
                cache.execute('INSERT OR IGNORE INTO responses VALUES (?,?)',(cache_key,json.dumps(output)))
        return output
