"""Pace generation input/output reservations below an OpenAI token rate limit.

Usage: python scripts/paced_eval.py scripts/full_longmemeval.py [runner args]
This changes scheduling only, never prompts, models, or outputs.
"""
from pathlib import Path
import hashlib
import json
import sqlite3
import runpy
import sys
import threading
import time
from capsule.openai_reader import OpenAIReader

original=OpenAIReader.generate
lock=threading.Lock()
next_slot=0.0

def paced(self,prompt,*,max_tokens=2048,context_tokens=32768):
    global next_slot
    # Cached answers do not consume API capacity; keep them immediately reusable.
    if self.cache_path and Path(self.cache_path).exists():
        body={'model':self.model,'messages':[{'role':'user','content':prompt}],
              'temperature':0,'max_tokens':max_tokens}
        key=hashlib.sha256(json.dumps(body,sort_keys=True).encode()).hexdigest()
        try:
            with sqlite3.connect(self.cache_path) as cache:
                saved=cache.execute('SELECT 1 FROM responses WHERE key=?',(key,)).fetchone()
            if saved:return original(self,prompt,max_tokens=max_tokens,context_tokens=context_tokens)
        except sqlite3.OperationalError:
            pass
    tokens=len(self.encoding.encode(prompt,disallowed_special=()))+max_tokens+32
    with lock:
        now=time.monotonic()
        slot=max(now,next_slot)
        next_slot=slot+tokens/5500  # 330K tokens/min; leave room for judging.
    delay=slot-time.monotonic()
    if delay>0:time.sleep(delay)
    return original(self,prompt,max_tokens=max_tokens,context_tokens=context_tokens)

if __name__=='__main__':
    OpenAIReader.generate=paced
    target=str(Path(sys.argv[1]).resolve());sys.argv=sys.argv[1:]
    runpy.run_path(target,run_name='__main__')
