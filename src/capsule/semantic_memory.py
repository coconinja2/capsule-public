"""OpenAI semantic retrieval over source spans, with exact source windows."""
import hashlib
import json
import re
from pathlib import Path
import sqlite3
import urllib.request
import urllib.error
import numpy as np
from .working_memory import MemorySpan, WorkingMemory, _spans


def fact_spans(sources):
    """Split mixed-topic user turns without changing the retained source evidence."""
    for source in sources:
        for span in _spans(source):
            if not span.role.startswith('user'):
                yield span
                continue
            separators=list(re.finditer(r"(?<=[.!?])\s+(?=[A-Z])|\s+and\s+(?=I(?:['’]m|\b)|my\b|we\b)|,\s+(?=but\b)",span.text))
            start=0
            for end,next_start in [(m.start(),m.end()) for m in separators]+[(len(span.text),len(span.text))]:
                if span.text[start:end].strip():
                    yield MemorySpan(span.source_id,span.start+start,span.start+end,span.text[start:end],span.role,span.timestamp)
                start=next_start


class SemanticMemory:
    model = 'text-embedding-3-small'

    def __init__(self, cache='benchmark_results/capsule-eval/embedding-cache.sqlite'):
        self.key = Path('.secrets/openai_api_key').read_text().strip()
        self.db = sqlite3.connect(cache)
        self.db.execute('CREATE TABLE IF NOT EXISTS embeddings (key TEXT PRIMARY KEY, vector BLOB)')
        self.api_calls = 0
        self.input_tokens = 0

    def vectors(self, texts):
        keys = [hashlib.sha256((self.model+'\0'+text).encode()).hexdigest() for text in texts]
        found = {};missing = {}
        for key,text in zip(keys,texts):
            row = self.db.execute('SELECT vector FROM embeddings WHERE key=?',(key,)).fetchone()
            if row is None:missing[key]=text
            else:found[key]=np.frombuffer(row[0],dtype=np.float32)
        pending = list(missing)
        for start in range(0,len(pending),128):
            batch = pending[start:start+128]
            from capsule.api_access import require_api_enabled
            require_api_enabled()
            req = urllib.request.Request('https://api.openai.com/v1/embeddings',
                data=json.dumps({'model':self.model,'input':[missing[k] for k in batch]}).encode(),
                headers={'Authorization':'Bearer '+self.key,'Content-Type':'application/json'})
            try:
                with urllib.request.urlopen(req,timeout=90) as response: result=json.load(response)
            except urllib.error.HTTPError as error:
                raise RuntimeError(f'Embedding API HTTP {error.code}; response body withheld') from None
            self.api_calls += 1;self.input_tokens += result.get('usage',{}).get('total_tokens',0)
            assert len(result['data'])==len(batch),'Incomplete embedding response'
            for item in result['data']:
                key=batch[item['index']];vector=np.asarray(item['embedding'],dtype=np.float32)
                found[key]=vector
                self.db.execute('INSERT OR REPLACE INTO embeddings VALUES (?,?)',(key,vector.tobytes()))
            self.db.commit()
        return np.stack([found[key] for key in keys])

    def recall(self, query, sources, *, max_tokens, count_tokens, queries=None, speaker="both", max_spans=24, granularity="turn"):
        sources=list(sources);by_id={s.source_id:s for s in sources}
        if len(by_id)!=len(sources):raise ValueError('Duplicate source IDs')
        if speaker not in {'user','assistant','both'}:raise ValueError('Invalid speaker scope')
        if granularity not in {'turn','fact'}:raise ValueError('Invalid granularity')
        candidates_spans = fact_spans(sources) if granularity=='fact' else (span for source in sources for span in _spans(source))
        spans=[span for span in candidates_spans
               if speaker=='both' or (speaker=='user' and span.role.startswith('user')) or span.role==speaker]
        if not spans:return WorkingMemory('',(),0)
        queries = list(dict.fromkeys([query,*(queries or [])]))[:5]
        vectors=self.vectors([span.text for span in spans]+queries)
        vectors /= np.maximum(np.linalg.norm(vectors,axis=1,keepdims=True),1e-12)
        scores=np.max(vectors[:-len(queries)]@vectors[-len(queries):].T,axis=1)
        order=np.argsort(-scores,kind='stable')
        selected=[];counts={}
        def render(items):return '\n\n'.join(s.render() for s in items)
        candidates=list(map(int,order[:max(256,max_spans*8)]))
        while candidates and len(selected)<max_spans:
            best=max(candidates,key=lambda i:float(scores[i])/(1+0.08*counts.get(spans[i].source_id,0)))
            candidates.remove(best);span=spans[best];source=by_id[span.source_id]
            start=max(0,span.start-500);end=min(len(source.text),span.end+500)
            expanded=MemorySpan(span.source_id,start,end,source.text[start:end],'source_window',span.timestamp)
            if any(s.source_id==expanded.source_id and max(0,min(s.end,end)-max(s.start,start))>0.35*min(s.end-s.start,end-start) for s in selected):continue
            if count_tokens(render(selected+[expanded]))>max_tokens:continue
            selected.append(expanded);counts[span.source_id]=counts.get(span.source_id,0)+1
        # Preserve chronology/source order after relevance selection.
        index={s.source_id:i for i,s in enumerate(sources)}
        selected.sort(key=lambda s:(index[s.source_id],s.start))
        text=render(selected)
        return WorkingMemory(text,tuple(selected),count_tokens(text))

    def close(self):self.db.close()
