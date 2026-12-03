"""Development-only evidence coverage scan; no answer model or judge calls."""
import json
import argparse
import re
from pathlib import Path
from dataclasses import asdict
from tokenizers import Tokenizer
from capsule.cognitive import CognitiveMemoryEngine
from capsule.events import EventStore
from capsule.working_memory import pack_working_memory
from scripts.capsule_eval import cases, prepare


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--policy', choices=['legacy_personal','balanced'], default='legacy_personal')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    manifest = json.loads(Path('benchmarks/capsule-eval-v1.json').read_text())
    output = args.output
    tokenizer = Tokenizer.from_file('external/qwen2.5-tokenizer.json')
    count = lambda text: len(tokenizer.encode(text, add_special_tokens=False).ids)
    with output.open('x') as stream:
        for suite, ident, item, stratum in cases(manifest, 'dev'):
            if suite != 'longmemeval':
                continue
            sources, query, _ = prepare(suite,item)
            store = EventStore();memory = CognitiveMemoryEngine(store);lookup = {}
            for source in sources:
                episode = memory.observe(agent_id='scan',session_id='case',text=source.text,event_time=source.timestamp)
                lookup[episode.episode_id] = source
            trace = memory.recall(query,agent_id='scan',session_id='case',limit=5)
            selected = [lookup[e.episode_id] for e in trace.episodes]
            packed = pack_working_memory(query,sources,max_tokens=8192,count_tokens=count,role_policy=args.policy)
            original_ids = {s.source_id for s in selected};packed_ids = {s.source_id for s in packed.spans}
            dataset_to_neutral = {sid:f'source-{i:04d}' for i,sid in enumerate(item['haystack_session_ids'])}
            gold = {dataset_to_neutral[sid] for sid in item['answer_session_ids']}
            normalize = lambda text:' '.join(re.findall(r'\w+',str(text).lower()))
            row = {'id':ident,'stratum':stratum,'gold_sources':sorted(gold),'raw_top5':sorted(original_ids),
                'global_spans_sources':sorted(packed_ids),'raw_recall_all':gold <= original_ids,
                'global_spans_recall_all':gold <= packed_ids,'raw_recall_fraction':len(gold & original_ids)/len(gold) if gold else None,
                'global_spans_recall_fraction':len(gold & packed_ids)/len(gold) if gold else None,
                'policy':args.policy,'literal_reference_present':normalize(item['answer']) in normalize(packed.text),
                'span_count':len(packed.spans),'evidence_tokens':packed.token_count,
                'spans':[asdict(s) for s in packed.spans],
                'limitation':'Parent-session coverage is not proof that selected spans contain the needed fact.'}
            stream.write(json.dumps(row)+'\n');stream.flush();store.close()
            print(json.dumps({k:v for k,v in row.items() if k not in {'spans','limitation'}}),flush=True)


if __name__=='__main__':
    main()
