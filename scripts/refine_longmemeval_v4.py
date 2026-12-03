"""Bounded, resumable OpenAI-only full LongMemEval-S evaluation.

Reference answers are used only by the judge and offline diagnostics. Generation
uses the same neutral source IDs and frozen reader policy as the subset runner.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
import hashlib
import json
from pathlib import Path
import shutil
import time

from capsule.cognitive import CognitiveMemoryEngine
from capsule.events import EventStore
from capsule.openai_reader import OpenAIReader
from capsule.research_benchmarks import stream_json_array
from capsule_eval import DATA, digest, prepare, prompt_for
from judge_longmemeval import Judge, MODEL


def read_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def report(run, rows, judgments, expected):
    answers={r['id']:r for r in rows}
    scored={r['id']:r for r in judgments}
    groups={}
    for ident, kind in expected.items():
        group=groups.setdefault(kind,{'total':0,'answered':0,'judged':0,'correct':0})
        group['total']+=1
        group['answered']+=int(ident in answers and answers[ident]['status']=='completed')
        group['judged']+=int(ident in scored)
        group['correct']+=int(scored.get(ident,{}).get('correct',False))
    correct=sum(r['correct'] for r in scored.values())
    out={'benchmark':'LongMemEval-S','expected':len(expected),'answered':sum(r['status']=='completed' for r in answers.values()),
         'judged':len(scored),'correct':correct,'accuracy_over_all_questions':correct/len(expected),
         'complete':len(scored)==len(expected),'by_type':groups,
         'note':'Unjudged cases count as zero in the all-question denominator. Published Hindsight uses a different reader and judge.'}
    (run/'full-summary.json').write_text(json.dumps(out,indent=2))
    return out


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--workers',type=int,default=4)
    parser.add_argument('--variant',choices=['raw','episodic_replay'],default='episodic_replay')
    parser.add_argument('--selection',choices=['development','confirmation','all'],default='development')
    parser.add_argument('--evidence-tokens',type=int,default=8192)
    parser.add_argument('--reader-policy',choices=['direct','synthesize'],default='synthesize')
    args=parser.parse_args()
    assert 1<=args.workers<=8
    run=args.output;run.mkdir(parents=True,exist_ok=True)
    source=Path(DATA['longmemeval'])
    expected={r['question_id']:r['question_type'] for r in stream_json_array(source)}
    assert len(expected)==500
    split_path=Path('benchmarks/longmemeval-full-refinement-split-v1.json')
    split=json.loads(split_path.read_text())
    if args.selection!='all':expected={k:v for k,v in expected.items() if k in split[args.selection]}
    files=list(Path('src/capsule').glob('*.py'))+[Path(__file__),Path('scripts/capsule_eval.py'),Path('scripts/judge_longmemeval.py'),Path('scripts/episodic_replay_v2.py'),Path('scripts/evidence_recollection_v2.py')]
    config={'benchmark':'LongMemEval-S','questions':len(expected),'selection':args.selection,'selection_sha256':digest(split_path),'dataset_sha256':digest(source),'provider':'openai',
            'model':'gpt-4.1-2025-04-14','judge':MODEL,'variant':args.variant,'reader_policy':args.reader_policy,
            'evidence_tokens':args.evidence_tokens,'context_tokens':max(32768,args.evidence_tokens+8192),'output_tokens':2048,
            'source_hashes':{str(p):digest(p) for p in files},
            'caveat':'Full public benchmark includes previously inspected development questions; not all questions are unseen.'}
    if (run/'config.json').exists():
        assert json.loads((run/'config.json').read_text())==config,'Configuration changed: choose a new output directory'
    else:
        (run/'config.json').write_text(json.dumps(config,indent=2))
        snapshot=run/'source-snapshot';snapshot.mkdir(exist_ok=True)
        for p in files:shutil.copy2(p,snapshot/p.name)
    rows=read_rows(run/'results.jsonl');judgments=read_rows(run/'judgments.jsonl')
    existing={r['id']:r for r in rows if r['status']=='completed'}
    done={r['id'] for r in judgments}
    judge=Judge()

    def evaluate(item):
        ident=item['question_id']
        row=existing.get(ident)
        if row is None:
            sources,query,_=prepare('longmemeval',item)
            client=OpenAIReader(config['model'])
            count=lambda text:len(client.encoding.encode(text,disallowed_special=()))
            store=EventStore();memory=CognitiveMemoryEngine(store);original={}
            try:
                for src in sources:
                    ep=memory.observe(agent_id='eval',session_id='case',text=src.text,event_time=src.timestamp)
                    original[ep.episode_id]=src
                trace=memory.recall(query,agent_id='eval',session_id='case',limit=5)
                selected=[original[e.episode_id] for e in trace.episodes]
            finally:store.close()
            evidence='\n\n'.join(f'[source={s.source_id}; date={s.timestamp}]\n{s.text}' for s in selected)
            extra={}
            if args.variant=='episodic_replay':
                from episodic_replay_v2 import replay_evidence
                evidence,replay=replay_evidence(query,sources,selected,encoding=client.encoding,max_tokens=args.evidence_tokens)
                extra['replay']=replay
                selected_ids=replay['selected_source_ids']
            if args.variant in {'semantic_spans','sentence_semantic'}:
                from capsule.semantic_memory import SemanticMemory
                semantic=SemanticMemory()
                try:
                    packed=semantic.recall(query,sources,max_tokens=args.evidence_tokens,count_tokens=count,
                        max_spans=max(24,24*args.evidence_tokens//8192),granularity='fact' if args.variant=='sentence_semantic' else 'turn')
                    extra['embedding_usage']={'model':semantic.model,'calls':semantic.api_calls,'input_tokens':semantic.input_tokens}
                finally:semantic.close()
            elif args.variant=='balanced_spans':
                from capsule.working_memory import pack_working_memory
                packed=pack_working_memory(query,sources,max_tokens=args.evidence_tokens,count_tokens=count,role_policy='balanced')
            if args.variant not in {'raw','episodic_replay'}:
                evidence=packed.text
                extra['span_provenance']=[{'source_id':s.source_id,'start':s.start,'end':s.end} for s in packed.spans]
                selected_ids=list(dict.fromkeys(s.source_id for s in packed.spans))
            elif args.variant=='raw':selected_ids=[s.source_id for s in selected]
            evidence=client.encoding.decode(client.encoding.encode(evidence,disallowed_special=())[:args.evidence_tokens])
            from evidence_recollection_v2 import recollect
            broad_evidence=evidence
            evidence,recollection=recollect(query,sources,evidence,client,item.get('question_date'))
            extra['recollection']=recollection
            extra['broad_evidence_tokens']=count(broad_evidence)
            if not recollection['fallback']:selected_ids=recollection['selected_source_ids']
            prompt=prompt_for('longmemeval',item,evidence,query,args.reader_policy)
            answer=client.generate(prompt,max_tokens=2048,context_tokens=config['context_tokens'])
            row={'suite':'longmemeval','id':ident,'variant':args.variant,'stratum':item['question_type'],
                 'question':query,'evidence':evidence,'prompt':prompt,'evidence_tokens':count(evidence),
                 'selected_source_ids':selected_ids,'status':'completed',**answer,**extra}
            # Diagnostic metadata is added only AFTER generation and never fed back.
            mapping={s.source_id:real for s,real in zip(sources,item['haystack_session_ids'])}
            row['retrieval_recall_all']=set(item['answer_session_ids'])<=set(mapping[s] for s in selected_ids)
        verdict=None;error=None
        for attempt in range(3):
            try:
                verdict={'id':ident,'variant':args.variant,'stratum':item['question_type'],
                         'prediction_sha256':hashlib.sha256(row['text'].encode()).hexdigest(),**judge.check(ident,row['text'])}
                break
            except Exception as exc:
                error=type(exc).__name__+': '+str(exc)
                if attempt<2:time.sleep(2**attempt)
        return row,verdict,error if verdict is None else None

    items=(r for r in stream_json_array(source) if r['question_id'] in expected and r['question_id'] not in done)
    def append(name,row):
        with (run/name).open('a') as f:f.write(json.dumps(row)+'\n')
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        pending={}
        def fill():
            while len(pending)<args.workers:
                item=next(items,None)
                if item is None:break
                pending[pool.submit(evaluate,item)]=item['question_id']
        fill()
        while pending:
            finished,_=wait(pending,return_when=FIRST_COMPLETED)
            for future in finished:
                ident=pending.pop(future)
                try:
                    row,verdict,error=future.result()
                    if ident not in existing:append('results.jsonl',row);rows.append(row);existing[ident]=row
                    if verdict:append('judgments.jsonl',verdict);judgments.append(verdict)
                    if error:append('errors.jsonl',{'id':ident,'stage':'judge','error':error})
                except Exception as exc:
                    append('errors.jsonl',{'id':ident,'stage':'generation','error':type(exc).__name__+': '+str(exc)})
                summary=report(run,rows,judgments,expected)
                print(json.dumps({k:summary[k] for k in ['answered','judged','correct','accuracy_over_all_questions']}),flush=True)
            fill()
    summary=report(run,rows,judgments,expected)
    if summary['complete']:(run/'finished.json').write_text(json.dumps({'finished_at':time.time(),'judged':len(expected)}))
    else:raise SystemExit('Incomplete run: preserve artifacts and resume with the same command')

if __name__=='__main__':main()
