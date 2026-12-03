"""Audit published predictions with Capsule's judge; never retain prediction text."""
from concurrent.futures import ThreadPoolExecutor,wait,FIRST_COMPLETED
import gzip
import hashlib
import json
from pathlib import Path
import time
import urllib.request
import ijson
from judge_longmemeval import Judge,MODEL
from capsule_eval import digest


def main():
    run=Path('benchmark_results/capsule-eval/published-hindsight-openai-judge-v1');run.mkdir(exist_ok=True)
    index=json.loads(Path('benchmarks/hindsight-longmemeval-published-index.json').read_text())
    config={'benchmark':'LongMemEval-S','questions':500,'dataset_sha256':digest('external/data/longmemeval_s_cleaned.json'),
            'model':index['reader'],'judge':MODEL,'source':index['source'],'published_judge':index['judge'],
            'mode':'Rejudge published answers only; no Hindsight execution, no competitor answers retained',
            'runner_sha256':digest(__file__)}
    if (run/'config.json').exists():assert json.loads((run/'config.json').read_text())==config
    else:(run/'config.json').write_text(json.dumps(config,indent=2))
    path=run/'judgments.jsonl';rows=[json.loads(x) for x in path.read_text().splitlines()] if path.exists() else []
    done={r['id']:r for r in rows};seen=set();judge=Judge()
    def check(ident,prediction):
        for attempt in range(3):
            try:return {'id':ident,'variant':'published_hindsight','stratum':judge.references[ident]['question_type'],
                'prediction_sha256':hashlib.sha256(prediction.encode()).hexdigest(),**judge.check(ident,prediction)}
            except Exception:
                if attempt==2:raise
                time.sleep(2**attempt)
    with urllib.request.urlopen(index['source'],timeout=120) as response,gzip.GzipFile(fileobj=response) as stream,ThreadPoolExecutor(max_workers=6) as pool:
        items=ijson.items(stream,'results.item');pending={}
        def fill():
            while len(pending)<6:
                row=next(items,None)
                if row is None:return
                ident=row['query_id'];prediction=row['answer']
                assert ident in judge.references and ident not in seen
                assert isinstance(prediction,str)
                seen.add(ident)
                if ident in done:
                    assert done[ident]['prediction_sha256']==hashlib.sha256(prediction.encode()).hexdigest()
                    continue
                pending[pool.submit(check,ident,prediction)]=ident
        fill()
        while pending:
            finished,_=wait(pending,return_when=FIRST_COMPLETED)
            for future in finished:
                ident=pending.pop(future)
                try:
                    row=future.result()
                    with path.open('a') as f:f.write(json.dumps(row)+'\n')
                    rows.append(row);done[ident]=row
                except Exception as exc:
                    with (run/'errors.jsonl').open('a') as f:f.write(json.dumps({'id':ident,'error':type(exc).__name__+': '+str(exc)})+'\n')
                summary={'expected':500,'judged':len(done),'correct':sum(r['correct'] for r in done.values()),
                    'accuracy_over_all_questions':sum(r['correct'] for r in done.values())/500,'complete':len(done)==500,
                    'published_correct':473,'published_accuracy':0.946,'judge':MODEL}
                (run/'full-summary.json').write_text(json.dumps(summary,indent=2))
                print(json.dumps(summary),flush=True)
            fill()
    assert seen==set(judge.references),'Published artifact IDs differ from benchmark'
    if len(done)!=500:raise SystemExit('Incomplete audit: rerun to retry missing judgments')
    (run/'finished.json').write_text(json.dumps({'finished_at':time.time(),'judged':500}))

if __name__=='__main__':main()
