"""Paired comparisons with model/budget differences made explicit."""
import argparse
import json
import math
from pathlib import Path


def compare(base,candidate):
    def load(run):
        return {r['id']:r for r in map(json.loads,(run/'judgments.jsonl').read_text().splitlines())}
    a=load(base);b=load(candidate)
    ac=json.loads((base/'config.json').read_text());bc=json.loads((candidate/'config.json').read_text())
    assert ac['dataset_sha256']==bc['dataset_sha256']
    assert {r['judge_model'] for r in a.values()}=={r['judge_model'] for r in b.values()}
    ids=sorted(a.keys() & b.keys())
    wins=[i for i in ids if not a[i]['correct'] and b[i]['correct']]
    losses=[i for i in ids if a[i]['correct'] and not b[i]['correct']]
    n=len(wins)+len(losses)
    p=min(1,2*sum(math.comb(n,k) for k in range(min(len(wins),len(losses))+1))/2**n) if n else 1
    return {'baseline':str(base),'candidate':str(candidate),'matched':len(ids),
        'baseline_correct':sum(a[i]['correct'] for i in ids),'candidate_correct':sum(b[i]['correct'] for i in ids),
        'wins':wins,'losses':losses,'mcnemar_exact_p':p,
        'settings_differences':{k:{'baseline':ac.get(k),'candidate':bc.get(k)} for k in ['model','reasoning_effort','variant','reader_policy','evidence_tokens','context_tokens','output_tokens'] if ac.get(k)!=bc.get(k)},
        'implementation_hashes_differ':ac.get('source_hashes')!=bc.get('source_hashes'),
        'note':'Paired shared questions only. Development comparisons are exploratory and selected after multiple trials.'}

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('baseline',type=Path);parser.add_argument('candidate',type=Path);args=parser.parse_args()
    result=compare(args.baseline,args.candidate)
    (args.candidate/('paired-with-'+args.baseline.name+'.json')).write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2))
