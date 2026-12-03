"""Coverage-aware full-run report; detailed failure inspection limited to frozen dev IDs."""
import argparse
from collections import Counter
import json
from pathlib import Path
import re
from capsule.research_benchmarks import stream_json_array


def analyze(run):
    split=json.loads(Path('benchmarks/longmemeval-full-refinement-split-v1.json').read_text())
    rows={r['id']:r for r in map(json.loads,(run/'results.jsonl').read_text().splitlines())}
    judged={r['id']:r for r in map(json.loads,(run/'judgments.jsonl').read_text().splitlines())}
    published=json.loads(Path('benchmarks/hindsight-longmemeval-published-index.json').read_text())
    report={'run':str(run),'splits':{},'failure_diagnostics':{},'limitations':[
        'Missing reference parent in rendered evidence is a retrieval warning, not proof that equivalent evidence is absent.',
        'A rendered reference parent does not establish that the relevant fact was retained.',
        'Detailed failures are inspected only on the frozen development split.',
        'Published Hindsight uses different models and judge; this is not a controlled comparison.']}
    for name,ids in [('all',split['development']+split['confirmation']),('development',split['development']),('confirmation',split['confirmation'])]:
        common=[i for i in ids if i in judged]
        report['splits'][name]={'expected':len(ids),'judged':len(common),'correct':sum(judged[i]['correct'] for i in common),
            'accuracy_all_expected':sum(judged[i]['correct'] for i in common)/len(ids),
            'hindsight_correct_matching_judged':sum(published['records'][i]['correct'] for i in common)}
    failures=[];counts=Counter()
    for item in stream_json_array('external/data/longmemeval_s_cleaned.json'):
        ident=item['question_id']
        if ident not in split['development'] or ident not in judged or judged[ident]['correct']:continue
        row=rows[ident]
        rendered=set(re.findall(r'source=(source-\d+)',row['evidence']))
        mapping={f'source-{i:04d}':sid for i,sid in enumerate(item['haystack_session_ids'])}
        visible={mapping[s] for s in rendered}
        missing=set(item['answer_session_ids'])-visible
        kind='abstention_case' if '_abs' in ident else ('reference_parent_missing' if missing else 'reference_parent_present')
        counts[kind]+=1
        failures.append({'id':ident,'stratum':row['stratum'],'diagnostic':kind,'question':row['question'],
            'reference':item['answer'],'prediction':row['text'],'evidence_tokens':row['evidence_tokens'],
            'missing_reference_parent_count':len(missing),'output_truncated':row.get('output_truncated',False),
            'evidence':row['evidence'],
            'reference_sessions':[{'date':date,'turns':turns} for sid,date,turns in zip(item['haystack_session_ids'],item['haystack_dates'],item['haystack_sessions']) if sid in item['answer_session_ids']]})
    report['failure_diagnostics']=dict(counts)
    (run/'development-failures.json').write_text(json.dumps(failures,indent=2))
    (run/'comparison-audit.json').write_text(json.dumps(report,indent=2))
    return report

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('run',type=Path);args=parser.parse_args()
    print(json.dumps(analyze(args.run),indent=2))
