"""Compare variants only on the same judged questions; incomplete coverage stays visible."""
import argparse
import json
import time
from pathlib import Path


def compare(judgments, baseline='raw'):
    by_variant = {}
    for row in judgments:
        by_variant.setdefault(row['variant'],{})[row['id']] = row
    base = by_variant.get(baseline,{})
    output = {}
    for name, rows in sorted(by_variant.items()):
        common = sorted(set(base) & set(rows))
        wins = sum(not base[i]['correct'] and rows[i]['correct'] for i in common)
        losses = sum(base[i]['correct'] and not rows[i]['correct'] for i in common)
        output[name] = {'judged':len(rows),'matched_to_baseline':len(common),'wins':wins,'losses':losses,
            'baseline_correct_matched':sum(base[i]['correct'] for i in common),
            'candidate_correct_matched':sum(rows[i]['correct'] for i in common),
            'accuracy_delta_matched':(wins-losses)/len(common) if common else None,
            'missing_baseline_ids':sorted(set(rows)-set(base)),
            'missing_candidate_ids':sorted(set(base)-set(rows))}
    return output


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('run',type=Path,nargs='+');args=parser.parse_args()
    configs=[json.loads((run/'config.json').read_text()) for run in args.run]
    for key in ['provider','model','context_tokens','evidence_tokens','output_tokens','manifest_sha256','split']:
        assert len({str(c.get(key)) for c in configs})==1, f'Incompatible comparison setting: {key}'
    rows=[];origins={}
    for run in args.run:
        for line in (run/'judgments.jsonl').read_text().splitlines():
            row=json.loads(line);variant=row['variant']
            origins.setdefault(variant,str(run))
            if origins[variant]!=str(run):row['variant']=run.name+':'+variant
            rows.append(row)
    assert len({r['judge_model'] for r in rows})==1, 'Different judges cannot be pooled'
    report={'generated_at_unix':time.time(),'runs':[str(p) for p in args.run],'baseline':'raw',
            'paired_results':compare(rows),'split':configs[0]['split'],
            'note':'Subset; only shared judged question IDs are compared. No leaderboard claim.'}
    (args.run[0]/'paired-comparison.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))
