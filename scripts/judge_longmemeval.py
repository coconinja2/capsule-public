"""Resumable OpenAI judging with the upstream LongMemEval rubric."""
import argparse
import ast
import hashlib
import json
from pathlib import Path
import urllib.error
import urllib.request
from capsule.research_benchmarks import stream_json_array

UPSTREAM = Path('external/LongMemEval/src/evaluation/evaluate_qa.py')
MODEL = 'gpt-4o-2024-08-06'


def rubric():
    tree = ast.parse(UPSTREAM.read_text())
    function = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'get_anscheck_prompt')
    namespace = {}
    exec(compile(ast.Module(body=[function], type_ignores=[]), str(UPSTREAM), 'exec'), namespace)
    return namespace['get_anscheck_prompt']


class Judge:
    def __init__(self):
        self.key = Path('.secrets/openai_api_key').read_text().strip()
        if not self.key:
            raise RuntimeError('OpenAI key file is empty')
        self.prompt = rubric()
        self.references = {r['question_id']:{k:r[k] for k in ['question','question_type','answer']}
                           for r in stream_json_array('external/data/longmemeval_s_cleaned.json')}

    def check(self, ident, prediction):
        ref = self.references[ident]
        prompt = self.prompt(ref['question_type'],ref['question'],ref['answer'],prediction,abstention='_abs' in ident)
        body = {'model':MODEL,'messages':[{'role':'user','content':prompt}],'temperature':0,'max_tokens':10,'n':1}
        from capsule.api_access import require_api_enabled
        require_api_enabled()
        request = urllib.request.Request('https://api.openai.com/v1/chat/completions',data=json.dumps(body).encode(),
            headers={'Authorization':'Bearer '+self.key,'Content-Type':'application/json'})
        try:
            with urllib.request.urlopen(request,timeout=60) as response:
                result = json.load(response)
        except urllib.error.HTTPError as error:
            raise RuntimeError(f'Judge HTTP {error.code}; key and response body withheld') from None
        choice = result['choices'][0]
        verdict = choice['message']['content'].strip()
        if choice['finish_reason'] != 'stop' or verdict.lower().strip('.!') not in {'yes','no'}:
            raise RuntimeError('Judge returned a truncated or ambiguous verdict; not scored')
        return {'judge_model':MODEL,'response_model':result['model'],'verdict':verdict,
                'correct':'yes' in verdict.lower(),'usage':result.get('usage'),
                'rubric_sha256':hashlib.sha256(UPSTREAM.read_bytes()).hexdigest(),
                'prompt_sha256':hashlib.sha256(prompt.encode()).hexdigest()}


def judge_available(run, judge):
    path = run/'judgments.jsonl'
    judgments = [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []
    seen = {(r['id'],r['variant'],r['prediction_sha256'],r['judge_model']) for r in judgments}
    results = run/'results.jsonl'
    for line in results.read_text().splitlines() if results.exists() else []:
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue  # A live writer may not have finished its last line.
        if row['suite'] != 'longmemeval' or row['status'] != 'completed':
            continue
        fingerprint = hashlib.sha256(row['text'].encode()).hexdigest()
        key = (row['id'],row['variant'],fingerprint,MODEL)
        if key in seen:
            continue
        judgment = {'id':row['id'],'variant':row['variant'],'stratum':row['stratum'],
                    'prediction_sha256':fingerprint,**judge.check(row['id'],row['text'])}
        with path.open('a') as f:
            f.write(json.dumps(judgment)+'\n')
        judgments.append(judgment);seen.add(key)
        print(json.dumps({'judged':row['id'],'variant':row['variant'],'correct':judgment['correct']}),flush=True)
    summary = {}
    for variant in sorted({r['variant'] for r in judgments}):
        rows = [r for r in judgments if r['variant']==variant]
        summary[variant] = {'judged':len(rows),'correct':sum(r['correct'] for r in rows),
                            'accuracy':sum(r['correct'] for r in rows)/len(rows),'judge':MODEL}
    (run/'judged-summary.json').write_text(json.dumps({'subset':True,'results':summary,
        'caveat':'Upstream LongMemEval rubric with GPT-4o judge; Hindsight 94.6% used a different reader and Gemini judge.'},indent=2))
    return len(judgments)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('run',type=Path);args=parser.parse_args()
    judge_available(args.run,Judge())
