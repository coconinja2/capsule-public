"""Invoke pinned upstream RULER generators without changing their task logic."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import runpy
import subprocess
import sys
import yaml


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, default=Path('external/data/ruler_16k_holdout_v1'))
    parser.add_argument('--samples', type=int, default=10)
    parser.add_argument('--length', type=int, default=16384)
    parser.add_argument('--seed', type=int, default=20261120)
    args = parser.parse_args()
    root = Path('external/RULER-main/scripts').resolve()
    constants = runpy.run_path(str(root / 'data/synthetic/constants.py'))['TASKS']
    tasks = yaml.safe_load((root / 'synthetic.yaml').read_text())
    args.output.mkdir(parents=True, exist_ok=True)
    config = {'seed':args.seed,'samples_per_task':args.samples,'max_sequence_tokens':args.length,
              'tokenizer':'Qwen/Qwen2.5-3B-Instruct','qa_question_offset':100,
              'upstream_commit':subprocess.check_output(['git','-C',str(root),'rev-parse','HEAD'],text=True).strip(),
              'note':'Fresh evaluation data. No predictions generated. Official base templates with answer prefix. UUID generation may not be seed-deterministic; exact generated files are hashed.'}
    manifest = args.output / 'generation.json'
    if manifest.exists():
        raise SystemExit('Existing generation manifest; use a new output directory rather than overwrite data')
    manifest.write_text(json.dumps(config,indent=2))
    records = []
    for task, customized in sorted(tasks.items()):
        base = constants[customized['task']]
        command = [sys.executable,str(root / 'data/synthetic' / (customized['task']+'.py')),
            '--save_dir',str(args.output.resolve()),'--save_name',task,'--subset','validation',
            '--tokenizer_path',str(Path('external/qwen2.5-3b-tokenizer').resolve()),'--tokenizer_type','hf',
            '--max_seq_length',str(args.length),'--tokens_to_generate',str(base['tokens_to_generate']),
            '--num_samples',str(args.samples),'--random_seed',str(args.seed),
            '--template',base['template']+base.get('answer_prefix','')]
        for key,value in customized.get('args',{}).items():
            command += ['--'+key,str(value)]
        if customized['task']=='qa':
            command += ['--pre_samples','100']
        env = {**os.environ,'NLTK_DATA':str(Path('external/nltk_data').resolve()),'HF_HUB_OFFLINE':'1'}
        with (args.output/(task+'.log')).open('x') as log:
            result = subprocess.run(command,env=env,stdout=log,stderr=subprocess.STDOUT)
        output = args.output/task/'validation.jsonl'
        record = {'task':task,'command':command,'exit_code':result.returncode}
        if output.exists():
            record.update(samples=len(output.read_text().splitlines()),sha256=hashlib.sha256(output.read_bytes()).hexdigest())
        records.append(record)
        manifest.write_text(json.dumps({**config,'tasks':records},indent=2))
        print(json.dumps({k:v for k,v in record.items() if k!='command'}),flush=True)
        if result.returncode or record.get('samples')!=args.samples:
            raise SystemExit('Generation failed; inspect preserved task log')


if __name__=='__main__':
    main()
