"""Finish this local pilot serially, preserving every original attempt."""
import argparse
import json
import os
import subprocess
import time
from pathlib import Path

from audit_letta_run import audit

ROOT = Path(__file__).resolve().parents[1]


def collect_results(attempts):
    rows = []
    for directory in attempts:
        run = Path(directory)
        manifest = json.loads((run / 'manifest.json').read_text())
        results = run / 'results.jsonl'
        for line in results.read_text().splitlines() if results.exists() else []:
            row = json.loads(line)
            rows.append({'run': directory, 'suite': manifest['suite'], 'case_id': manifest['case_id'],
                         **{k: v for k, v in row.items() if k not in {'raw', 'evidence'}}})
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--wait-pid', type=int, required=True)
    parser.add_argument('--longbench-run', type=Path, required=True)
    parser.add_argument('--longmemeval-run', type=Path, required=True)
    parser.add_argument('--report', type=Path, required=True)
    args = parser.parse_args()
    while True:
        try:
            os.kill(args.wait_pid, 0)
        except ProcessLookupError:
            break
        time.sleep(10)
    attempts = []
    for suite, run in [('longbench', args.longbench_run), ('longmemeval', args.longmemeval_run)]:
        original = [json.loads(line) for line in (run / 'results.jsonl').read_text().splitlines()]
        attempts.append(str(run))
        if list(run.glob('letta-ingest-*.json')):
            (run / 'letta-trace-audit.json').write_text(json.dumps(audit(run), indent=2))
        hindsight = [r for r in original if r['system'] == 'hindsight']
        if not hindsight or hindsight[-1]['status'] == 'infrastructure_error':
            before = set((ROOT / 'benchmark_results/local').glob(suite + '-*'))
            print('Retrying Hindsight:', suite, flush=True)
            result = subprocess.run([str(ROOT / '.venv/bin/python'), 'scripts/local_match.py',
                '--suite', suite, '--systems', 'hindsight'], cwd=ROOT)
            after = set((ROOT / 'benchmark_results/local').glob(suite + '-*'))
            attempts.extend(str(p.relative_to(ROOT)) for p in sorted(after - before))
            print('Retry process exit:', result.returncode, flush=True)
        args.report.write_text(json.dumps({'status': 'running' if suite == 'longbench' else 'finished',
            'representative_benchmark': False, 'attempt_directories': attempts, 'results': collect_results(attempts),
            'note': 'One shortest-first case per suite. Preserve infrastructure failures separately. RULER integration results are documented in docs/local-comparison-status.md.'}, indent=2))
    print('Pilot attempt report:', args.report, flush=True)


if __name__ == '__main__':
    main()
