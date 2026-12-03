"""Serial Capsule-only development runs, with live external QA judging."""
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time
from judge_longmemeval import Judge, judge_available

ROOT = Path(__file__).resolve().parents[1]


def main():
    judge = Judge()
    calibration = judge.check('4f54b7c9','2')
    (ROOT/'benchmark_results/capsule-eval/judge-calibration.json').write_text(json.dumps(calibration,indent=2))
    print('OpenAI judge generation verified; calibration verdict:',calibration['verdict'],flush=True)
    stages = [
        ('openai-longmemeval-dev-v1',['--suites','longmemeval','--variants','raw','spans','global_spans','balanced_spans']),
        ('openai-ruler-longbench-dev-v1',['--suites','ruler','longbench','--variants','raw','balanced_spans','verified_aggregate']),
    ]
    for name,arguments in stages:
        run = ROOT/'benchmark_results/capsule-eval'/name
        run.mkdir(parents=True,exist_ok=True)
        snapshot = run/'source-snapshot';snapshot.mkdir(exist_ok=True)
        for source in [ROOT/'scripts/capsule_eval.py',*list((ROOT/'src/capsule').glob('*.py'))]:
            dest = snapshot/source.name
            if not dest.exists():shutil.copyfile(source,dest)
        print('Starting',name,flush=True)
        with (run/'process.log').open('a') as log:
            proc = subprocess.Popen([sys.executable,'scripts/capsule_eval.py','--provider','openai','--model','gpt-4.1-2025-04-14','--output',str(run),*arguments],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
            (run/'process.json').write_text(json.dumps({'pid':proc.pid,'started':time.time()}))
            try:
                while proc.poll() is None:
                    if name=='openai-longmemeval-dev-v1':judge_available(run,judge)
                    time.sleep(5)
                if proc.returncode:
                    raise RuntimeError(f'{name} exited {proc.returncode}; inspect preserved process.log')
                if name=='openai-longmemeval-dev-v1':judge_available(run,judge)
            finally:
                if proc.poll() is None:
                    proc.terminate();proc.wait(timeout=30)
        print('Finished',name,flush=True)
    print('Development stages complete; reserved evaluation cases remain untouched.',flush=True)


if __name__=='__main__':main()
