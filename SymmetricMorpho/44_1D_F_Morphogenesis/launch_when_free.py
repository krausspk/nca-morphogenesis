"""Bounded autonomous queue: wait for preceding 2D job and free assigned GPU1."""
from pathlib import Path
import json
import os
import subprocess
import time

ROOT=Path(__file__).resolve().parent
GPU='GPU-36058b18-22bc-3286-d28a-c517d3d9b4d4'
PYTHON='/home/claus/projects/.venv-task35/bin/python'

def write_status(**data):
  tmp=ROOT/'status.json.tmp';tmp.write_text(json.dumps(data,indent=2)+'\n');os.replace(tmp,ROOT/'status.json')

def main():
  assert not (ROOT/'QUEUE_STARTED.json').exists(),'No duplicate queue'
  (ROOT/'QUEUE_STARTED.json').write_text(json.dumps(dict(pid=os.getpid(),time=time.time(),GPU=GPU,max_wait_seconds=21600),indent=2)+'\n')
  start=time.monotonic()
  while True:
    prior=subprocess.run(['tmux','has-session','-t','nca2d43'],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL).returncode==0
    result=subprocess.run(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader'],capture_output=True,text=True,check=True)
    busy=any(GPU in row for row in result.stdout.splitlines())
    if not prior and not busy:
      break
    elapsed=time.monotonic()-start
    write_status(phase='queued',waiting_for='2D experiment completion and GPU1 free',queue_elapsed_seconds=round(elapsed,1),prior_2D_session=prior,GPU1_busy=busy)
    print(time.strftime('%Y-%m-%d %H:%M:%S%z'),f'QUEUED: prior2D={prior} GPU1_busy={busy} waited={elapsed:.0f}s',flush=True)
    if elapsed>=21600 or (ROOT/'STOP').exists():
      write_status(phase='stopped_before_training',reason='Queue6hour limit or STOP file');return
    time.sleep(30)
  if (ROOT/'STOP').exists():
    write_status(phase='stopped_before_training',reason='STOP file');return
  env=dict(os.environ,CUDA_VISIBLE_DEVICES='1',CUBLAS_WORKSPACE_CONFIG=':4096:8',OPENBLAS_NUM_THREADS='2',OMP_NUM_THREADS='2')
  print(time.strftime('%Y-%m-%d %H:%M:%S%z'),'GPU1 FREE: starting independent1D training',flush=True)
  result=subprocess.run([PYTHON,'-u','train.py'],cwd=ROOT,env=env)
  if result.returncode:
    (ROOT/'launcher_failure.json').write_text(json.dumps(dict(training_exit_code=result.returncode),indent=2)+'\n')
    raise SystemExit(result.returncode)

if __name__=='__main__':main()
