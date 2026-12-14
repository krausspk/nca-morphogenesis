"""Recover coarse stage walltimes from server-side log birth and completion files."""

import json
from pathlib import Path
import subprocess


def main():
  pairs = (("audit","audit.log","audit.json"),
    ("phase1","phase1.log","phase1_complete.json"),
    ("phase2_400","phase2.log","phase2_budget400_complete.json"),
    ("phase3","phase3.log","phase3_complete.json"),
    ("phase2_800","phase2_800.log","phase2_complete.json"))
  rows = []
  for name,log,end in pairs:
    if not Path(log).exists():
      continue
    birth = int(subprocess.check_output(['stat','-c','%W',log],text=True).strip())
    if birth<=0:
      continue
    finish = Path(end).stat().st_mtime
    rows.append(dict(stage=name,start_unix_seconds=birth,end_unix_seconds=finish,
      wall_seconds=finish-birth,method='log birth to completion mtime; start resolution1s; includes graph setup, validation and output'))
  gpu = subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,name,driver_version,memory.total','--format=csv'],text=True)
  result = dict(stages=rows,gpu_inventory=gpu,
    note='Historical stages were not individually timed by perf_counter. File timestamps give coarse actual process wall durations, not profiler kernel time. Phase4 and correction have instrumented elapsed_seconds.')
  Path('timing.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
  print(json.dumps(result,indent=2))


if __name__=='__main__':
  main()
