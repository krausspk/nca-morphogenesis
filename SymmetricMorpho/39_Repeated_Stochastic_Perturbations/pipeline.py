"""Persistent downstream analysis, entered only after primary completion."""
import subprocess
import sys
from common import *

def main():
  while not (ROOT/'primary_complete.json').exists():
    assert time.time()-json.loads((ROOT/'PRIMARY_STARTED.json').read_text())['time']<14400
    time.sleep(10)
  for script,marker in [('analyze.py','summary.json'),('replay_fit.py','pca_fit.npz'),('replay_project.py','project_complete.json'),('figures.py','figure_linkage.json'),('verify.py','verification.json'),('report.py','resource_audit.json')]:
    if (ROOT/marker).exists():
      print('Already complete',script,flush=True);continue
    print('Starting',script,flush=True);subprocess.run([sys.executable,'-u',str(ROOT/script)],check=True,cwd=ROOT)
  write('pipeline_complete.json',dict(completed=True,time=time.time(),resources=safe()))
  print('Pipeline complete',flush=True)

if __name__=='__main__':
  main()
