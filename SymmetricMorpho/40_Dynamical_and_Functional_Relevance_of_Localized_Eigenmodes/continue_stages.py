"""Continue authorized conditional stages after the bounded screen finishes."""
import time,json,subprocess,sys
from common import ROOT,write
start=time.time()
while time.time()-start<1800:
  p=ROOT/'screen_status.json'
  if p.exists():
    status=json.loads(p.read_text())['status']
    if status=='complete':
      subprocess.run([sys.executable,str(ROOT/'stage_causal.py')],check=True);break
    if status not in ['running']:
      write('causal_status.json',dict(stage='causal',status='skipped',reason='screen did not complete',screen_status=status));break
  time.sleep(10)
else:write('causal_status.json',dict(stage='causal',status='skipped',reason='bounded wait for screen expired'))
