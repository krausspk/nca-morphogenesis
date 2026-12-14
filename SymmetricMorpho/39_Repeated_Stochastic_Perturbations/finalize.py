"""Finalize display-only revisions without repeating validated simulations."""
import subprocess
import sys
from common import *

def main():
  assert json.loads((ROOT/'verification.json').read_text())['passed']
  for script in ['figures.py','report.py']:
    subprocess.run([sys.executable,'-u',str(ROOT/script)],cwd=ROOT,check=True)
  link=json.loads((ROOT/'figure_linkage.json').read_text());assert link['code_sha256']==sha(ROOT/'figures.py') and link['conditions_sha256']==sha(ROOT/'conditions.json') and link['pca_sha256']==sha(ROOT/'pca_fit.npz')
  for e in link['examples']:
    for kind in ['fields','projection']:
      assert e[kind+'_sha256']==sha(ROOT/f'selected/{e["id"]}_{kind}.npz')
  write('FINALIZATION.json',dict(display_only_revision=True,measured_inputs_unchanged_and_hash_verified=True,data_audit_sha256=sha(ROOT/'verification.json'),figure_linkage_sha256=sha(ROOT/'figure_linkage.json'),figures_code_sha256=sha(ROOT/'figures.py'),time=time.time(),resources=safe()))

if __name__=='__main__':
  main()
