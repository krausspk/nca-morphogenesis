# -*- coding: utf-8 -*-
"""Explicit recovery of the not-yet-started F probes; retain all completed work."""
import json
import time
import traceback
import numpy as np
import torch
from common import ROOT,PREV,SOURCE,sha,write,model_for
from relaxation import experiment


def main():
  assert not (ROOT/'run.json').exists()
  assert (ROOT/'W_relaxation.npz').exists() and (ROOT/'W_trials.json').exists()
  assert (ROOT/'relaxation_failure.json').exists() and (ROOT/'failure.json').exists()
  assert 'target.npz' in json.loads((ROOT/'relaxation_failure.json').read_text())['traceback']
  roots=np.load(ROOT/'roots.npz');target=np.load(PREV/'reference.npz')['target']
  assert target.shape==(24,24) and target.sum()==20 and not target[0,0]
  np.savez_compressed(ROOT/'target.npz',target=target)
  write('RECOVERY.json',dict(resolved=False,reason='Missing target.npz at transition to F probes, before any F update',
    retained='All roots, Fourier, threeArnoldi, complete dense spectrum andall42 completed W probes unchanged',
    action='create target from unchanged Task34 reference; run only original F experiment once',
    W_npz_before_sha256=sha(ROOT/'W_relaxation.npz'),start_UTC=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())))
  torch.set_num_threads(2);torch.use_deterministic_algorithms(True);m=model_for()
  for representative in roots['representative_ids']:
    assert not (ROOT/f'F{representative}_relaxation.npz').exists()
    experiment(f'F{representative}',roots['F'][representative],m)
  recovery=json.loads((ROOT/'RECOVERY.json').read_text());assert sha(ROOT/'W_relaxation.npz')==recovery['W_npz_before_sha256']
  recovery['resolved']=True;write('RECOVERY.json',recovery)
  write('run.json',dict(completed=True,code_hashes={name:sha(ROOT/name) for name in ['spectral.py','common.py','eigen_worker.py','relaxation.py','resume.py']},
    plan_sha256=sha(ROOT/'plan.json'),npz_hashes={p.name:sha(p) for p in sorted(ROOT.glob('*.npz'))},
    checkpoint_sha256=sha(SOURCE/'runs/R1/best.pt'),explicit_recovery='RECOVERY.json, no scientific trajectory repeated'))
  print('Task35 numerical runs completed, F part explicitly resumed',flush=True)


if __name__=='__main__':
  try:
    main()
  except Exception:
    write('recovery_failure.json',dict(traceback=traceback.format_exc()));raise
