# -*- coding: utf-8 -*-
"""Recover failed F archive write using only own Task35 files and private storage."""
import json
import shutil
import time
import traceback
from pathlib import Path
import numpy as np
import torch
from common import ROOT,SOURCE,sha,write,model_for
from relaxation import experiment


def main():
  assert not (ROOT/'run.json').exists()
  prior=json.loads((ROOT/'recovery_failure.json').read_text())
  assert 'No space left on device' in prior['traceback']
  task_storage=Path('/data/claus/private/SymmetricMorpho/35_Fixed_Point_Verification_and_Spectral_Stability').resolve()
  assert str(task_storage).startswith('/data/claus/private/SymmetricMorpho/')
  task_storage.mkdir(parents=True,exist_ok=True)
  assert shutil.disk_usage(task_storage).free>2*1024**3
  expected_root=Path('/home/claus/projects/SymmetricMorpho/35_Fixed_Point_Verification_and_Spectral_Stability').resolve()
  assert ROOT==expected_root
  moves=[]
  for name,dest in [('W_relaxation.npz','W_relaxation.npz'),('F0_relaxation.npz','F0_relaxation_incomplete_attempt1.npz.partial')]:
    source=ROOT/name;destination=task_storage/dest
    assert source.is_file() and not source.is_symlink() and not destination.exists()
    digest=sha(source);size=source.stat().st_size
    shutil.move(str(source),str(destination));assert sha(destination)==digest
    if name.startswith('W'):
      source.symlink_to(destination)
    moves.append(dict(source=str(source),destination=str(destination),bytes=size,sha256=digest))
  final_path=task_storage/'F0_relaxation.npz';assert not final_path.exists()
  (ROOT/'F0_relaxation.npz').symlink_to(final_path)
  write('STORAGE_RECOVERY.json',dict(resolved=False,reason='OS ENOSPC writing completed F simulation archive on full system partition',
    moves=moves,data_directory=str(task_storage),action='one deterministic repeat of F30 probes, same code/starts/seeds/amplitudes/horizon',
    retained='complete W, roots and all spectra unchanged; incomplete F archive retained privately for provenance',
    system_free_after_moves=shutil.disk_usage(ROOT).free,start_UTC=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())))
  torch.set_num_threads(2);torch.use_deterministic_algorithms(True);roots=np.load(ROOT/'roots.npz');m=model_for()
  for representative in roots['representative_ids']:
    experiment(f'F{representative}',roots['F'][representative],m)
  storage=json.loads((ROOT/'STORAGE_RECOVERY.json').read_text());storage['resolved']=True
  # Check all actually logged progress values against the first execution.
  old=[line.strip() for line in (ROOT/'recovery.log').read_text().splitlines() if line.startswith('F0 ') and 'active' in line]
  new=[line.strip() for line in (ROOT/'storage_recovery.log').read_text().splitlines() if line.startswith('F0 ') and 'active' in line]
  assert all(line in new for line in old)
  storage['identical_prior_progress_lines']=old;write('STORAGE_RECOVERY.json',storage)
  recovery=json.loads((ROOT/'RECOVERY.json').read_text());assert sha(ROOT/'W_relaxation.npz')==recovery['W_npz_before_sha256']
  recovery['resolved']=True;recovery['additional_archive_failure']='STORAGE_RECOVERY.json';write('RECOVERY.json',recovery)
  write('run.json',dict(completed=True,code_hashes={name:sha(ROOT/name) for name in ['spectral.py','common.py','eigen_worker.py','relaxation.py','resume.py','storage_recovery.py']},
    plan_sha256=sha(ROOT/'plan.json'),npz_hashes={p.name:sha(p) for p in sorted(ROOT.glob('*.npz'))},
    checkpoint_sha256=sha(SOURCE/'runs/R1/best.pt'),explicit_recovery='RECOVERY.json and STORAGE_RECOVERY.json; F repeated once because its archive write failed'))
  print('Task35 numerical runs completed, storage recovery resolved',flush=True)


if __name__=='__main__':
  try:
    main()
  except Exception:
    write('storage_recovery_failure.json',dict(traceback=traceback.format_exc()));raise
