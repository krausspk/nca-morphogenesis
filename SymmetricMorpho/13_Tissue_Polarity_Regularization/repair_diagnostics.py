"""Preserve originals, correct observer diagnostic buffers, certify primary identity."""

import hashlib
import json
from pathlib import Path
import shutil
import tarfile
import time

import numpy as np
import torch

from evaluate import evaluate
from train import ARMS,write_json


def digest(p):
  return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
  torch.set_num_threads(2)
  started = time.perf_counter()
  items = []
  for arm in ARMS:
    run = Path('runs')/arm
    for path in (run/'budget_400',run):
      archive = path/'archived.json'
      originals = path/'diagnostic_originals'
      originals.mkdir(exist_ok=True)
      if archive.exists() and not (originals/'archived.json').exists():
        shutil.copy2(archive,originals/'archived.json')
      jobs = sorted(set([*path.glob('test_*.json'),*path.glob('selection_*.json'),
                         *[path/p.name for p in originals.glob('test_*.json')],
                         *[path/p.name for p in originals.glob('selection_*.json')]]))
      for p in jobs:
        prior = originals/p.name
        if not prior.exists():
          p.rename(prior)
          p.with_suffix('.npz').rename(originals/p.with_suffix('.npz').name)
        old = json.loads(prior.read_text())
        prefix = p.stem.split('_')[0]
        report = evaluate(path,old['steps'],old['samples'],old['seed'],old['continuation_from'],prefix)
        with np.load(originals/p.with_suffix('.npz').name) as a,np.load(p.with_suffix('.npz')) as b:
          for key in a.files:
            if key!='pose_errors':
              assert np.array_equal(a[key],b[key]),(str(p),key)
          specific = b['pose_errors'][np.arange(old['samples']),:,b['pose']]
          assert np.array_equal(specific,b['errors']),str(p)
        items.append(dict(path=str(p),primary_arrays_bitwise_equal=True,
          original_json_sha256=digest(prior),original_npz_sha256=digest(originals/p.with_suffix('.npz').name),
          corrected_json_sha256=digest(p),corrected_npz_sha256=digest(p.with_suffix('.npz')),
          corrected_elapsed_seconds=report['elapsed_seconds'],prior_elapsed_seconds=old.get('elapsed_seconds')))
        torch.cuda.empty_cache()
      if archive.exists():
        old_index = json.loads((originals/'archived.json').read_text())
        files = dict(old_index['files'])
        for p in originals.iterdir():
          files[str(p.relative_to(path))] = digest(p)
        for p in path.glob('test_*'):
          files[p.name] = digest(p)
        write_json(archive,dict(files=files,reason=old_index['reason'],
          correction='Original diagnostic arrays retained in diagnostic_originals; corrected pose_errors verified against prescribed errors. All other arrays bitwise identical.'))
  write_json(Path('diagnostic_correction.json'),dict(passed=True,cohorts=items,
    elapsed_seconds=time.perf_counter()-started,
    reason='Observer.metrics reassigned the pose diagnostic tensor outside graph capture. Use stable preallocated buffer and copy_. Primary metrics, trajectories, checkpoints and selection are unchanged.'))
  # A small transfer bundle containing only changed diagnostics and original evidence.
  with tarfile.open('diagnostic_correction.tar.gz','w:gz') as tar:
    tar.add('diagnostic_correction.json')
    for arm in ARMS:
      for path in (Path('runs')/arm,Path('runs')/arm/'budget_400'):
        for p in path.iterdir():
          if p.name=='diagnostic_originals' or p.name=='archived.json' or p.name.startswith(('test_','selection_')):
            tar.add(p)


if __name__=='__main__':
  main()
