"""Read archived models and regenerate RNG inputs only; no dynamics or training."""
from pathlib import Path
import hashlib
import json
import sys
import numpy as np
import torch

task=Path(sys.argv[1]);sys.path.insert(0,str(task))
torch.set_num_threads(2)
plan=json.loads((task/'plan.json').read_text());seed=plan.get('final_test_seed',plan.get('test_seed'))
checks=[];hashes={};test_positions=None
names=['R1'] if task.name.startswith('45_') else ['R1','R2']
for name in names:
  z=np.load(task/name/'independent_test.npz')
  assert np.array_equal(np.bincount(z['pose'],minlength=4),[16]*4)
  positions=np.stack([z['pose'],z['seed_position']])
  if test_positions is None:test_positions=positions
  else:assert np.array_equal(test_positions,positions)
  hashes[name]={k:hashlib.sha256(z[k].tobytes()).hexdigest() for k in ['pose','seed_position']}
  w=torch.load(task/name/'best.pt',map_location='cpu',weights_only=True)
  D=w['readout.weight'].shape[1];assert w['update.0.weight'].shape==(64,4*D) and w['update.2.weight'].shape==(D+1,64)
  checks.append(dict(run=name,D=D,parameters=sum(v.numel() for v in w.values()),checkpoint_sha256=hashlib.sha256((task/name/'best.pt').read_bytes()).hexdigest()))
for name,digest in plan['code_sha256'].items():assert hashlib.sha256((task/name).read_bytes()).hexdigest()==digest,name
reference=torch.load(Path('/home/claus/projects/SymmetricMorpho/20_Frozen_Robustness_From_Scratch/runs/R1/best.pt'),map_location='cpu',weights_only=True)
assert sum(v.numel() for v in reference.values())==5282
print(json.dumps(dict(task=task.name,passed=True,test_seed=seed,validation_seed=plan['validation_seed'],
  archived_test_positions_and_pose_balance_checked=True,test_position_hashes=hashes,models=checks,reference16D_parameters=5282,
  initial_field_regeneration='Not performed: current CUDA driver/library mismatch; full initial test fields were not archived',
  original_code_hashes_match=True,new_NCA_updates=0,new_optimization_steps=0),indent=2))
