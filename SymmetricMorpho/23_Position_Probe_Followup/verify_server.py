"""Read-only source/budget verification. No NCA steps or probe fitting."""
import json
from pathlib import Path
import hashlib
import numpy as np

root=Path(__file__).resolve().parent
digest=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
audit=json.loads((root/'audit.json').read_text())
results=json.loads((root/'results.json').read_text())
source=root.parent/'20_Frozen_Robustness_From_Scratch'
old=root.parent/'22_Relative_Position_Probes'
assert digest(source/'runs/R1/best.pt')==audit['checkpoint_sha256']
assert json.loads((source/'selection.json').read_text())['runs']['R1']['sha256']==audit['checkpoint_sha256']
for name,value in audit['source_hashes'].items():assert digest(source/name)==digest(old/name)==digest(root/name)==value
for name,value in audit['source_cohort_hashes'].items():assert digest(old/name)==value
assert digest(root/'probe_reference.py')==digest(old/'pilot.py')==audit['probe_reference_sha256']
assert digest(root/'plan.json')==audit['plan_sha256']==results['plan_sha256']
assert results['time_MLPs']==results['ridge_probes']==12 and results['background_MLPs']==4
assert len(results['configs'])==16 and all(v['MLP']['epochs']<=100 for v in results['configs'].values())
assert audit['all_h16_bitwise'] and audit['nca_weights_unchanged'] and audit['all_steps_theta_bitwise_frozen']
assert audit['short_rollouts']==96 and audit['max_new_time']==24
count=0
for sigma in (0,10):
    for split,n in (('train',24),('validation',8),('test',16)):
        early=np.load(root/f'early_sigma{sigma}_{split}.npz')
        historical=np.load(old/f'cohort_sigma{sigma}_{split}.npz')
        assert early['h8'].shape==early['h24'].shape==(n,169,16)
        for key in ('seed_position','pose','uv','local_target_F'):assert np.array_equal(early[key],historical[key])
        assert np.all(early['local_target_F'].sum(1)==20)
        count+=n
assert count==96
print('PASS: exact Task20 R1 and Task22 source hashes; original cohort identities; 96 short rollouts; 12+4 bounded MLPs. No simulation or fitting performed.')
