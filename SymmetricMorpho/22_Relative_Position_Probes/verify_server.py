"""Read-only server provenance/data checks. No rollouts or fitting."""
import hashlib
import json
from pathlib import Path
import numpy as np

root=Path(__file__).resolve().parent
source=root.parent/'20_Frozen_Robustness_From_Scratch'
audit=json.loads((root/'audit.json').read_text(encoding='utf-8'))
results=json.loads((root/'results.json').read_text(encoding='utf-8'))
digest=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
assert digest(source/'runs/R1/best.pt')==audit['checkpoint_sha256']
assert json.loads((source/'selection.json').read_text())['runs']['R1']['sha256']==audit['checkpoint_sha256']
for name,value in audit['source_hashes'].items():
    assert digest(root/name)==value==digest(source/name)
assert results['rollouts']==96 and results['max_time']==128
assert results['angles_frozen_every_step'] and results['nca_weights_unchanged']
seen=set()
for sigma in (0,10):
    for split,n in (('train',24),('validation',8),('test',16)):
        data=np.load(root/f'cohort_sigma{sigma}_{split}.npz')
        assert all(data[f'h{t}'].shape==(n,169,16) for t in (16,32,48,128))
        assert np.all(data['local_target_F'].sum(1)==20)
        assert np.all(data['uv'][84]==0)
        for i in range(n):
            value=hashlib.sha256(data['h16'][i].tobytes()).hexdigest()
            assert value not in seen,'Repeated organism across cohorts'
            seen.add(value)
assert len(seen)==96
for sigma,config in results['configs'].items():
    assert config['MLP']['epochs']<=100
    assert len(config['ridge']['trials'])==len(config['shuffle']['trials'])==3
print('PASS: original server R1/checkpoint and module hashes; 96 distinct organisms; fixed probe budget. No new simulation.')
