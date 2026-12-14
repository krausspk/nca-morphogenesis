"""Read-only checks of original server weights and saved binary trajectories."""
import json
from pathlib import Path
import hashlib
import numpy as np

root=Path(__file__).resolve().parent
source=root.parent/'20_Frozen_Robustness_From_Scratch'
digest=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
audit=json.loads((root/'audit.json').read_text())
simulation=json.loads((root/'simulation.json').read_text())
results=json.loads((root/'results.json').read_text())
assert digest(source/'runs/R1/best.pt')==audit['checkpoint_sha256']
assert json.loads((source/'selection.json').read_text())['runs']['R1']['sha256']==audit['checkpoint_sha256']
assert digest(root/'plan.json')==audit['plan_sha256']==simulation['plan_sha256']==results['plan_sha256']
for name,value in audit['source_hashes'].items():assert digest(source/name)==digest(root/name)==value
assert simulation['complete'] and simulation['rollouts']==192 and simulation['max_time']==128
assert simulation['nca_weights_bitwise_unchanged'] and simulation['theta_bitwise_frozen_all_steps']
assert audit['above_seed_is_middle_bar'] and audit['t0_readout_checked_before_first_step']
hashes=[]
for sigma,n in ((0,128),(10,64)):
    raw=np.load(root/f'raw_sigma{sigma}.npz');cohort=results['cohorts'][str(sigma)]
    assert digest(root/f'raw_sigma{sigma}.npz')==results['raw_sha256'][str(sigma)]
    on=np.unpackbits(raw['black_packed'],axis=-1,count=576,bitorder='little').astype(bool)
    assert on.shape==(n,129,576) and raw['watch_logits'].shape==(n,129,24)
    assert np.array_equal(raw['watch_logits']>0,on[:,:,raw['watch_indices']])
    assert not on[:,0].any()
    hashes.extend(raw['h0_sha256'].tolist())
    target=raw['target_mask'];ti=raw['target_indices']
    assert target.sum()==20 and target[552] and not target[0]
    first=np.where(on.any(1),on.argmax(1),-1)
    exact=(on==target).all(-1);ef=np.where(exact.any(1),exact.argmax(1),-1)
    assert int(exact[:,48].sum())==cohort['exact48'] and int(exact[:,128].sum())==cohort['exact128']
    count=sum(int(t>=0 and exact[i,t:].all()) for i,t in enumerate(ef))
    assert count==cohort['continuous_exact_after_first']
    assert int((first[:,552]==2).sum())==cohort['above']['first_on_exactly2']
    for i,event in enumerate(cohort['earliest_events']):
        t=first[i,552]
        observed=first[i][first[i]>=0]
        assert np.sum(first[i]==t)==1 and int(observed.min())==t
        assert event['above_unique_first_grid'] and event['above_unique_first_F']
    assert not on[:,-1,~target].any()
    for j in range(20):
        for k in range(20):
            valid=(first[:,ti[j]]>=0)&(first[:,ti[k]]>=0)
            assert valid.all()
assert len(hashes)==len(set(hashes))==192
print('PASS: original checkpoint/source hashes, 192 unique initial states, exact t0/first-cell/full-F counts and frozen-run audit. No new rollout or training.')
