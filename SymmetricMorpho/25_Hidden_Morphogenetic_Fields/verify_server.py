"""Independent saved-basis checks. No NCA steps, no PCA fitting."""
import hashlib
import json
from pathlib import Path
import numpy as np
import torch

root=Path(__file__).resolve().parent
source=root.parent/'20_Frozen_Robustness_From_Scratch'
digest=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
audit=json.loads((root/'audit.json').read_text());simulation=json.loads((root/'simulation.json').read_text());result=json.loads((root/'results.json').read_text())
assert digest(source/'runs/R1/best.pt')==audit['checkpoint_sha256']
selected=json.loads((source/'selection.json').read_text())['runs']['R1']
assert selected['update']==2500 and selected['sha256']==audit['checkpoint_sha256']
for name,value in audit['source_hashes'].items():assert digest(root/name)==digest(source/name)==value
assert digest(root/'plan.json')==audit['plan_sha256']==result['plan_sha256']==simulation['plan_sha256']
assert digest(root/'raw_full.npz')==simulation['raw_sha256']==result['raw_sha256']
assert simulation['complete'] and simulation['rollouts']==32 and simulation['max_time']==48
assert simulation['nca_weights_bitwise_unchanged'] and simulation['theta_bitwise_frozen_all_steps']
raw=np.load(root/'raw_full.npz');basis=np.load(root/'pca_basis.npz');fields=np.load(root/'pc_fields.npz')
h=raw['h'];ll=raw['logits'];assert h.shape==(32,49,24,24,16) and ll.shape==(32,49,24,24)
assert len(set(raw['h0_sha256']))==32
state=torch.load(source/'runs/R1/best.pt',map_location='cpu',weights_only=True)
assert np.array_equal(raw['readout_w'],state['readout.weight'].numpy().reshape(16))
assert float(raw['readout_b'])==float(state['readout.bias'][0])
u,v=np.meshgrid(np.arange(-6,7),np.arange(-6,7));idx=(-v.ravel()%24)*24+(u.ravel()%24)
x=h.reshape(32,49,576,16)[:,:,idx].astype('float64');logit=ll.reshape(32,49,576)[:,:,idx].astype('float64')
mu=basis['mu'];E=basis['eigenvectors'];ev=basis['eigenvalues'];cov=basis['covariance']
assert np.allclose(E.T@E,np.eye(16),atol=1e-12) and np.all(np.diff(ev)<=0)
assert np.allclose(cov@E,E*ev,atol=1e-10)
assert np.allclose(mu,x[:24].mean((0,1,2)),atol=1e-12)
for j in range(16):assert E[np.argmax(abs(E[:,j])),j]>0
fit=x[:24].reshape(-1,16);centered=fit-mu
assert np.allclose(cov,centered.T@centered/len(fit),atol=1e-10)
z=(x-mu)@E;contribution=z*basis['readout_loading']
assert np.max(abs(z@E.T+mu-x))<1e-10
assert np.max(abs(basis['b_eff']+contribution.sum(-1)-logit))<2e-5
assert np.array_equal((basis['b_eff']+contribution.sum(-1))>0,logit>0)
assert np.allclose(fields['scores'].reshape(32,49,169,16),z,atol=2e-6)
assert np.allclose(fields['contributions'].reshape(32,49,169,16),contribution,atol=2e-6)
series=np.load(root/'target_series.npz');assert series['logits'].shape==(8,49,20) and series['contributions'].shape==(8,49,20,16)
assert np.max(abs(series['b_eff']+series['contributions'].sum(-1)-series['logits']))<2e-5
local=np.load(root/'local_subspace_axes.npz')
for name in ('early_middle','remaining_middle','upper_and_stem','background'):
    components=[local[name+'_'+comp+'_covariance'] for comp in ('time_mean_trajectory','between_organisms_given_cell_time','spatial_mean_differences')]
    assert np.allclose(sum(components),local[name+'_pooled_covariance'],atol=1e-10)
for item in result['principal_angles']:
    A=local[item['region_A']+'_pooled_axes'][:,:2];B=local[item['region_B']+'_pooled_axes'][:,:2]
    sv=np.linalg.svd(A.T@B,compute_uv=False)
    assert np.allclose(sv,[item['singular_value1'],item['singular_value2']],atol=1e-12)
assert result['activation']['above_first2']==result['activation']['above_unique_first']==32
print('PASS: original F-R1, complete32x49 grids, fit-only common PCA, exact h/readout algebra, fixed held-out application, regional covariance identities and principal angles. No rollout/refit.')
