"""Verify artifacts, no new NCA step, PCA fit, or classifier fit."""
import json
import sys
import hashlib
import numpy as np
import torch
from prepare import ROOT,sha,write,CHECKPOINT,BASIS
from analyze import read,ix,classification

def main():
  plan=json.loads((ROOT/'plan.json').read_text());sim=json.loads((ROOT/'simulation.json').read_text());r=json.loads((ROOT/'results.json').read_text());audit=json.loads((ROOT/'audit.json').read_text())
  source=ROOT.parent/'20_Frozen_Robustness_From_Scratch';old=ROOT.parent/'25_Hidden_Morphogenetic_Fields'
  assert sha(source/'runs/R1/best.pt')==CHECKPOINT and sha(old/'pca_basis.npz')==BASIS
  assert sha(old/'raw_full.npz')==plan['historical_raw_sha256'] and sha(ROOT.parent/'24_F_Activation_Timing/target_summary.tsv')==plan['task24_timing_sha256']
  assert sha(ROOT/'raw_early.npz')==sim['raw_sha256']==r['raw_sha256']
  assert sha(ROOT/'plan.json')==sim['plan_sha256']==r['plan_sha256']==audit['plan_sha256']
  assert sim['complete'] and sim['organisms']==32 and sim['max_time']==6 and sim['theta_all_steps_bitwise'] and sim['nca_weights_bitwise_unchanged']
  for name,value in audit['source_hashes'].items():
    assert sha(ROOT/name)==sha(source/name)==value
  state=torch.load(source/'runs/R1/best.pt',map_location='cpu',weights_only=True);basis=np.load(old/'pca_basis.npz')
  assert np.array_equal(basis['readout_w'],state['readout.weight'].numpy().reshape(16)) and float(basis['readout_b'])==float(state['readout.bias'][0])
  E=basis['eigenvectors'];mu=basis['mu'];a=basis['readout_loading'];b_eff=float(basis['b_eff'])
  assert np.allclose(E.T@E,np.eye(16),atol=1e-12)
  raw=np.load(ROOT/'raw_early.npz');h=raw['h'].reshape(32,7,576,16).astype('float64');ll=raw['logits'].reshape(32,7,576)
  assert raw['h'].shape==(32,7,24,24,16) and np.array_equal(raw['data_seeds'],np.arange(271000,271032))
  hashes=[]
  for i,pos in enumerate(raw['seed_positions']):
    absolute=np.roll(raw['h'][i,0],(int(pos)//24,int(pos)%24),axis=(0,1))
    hh=hashlib.sha256(absolute.tobytes()).hexdigest();assert hh==str(raw['h0_sha256'][i]);hashes.append(hh)
  assert len(set(hashes))==32
  zfull=(h-mu)@E;assert np.max(abs(zfull@E.T+mu-h))<1e-10
  assert np.max(abs(b_eff+(zfull*a).sum(-1)-ll))<2e-5
  u,v=np.meshgrid(np.arange(-6,7),np.arange(-6,7));idx=(-v.ravel()%24)*24+(u.ravel()%24)
  z=zfull[:,:,idx];c=z*a;local_ll=ll[:,:,idx];fields=np.load(ROOT/'early_fields.npz')
  assert np.allclose(fields['scores'].reshape(32,7,169,16),z,atol=1e-6)
  assert np.allclose(fields['contributions'].reshape(32,7,169,16),c,atol=1e-6)
  assert np.allclose(fields['full_grid_PC1_3'].reshape(32,7,576,3),zfull[:,:,:,:3],atol=1e-6)
  assert np.allclose(fields['score_mean'].reshape(7,169,16),z.mean(0),atol=1e-12)
  assert np.allclose(fields['score_sd'].reshape(7,169,16),z.std(0,ddof=1),atol=1e-12)
  assert np.allclose(fields['delta_mean'].reshape(6,169,16),np.diff(z,axis=1).mean(0),atol=1e-12)
  assert np.allclose(fields['delta_sd'].reshape(6,169,16),np.diff(z,axis=1).std(0,ddof=1),atol=1e-12)
  on=ll>0
  for i in range(32):
    earliest=next(t for t in range(7) if on[i,t].any())
    assert earliest==2 and on[i,2].sum()==1 and on[i,2,552]
  # Reproduce each fixed predictor from train-only standardization and stored slopes.
  models=np.load(ROOT/'predictors.npz');pp=np.load(ROOT/'prediction_probabilities.npz');y=local_ll[:,2]>0
  assert np.array_equal(y,pp['y']) and np.all(y.sum(1)==1)
  metrics=read(ROOT/'prediction_organisms.tsv');lookup={(x['model'],int(x['organism'])):x for x in metrics}
  metric_checks=0
  for name,features in (('z1',z[:,1,:,:1]),('z1_z2',z[:,1,:,:2]),('z1_z2_z3',z[:,1,:,:3]),('c1_c2_c3',c[:,1,:,:3])):
    X=features[:16].reshape(-1,features.shape[-1]);mean=models[name+'_mean'];sd=models[name+'_sd'];beta=models[name+'_beta']
    assert np.allclose(mean,X.mean(0),atol=1e-12) and np.allclose(sd,X.std(0).clip(1e-6),atol=1e-12)
    eta=((features-mean)/sd)@beta[:-1]+beta[-1];p=1/(1+np.exp(-np.clip(eta,-60,60)))
    assert np.allclose(p,pp[name],atol=1e-12)
    for i in range(32):
      values=classification(p[i],y[i]);row=lookup[(name,i)]
      for key,value in values.items():
        assert np.isclose(float(row[key]),value,atol=1e-12)
      metric_checks+=1
  assert np.max(abs(pp['z1_z2_z3']-pp['c1_c2_c3']))<1e-10
  for group in r['prediction_summary']:
    selected=[x for x in metrics if x['split']==group['split'] and x['model']==group['model']]
    for key in ('ROC_AUC','AP','balanced_accuracy','precision','recall','F1','accuracy','TP','FP','FN'):
      values=np.array([float(x[key]) for x in selected])
      assert np.isclose(values.mean(),group[key+'_mean']) and np.isclose(values.std(ddof=1),group[key+'_sd'])
  # Independently check all20 fixed reference positions/times against historical h.
  ref=read(ROOT/'historical_reference_crossings.tsv');hist=np.load(old/'raw_full.npz')
  hz=(hist['h'][24:].reshape(8,49,576,16)[:,:,idx].astype('float64')-mu)@E
  hl=hist['logits'][24:].reshape(8,49,576)[:,:,idx]
  for row in ref:
    i=int(row['historical_organism'])-24;j=ix(int(row['u']),int(row['v']));t=int(row['task24_median_first'])
    for stage,time in (('before',t-1),('at',t),('after',t+1)):
      assert np.isclose(float(row['logit_'+stage]),hl[i,time,j],atol=1e-12)
      for k in range(3):
        assert np.isclose(float(row[f'z{k+1}_{stage}']),hz[i,time,j,k],atol=1e-12)
    for k in range(3):
      assert np.isclose(float(row[f'delta_z{k+1}']),hz[i,t,j,k]-hz[i,t-1,j,k],atol=1e-12)
  verify=dict(passed=True,organisms=32,max_new_time=6,global_basis_fixed=True,early_PCA=False,new_interventions=False,
    all_32_unique_first_A2=True,field_means_sd_increments_verified=True,predictor_individual_metric_checks=metric_checks,
    predictor_fit_only_standardization=True,stored_predictors_reproduced_without_refit=True,historical_reference_rows_checked=len(ref),
    no_new_rollout_for_verification=True,checkpoint_sha256=CHECKPOINT,basis_sha256=BASIS,plan_sha256=sha(ROOT/'plan.json'))
  if '--read-only' not in sys.argv:
    write('verification.json',verify)
  print('PASS:32x7 fixed-basis states, train-only classifiers and all160 historical reference rows independently verified, no rollout/refit.')

if __name__=='__main__':
  main()
