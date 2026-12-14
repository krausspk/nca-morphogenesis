"""Independent archive audit and compact analysis; never evolves trajectories."""
from pathlib import Path
import hashlib
import json
import os
import numpy as np
import torch
from scipy.stats import rankdata
from model import SteerableNCA

ROOT=Path(__file__).resolve().parent
def read(name):return json.loads((ROOT/name).read_text())
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def write(name,obj):(ROOT/name).write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')
def norm(x):return np.sqrt(np.mean(x*x,axis=(-3,-2,-1)))

def numpy_step(h,w):
  east=np.roll(h,-1,axis=-2);west=np.roll(h,1,axis=-2);north=np.roll(h,1,axis=-3);south=np.roll(h,-1,axis=-3)
  perception=np.concatenate([h,.25*((east+west)+(north+south))-h,.5*(east-west),.5*(north-south)],-1)
  hidden=np.maximum(perception@w['update.0.weight'].T+w['update.0.bias'],0)
  delta=hidden@w['update.2.weight'].T+w['update.2.bias']
  return 4*np.tanh((h+.2*delta[...,:16])/4)

def representative(indices,activity,variance):
  a=np.log10(np.maximum(activity[indices],1e-16));v=np.log10(np.maximum(variance[indices],1e-24))
  score=(rankdata(a,method='average')-(len(indices)+1)/2)**2+(rankdata(v,method='average')-(len(indices)+1)/2)**2
  return int(indices[np.lexsort((indices,score))[0]])

def main():
  assert read('complete.json')['completed'];torch.set_num_threads(4);torch.use_deterministic_algorithms(True)
  plan=read('plan.json');rows=read('models.json');initial=np.load(ROOT/'initial_fields.npz');starts=initial['initial'];target=initial['target'];fields=initial['standardized']
  for k,seed in enumerate(plan['field_seeds']):
    actual=torch.randn(24,24,16,generator=torch.Generator().manual_seed(seed),dtype=torch.float64).numpy()
    assert np.array_equal(actual,fields[k])
  assert np.array_equal(starts[0],.05*fields) and np.array_equal(starts[2],.5*fields) and np.array_equal(starts[3],2*fields)
  marker=np.zeros_like(starts[0]);marker[:,0,0,:4]=2
  assert np.array_equal(starts[1],starts[0]+marker)
  model_means=[];model_stds=[];pairs=[];stationary=[];firsts=[];exact_counts=[];final_pair=[];examples={};audits=[];full=[]
  for i,row in enumerate(rows):
    assert row['file_sha256']==sha(ROOT/row['file'])
    if row['weight_seed'] is not None:
      torch.manual_seed(row['weight_seed']);m=SteerableNCA('B');saved=torch.load(ROOT/row['file'],map_location='cpu',weights_only=True)
      assert all(torch.equal(v,saved[k]) for k,v in m.state_dict().items()),row['id']
    else:
      m=SteerableNCA('B');m.load_state_dict(torch.load(ROOT/row['file'],map_location='cpu',weights_only=True))
    w={k:v.detach().numpy().astype(np.float64) for k,v in m.state_dict().items()}
    q=np.load(ROOT/f'raw/{row["id"]}.npz');metrics=q['metrics'].reshape(4097,4,4,10);snap=q['snapshots'].reshape(7,4,4,24,24,16)
    tail=q['tail_states'];lastnext=q['next_final'];assert metrics.shape==(4097,4,4,10) and tail.shape==(32,16,24,24,16)
    assert np.array_equal(snap[0],starts)
    assert np.array_equal(snap[-1].reshape(16,24,24,16),tail[-1])
    assert np.isfinite(metrics[...,:5]).all() and np.isfinite(metrics[...,7:]).all()
    state=snap.reshape(7,16,24,24,16);mean=state.mean((-3,-2),keepdims=True);center=state-mean
    var=(center*center).mean((-3,-2,-1));nx=((state-np.roll(state,-1,axis=-2))**2).mean((-3,-2,-1));ny=((state-np.roll(state,-1,axis=-3))**2).mean((-3,-2,-1))
    cx=(center*np.roll(center,-1,axis=-2)).mean((-3,-2,-1));cy=(center*np.roll(center,-1,axis=-3)).mean((-3,-2,-1))
    with np.errstate(divide='ignore',invalid='ignore'):
      cx=np.where(var>1e-24,cx/var,np.nan);cy=np.where(var>1e-24,cy/var,np.nan)
    archived=q['metrics'][q['snapshot_times']]
    for array,col in [(var,2),(nx,3),(ny,4),(cx,5),(cy,6)]:
      assert np.allclose(array,archived[...,col],rtol=5e-10,atol=2e-14,equal_nan=True),(row['id'],col)
    logits=state@w['readout.weight'][0]+w['readout.bias'][0];mask=logits>0
    assert np.array_equal(mask.sum((-2,-1)),archived[...,8])
    assert np.array_equal((mask!=target).sum((-2,-1)),archived[...,9])
    expected_next=np.concatenate([tail[1:],lastnext[None]],axis=0);diff=expected_next-tail
    assert np.allclose(norm(diff),q['metrics'][-32:,:,0],rtol=2e-12,atol=1e-16)
    assert np.allclose(abs(diff).max((-3,-2,-1)),q['metrics'][-32:,:,1],rtol=2e-12,atol=1e-16)
    # Independent NumPy expression checks the original map at every stored snapshot.
    computed=numpy_step(state,w);single_error=float(abs(computed[-1]-lastnext).max())
    assert single_error<1e-12,(row['id'],single_error)
    assert np.allclose(norm(computed-state),archived[...,0],rtol=1e-8,atol=1e-14)
    assert np.allclose(abs(computed-state).max((-3,-2,-1)),archived[...,1],rtol=1e-8,atol=1e-13)
    for k,t in enumerate(q['snapshot_times']):
      pair=norm(snap[k,1]-snap[k,0]);assert np.allclose(pair,q['pair_RMS'][t],rtol=1e-12,atol=1e-16)
    delta=snap[1,1]-snap[1,0];dist=np.minimum(np.arange(24),24-np.arange(24));outside=dist[:,None]+dist[None,:]>4
    assert np.count_nonzero(delta[:,outside])==0,'Causality at t4'
    cond_stationary=((q['metrics'][-32:,:,0]<=1e-10)&(q['metrics'][-32:,:,1]<=1e-8)).all(0).reshape(4,4)
    f=snap[-1];distances=norm(f[:,:,None]-f[:,None,:])
    expected=np.load(ROOT/'endpoint_reproducibility.npz')['RMS'][i]
    assert np.allclose(distances,expected,rtol=2e-12,atol=1e-16)
    model_means.append(metrics.mean(2));model_stds.append(metrics.std(2,ddof=1));pairs.append(q['pair_RMS'].copy());stationary.append(cond_stationary)
    firsts.append(q['first_exact_F'].reshape(4,4));exact_counts.append(q['exact_F_samples'].reshape(4,4));final_pair.append(distances)
    full.append(q['metrics'].copy())
    audits.append(dict(id=row['id'],independent_numpy_final_step_max_error=single_error,raw_sha256=sha(ROOT/f'raw/{row["id"]}.npz')))
  means=np.stack(model_means);st=np.stack(stationary);allmetrics=np.stack(full)
  typical=representative(np.arange(16),means[:,-1,1,0],means[:,-1,1,2]);typical_type=bool(st[typical,1].all())
  other=np.array([i for i in range(16) if bool(st[i,1].all())!=typical_type],int)
  atypical=representative(other,means[:,-1,1,0],means[:,-1,1,2]) if len(other) else None
  chosen=[16,typical]+([atypical] if atypical is not None else [])
  selection=[];arrays=dict(model_means=means,model_field_SD=np.stack(model_stds),all_metrics=allmetrics,pair_RMS=np.stack(pairs),stationary=st,first_exact_F=np.stack(firsts),exact_F_samples=np.stack(exact_counts),endpoint_pair_RMS=np.stack(final_pair),snapshot_times=np.array([0,4,16,64,256,1024,4096]),target=target)
  for i in chosen:
    activity=allmetrics[i,-1,4:8,0];variance=allmetrics[i,-1,4:8,2]
    score=(np.log10(np.maximum(activity,1e-16))-np.log10(max(activity.mean(),1e-16)))**2+(np.log10(np.maximum(variance,1e-24))-np.log10(max(variance.mean(),1e-24)))**2
    k=int(np.argmin(score));q=np.load(ROOT/f'raw/m{i:02d}.npz');snap=q['snapshots'].reshape(7,4,4,24,24,16)
    arrays[f'm{i:02d}_B_fields']=snap[:,1,k];arrays[f'm{i:02d}_response']=np.linalg.norm(snap[:,1,k]-snap[:,0,k],axis=-1)
    w=torch.load(ROOT/f'weights/m{i:02d}.pt',map_location='cpu',weights_only=True)
    logit=snap[:,1,k]@w['readout.weight'][0].numpy().astype(float)+float(w['readout.bias'][0]);arrays[f'm{i:02d}_B_masks']=logit>0
    selection.append(dict(model=i,id=f'm{i:02d}',kind=rows[i]['kind'],field=k,role='trained' if i==16 else ('typical' if i==typical else 'different_stationarity_class'),B_all4_stationary=bool(st[i,1].all())))
  np.savez_compressed(ROOT/'figure_data.npz',**arrays)
  write('selection.json',selection)
  summary=dict(conditions=['A','B','C','D'],untrained_stationary_counts_by_condition=st[:16].sum((0,2)).tolist(),untrained_total_per_condition=64,
    untrained_models_all4_stationary_by_condition=st[:16].all(2).sum(0).tolist(),trained_stationary_counts=st[16].sum(1).tolist(),R1_initial_stationary_counts=st[17].sum(1).tolist(),
    untrained_any_exact_F_runs_by_condition=(np.stack(firsts)[:16]>=0).sum((0,2)).tolist(),trained_any_exact_F_fields_by_condition=(np.stack(firsts)[16]>=0).sum(1).tolist(),
    R1_initial_any_exact_F_fields_by_condition=(np.stack(firsts)[17]>=0).sum(1).tolist(),
    untrained_end_activity_median_of_model_means=np.median(means[:16,-1,:,0],axis=0).tolist(),
    untrained_end_variance_median_of_model_means=np.median(means[:16,-1,:,2],axis=0).tolist(),
    untrained_end_activity_modelmeans_range=[means[:16,-1,:,0].min(0).tolist(),means[:16,-1,:,0].max(0).tolist()],
    trained_end_activity=allmetrics[16,-1,:,0].reshape(4,4).tolist(),trained_end_variance=allmetrics[16,-1,:,2].reshape(4,4).tolist(),
    selection=selection,no_stability_spectrum=True,no_optimization=True)
  write('summary.json',summary)
  verification=dict(passed=True,models=18,total_trajectories=288,independent_untrained_models=16,unique_weight_hashes=len({r['float32_weight_sha256'] for r in rows}),
    original_constructor_reproduced=True,common_fields_reproduced=True,exact_AB_pairing=True,all_initial_fields_identical_across_models=True,
    all_snapshots_metrics_and_masks_checked=True,all_final32_activity_steps_checked=True,all_endpoint_pair_distances_checked=True,
    early_causal_support_verified=True,final_step_independent_numpy_checked=True,untrained_runs=256,trained_runs=16,R1_initial_extra=16,
    trained_original_source_sha256=plan['sources']['20_Frozen_Robustness_From_Scratch/runs/R1/best.pt'],per_model=audits)
  write('verification.json',verification);print(json.dumps(summary,indent=2),flush=True)

if __name__=='__main__':main()
