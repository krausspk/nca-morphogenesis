# -*- coding: utf-8 -*-
"""Six minimal mode probes; reuse dominant Task35 data and save only snapshots."""
import json
import argparse
import time
import traceback
import numpy as np
from scipy import sparse
import torch
from common import ROOT,PREV,sha,write,model_for,G,preactivation,ensure_storage


def run_unit(item,amplitudes,model,archive,suffix='',reuse=False):
  name=item['id']+suffix;path=ROOT/f'demo_{name}.npz';assert not path.exists()
  vector=archive['vectors'][item['representative']];value=archive['eigenvalues'][item['representative']]
  F=archive['F_root'];target=archive['target'];J=sparse.load_npz(PREV/'F0_jacobian.npz')
  direction=vector.real.reshape(24,24,16).copy();direction/=np.sqrt(np.mean(direction*direction));n=len(amplitudes)
  initial=np.stack([F+a*direction for a in amplitudes]+[F.copy()]);source_dense=None;source_check=None;source_times=None;source_rms=None;match_records=[]
  if reuse:
    records=json.loads((PREV/'F0_trials.json').read_text());ids=[]
    for amplitude in amplitudes:
      ids.append(next(i for i,r in enumerate(records['trials']) if r['kind']=='mode' and r['sign']==1 and r['amplitude']==amplitude and abs(r['eigenvalue_real']-value.real)<1e-8))
    ids.append(records['control_index']);source=np.load(PREV/'F0_relaxation.npz');initial=source['initial_h'][ids].copy()
    source_dense=source['dense_h'][:,ids];source_check=source['checkpoint_h'][:,ids];source_times=source['checkpoint_times'];source_rms=source['RMS'][:513,ids]
    original_vector=np.load(PREV/'F0_arnoldi128.npz')['eigenvectors'][:,0].copy()
    original_vector*=np.exp(-1j*np.angle(original_vector[np.argmax(abs(original_vector))]))
    original_direction=original_vector.real.reshape(24,24,16);original_direction/=np.sqrt(np.mean(original_direction**2))
    direction_error=float(np.linalg.norm(original_direction-direction)/np.linalg.norm(direction));assert direction_error<1e-9
    for i,amplitude in enumerate(amplitudes):
      err=float(np.linalg.norm((initial[i]-F)/amplitude-direction)/np.linalg.norm(direction))
      initial_error=float(abs(initial[i]-(F+amplitude*direction)).max());assert initial_error<1e-12
      match_records.append(dict(source_trial=int(ids[i]),direction_generator_relative_difference=direction_error,
        direction_from_subtraction_relative_difference=err,initial_state_max_abs_difference=initial_error))
  h=torch.from_numpy(initial.copy());lin=(initial[:-1]-F).reshape(n,9216).T.copy()
  if item['kind']=='real':
    B=vector.real[:,None];A=np.array([[value.real]])
  else:
    B=np.column_stack((vector.real,vector.imag));A=np.array([[value.real,value.imag],[-value.imag,value.real]])
  dual=np.linalg.pinv(B,rcond=1e-12);identity_error=float(abs(dual@B-np.eye(B.shape[1])).max())
  invariant_error=float(np.linalg.norm(J@B-B@A)/np.linalg.norm(J@B));assert identity_error<1e-12 and invariant_error<1e-9
  coeff=dual@lin
  metrics={key:np.empty((513,n+1),float) for key in ['RMS','paired_RMS','infinity','max_cell_L2','step_RMS','min_margin']}
  linear_metrics={key:np.empty((513,n),float) for key in ['linear_RMS','absolute_error_RMS','paired_error_RMS','relative_error','paired_relative_error','subspace_error_relative','analytic_subspace_relative']}
  coords_nl=np.empty((513,n,B.shape[1]));coords_lin=coords_nl.copy();coords_theory=coords_nl.copy()
  masks=np.empty((513,n+1,72),np.uint8);errors=np.empty((513,n+1),np.int16);switches=np.empty((513,n+1),np.int32)
  snapshots=[];linear_snapshots=[];times=[0,1,4,16,32,64,128,256,512]
  matches=[];clock=time.perf_counter()
  with torch.inference_mode():
    root_active=preactivation(model,torch.from_numpy(F[None]))[0]>0
    for t in range(513):
      if reuse and t<=128:
        h=torch.from_numpy(source_dense[t].copy())
      nxt=G(model,h);state=h.numpy();delta=state-F;paired=state[:-1]-state[-1]
      metrics['RMS'][t]=np.sqrt(np.mean(delta*delta,axis=(1,2,3)));metrics['paired_RMS'][t]=np.r_[np.sqrt(np.mean(paired*paired,axis=(1,2,3))),0]
      metrics['infinity'][t]=abs(delta).max((1,2,3));metrics['max_cell_L2'][t]=np.linalg.norm(delta,axis=-1).max((1,2))
      metrics['step_RMS'][t]=np.sqrt(np.mean((nxt.numpy()-state)**2,axis=(1,2,3)))
      logits=model.logits(h).numpy();binary=logits>0;errors[t]=(binary!=target).sum((1,2));masks[t]=np.packbits(binary.reshape(n+1,576),axis=-1)
      metrics['min_margin'][t]=np.where(target,logits,-logits).min((1,2));switches[t]=((preactivation(model,h)>0)!=root_active).sum((1,2,3)).numpy()
      linear=lin.T.reshape(n,24,24,16);lrms=np.sqrt(np.mean(linear*linear,axis=(1,2,3)));absolute=delta[:-1]-linear;paired_error=paired-linear
      linear_metrics['linear_RMS'][t]=lrms
      linear_metrics['absolute_error_RMS'][t]=np.sqrt(np.mean(absolute*absolute,axis=(1,2,3)))
      linear_metrics['paired_error_RMS'][t]=np.sqrt(np.mean(paired_error*paired_error,axis=(1,2,3)))
      linear_metrics['relative_error'][t]=linear_metrics['absolute_error_RMS'][t]/np.maximum(lrms,1e-300)
      linear_metrics['paired_relative_error'][t]=linear_metrics['paired_error_RMS'][t]/np.maximum(lrms,1e-300)
      cn=dual@paired.reshape(n,9216).T;cl=dual@lin
      coords_nl[t]=cn.T;coords_lin[t]=cl.T;coords_theory[t]=coeff.T
      reconstruction=(B@cn).T.reshape(n,24,24,16)
      linear_metrics['subspace_error_relative'][t]=np.linalg.norm((paired-reconstruction).reshape(n,-1),axis=1)/np.maximum(np.linalg.norm(paired.reshape(n,-1),axis=1),1e-300)
      linear_metrics['analytic_subspace_relative'][t]=np.linalg.norm(lin-B@coeff,axis=0)/np.maximum(np.linalg.norm(lin,axis=0),1e-300)
      if t in times:
        snapshots.append(state.copy());linear_snapshots.append(linear.copy())
      if reuse and t in [256,512]:
        src=source_check[list(source_times).index(t)];difference=state-src
        maximum=float(abs(difference).max());assert maximum<1e-12
        matches.append(dict(t=t,max_abs=maximum,component_RMS=float(np.sqrt(np.mean(difference*difference))),
          source_RMS_max_difference=float(abs(metrics['RMS'][t]-source_rms[t]).max()),bitwise=bool(np.array_equal(state,src))))
      assert torch.isfinite(h).all()
      h=nxt;lin=J@lin;coeff=A@coeff
  floor=max(1e-13,100*float(metrics['RMS'][:,-1].max()));trial_rows=[]
  for i,amplitude in enumerate(amplitudes):
    valid=(np.arange(513)>0)&(linear_metrics['linear_RMS'][:,i]>floor)
    early=valid&(np.arange(513)<=32)
    trial_rows.append(dict(amplitude=amplitude,actual_initial_RMS=float(metrics['RMS'][0,i]),valid_relative_times=int(valid.sum()),
      mean_early32_relative_error=float(linear_metrics['paired_relative_error'][early,i].mean()),
      maximum_valid_relative_error=float(linear_metrics['paired_relative_error'][valid,i].max()) if valid.any() else None,
      max_ReLU_switches=int(switches[:,i].max()),max_mask_errors=int(errors[:,i].max()),
      final_RMS=float(metrics['RMS'][-1,i]),final_linear_RMS=float(linear_metrics['linear_RMS'][-1,i]),
      minimum_margin=float(metrics['min_margin'][:,i].min())))
  ensure_storage()
  np.savez_compressed(path,**metrics,**linear_metrics,coords_nonlinear=coords_nl,coords_linear=coords_lin,coords_theory=coords_theory,
    packed_masks=masks,mask_errors=errors,ReLU_switches=switches,snapshot_h=np.stack(snapshots),snapshot_linear=np.stack(linear_snapshots),
    snapshot_times=times,initial_h=initial,amplitudes=amplitudes,basis=B,dual=dual,coordinate_matrix=A)
  record=dict(unit=item['id'],file=path.name,representative_mode=int(item['representative']),kind=item['kind'],horizon=512,trials=trial_rows,
    reuse_Task35=reuse,source_matches=match_records,checkpoint_matches=matches,control_index=n,precision_floor=floor,
    dual_identity_max_abs=identity_error,invariance_relative_error=invariant_error,basis_condition=float(np.linalg.cond(B)),
    basis_interpretation='single real invariant-subspace least-squares fit, not independent amplitudes of allright eigenvectors',
    elapsed_seconds=time.perf_counter()-clock)
  print(name,trial_rows,flush=True);return record


def main(resume_start_check=False):
  if resume_start_check:
    assert (ROOT/'dynamics_initial_check_failure.json').exists() and not list(ROOT.glob('demo_*.npz'))
    assert json.loads((ROOT/'DYNAMICS_STARTED.json').read_text())['code_sha256']==sha(ROOT/'dynamics_initial.py')
    write('DYNAMICS_RESUME.json',dict(reason='Cancellation in initial direction comparison; actual initialstates bitwise identical, compare generator direction directly',
      code_sha256=sha(ROOT/'dynamics.py'),no_new_dynamics_started_before_failure=True))
  else:
    assert not (ROOT/'DYNAMICS_STARTED.json').exists()
    write('DYNAMICS_STARTED.json',dict(code_sha256=sha(ROOT/'dynamics.py'),plan_sha256=sha(ROOT/'plan.json')))
  ensure_storage();torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
  archive=dict(np.load(ROOT/'modes.npz'));units=json.loads((ROOT/'units.json').read_text());selected=[u for u in units if u['primary']][:3]
  model=model_for();records=[]
  for i,item in enumerate(selected):
    record=run_unit(item,[1e-7,1e-5],model,archive,reuse=(i==0));records.append(record)
    small=record['trials'][0]
    if small['max_ReLU_switches']>0 or small['mean_early32_relative_error']>1e-2:
      records.append(run_unit(item,[1e-8],model,archive,suffix='_lower',reuse=False))
    write('demonstrations.json',records)
  write('run.json',dict(completed=True,primary_algebraic=11,selected_units=[u['id'] for u in selected],
    code_hashes={n:sha(ROOT/n) for n in ['common.py','analyze_modes.py','dynamics.py']},
    npz_hashes={p.name:sha(p) for p in sorted(ROOT.glob('*.npz'))},plan_sha256=sha(ROOT/'plan.json')))
  print('Minimal mode demonstrations complete',flush=True)


if __name__=='__main__':
  try:
    p=argparse.ArgumentParser();p.add_argument('--resume-start-check',action='store_true');main(p.parse_args().resume_start_check)
  except Exception:
    write('dynamics_failure.json',dict(traceback=traceback.format_exc()));raise
