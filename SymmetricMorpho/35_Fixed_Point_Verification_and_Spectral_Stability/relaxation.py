# -*- coding: utf-8 -*-
"""Unforced nonlinear local probes and simultaneously propagated linear response."""
import json
import time
import traceback
import numpy as np
from scipy import sparse
import torch
from common import ROOT,model_for,G,weights,preactivation,write,sha


def mode_directions(vector,base_name,ev):
  z=np.asarray(vector,dtype=complex).copy();z*=np.exp(-1j*np.angle(z.ravel()[np.argmax(abs(z))]))
  parts=[('real',z.real)]
  if np.linalg.norm(z.imag)>1e-10*np.linalg.norm(z.real):
    parts.append(('imag',z.imag))
  result=[]
  for part,v in parts:
    v=v.reshape(24,24,16);v=v/np.sqrt(np.mean(v*v))
    for sign in [1,-1]:
      result.append((dict(name=f'{base_name}_{part}_{sign:+}',kind='mode',eigenvalue_real=float(ev.real),eigenvalue_imag=float(ev.imag),sign=sign),sign*v))
  return result


def get_directions(name,roots):
  directions=[]
  for seed in range(350300,350308):
    v=np.random.default_rng(seed).normal(size=(24,24,16));v/=np.sqrt(np.mean(v*v))
    directions.append((dict(name=f'random{seed}',kind='random',seed=seed),v))
  if name=='W':
    fourier=dict(np.load(ROOT/'W_fourier.npz'));vals=fourier['eigenvalues'];vecs=fourier['eigenvectors'];rho=abs(vals[:,:,0]).copy();rho[0,0]=-1
    slow=np.unravel_index(np.argmax(rho),rho.shape);r,c=np.indices((24,24))
    for label,(ny,nx) in [('uniform',(0,0)),('slow_spatial',slow)]:
      value=vals[ny,nx,0];vector=vecs[ny,nx,:,0];phase=np.exp(2j*np.pi*(nx*c-ny*r)/24)
      directions+=mode_directions(phase[...,None]*vector,f'{label}_nx{nx}_ny{ny}',value)
  else:
    available=[p for p in ROOT.glob(f'{name}_arnoldi*.npz')]
    assert available,'No eigenvector available for nonlinear mode probes'
    selected=max(available,key=lambda p:len(np.load(p)['eigenvalues']))
    data=np.load(selected);value=data['eigenvalues'][0];vector=data['eigenvectors'][:,0]
    directions+=mode_directions(vector,f'{name}_dominant',value)
  return directions


def experiment(name,root,model):
  assert not (ROOT/f'{name}_relaxation.npz').exists()
  weights_np=weights(model);directions=get_directions(name,None);J=sparse.load_npz(ROOT/f'{name}_jacobian.npz')
  trial_records=[];initial=[]
  for rec,v in directions:
    for amplitude in [1e-7,1e-5,1e-3]:
      trial_records.append(dict(**rec,amplitude=amplitude,direction_RMS=float(np.sqrt(np.mean(v*v)))))
      initial.append(root+amplitude*v)
  trial_records.append(dict(name='unperturbed',kind='control',amplitude=0.,direction_RMS=0.));initial.append(root.copy())
  initial=np.stack(initial);n=len(initial);control=n-1;h=torch.from_numpy(initial.copy());active=np.arange(n)
  lin=(initial[:-1]-root).reshape(n-1,9216).T.copy()
  initial_norms=[]
  for i in range(n):
    d=initial[i]-root;initial_norms.append(dict(L2=float(np.linalg.norm(d)),RMS=float(np.sqrt(np.mean(d*d))),infinity=float(abs(d).max())))
  maxT=10000;metrics={key:np.full((maxT+1,n),np.nan) for key in ['RMS','infinity','max_cell_L2','paired_RMS','step_RMS','margin','activation_min_abs',
    'linear_RMS','linear_absolute_error_RMS','linear_paired_error_RMS','linear_relative_error','linear_paired_relative_error']}
  mask_errors=np.full((maxT+1,n),-1,np.int16);changed=np.full((maxT+1,n),-1,np.int32);packed=np.zeros((maxT+1,n,72),np.uint8)
  dense=np.empty((129,n,24,24,16),np.float64);checkpoint_h=[];checkpoint_times=[];linear_h=[];linear_times=[]
  horizon=np.full(n,4096,int);hfinal=np.empty_like(initial);streak=np.zeros(n,int);first_return=np.full(n,-1,int)
  root_preact=preactivation(root,weights_np);root_active=root_preact>0;ever_changed=np.zeros((n,24,24,64),bool)
  target=np.zeros((24,24),bool) if name=='W' else np.load(ROOT/'target.npz')['target']
  clock=time.perf_counter()
  with torch.inference_mode():
    for t in range(maxT+1):
      hn=G(model,h);state=h.numpy();drift=state-root
      rms=np.sqrt(np.mean(drift*drift,axis=(1,2,3)));infinity=abs(drift).max((1,2,3))
      root_control_index=int(np.flatnonzero(active==control)[0]);paired=state-state[root_control_index]
      metrics['RMS'][t,active]=rms;metrics['infinity'][t,active]=infinity
      metrics['max_cell_L2'][t,active]=np.linalg.norm(drift,axis=-1).max((1,2))
      metrics['paired_RMS'][t,active]=np.sqrt(np.mean(paired*paired,axis=(1,2,3)))
      metrics['step_RMS'][t,active]=np.sqrt(np.mean((hn.numpy()-state)**2,axis=(1,2,3)))
      logits=model.logits(h).numpy();binary=logits>0
      packed[t,active]=np.packbits(binary.reshape(len(active),576),axis=-1);mask_errors[t,active]=(binary!=target).sum((1,2))
      metrics['margin'][t,active]=np.where(target,logits,-logits).min((1,2))
      pre=preactivation(state,weights_np);cross=(pre>0)!=root_active
      changed[t,active]=cross.sum((1,2,3));ever_changed[active]|=cross
      metrics['activation_min_abs'][t,active]=abs(pre).min((1,2,3))
      assert np.isfinite(state).all() and np.isfinite(pre).all()
      good=(rms<=1e-10)&(infinity<=1e-8);streak[active]=np.where(good,streak[active]+1,0)
      new=(first_return[active]<0)&(streak[active]>=32);first_return[active[new]]=t
      if t<=128:
        dense[t]=state
        linear=lin.T.reshape(n-1,24,24,16);absolute_error=drift[:-1]-linear;pair_error=paired[:-1]-linear
        normlin=np.sqrt(np.mean(linear*linear,axis=(1,2,3)));err=np.sqrt(np.mean(absolute_error**2,axis=(1,2,3)));errpair=np.sqrt(np.mean(pair_error**2,axis=(1,2,3)))
        metrics['linear_RMS'][t,:n-1]=normlin;metrics['linear_absolute_error_RMS'][t,:n-1]=err;metrics['linear_paired_error_RMS'][t,:n-1]=errpair
        metrics['linear_relative_error'][t,:n-1]=err/np.maximum(normlin,1e-300);metrics['linear_paired_relative_error'][t,:n-1]=errpair/np.maximum(normlin,1e-300)
        if t in [0,1,2,4,8,16,32,64,128]:
          linear_h.append(lin.T.copy());linear_times.append(t)
        lin=J@lin
      if t in [256,512,1024,2048,4096,10000]:
        padded=np.full_like(initial,np.nan);padded[active]=state;checkpoint_h.append(padded);checkpoint_times.append(t)
      if t==4096:
        hfinal[:]=state;unresolved=np.flatnonzero(streak[:-1]<32)
        if not len(unresolved):
          break
        active=np.r_[unresolved,control];horizon[active]=10000;h=hn[active].clone()
      elif t==10000:
        hfinal[active]=state
      else:
        h=hn
      if t%1024==0:
        print(name,t,'active',len(active),'max RMS',float(rms.max()),flush=True)
  validT=int(horizon.max())+1
  payload=dict(initial_h=initial,dense_h=dense,final_h=hfinal,horizon=horizon,packed_masks=packed[:validT],mask_errors=mask_errors[:validT],
    changed_activations=changed[:validT],ever_changed_counts=ever_changed.sum((1,2,3)),first_return=first_return,
    checkpoint_h=np.stack(checkpoint_h),checkpoint_times=checkpoint_times,linear_h=np.stack(linear_h),linear_times=linear_times)
  payload.update({key:arr[:validT] for key,arr in metrics.items()})
  np.savez_compressed(ROOT/f'{name}_relaxation.npz',**payload)
  write(f'{name}_trials.json',dict(root=name,n_trials=n-1,control_index=control,trials=trial_records,actual_initial_norms=initial_norms,
    elapsed_seconds=time.perf_counter()-clock,metrics_horizon=int(horizon.max()),code_sha256=sha(ROOT/'relaxation.py')))
  print(name,'finished nonlinear',n-1,'trials',round(time.perf_counter()-clock,2),flush=True)


def main():
  torch.set_num_threads(2);torch.use_deterministic_algorithms(True);m=model_for();roots=np.load(ROOT/'roots.npz')
  experiment('W',roots['W'],m)
  for representative in roots['representative_ids']:
    experiment(f'F{representative}',roots['F'][representative],m)


if __name__=='__main__':
  try:
    main()
  except Exception:
    write('relaxation_failure.json',dict(traceback=traceback.format_exc()));raise
