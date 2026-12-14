# -*- coding: utf-8 -*-
"""Frozen Task34 experiments; compact full-mask outcomes and representative fields."""
import json
import platform
import time
import traceback
import numpy as np
import torch
from common import ROOT,PREV,EXPECTED,AGES,EARLY,sha,write,model_for,uniform_map,load_age


def refine_root(x,model):
  start=x.clone();history=[];converged=False
  for iteration in range(51):
    f=uniform_map(x,model)-x;norm=float(f.norm());history.append(norm)
    if norm<1e-12:
      converged=True;break
    if iteration==50:
      break
    jac=torch.autograd.functional.jacobian(lambda z:uniform_map(z,model)-z,x)
    step=torch.linalg.lstsq(jac,-f).solution
    accepted=False
    for j in range(24):
      candidate=x+step*(.5**j)
      if float((uniform_map(candidate,model)-candidate).norm())<norm:
        x=candidate.detach();accepted=True;break
    if not accepted:
      break
  return x,dict(converged=converged,iterations=len(history)-1,residual_L2=history[-1],
    displacement_L2=float((x-start).norm()),residual_history=history,components=x.tolist(),
    method='float64 damped Newton, uniform16D map, no global stability or uniqueness claim')


class Experiment:
  def __init__(self):
    self.models={torch.float32:model_for(torch.float32),torch.float64:model_for(torch.float64)}
    data=np.load(PREV/'initial_states.npz')
    self.h0=torch.from_numpy(data['h']);self.target=torch.from_numpy(data['target']).bool()
    self.records=[]

  def run(self,name,base,ids,protocol,age,dtype,amplitude=2.,noise=None,uniform=False,late=False):
    assert not (ROOT/'cohorts'/f'{name}.npz').exists(),name
    model=self.models[dtype];base=base.to(dtype=dtype).clone();n=len(base)
    control=base.clone();intervention=base.clone();before=intervention.clone()
    vectors=self.h0[1,ids,0,0].to(dtype)
    if protocol=='add':
      intervention[:,0,0,:4]+=amplitude
    elif protocol=='replace':
      intervention[:,0,0]=vectors
    else:
      raise ValueError(protocol)
    outside=torch.ones_like(intervention,dtype=torch.bool);outside[:,0,0]=False
    assert torch.equal(intervention[outside],before[outside])
    if protocol=='add':
      assert torch.equal(intervention[:,0,0,4:],before[:,0,0,4:])
    zero=base.clone();zero[:,0,0,:4]+=0
    assert torch.equal(zero,base)
    h=torch.cat((control,intervention));theta=h.new_zeros(2*n,24,24)
    with torch.inference_mode():
      one,_=model.step(base,theta[:n]);zero_next,_=model.step(zero,theta[:n])
    assert torch.equal(one,zero_next)
    max_tau=10000 if late else 1024
    masks=np.zeros((max_tau+1,2,n,72),np.uint8)
    errors=np.full((max_tau+1,n),-1,np.int16);fp=errors.copy();fn=errors.copy()
    margins=np.full((max_tau+1,n),np.nan);energy=np.full((max_tau+1,n),np.nan)
    control_black=np.full((max_tau+1,n),-1,np.int16)
    first=np.full(n,-1,int);confirmed=first.copy();first_black=first.copy()
    first_black_rc=np.full((n,2),-1,int);streak=np.zeros(n,int);broken=np.zeros(n,bool)
    horizon=np.full(n,1024,int);active=np.arange(n);snapshots=[];snap_times=[]
    final=np.empty((2,n,24,24,16),dtype=str(base.numpy().dtype));at1024=None
    norm_min=float(h.min());norm_max=float(h.max());nonfinite=0
    start=time.perf_counter()
    with torch.inference_mode():
      for tau in range(max_tau+1):
        if tau:
          h,theta=model.step(h,theta)
        state=h.reshape(2,len(active),24,24,16)
        logits=model.logits(h).reshape(2,len(active),24,24)
        binary=logits>0
        e=(binary[1]!=self.target).sum((1,2)).numpy()
        errors[tau,active]=e
        fp[tau,active]=(binary[1]&~self.target).sum((1,2)).numpy()
        fn[tau,active]=(~binary[1]&self.target).sum((1,2)).numpy()
        margins[tau,active]=torch.where(self.target,logits[1],-logits[1]).amin((1,2)).double().numpy()
        control_black[tau,active]=binary[0].sum((1,2)).numpy()
        masks[tau,:,active]=np.packbits(binary.numpy().reshape(2,len(active),576),axis=-1).transpose(1,0,2)
        delta=state[1].double()-state[0].double();energy[tau,active]=delta.square().sum((1,2,3)).numpy()
        good=e==0;new=(first[active]<0)&good;first[active[new]]=tau
        streak[active]=np.where(good,streak[active]+1,0)
        new_confirm=(confirmed[active]<0)&(streak[active]>=16)
        confirmed[active[new_confirm]]=tau
        broken[active]|=(confirmed[active]>=0)&~good
        black=binary[1].flatten(1).any(1).numpy();new_black=(first_black[active]<0)&black
        for j in np.flatnonzero(new_black):
          first_black[active[j]]=tau
          first_black_rc[active[j]]=np.argwhere(binary[1,j].numpy())[0]
        if tau in EARLY:
          snapshots.append(state[:,:min(8,n)].numpy().copy());snap_times.append(tau)
        if tau in [0,1,2,4,16,128,512,1024,2048,4096,8192,9999,10000]:
          nonfinite+=int((~torch.isfinite(h)).sum())
          assert nonfinite==0
          norm_min=min(norm_min,float(h.min()));norm_max=max(norm_max,float(h.max()))
        if tau==1024:
          at1024=state.numpy().copy();final[:]=at1024
          success=np.flatnonzero(first>=0)
          if not late:
            break
          selected=success if len(success) else np.arange(min(8,n))
          if uniform and not len(success):
            break
          active=selected;h=state[:,selected].reshape(2*len(selected),24,24,16).clone()
          theta=h.new_zeros(2*len(selected),24,24);horizon[selected]=10000
        if tau==10000:
          final[:,active]=state.numpy()
    final_t=torch.from_numpy(final).reshape(2*n,24,24,16)
    with torch.inference_mode():
      nxt,_=model.step(final_t,final_t.new_zeros(2*n,24,24))
    residual=(nxt.double()-final_t.double()).reshape(2,n,-1).square().mean(-1).sqrt().numpy()
    final_error=np.array([errors[horizon[i],i] for i in range(n)])
    rec=dict(name=name,age=age,protocol=protocol,amplitude=amplitude,dtype=str(dtype),ids=list(map(int,ids)),n=n,
      cohort='deterministic uniform controls' if uniform else 'paired Task33 backgrounds',
      success_by1024=int(((first>=0)&(first<=1024)).sum()),confirmation_by1024=int(((confirmed>=0)&(confirmed<=1024)).sum()),
      first_correct=first.tolist(),confirmation_complete=confirmed.tolist(),uninterrupted_after_confirmation=(~broken).tolist(),
      final_correct=(final_error==0).tolist(),horizons=horizon.tolist(),first_black=first_black.tolist(),
      state_range_sampled=[norm_min,norm_max],post_pulse_range=[float(intervention.min()),float(intervention.max())],
      post_pulse_abs_gt4=int((abs(intervention)>4).sum()),nonfinite=nonfinite,zero_pulse_exact=True,
      matched_local_intervention_exact=True,elapsed_seconds=time.perf_counter()-start,noise_sigma=noise,
      late_selected_ids=[int(ids[i]) for i in np.flatnonzero(horizon==10000)],
      final_step_component_RMS=residual.tolist())
    np.savez_compressed(ROOT/'cohorts'/f'{name}.npz',ids=ids,age=age,h_start=np.stack((control.numpy(),intervention.numpy())),
      h_1024=at1024,h_final=final,horizon=horizon,packed_masks=masks,errors=errors,false_positive=fp,false_negative=fn,
      min_correct_margin=margins,energy=energy,control_black=control_black,first_correct=first,confirmation=confirmed,
      first_black=first_black,first_black_rc=first_black_rc,uninterrupted=~broken,early_h=np.stack(snapshots),
      early_times=snap_times,residual_component_RMS=residual)
    self.records.append(rec);write('cohort_records.json',self.records)
    write('progress.json',dict(last=name,success=rec['success_by1024'],n=n,finished_cohorts=len(self.records)))
    print(name,rec['success_by1024'],'/',n,'seconds',round(rec['elapsed_seconds'],2),flush=True)
    return rec


def main():
  assert not (ROOT/'RUN_STARTED.json').exists()
  plan=json.loads((ROOT/'plan.json').read_text());assert sha(__import__('common').SOURCE/'runs/R1/best.pt')==EXPECTED
  torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
  write('RUN_STARTED.json',dict(code_sha256=sha(ROOT/'experiment.py'),plan_sha256=sha(ROOT/'plan.json'),time_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())))
  write('environment.json',dict(python=platform.python_version(),torch=torch.__version__,numpy=np.__version__,device='cpu',threads=2))
  (ROOT/'cohorts').mkdir();exp=Experiment();model64=exp.models[torch.float64]
  endpoint=np.load(PREV/'checkpoints/state_10000.npz')['h'];bg=torch.from_numpy(endpoint[0]).double()
  hs=bg.mean((0,1,2));root,root_info=refine_root(hs,model64)
  with torch.inference_mode():
    hs_residual=uniform_map(hs,model64)-hs
    bg_next,_=model64.step(bg,bg.new_zeros(64,24,24))
  write('root.json',root_info)
  np.savez_compressed(ROOT/'reference.npz',hstar=hs.numpy(),root=root.numpy(),hstar_uniform_step_residual=hs_residual.numpy(),
    seedless_endpoint=endpoint[0],seeded_endpoint=endpoint[1],bg_next64=bg_next.numpy(),target=exp.target.numpy())
  # Full float64 reconstruction from the same archived float32 initial arrays.
  h=exp.h0[:,:8].double().reshape(16,24,24,16).clone();theta=h.new_zeros(16,24,24)
  ages64={};late64={};initial64=h.clone()
  with torch.inference_mode():
    for t in range(10001):
      if t:
        h,theta=model64.step(h,theta)
      if t in AGES:
        ages64[t]=h.reshape(2,8,24,24,16)[0].clone()
      if t in [0,1,2,4,8,16,32,64,128,256,512,1024,9999,10000]:
        late64[f'h_{t}']=h.reshape(2,8,24,24,16).numpy().copy()
      if t%2000==0:
        print('float64 reconstruction',t,flush=True)
  with torch.inference_mode():
    nxt,_=model64.step(h,theta)
  late64['next10000']=nxt.reshape(2,8,24,24,16).numpy()
  np.savez_compressed(ROOT/'reconstruction64.npz',**late64)
  ids=np.arange(64);late_records={}
  for age in AGES:
    base=torch.from_numpy(load_age(age))
    result=exp.run(f'age{age}_add_f32',base,ids,'add',age,torch.float32,late=age in [512,10000])
    if age in [512,10000]:
      late_records[(age,'add')]=result
      late_records[(age,'replace')]=exp.run(f'age{age}_replace_f32',base,ids,'replace',age,torch.float32,late=True)
  for age in [512,10000]:
    for protocol in ['add','replace']:
      exp.run(f'age{age}_{protocol}_f64',ages64[age],np.arange(8),protocol,age,torch.float64,late=True)
  for dtype in [torch.float32,torch.float64]:
    tag='f32' if dtype==torch.float32 else 'f64'
    for protocol,n in [('add',1),('replace',8)]:
      base=hs.to(dtype).expand(n,24,24,16).clone()
      exp.run(f'uniform_empirical_{protocol}_{tag}',base,np.arange(n),protocol,-1,dtype,uniform=True,late=True)
  if root_info['converged']:
    for protocol,n in [('add',1),('replace',8)]:
      exp.run(f'uniform_root_{protocol}_f64',root.expand(n,24,24,16).clone(),np.arange(n),protocol,-2,torch.float64,uniform=True,late=True)
  dose_trigger=late_records[(10000,'add')]['success_by1024']<64
  noise_trigger=all(late_records[(10000,p)]['success_by1024']==0 for p in ['add','replace'])
  if dose_trigger:
    base=torch.from_numpy(load_age(10000))[:8]
    for amp in [.5,1,3,4]:
      exp.run(f'dose{amp}_age10000_f32',base,np.arange(8),'add',10000,torch.float32,amplitude=amp)
  if noise_trigger:
    base=torch.from_numpy(load_age(10000))[:8]
    noise_arrays={}
    for sigma,seed in zip([.01,.05],[340000,340001]):
      noise=sigma*torch.randn(base.shape,generator=torch.Generator().manual_seed(seed))
      noise_arrays[f'noise_{sigma}']=noise.numpy()
      exp.run(f'noise{sigma}_age10000_f32',base+noise,np.arange(8),'add',10000,torch.float32,noise=sigma)
    np.savez_compressed(ROOT/'noise_arrays.npz',**noise_arrays)
  write('conditions.json',dict(root_controls_completed=root_info['converged'],dose_triggered=dose_trigger,
    standard_dose2_reused='age10000_add_f32 IDs0..7',noise_triggered=noise_trigger))
  assert torch.equal(initial64,exp.h0[:,:8].double().reshape_as(initial64))
  write('run.json',dict(completed=True,cohorts=len(exp.records),raw_hashes={str(p.relative_to(ROOT)).replace('\\','/'):sha(p) for p in sorted(ROOT.rglob('*.npz'))},
    code_sha256=sha(ROOT/'experiment.py'),checkpoint_sha256=EXPECTED))


if __name__=='__main__':
  try:
    main()
  except Exception:
    write('failure.json',dict(traceback=traceback.format_exc()));raise
