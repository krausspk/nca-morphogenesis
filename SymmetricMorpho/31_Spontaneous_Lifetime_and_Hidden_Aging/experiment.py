"""Unperturbed64-organism lifetime observation with compact state archives."""
import hashlib
import json
import time
import traceback
from collections import deque
import numpy as np
import torch
from model import SteerableNCA,initial
from protocol import canonical_indices,prescribed
from targets import offsets
from prepare import ROOT,SOURCE,EXPECTED,sha,write

def main():
  assert not (ROOT/'RUN_STARTED.json').exists(),'Do not silently restart an observation'
  start=time.perf_counter();plan=json.loads((ROOT/'plan.json').read_text())
  assert sha(SOURCE/'runs/R1/best.pt')==EXPECTED
  assert all(sha(ROOT/k)==v==sha(SOURCE/k) for k,v in plan['source_hashes'].items())
  torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
  torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False
  device='cuda';model=SteerableNCA('B').to(device)
  model.load_state_dict(torch.load(SOURCE/'runs/R1/best.pt',map_location=device,weights_only=True));model.eval();model.requires_grad_(False)
  before={k:v.cpu().clone() for k,v in model.state_dict().items()}
  hs=[];positions=[];records=[]
  for i,seed in enumerate(plan['data_seeds']):
    state,theta,pos=initial(1,device,'fixed',torch.Generator(device=device).manual_seed(seed))
    assert not bool(theta.any());hs.append(state);positions.append(int(pos[0]))
    records.append(dict(organism=i,data_seed=seed,absolute_seed_position=int(pos[0]),absolute_h0_sha256=hashlib.sha256(state.cpu().numpy().tobytes()).hexdigest()))
  absolute=torch.cat(hs);gather=torch.tensor(canonical_indices(positions,np.zeros(64,int)),device=device)
  h=absolute.reshape(64,576,16).gather(1,gather[...,None].expand(-1,-1,16)).reshape(64,24,24,16)
  theta=torch.zeros((64,24,24),device=device);theta0=theta.clone()
  target=prescribed(torch.zeros(64,device=device,dtype=torch.long),torch.zeros(64,device=device,dtype=torch.long),offsets(device)).bool()
  true_absolute=prescribed(torch.tensor(positions,device=device),torch.zeros(64,device=device,dtype=torch.long),offsets(device)).bool()
  assert torch.equal(target.flatten(1),true_absolute.flatten(1).gather(1,gather)) and int(target[0].sum())==20
  with torch.inference_mode():
    first,_=model.step(h,theta);repeat,_=model.step(h,theta)
    abs_first,_=model.step(absolute,theta)
  canonical_first=abs_first.reshape(64,576,16).gather(1,gather[...,None].expand(-1,-1,16)).reshape_as(first)
  assert torch.equal(first,repeat) and torch.equal(first,canonical_first)
  for i in range(64):
    records[i]['canonical_h0_sha256']=hashlib.sha256(h[i].cpu().numpy().tobytes()).hexdigest()
  assert len({r['canonical_h0_sha256'] for r in records})==64
  write('organisms.json',records)
  write('audit.json',dict(passed=True,checkpoint_sha256=EXPECTED,update=2500,torch=torch.__version__,gpu=str(torch.cuda.get_device_properties(0)),
    deterministic_algorithms=True,TF32=False,initial_repeated_step_bitwise_equal=True,canonical_vs_absolute_step_bitwise_equal=True,
    original_initial_function_used=True,initial_noise=.05,seed_amplitude=2,seed_channels=[0,1,2,3],theta0=True,target_ink=20,target_all576=True))
  write('RUN_STARTED.json',dict(plan_sha256=sha(ROOT/'plan.json'),code_sha256=sha(ROOT/'experiment.py'),organisms=64,initial_horizon=10000))
  (ROOT/'traces').mkdir();(ROOT/'checkpoints').mkdir();(ROOT/'events').mkdir()
  consecutive=np.zeros(64,int);confirmation=np.full(64,-1,int);event=np.full(64,-1,int);formation=np.full(64,-1,int)
  early=torch.full((64,16,24,24,16),float('nan'),device=device);late=torch.full_like(early,float('nan'))
  ref=h.clone();ring=deque(maxlen=16);follow=[];event_checks=[]
  trace_t=[];trace_error=[];trace_margin=[];trace_location=[];part=0
  hidden_t=[];hidden_step=[];hidden_drift=[];hidden_mean=[]
  sign=target.float()*2-1;ink=target[0];regions=[torch.ones_like(ink),ink,~ink]
  horizon=10000;decisions=[];horizon_stats=[]
  cpu_model=SteerableNCA('B').double();cpu_model.load_state_dict({k:v.double() for k,v in before.items()});cpu_model.eval();cpu_model.requires_grad_(False)
  def flush():
    nonlocal part
    if trace_t:
      np.savez_compressed(ROOT/'traces'/f'part_{part:04d}.npz',t=np.array(trace_t),errors=np.array(trace_error,dtype='int16'),
        min_margin=np.array(trace_margin,dtype='float32'),min_location=np.array(trace_location,dtype='int16'))
      trace_t.clear();trace_error.clear();trace_margin.clear();trace_location.clear();part+=1
  with torch.inference_mode():
    for t in range(1000001):
      previous=h
      if t:
        h,theta=model.step(h,theta)
      logits=model.logits(h);wrong=(logits>0)!=target
      errors=wrong.sum((1,2));margin,location=(logits*sign).flatten(1).min(1)
      packed=torch.stack((errors.float(),margin,location.float())).cpu().numpy()
      counts=packed[0].astype('int16');assert np.isfinite(packed[1]).all()
      trace_t.append(t);trace_error.append(counts);trace_margin.append(packed[1]);trace_location.append(packed[2])
      consecutive=np.where(counts==0,consecutive+1,0)
      new_confirmation=np.flatnonzero((confirmation<0)&(consecutive>=16))
      for i in new_confirmation:
        confirmation[i]=t;formation[i]=t-15;ref[i]=h[i]
      newly_failed=np.flatnonzero((confirmation>=0)&(event<0)&(t>confirmation)&(counts>0))
      if len(newly_failed):
        replayed,replayed_theta=model.step(previous,theta)
        assert torch.equal(replayed,h) and torch.equal(replayed_theta,theta)
        for i in newly_failed:
          event[i]=t
          if len(ring)==16:
            late[i]=torch.stack([state[i] for state in ring])
          pred,_=cpu_model.step(previous[i:i+1].cpu().double(),torch.zeros((1,24,24),dtype=torch.float64))
          double_logits=cpu_model.logits(pred)[0].numpy();double_wrong=(double_logits>0)!=ink.cpu().numpy()
          exact_logits=h[i].cpu().double()@before['readout.weight'].double().T+before['readout.bias'].double()
          pure_readout_wrong=(exact_logits[...,0].numpy()>0)!=ink.cpu().numpy()
          fp=(wrong[i]&~ink).cpu().numpy();fn=(wrong[i]&ink).cpu().numpy()
          np.savez_compressed(ROOT/'events'/f'event_{i:02d}.npz',t=t,organism=i,previous_h=previous[i].cpu().numpy(),h=h[i].cpu().numpy(),
            logits=logits[i].cpu().numpy(),wrong=wrong[i].cpu().numpy(),false_positive=fp,false_negative=fn,
            double_next_h=pred[0].numpy(),double_next_logits=double_logits)
          event_checks.append(dict(organism=int(i),t=t,event_pixels=int(counts[i]),FP=int(fp.sum()),FN=int(fn.sum()),
            same_GPU_step_bitwise=True,float64_update_same_error_mask=bool(np.array_equal(double_wrong,wrong[i].cpu().numpy())),
            float64_update_error_count=int(double_wrong.sum()),float64_readout_same_error_mask=bool(np.array_equal(pure_readout_wrong,wrong[i].cpu().numpy())),
            min_abs_error_logit=float(abs(logits[i][wrong[i]]).min()),double_update_max_abs=float(abs(pred[0].numpy()-h[i].cpu().numpy()).max())))
        write('event_checks.json',event_checks)
      # Capture only intact postconfirmation states for the fixed early window.
      for i in np.flatnonzero((confirmation>=0)&(t>confirmation)&(t<=confirmation+16)&(event<0)):
        early[i,t-confirmation[i]-1]=h[i]
      if t<=256 or (t<=10000 and t%10==0) or (t>10000 and t%100==0):
        step2=((h-previous)**2).mean(-1);drift2=((h-ref)**2).mean(-1)
        steps=torch.stack([step2[:,select].mean(1).sqrt() for select in regions],dim=1).cpu().numpy()
        drifts=torch.stack([drift2[:,select].mean(1).sqrt() for select in regions],dim=1).cpu().numpy()
        drifts[confirmation<0]=np.nan
        means=torch.stack([h[:,select].mean(1) for select in regions[1:]],dim=1).cpu().numpy()
        hidden_t.append(t);hidden_step.append(steps);hidden_drift.append(drifts);hidden_mean.append(means)
      checkpoint=(t==0 or (t&(t-1)==0) or t in (10000,100000,1000000))
      if checkpoint:
        assert torch.equal(theta,theta0) and bool(torch.isfinite(h).all())
        np.savez_compressed(ROOT/'checkpoints'/f'state_{t:07d}.npz',t=t,h=h.cpu().numpy(),logits=logits.cpu().numpy(),target=ink.cpu().numpy())
      ring.append(h.clone())
      if len(trace_t)>=4096:
        flush()
      if t%1000==0:
        elapsed=time.perf_counter()-start
        write('progress.json',dict(t=t,horizon=horizon,formed=int((confirmation>=0).sum()),events=int((event>=0).sum()),elapsed_seconds=elapsed,
          step_rate=t/elapsed if t else 0,confirmation=confirmation.tolist(),event=event.tolist()))
        print('PROGRESS',t,'formed',int((confirmation>=0).sum()),'failed',int((event>=0).sum()),'seconds',round(elapsed,2),flush=True)
      if t==horizon:
        elapsed=time.perf_counter()-start;nformed=int((confirmation>=0).sum());nfailed=int((event>=0).sum())
        horizon_stats.append(dict(t=t,formed=nformed,failed=nfailed,intact=nformed-nfailed,unformed=64-nformed,elapsed_seconds=elapsed))
        extend=nformed>0 and nfailed<=6 and t<1000000
        if t==100000:
          extend=extend and elapsed/t*1000000<=900
        decisions.append(dict(t=t,formed=nformed,events=nfailed,extend=bool(extend),projected_million_seconds=elapsed/t*1000000))
        write('stage_decisions.json',decisions)
        if not extend:
          break
        horizon=100000 if t==10000 else 1000000
  flush()
  assert torch.equal(theta,theta0) and all(torch.equal(before[k],val.cpu()) for k,val in model.state_dict().items())
  assert all(param.grad is None for param in model.parameters()) and sha(SOURCE/'runs/R1/best.pt')==EXPECTED
  np.savez_compressed(ROOT/'life_windows.npz',early=early.cpu().numpy(),late=late.cpu().numpy(),confirmation=confirmation,event=event,formation=formation,target=ink.cpu().numpy())
  np.savez_compressed(ROOT/'hidden_summaries.npz',t=np.array(hidden_t),step_RMS=np.array(hidden_step),drift_RMS=np.array(hidden_drift),
    region_mean16D=np.array(hidden_mean),regions=np.array(['all','black','white']))
  write('lifetimes_raw.json',[dict(organism=i,data_seed=plan['data_seeds'][i],formation_start=int(formation[i]),confirmation=int(confirmation[i]),
    first_error=int(event[i]),formed=bool(confirmation[i]>=0),event=bool(event[i]>=0),last_time=t,
    lifetime_or_censor=int((event[i] if event[i]>=0 else t)-confirmation[i]) if confirmation[i]>=0 else None) for i in range(64)])
  write('horizons.json',horizon_stats)
  write('run.json',dict(complete=True,last_time=t,organisms=64,formed=int((confirmation>=0).sum()),events=int((event>=0).sum()),
    device='cuda:0 physicalGPU1',torch=torch.__version__,elapsed_seconds=time.perf_counter()-start,weights_bitwise_unchanged=True,
    theta_bitwise_frozen=True,all_parameter_gradients_none=True,no_interventions=True,plan_sha256=sha(ROOT/'plan.json'),code_sha256=sha(ROOT/'experiment.py')))
  print('COMPLETE',t,time.perf_counter()-start,flush=True)

if __name__=='__main__':
  try:
    main()
  except Exception as exc:
    write('failure.json',dict(error=repr(exc),traceback=traceback.format_exc()))
    raise
