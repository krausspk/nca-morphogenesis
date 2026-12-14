"""One Full/Replay experiment; Task29 Frozen data are only copied."""
import json
import time
import traceback
import numpy as np
import torch
from prepare import ROOT,OLD,SOURCE,DATA,CHECKPOINT,RAW,sha,write
from model import SteerableNCA

def local_step(model,h,neighbors):
  north,south,east,west=neighbors.unbind(-2)
  lap=.25*((east+west)+(north+south))-h
  gx=(.5*(east-west)).expand_as(h);gy=(.5*(north-south)).expand_as(h)
  perception=torch.cat((h,lap,gx,gy),dim=-1)
  delta=model.update(perception)
  return 4*((h+.2*delta[...,:16])/4).tanh()

def main():
  assert not (ROOT/'RUN_STARTED.json').exists(),'One experiment only'
  start=time.perf_counter();plan=json.loads((ROOT/'plan.json').read_text())
  assert sha(SOURCE/'runs/R1/best.pt')==CHECKPOINT and sha(DATA/'raw_full.npz')==RAW
  for name,digest in plan['task29_hashes'].items():
    assert sha(OLD/name)==digest
  assert sha(ROOT/'directions.npz')==plan['task29_hashes']['directions.npz']
  assert sha(ROOT/'model.py')==sha(SOURCE/'model.py')
  source=np.load(DATA/'raw_full.npz');full0=source['h'][24:32,48].copy();target=source['target_mask']
  assert ((source['logits'][24:32,48]>0)==target).all()
  source_audit=json.loads((DATA/'audit.json').read_text());source_sim=json.loads((DATA/'simulation.json').read_text())
  assert source_audit['variant']=='B' and source_sim['theta_bitwise_frozen_all_steps']
  old=np.load(OLD/'local_trajectories.npz');om=np.load(OLD/'metrics.npz');fh=old['h'][:,3];fl=old['logits'][:,3];impulse=old['actual_impulses'][:,3]
  assert np.array_equal(full0[:,23,20],fh[:,0,0]) and (fl[:,0,0]>0).all() and bool(target[23,20])
  assert not om['strong_sync'][:,3].any()
  torch.set_num_threads(2);model=SteerableNCA('B')
  model.load_state_dict(torch.load(SOURCE/'runs/R1/best.pt',map_location='cpu',weights_only=True));model.eval();model.requires_grad_(False)
  before={k:v.clone() for k,v in model.state_dict().items()}
  h=torch.from_numpy(full0[:,None].repeat(13,axis=1).reshape(104,24,24,16));theta=torch.zeros((104,24,24));theta_before=theta.clone()
  initial=h.reshape(8,13,24,24,16)
  initial[:,:,23,20]=torch.from_numpy(fh[:,:,0].copy())
  actual=(initial[:,:,23,20]-initial[:,0,None,23,20]).numpy()
  assert np.array_equal(actual,impulse)
  check=initial.numpy().copy();check[:,:,23,20]=full0[:,None,23,20]
  assert np.array_equal(check,full0[:,None].repeat(13,axis=1))
  w=model.readout.weight.detach().numpy().reshape(16).astype('float64')
  for c in plan['conditions'][1:]:
    k=c['condition'];assert np.max(abs(np.linalg.norm(actual[:,k],axis=-1)-c['epsilon']))<2e-6
  write('RUN_STARTED.json',dict(plan_sha256=sha(ROOT/'plan.json'),full_controls=8,full_pulses=96,replay_pulses=96,new_frozen=0,max_tau=64))
  full_h=np.empty((8,13,65,24,24,16),dtype='float32');full_logits=np.empty((8,13,65,24,24),dtype='float32')
  with torch.inference_mode():
    for tau in range(65):
      if tau:
        h,theta=model.step(h,theta)
      assert torch.equal(theta,theta_before) and bool(torch.isfinite(h).all())
      full_h[:,:,tau]=h.reshape(8,13,24,24,16).numpy();full_logits[:,:,tau]=model.logits(h).reshape(8,13,24,24).numpy()
      if tau%16==0:
        print('FULL',tau,flush=True)
  np.savez_compressed(ROOT/'full_trajectories.npz',h=full_h,logits=full_logits,target_mask=target,initial_grids=full0,
    actual_impulses=actual,theta=np.zeros((8,13,24,24),dtype='float32'),organism_ids=np.arange(24,32),taus=np.arange(65))
  print('FULL SAVED',flush=True)
  # Only unperturbed control grids drive Replay. Time tau feeds tau->tau+1.
  neighbor_rows=np.array([22,0,23,23]);neighbor_cols=np.array([20,20,21,19])
  # Stack explicitly to keep organism,time,neighbor,channel axes in that order.
  neighbors=np.stack([full_h[:,0,:,r,c,:] for r,c in zip(neighbor_rows,neighbor_cols)],axis=2)
  assert neighbors.shape==(8,65,4,16)
  replay_h=np.empty((8,13,65,16),dtype='float32');replay_logits=np.empty((8,13,65),dtype='float32')
  rh=torch.from_numpy(fh[:,:,0].copy())
  with torch.inference_mode():
    for tau in range(65):
      if tau:
        rh=local_step(model,rh,torch.from_numpy(neighbors[:,tau-1,None]))
      assert bool(torch.isfinite(rh).all())
      replay_h[:,:,tau]=rh.numpy();replay_logits[:,:,tau]=model.logits(rh).numpy()
  control_error=float(np.max(abs(replay_h[:,0]-full_h[:,0,:,23,20])))
  first_error=float(np.max(abs(replay_h[:,:,1]-full_h[:,:,1,23,20])))
  assert control_error<plan['replay_control_max_abs_tolerance'] and first_error<plan['first_update_abs_tolerance']
  # Frozen has the same initial neighbors and central states, so step1 also agrees.
  frozen_first_error=float(np.max(abs(full_h[:,:,1,23,20]-fh[:,:,1])))
  assert frozen_first_error<2e-6
  initial_logit_error=float(np.max(abs(full_logits[:,:,0,23,20]-fl[:,:,0])))
  assert initial_logit_error<1e-5
  O_error=P_error=0.
  for c in plan['conditions'][1:]:
    delta=full_logits[:,c['condition'],0,23,20]-full_logits[:,0,0,23,20]
    if c['family']=='P':
      P_error=max(P_error,float(np.max(abs(delta-c['sign']*c['epsilon']*np.linalg.norm(w)))))
    else:
      O_error=max(O_error,float(np.max(abs(delta))))
  assert O_error<1e-5 and P_error<1e-5
  assert all(torch.equal(before[k],v) for k,v in model.state_dict().items()) and all(p.grad is None for p in model.parameters())
  assert sha(SOURCE/'runs/R1/best.pt')==CHECKPOINT and sha(DATA/'raw_full.npz')==RAW
  for name,digest in plan['task29_hashes'].items():
    assert sha(OLD/name)==digest
  np.savez_compressed(ROOT/'replay_trajectories.npz',h=replay_h,logits=replay_logits,control_neighbors=neighbors,
    primary_control_h=full_h[:,0,:,23,20],primary_control_logits=full_logits[:,0,:,23,20],independent_control_h=replay_h[:,0])
  np.savez_compressed(ROOT/'frozen_reference.npz',h=fh,logits=fl,actual_impulses=impulse,R=om['R'][:,3],
    d_pair=om['d_pair'][:,3],strong_sync=om['strong_sync'][:,3],control_step=om['control_step'][:,3],drift=om['drift'][:,3])
  audit=dict(passed=True,source_all8_full_masks_exact=True,D_index=[23,20],canonical_no_extra_shift=True,
    actual_impulses_byte_identical=True,full_outside_D_initial_byte_identical=True,original_t48_not_reclamped=True,
    replay_control_all65_max_abs=control_error,replay_full_first_step_all13_max_abs=first_error,
    frozen_full_first_step_all13_max_abs=frozen_first_error,initial_logit_vs_Task29_max_abs=initial_logit_error,
    immediate_O_abs_max=O_error,immediate_P_expected_error_max=P_error,theta_bitwise_unchanged=True,weights_bitwise_unchanged=True,
    no_parameter_gradients=True,no_stochastic_update_masks=True,no_new_frozen=True,no_PCA_refit=True,
    source_theta0_established_by_Task25_B_audit=True,source_theta_array_absent=('theta' not in source.files))
  write('audit.json',audit)
  write('run.json',dict(complete=True,plan_sha256=sha(ROOT/'plan.json'),device='cpu',torch=torch.__version__,threads=2,
    restart_authorization_sha256=sha(ROOT/'restart_authorization.json'),completed_attempt=2,experiment_code_sha256=sha(ROOT/'experiment.py'),
    full_controls=8,full_pulses=96,replay_pulses=96,redundant_replay_control_validation=8,new_frozen=0,max_tau=64,
    elapsed_seconds=time.perf_counter()-start,raw_hashes={name:sha(ROOT/name) for name in ['full_trajectories.npz','replay_trajectories.npz','frozen_reference.npz']}))
  print('COMPLETE',time.perf_counter()-start,flush=True)

if __name__=='__main__':
  try:
    main()
  except Exception as exc:
    write('failure.json',dict(error=repr(exc),traceback=traceback.format_exc()))
    raise
