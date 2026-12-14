"""Budget-limited, inference-only frozen-polarity audit and 64-start test."""

import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch

from archived_b import SteerableNCA as ArchivedB
from model import SteerableNCA,TAU,rotate,initial
from protocol import prescribed,rotate_position
from targets import offsets,targets


ROOT = Path(__file__).resolve().parent
SHA = "afa6ca847aa3172accb286702cf064fb65705a44d59ebc550216ce28eea81fcf"
AUDIT_SEED,TEST_SEED,POSE_SEED = 145710,145740,2145740


def write(name,value):
  (ROOT/name).write_text(json.dumps(value,indent=2,allow_nan=False)+'\n',encoding='utf-8')


def sync(device):
  if device=='cuda':
    torch.cuda.synchronize()


@torch.inference_mode()
def audit(device):
  started = time.perf_counter()
  provenance = json.loads((ROOT/'provenance.json').read_text())
  for name,item in provenance.items():
    assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==item['sha256'],name
  assert provenance['source_B.pt']['sha256']==SHA
  assert (ROOT/'model.py').read_bytes()==(ROOT/'archived_b.py').read_bytes()
  weights = torch.load(ROOT/'source_B.pt',map_location=device,weights_only=True)
  model = SteerableNCA('B').to(device).eval()
  reference = ArchivedB('B').to(device).eval()
  model.load_state_dict(weights,strict=True)
  reference.load_state_dict(weights,strict=True)
  assert model.variant=='B' and sum(p.numel() for p in model.parameters())==5282
  coordinates = offsets(device)
  # Exhaustive geometry, including all edge-wrapping positions and starting poses.
  positions = torch.arange(576,device=device)
  bank = targets(positions,coordinates,4)
  assert torch.equal(bank.sum((2,3)),torch.full((576,4),20,device=device))
  for phi in range(4):
    for k in range(4):
      goal = prescribed(rotate_position(positions,k),torch.full_like(positions,(phi+k)%4),coordinates)
      assert torch.equal(goal,bank[:,phi].rot90(k,(1,2)))
  rng = torch.Generator(device=device).manual_seed(AUDIT_SEED)
  h,a,pos = initial(4,device,'fixed',rng)
  hh,aa = h.clone(),a.clone()
  ref_h,ref_a = h.clone(),a.clone()
  history = []
  for _ in range(48):
    hh,aa = model.step(hh,aa)
    ref_h,ref_a = reference.step(ref_h,ref_a)
    assert torch.equal(hh,ref_h) and torch.equal(aa,ref_a)
    assert torch.equal(model.logits(hh),reference.logits(ref_h))
    assert torch.equal(aa,a)
    history.append(hh)
  rotations = {}
  for k in range(4):
    hh,aa = rotate(h,a,k)
    initial_angle = aa.clone()
    errors = torch.zeros(2,device=device)
    for expected in history:
      hh,aa = model.step(hh,aa)
      assert torch.equal(aa,initial_angle)
      errors = torch.maximum(errors,torch.stack(((hh-expected.rot90(k,(1,2))).abs().max(),
        (model.logits(hh)-model.logits(expected).rot90(k,(1,2))).abs().max())))
    rotations[str(k*90)] = dict(h_max_abs=float(errors[0]),logit_max_abs=float(errors[1]),theta_bitwise_constant=True)
    assert float(errors.max())<.002,rotations
  sync(device)
  report = dict(passed=True,source_sha256=SHA,format='plain state_dict, strict=True',variant='B',parameters=5282,
    zero_angle_archived_agreement_bitwise=True,zero_angle_steps=48,
    target_geometry='576 positions x4 starting poses x4 quarter-turns, including torus edges',
    rotated_initial_states=4,trajectory_steps=48,rotations=rotations,tolerance_abs=.002,
    seed=AUDIT_SEED,elapsed_seconds=time.perf_counter()-started)
  write('audit.json',report)
  print('Audit passed',report,flush=True)
  return model


def summary(errors,iou):
  exact = errors==0
  formed = exact.any(1)
  early = exact[:,:49].any(1)
  first = np.where(formed,exact.argmax(1),-1)
  timeline = np.arange(129)[None]
  failed = formed[:,None]&(timeline>first[:,None])&~exact
  first_failure = np.where(failed.any(1),failed.argmax(1),-1)
  recovered = exact&(timeline>first_failure[:,None])&(first_failure[:,None]>=0)
  first_recovery = np.where(recovered.any(1),recovered.argmax(1),-1)
  continuous = early&~failed.any(1)
  return dict(samples=len(errors),formed48=int(early.sum()),continuous_to128=int(continuous.sum()),
    exact128=int(exact[:,-1].sum()),first_formation_median=float(np.median(first[early])) if early.any() else None,
    failed_after_formation=int(failed.any(1).sum()),recovered=int(recovered.any(1).sum()),
    mean_errors128=float(errors[:,-1].mean()),max_errors128=int(errors[:,-1].max()),
    mean_soft_iou128=float(iou[:,-1].astype(np.float64).mean()),min_soft_iou128=float(iou[:,-1].min())),dict(
      first_exact=first,first_failure=first_failure,first_recovery=first_recovery,continuous=continuous)


@torch.inference_mode()
def test(model,device):
  started = time.perf_counter()
  rng = torch.Generator(device=device).manual_seed(TEST_SEED)
  prng = torch.Generator(device=device).manual_seed(POSE_SEED)
  h,a,pos = initial(64,device,'fixed',rng)
  pose = (torch.arange(64,device=device)%4)[torch.randperm(64,device=device,generator=prng)]
  a = (pose[:,None,None]*TAU/4).expand_as(a).clone()
  original_angle = a.clone()
  coordinates = offsets(device)
  bank = targets(pos,coordinates,4).bool()
  goal = bank[torch.arange(64,device=device),pose]
  selected = torch.stack([torch.where(pose==k)[0][0] for k in range(4)])
  target = goal[selected]
  rim = (target.roll(1,1)|target.roll(-1,1)|target.roll(1,2)|target.roll(-1,2))&~target
  regions = torch.stack((target,rim),dim=1)
  denom = regions.sum((2,3))*16
  step_power = torch.zeros(2,4,2,device=device)
  errors = torch.empty(64,129,device=device,dtype=torch.int16)
  iou = torch.empty(64,129,device=device)
  wrong_pose = torch.zeros(64,129,device=device,dtype=torch.bool)
  frames = []
  for t in range(129):
    if t:
      hh,aa = model.step(h,a)
      assert torch.equal(aa,original_angle),t
      dh = (hh[selected]-h[selected]).square().sum(3)
      step_power[0 if t<=48 else 1] += (dh[:,None]*regions).sum((2,3))/denom
      h,a = hh,aa
    p = model.logits(h).sigmoid()
    binary = p>=.5
    errors[:,t] = (binary!=goal).sum((1,2))
    iou[:,t] = (p*goal).sum((1,2))/(goal.sum((1,2))+(p*~goal).sum((1,2)))
    alternate = (binary[:,None]!=bank).sum((2,3))
    wrong_pose[:,t] = (alternate.min(1).values==0)&(errors[:,t]>0)
    if t in (16,48,128):
      frames.append(p[selected].clone())
  sync(device)
  e,q = errors.cpu().numpy(),iou.cpu().numpy()
  pose_np,pos_np = pose.cpu().numpy(),pos.cpu().numpy()
  overall,events = summary(e,q)
  by_pose = {str(k*90):summary(e[pose_np==k],q[pose_np==k])[0] for k in range(4)}
  wrong = wrong_pose.cpu().numpy()
  for key,row in [('all',overall),*by_pose.items()]:
    take = np.ones(64,bool) if key=='all' else pose_np==int(key)//90
    row.update(wrong_pose_exact_at128=int(wrong[take,-1].sum()),
      wrong_pose_exact_ever=int(wrong[take].any(1).sum()))
  power = (step_power/torch.tensor([48,80],device=device)[:,None,None]).sqrt().cpu().tolist()
  report = dict(overall=overall,per_phi=by_pose,source_sha256=SHA,
    test_seed=TEST_SEED,pose_seed=POSE_SEED,samples=64,steps=128,batch=64,
    pose_assignment='16 per pose, independent random permutation',
    angles_bitwise_unchanged_every_step=True,max_angle_change=0.,
    examples=[dict(organism=int(i),phi_degrees=k*90,seed_position=int(pos_np[i])) for k,i in enumerate(selected.cpu().tolist())],
    step_rms_16D=power,step_rms_axes=['window:1..48,49..128','example:phi0,90,180,270','region:F,rim'],
    elapsed_seconds=time.perf_counter()-started,training_updates=0,
    stop_rule_met=overall['continuous_to128']>=60)
  np.savez_compressed(ROOT/'compact_data.npz',errors=e,soft_iou=q,pos=pos_np,pose=pose_np,
    wrong_pose=wrong,**events,frames=torch.stack(frames).cpu().numpy(),frame_times=[16,48,128],
    example_indices=selected.cpu().numpy())
  write('test_128.json',report)
  write('decision.json',dict(stop=report['stop_rule_met'],criterion='continuous_to128 >=60/64 with first formation <=48',
    observed=overall['continuous_to128'],training_started=False,long_tests_started=False,
    next='Finish short report. No training, no4096, no further analysis.' if report['stop_rule_met'] else 'Review failure and audit before considering the single authorized minimal pilot.'))
  print('Test completed',report,flush=True)
  return report


if __name__=='__main__':
  parser = argparse.ArgumentParser()
  parser.add_argument('--device',choices=('cuda','cpu'),default='cuda')
  args = parser.parse_args()
  torch.set_num_threads(2)
  try:
    model = audit(args.device)
  except Exception as exc:
    write('audit_failure.json',dict(passed=False,error=repr(exc),stopped_before_test=True))
    raise
  result = test(model,args.device)
  write('timing.json',dict(audit_seconds=json.loads((ROOT/'audit.json').read_text())['elapsed_seconds'],
    test_seconds=result['elapsed_seconds'],training_seconds=0,torch=str(torch.__version__),numpy=np.__version__,
    device=args.device,gpu=torch.cuda.get_device_name() if args.device=='cuda' else None,
    note='Inference only, eager execution, no CUDA graph setup; walltime includes scoring and synchronization.'))
