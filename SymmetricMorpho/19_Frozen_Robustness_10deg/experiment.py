"""One staged frozen-B fine-tuning run and one independent paired short test."""

import argparse
import hashlib
import json
import shutil
from pathlib import Path
import time

import numpy as np
import torch

from archived_b import SteerableNCA as ArchivedB
from engine import Trainer,save_torch,weight_hash,write_json
from model import SteerableNCA,initial,TAU
from protocol import morphology_loss,prescribed,rotate_position
from targets import offsets,targets


ROOT = Path(__file__).resolve().parent
SHA = 'abafe5c199996f5a7d5566732eb3d957cfc3d49827c76a34e13808df8722acb7'
TRAIN_SEED,VALIDATION_SEED,TEST_SEED = 195720,195730,195740
SUPERVISION = (32,36,40,44,48)


def read(name):
  return json.loads((ROOT/name).read_text(encoding='utf-8'))


def load(name='source_B.pt'):
  model = SteerableNCA('B').cuda().eval()
  model.load_state_dict(torch.load(ROOT/name,map_location='cuda',weights_only=True),strict=True)
  assert model.variant=='B'
  return model


def generators(seed):
  return {key:torch.Generator(device='cuda').manual_seed(seed+offset)
    for key,offset in dict(h=0,pose=2000000,z=2,mixture=3).items()}


def draw(batch,rng,sigma=None):
  h,a,pos = initial(batch,'cuda','fixed',rng['h'])
  pose = (torch.arange(batch,device='cuda')%4)[torch.randperm(batch,device='cuda',generator=rng['pose'])]
  z = torch.randn(a.shape,device='cuda',generator=rng['z'])
  if sigma is None:
    u = torch.rand(batch,device='cuda',generator=rng['mixture'])
    p0,p5 = .20,.50
    degrees = torch.where(u<p0,0.,torch.where(u<p5,5.,10.))
  else:
    degrees = torch.full((batch,),float(sigma),device='cuda')
  a = (pose[:,None,None]*TAU/4+degrees[:,None,None]*(TAU/360)*z).remainder(TAU)
  return h,a,pos,pose,degrees,z


@torch.inference_mode()
def cohort(n,seed):
  h,a,pos,pose,_,z = draw(n,generators(seed),0)
  hashes = {key:hashlib.sha256(value.cpu().numpy().tobytes()).hexdigest()
    for key,value in dict(h=h,pos=pos,pose=pose,z=z).items()}
  return dict(h=h,pos=pos,pose=pose,z=z,hashes=hashes,seed=seed)


def metrics(e,q,wrong):
  exact = e==0
  formed = exact.any(1)
  first = np.where(formed,exact.argmax(1),-1)
  early = exact[:,:49].any(1)
  time_axis = np.arange(e.shape[1])[None]
  failed = formed[:,None]&(time_axis>first[:,None])&~exact
  fail = np.where(failed.any(1),failed.argmax(1),-1)
  recovered_mask = exact&(fail[:,None]>=0)&(time_axis>fail[:,None])
  recovered = np.where(recovered_mask.any(1),recovered_mask.argmax(1),-1)
  event = dict(first=first,fail=fail,recovery=recovered,early=early)
  report = dict(samples=len(e),formed48=int(early.sum()),ever_formed=int(formed.sum()),
    first_exact_median=float(np.median(first[formed])) if formed.any() else None,
    first_failure_median=float(np.median(fail[fail>=0])) if (fail>=0).any() else None,
    wrong_pose_exact_ever=int(wrong.any(1).sum()))
  for horizon in (128,256):
    if horizon>=e.shape[1]:
      continue
    continuous = early&~failed[:,:horizon+1].any(1)
    event[f'continuous{horizon}'] = continuous
    before_fail = fail[(fail>=0)&(fail<=horizon)]
    report.update({f'continuous_to{horizon}':int(continuous.sum()),
      f'exact{horizon}':int(exact[:,horizon].sum()),
      f'failed_after_formation{horizon}':int(len(before_fail)),
      f'first_failure_median{horizon}':float(np.median(before_fail)) if len(before_fail) else None,
      f'recovered{horizon}':int(((recovered>=0)&(recovered<=horizon)).sum()),
      f'mean_errors{horizon}':float(e[:,horizon].mean()),f'max_errors{horizon}':int(e[:,horizon].max()),
      f'mean_soft_iou{horizon}':float(q[:,horizon].astype(np.float64).mean()),
      f'min_soft_iou{horizon}':float(q[:,horizon].min()),f'wrong_pose_exact{horizon}':int(wrong[:,horizon].sum())})
  return report,event


@torch.inference_mode()
def evaluate(model,data,sigma,end=128):
  h = data['h'].clone()
  pos,pose = data['pos'],data['pose']
  n = len(h)
  a = (pose[:,None,None]*TAU/4+float(sigma)*(TAU/360)*data['z']).remainder(TAU)
  a0 = a.clone()
  bank = targets(pos,offsets('cuda'),4).bool()
  goal = bank[torch.arange(n,device='cuda'),pose]
  errors = torch.empty(n,end+1,device='cuda',dtype=torch.int16)
  iou = torch.empty(n,end+1,device='cuda')
  wrong = torch.zeros(n,end+1,device='cuda',dtype=torch.bool)
  for t in range(end+1):
    if t:
      h,a = model.step(h,a)
      assert torch.equal(a,a0),(sigma,t)
    p = model.logits(h).sigmoid()
    binary = p>=.5
    errors[:,t] = (binary!=goal).sum((1,2))
    iou[:,t] = (p*goal).sum((1,2))/(goal.sum((1,2))+(p*~goal).sum((1,2)))
    wrong[:,t] = (((binary[:,None]!=bank).sum((2,3)).min(1).values==0)&(errors[:,t]>0))
  e,q,w = errors.cpu().numpy(),iou.cpu().numpy(),wrong.cpu().numpy()
  phi,positions = pose.cpu().numpy(),pos.cpu().numpy()
  overall,events = metrics(e,q,w)
  by_phi = {str(k*90):metrics(e[phi==k],q[phi==k],w[phi==k])[0] for k in range(4)}
  individuals = [dict(organism=i,phi=int(phi[i]*90),seed_position=int(positions[i]),
    first_exact=int(events['first'][i]),first_failure=int(events['fail'][i]),first_recovery=int(events['recovery'][i]),
    formed48=bool(events['early'][i]),continuous_to128=bool(events['continuous128'][i]),
    errors128=int(e[i,128]),soft_iou128=float(q[i,128])) for i in range(n)]
  if end==256:
    for i,row in enumerate(individuals):
      row.update(continuous_to256=bool(events['continuous256'][i]),errors256=int(e[i,256]),soft_iou256=float(q[i,256]))
  return dict(overall=overall,per_phi=by_phi,sigma_degrees=sigma,seed=data['seed'],steps=end,
    paired_input_hashes=data['hashes'],angles_bitwise_frozen_all_steps=True),individuals


def validate(model,data):
  return {str(sigma):evaluate(model,data,sigma)[0] for sigma in (0,5,10)}


def score(record,source):
  r,base = record['validation'],source['validation']
  if record['update']!=0 and (r['0']['overall']['continuous_to128']!=32 or
      r['5']['overall']['continuous_to128']<base['5']['overall']['continuous_to128']):
    return (-1,-1,-1,-record['update'])
  return (r['10']['overall']['continuous_to128'],r['5']['overall']['continuous_to128'],
    r['10']['overall']['formed48'],-record['update'])


def audit():
  started = time.perf_counter()
  for name,item in read('provenance.json').items():
    assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==item['sha256']
  assert hashlib.sha256((ROOT/'source_B.pt').read_bytes()).hexdigest()==SHA
  assert (ROOT/'model.py').read_bytes()==(ROOT/'archived_b.py').read_bytes()
  model = load()
  rng = generators(195710)
  h,a,pos,pose,_,_ = draw(4,rng,5)
  h = h.detach().requires_grad_(True)
  original_angle = a.clone()
  target = prescribed(pos,pose,offsets('cuda'))
  x = h
  for t in range(1,129):
    x,a = model.step(x,a)
    assert torch.equal(a,original_angle)
  late_loss = morphology_loss(model.logits(x)[:,None],target)
  input_gradient = torch.autograd.grad(late_loss,h,retain_graph=True,allow_unused=False)[0]
  late_loss.backward()
  h_grad = float(model.update[-1].weight.grad[:16].norm())
  assert h_grad>0 and int(model.update[-1].weight.grad[16].count_nonzero())==0
  assert input_gradient.isfinite().all() and late_loss.requires_grad
  late_audit = dict(time=128,requires_grad=True,initial_h_connected=True,
    initial_h_gradient_norm=float(input_gradient.norm()),h_update_gradient_norm=h_grad,
    angle_output_row_gradient_zero=True)
  del x,late_loss,input_gradient,h
  reference = ArchivedB('B').cuda().eval()
  reference.load_state_dict(torch.load(ROOT/'source_B.pt',map_location='cuda',weights_only=True))
  with torch.inference_mode():
    h,a,pos,pose,_,_ = draw(4,rng,0)
    x,b = h.clone(),a.clone()
    for _ in range(48):
      h,a = model.step(h,a)
      x,b = reference.step(x,b)
      assert torch.equal(h,x) and torch.equal(a,b)
    for k in range(4):
      from model import rotate
      rh,ra = rotate(x,b,k)
      hh,aa = model.step(x,b)
      expected_h,expected_a = rotate(hh,aa,k)
      actual_h,actual_a = model.step(rh,ra)
      assert float((actual_h-expected_h).abs().max())<.002
      assert torch.equal(actual_a,expected_a)
    positions = torch.tensor([0,23,552,575],device='cuda')
    coords = offsets('cuda')
    bank = targets(positions,coords,4)
    for phi in range(4):
      for k in range(4):
        assert torch.equal(prescribed(rotate_position(positions,k),torch.full_like(positions,(phi+k)%4),coords),bank[:,phi].rot90(k,(1,2)))
  del model,reference
  torch.cuda.empty_cache()
  model = load()
  initial_hash = weight_hash(model)
  torch.cuda.reset_peak_memory_stats()
  worker = Trainer(model,lr=.0001)
  assert weight_hash(model)==initial_hash
  assert all(int(s['step'])==0 and int(s['exp_avg'].count_nonzero())==0 and int(s['exp_avg_sq'].count_nonzero())==0 for s in worker.optimizer.state.values())
  torch.cuda.synchronize()
  before = time.perf_counter()
  for _ in range(3):
    h,a,pos,pose,_,_ = draw(8,rng)
    worker.step(h,a,prescribed(pos,pose,coords))
    assert torch.equal(worker.final_theta,worker.theta)
  torch.cuda.synchronize()
  elapsed = time.perf_counter()-before
  peak = torch.cuda.max_memory_allocated()/2**20
  assert torch.isfinite(worker.objective) and torch.isfinite(worker.gradnorm)
  report = dict(passed=True,source_sha256=SHA,variant='B',noisy_angles_bitwise_frozen128=True,
    target_corner_rotations=True,C4_step=True,zero_noise_archived_rollout_bitwise=True,
    late_gradient=late_audit,capture_weights_optimizer_reset=True,
    dry_updates=3,dry_updates_discarded=True,dry_seconds=elapsed,seconds_per_update=elapsed/3,
    peak_allocated_mib=peak,batch=8,early_times=list(SUPERVISION),late_times=[64,80,96,112,128],
    full_BPTT=True,proceed=elapsed/3<.2 and peak<1024,elapsed_seconds=time.perf_counter()-started)
  write_json(ROOT/'audit.json',report)
  print('AUDIT',report,flush=True)


def train(end):
  started = time.perf_counter()
  for name,item in read('provenance.json').items():
    assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==item['sha256']
  if not read('audit.json')['proceed']:
    raise RuntimeError('Dry-run safety limit failed')
  if (ROOT/'early_stop.json').exists():
    raise RuntimeError('Safety stop already recorded; no repair or continuation')
  if end==800 and not read('pilot_decision.json')['continue']:
    raise RuntimeError('Phase II gate is closed')
  if (ROOT/f'phase_{end}.json').exists():
    raise RuntimeError('Phase already completed; no repeated updates')
  model = load()
  initial_hash = weight_hash(model)
  worker = Trainer(model,lr=.0001)
  assert weight_hash(model)==initial_hash
  rng = generators(TRAIN_SEED)
  validation_data = cohort(32,VALIDATION_SEED)
  update,history,losses,train_seconds,pose_counts,mix_counts = 0,[],[],0.,[0]*4,[0]*3
  continuation = None
  if (ROOT/'resume.pt').exists() or end==800:
    path = ROOT/'resume.pt' if (ROOT/'resume.pt').exists() else ROOT/'state_400.pt'
    assert hashlib.sha256(path.read_bytes()).hexdigest()==read('state_hashes.json')[path.name]
    saved = torch.load(path,map_location='cuda',weights_only=False)
    assert saved['update']<=end
    if end==800:
      assert saved['update']>=400 and read('phase_400.json')['completed']
    model.load_state_dict(saved['model'])
    worker.restore_optimizer(saved['optimizer'])
    for key,value in saved['rng'].items():
      rng[key].set_state(value.cpu())
    update,history,losses,train_seconds = saved['update'],saved['history'],saved['losses'],saved['train_seconds']
    pose_counts,mix_counts = saved['pose_counts'],saved['mix_counts']
    assert weight_hash(model)==saved['weight_hash']
    for parameter,idx in zip(worker.optimizer.param_groups[0]['params'],saved['optimizer']['param_groups'][0]['params']):
      for key,value in saved['optimizer']['state'][idx].items():
        assert torch.equal(worker.optimizer.state[parameter][key],value)
    assert all(torch.equal(g.get_state().cpu(),saved['rng'][k].cpu()) for k,g in rng.items())
    continuation = dict(from_update=update,state_file_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
      weights_adam_rng_bitwise_restored=True,from_end_state_not_best=True)
    write_json(ROOT/f'resume_audit_{update}.json',continuation)
    state = saved
  def save_state(current):
    save_torch(ROOT/'resume.pt',current)
    save_torch(ROOT/f'state_{current["update"]}.pt',current)
    save_torch(ROOT/f'last_{current["update"]}.pt',model.state_dict())
    hashes = read('state_hashes.json') if (ROOT/'state_hashes.json').exists() else {}
    for name in ('resume.pt',f'state_{current["update"]}.pt',f'last_{current["update"]}.pt','best.pt','source_B.pt'):
      hashes[name] = hashlib.sha256((ROOT/name).read_bytes()).hexdigest()
    write_json(ROOT/'state_hashes.json',hashes)
  if not history:
    record = dict(update=0,source_candidate=True,validation=validate(model,validation_data))
    history.append(record)
    shutil.copy2(ROOT/'source_B.pt',ROOT/'best.pt')
    write_json(ROOT/'best.json',record)
    write_json(ROOT/'initial.json',dict(source_sha256=SHA,weights_sha256=initial_hash,
      optimizer_step=0,fresh_adam_not_task18=True,
      optimizer_moments_zero=all(int(v['step'])==0 and int(v['exp_avg'].count_nonzero())==0 and int(v['exp_avg_sq'].count_nonzero())==0 for v in worker.optimizer.state.values())))
    state = dict(model=model.state_dict(),optimizer=worker.optimizer.state_dict(),update=0,
      rng={k:g.get_state() for k,g in rng.items()},history=history,losses=losses,
      train_seconds=0.,pose_counts=pose_counts,mix_counts=mix_counts,initial_hash=initial_hash,weight_hash=initial_hash)
    save_state(state)
    write_json(ROOT/'history.json',history)
  best_score = max(score(row,history[0]) for row in history)
  initial_seconds = train_seconds
  interval = time.perf_counter()
  while update<end:
    h,a,pos,pose,degrees,_ = draw(8,rng)
    worker.step(h,a,prescribed(pos,pose,offsets('cuda')))
    assert torch.equal(worker.final_theta,worker.theta)
    loss = float(worker.objective)
    assert np.isfinite(loss) and torch.isfinite(worker.gradnorm)
    losses.append(loss)
    update += 1
    pose_counts = [n+int((pose==k).sum()) for k,n in enumerate(pose_counts)]
    mix_counts = [n+int((degrees==k).sum()) for k,n in zip((0,5,10),mix_counts)]
    if update%100==0:
      torch.cuda.synchronize()
      train_seconds += time.perf_counter()-interval
      record = dict(update=update,source_candidate=False,mean_loss_last100=float(np.mean(losses[-100:])),
        early_loss=float(worker.early_loss),late_loss=float(worker.late_loss),last_loss=loss,
        gradient_norm=float(worker.gradnorm),train_seconds=train_seconds,
        pose_counts=pose_counts,mix_counts=mix_counts,validation=validate(model,validation_data))
      history.append(record)
      if score(record,history[0])>best_score:
        best_score = score(record,history[0])
        save_torch(ROOT/'best.pt',model.state_dict())
        write_json(ROOT/'best.json',record)
      state = dict(model=model.state_dict(),optimizer=worker.optimizer.state_dict(),update=update,
        rng={k:g.get_state() for k,g in rng.items()},history=history,losses=losses,
        train_seconds=train_seconds,pose_counts=pose_counts,mix_counts=mix_counts,
        initial_hash=initial_hash,weight_hash=weight_hash(model))
      save_state(state)
      write_json(ROOT/'history.json',history)
      print('TRAIN',update,record['mean_loss_last100'],{s:r['overall']['continuous_to128'] for s,r in record['validation'].items()},flush=True)
      interval = time.perf_counter()
      if update==200 and record['validation']['0']['overall']['continuous_to128']<28:
        write_json(ROOT/'early_stop.json',dict(update=200,reason='Strong zero-noise regression below28/32; no repair.'))
        end = 200
        break
  write_json(ROOT/f'phase_{end}.json',dict(completed=True,updates=end,train_seconds=train_seconds,
    stage_update_seconds=train_seconds-initial_seconds,stage_process_seconds=time.perf_counter()-started,
    selected_update=read('best.json')['update'],stopped_for_review=True,continuation=continuation))


@torch.inference_mode()
def final_test():
  if (ROOT/'final_test.json').exists():
    raise RuntimeError('Final paired test already exists; no automatic repeat')
  selection = read('selection.json')
  assert selection['finalized_before_test']
  end = selection['total_updates']
  assert selection['best_sha256']==hashlib.sha256((ROOT/'best.pt').read_bytes()).hexdigest()
  assert read(f'phase_{end}.json')['completed']
  history = read('history.json')
  best = read('best.json')
  assert best==max(history,key=lambda row:score(row,history[0]))
  started = time.perf_counter()
  data = cohort(64,TEST_SEED)
  all_results,individuals = {},[]
  for name,checkpoint in (('source','source_B.pt'),('continued','best.pt')):
    model = load(checkpoint)
    all_results[name] = {}
    for sigma in (0,5,10,15):
      r,rows = evaluate(model,data,sigma,256)
      r['checkpoint_sha256'] = hashlib.sha256((ROOT/checkpoint).read_bytes()).hexdigest()
      all_results[name][str(sigma)] = r
      individuals.extend(dict(model=name,sigma_degrees=sigma,**row) for row in rows)
      print('FINAL',name,sigma,r['overall'],flush=True)
  torch.cuda.synchronize()
  write_json(ROOT/'final_test.json',dict(results=all_results,individuals=individuals,
    source_sha256=SHA,selected_update=best['update'],total_updates=end,seed=TEST_SEED,
    elapsed_seconds=time.perf_counter()-started,steps=256,samples_per_sigma=64,trajectories=512,
    training_replicates=1,stopped=True))
  write_json(ROOT/'hashes.json',{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in ROOT.glob('*.pt')})


if __name__=='__main__':
  torch.set_num_threads(2)
  p = argparse.ArgumentParser()
  p.add_argument('stage',choices=('audit','train','test'))
  p.add_argument('--end',type=int,choices=(400,800),default=400)
  args = p.parse_args()
  if args.stage=='audit':
    audit()
  elif args.stage=='train':
    train(args.end)
  else:
    final_test()
