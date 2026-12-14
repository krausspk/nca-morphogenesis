"""One staged frozen-B fine-tuning run and one independent paired short test."""

import argparse
import hashlib
import json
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
SHA = 'afa6ca847aa3172accb286702cf064fb65705a44d59ebc550216ce28eea81fcf'
TRAIN_SEED,VALIDATION_SEED,TEST_SEED = 165720,165730,165740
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
    degrees = torch.where(u<.25,0.,torch.where(u<.75,5.,10.))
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
  correct = e==0
  formed = correct.any(1)
  first = np.where(formed,correct.argmax(1),-1)
  early = correct[:,:49].any(1)
  failed = formed[:,None]&(np.arange(129)[None]>first[:,None])&~correct
  fail = np.where(failed.any(1),failed.argmax(1),-1)
  recovery_mask = correct&(fail[:,None]>=0)&(np.arange(129)[None]>fail[:,None])
  recovery = np.where(recovery_mask.any(1),recovery_mask.argmax(1),-1)
  continuous = early&~failed.any(1)
  r = dict(samples=len(e),formed48=int(early.sum()),continuous_to128=int(continuous.sum()),
    exact128=int(correct[:,-1].sum()),ever_formed=int(formed.sum()),
    first_exact_median=float(np.median(first[formed])) if formed.any() else None,
    first_failure_median=float(np.median(fail[fail>=0])) if (fail>=0).any() else None,
    failed_after_formation=int((fail>=0).sum()),recovered=int((recovery>=0).sum()),
    mean_errors128=float(e[:,-1].mean()),max_errors128=int(e[:,-1].max()),
    mean_soft_iou128=float(q[:,-1].astype(np.float64).mean()),min_soft_iou128=float(q[:,-1].min()),
    wrong_pose_exact_ever=int(wrong.any(1).sum()),wrong_pose_exact128=int(wrong[:,-1].sum()))
  return r,dict(first=first,fail=fail,recovery=recovery,early=early,continuous=continuous)


@torch.inference_mode()
def evaluate(model,data,sigma):
  h = data['h'].clone()
  pos,pose = data['pos'],data['pose']
  n = len(h)
  a = (pose[:,None,None]*TAU/4+float(sigma)*(TAU/360)*data['z']).remainder(TAU)
  a0 = a.clone()
  bank = targets(pos,offsets('cuda'),4).bool()
  goal = bank[torch.arange(n,device='cuda'),pose]
  errors = torch.empty(n,129,device='cuda',dtype=torch.int16)
  iou = torch.empty(n,129,device='cuda')
  wrong = torch.zeros(n,129,device='cuda',dtype=torch.bool)
  for t in range(129):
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
    formed48=bool(events['early'][i]),continuous_to128=bool(events['continuous'][i]),
    errors128=int(e[i,-1]),soft_iou128=float(q[i,-1])) for i in range(n)]
  return dict(overall=overall,per_phi=by_phi,sigma_degrees=sigma,seed=data['seed'],
    paired_input_hashes=data['hashes'],angles_bitwise_frozen_all_steps=True),individuals


def validate(model,data):
  return {str(sigma):evaluate(model,data,sigma)[0] for sigma in (0,5,10)}


def score(record,source):
  r,base = record['validation'],source['validation']
  eligible = all(r['0']['overall'][key]>=base['0']['overall'][key] for key in ('formed48','continuous_to128'))
  if not eligible:
    return (-1,-1,-1,-1,-record['update'])
  return (r['5']['overall']['continuous_to128'],r['5']['overall']['formed48'],
    r['10']['overall']['continuous_to128'],r['10']['overall']['formed48'],-record['update'])


def audit():
  started = time.perf_counter()
  for name,item in read('provenance.json').items():
    assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==item['sha256']
  assert hashlib.sha256((ROOT/'source_B.pt').read_bytes()).hexdigest()==SHA
  assert (ROOT/'model.py').read_bytes()==(ROOT/'archived_b.py').read_bytes()
  model = load()
  rng = generators(165710)
  h,a,pos,pose,_,_ = draw(8,rng,5)
  original = a.clone()
  target = prescribed(pos,pose,offsets('cuda'))
  x = h
  logits = []
  for t in range(1,49):
    x,a = model.step(x,a)
    assert torch.equal(a,original)
    if t in SUPERVISION:
      logits.append(model.logits(x))
  loss = morphology_loss(torch.stack(logits,dim=1),target)
  loss.backward()
  grad_h = float(model.update[-1].weight.grad[:16].norm())
  assert grad_h>0 and int(model.update[-1].weight.grad[16].count_nonzero())==0
  assert float(model.update[0].weight.grad.norm())>0
  reference = ArchivedB('B').cuda().eval()
  reference.load_state_dict(torch.load(ROOT/'source_B.pt',map_location='cuda',weights_only=True))
  with torch.inference_mode():
    x,a,pos,pose,_,_ = draw(4,rng,0)
    y,b = x.clone(),a.clone()
    for _ in range(48):
      x,a = model.step(x,a)
      y,b = reference.step(y,b)
      assert torch.equal(x,y) and torch.equal(a,b)
      assert torch.equal(model.logits(x),reference.logits(y))
    positions = torch.tensor([0,23,552,575],device='cuda')
    coords = offsets('cuda')
    bank = targets(positions,coords,4)
    assert (bank.sum((2,3))==20).all()
    for phi in range(4):
      for k in range(4):
        assert torch.equal(prescribed(rotate_position(positions,k),torch.full_like(positions,(phi+k)%4),coords),bank[:,phi].rot90(k,(1,2)))
  smoke_model = load()
  initial_hash = weight_hash(smoke_model)
  worker = Trainer(smoke_model,lr=.0001)
  assert weight_hash(smoke_model)==initial_hash
  assert all(int(s['step'])==0 for s in worker.optimizer.state.values())
  torch.cuda.synchronize()
  before = time.perf_counter()
  for _ in range(20):
    h,a,pos,pose,_,_ = draw(8,rng)
    worker.step(h,a,prescribed(pos,pose,coords))
    assert torch.equal(worker.final_theta,worker.theta)
  torch.cuda.synchronize()
  smoke_time = time.perf_counter()-before
  assert torch.isfinite(worker.objective) and torch.isfinite(worker.gradnorm)
  report = dict(passed=True,source_sha256=SHA,variant='B',noisy_angles_bitwise_frozen48=True,
    target_corner_rotations=True,zero_noise_archived_rollout_bitwise=True,h_update_gradient_norm=grad_h,
    angle_output_row_gradient_zero=True,capture_weights_optimizer_reset=True,
    smoke_updates=20,smoke_discarded=True,smoke_seconds=smoke_time,seconds_per_update=smoke_time/20,
    proceed=smoke_time/20<.2,elapsed_seconds=time.perf_counter()-started)
  write_json(ROOT/'audit.json',report)
  print('AUDIT',report,flush=True)


def train(end):
  if not read('audit.json')['proceed']:
    raise RuntimeError('Smoke budget failed; do not train')
  if end==800 and not read('continuation.json')['continue']:
    raise RuntimeError('Review pilot before optional extension')
  model = load()
  initial_hash = weight_hash(model)
  worker = Trainer(model,lr=.0001)
  assert weight_hash(model)==initial_hash
  rng = generators(TRAIN_SEED)
  validation_data = cohort(32,VALIDATION_SEED)
  update,history,losses,train_seconds,pose_counts,mix_counts = 0,[],[],0.,[0]*4,[0]*3
  if (ROOT/'resume.pt').exists():
    saved = torch.load(ROOT/'resume.pt',map_location='cuda',weights_only=False)
    model.load_state_dict(saved['model'])
    worker.restore_optimizer(saved['optimizer'])
    for key,state in saved['rng'].items():
      rng[key].set_state(state.cpu())
    update,history,losses,train_seconds = saved['update'],saved['history'],saved['losses'],saved['train_seconds']
    pose_counts,mix_counts = saved['pose_counts'],saved['mix_counts']
  if not history:
    record = dict(update=0,source_candidate=True,validation=validate(model,validation_data))
    history.append(record)
    save_torch(ROOT/'best.pt',model.state_dict())
    write_json(ROOT/'best.json',record)
    write_json(ROOT/'initial.json',dict(source_sha256=SHA,weights_sha256=initial_hash,optimizer_step=0,
      optimizer_moments_zero=all(int(torch.count_nonzero(s['exp_avg']))==0 and int(torch.count_nonzero(s['exp_avg_sq']))==0 for s in worker.optimizer.state.values())))
  best_score = max(score(row,history[0]) for row in history)
  interval = time.perf_counter()
  while update<end:
    h,a,pos,pose,degrees,_ = draw(8,rng)
    worker.step(h,a,prescribed(pos,pose,offsets('cuda')))
    assert torch.equal(worker.final_theta,worker.theta)
    loss = float(worker.objective)
    assert np.isfinite(loss)
    losses.append(loss)
    update += 1
    pose_counts = [n+int((pose==k).sum()) for k,n in enumerate(pose_counts)]
    mix_counts = [n+int((degrees==k).sum()) for k,n in zip((0,5,10),mix_counts)]
    if update%100==0:
      torch.cuda.synchronize()
      train_seconds += time.perf_counter()-interval
      record = dict(update=update,source_candidate=False,mean_loss_last100=float(np.mean(losses[-100:])),
        last_loss=loss,gradient_norm=float(worker.gradnorm),train_seconds=train_seconds,
        pose_counts=pose_counts,mix_counts=mix_counts,validation=validate(model,validation_data))
      history.append(record)
      if score(record,history[0])>best_score:
        best_score = score(record,history[0])
        save_torch(ROOT/'best.pt',model.state_dict())
        write_json(ROOT/'best.json',record)
      state = dict(model=model.state_dict(),optimizer=worker.optimizer.state_dict(),update=update,
        rng={k:g.get_state() for k,g in rng.items()},history=history,losses=losses,
        train_seconds=train_seconds,pose_counts=pose_counts,mix_counts=mix_counts,initial_hash=initial_hash)
      save_torch(ROOT/'resume.pt',state)
      write_json(ROOT/'history.json',history)
      print('TRAIN',update,'mean_loss',record['mean_loss_last100'],
        {sigma:r['overall']['continuous_to128'] for sigma,r in record['validation'].items()},flush=True)
      interval = time.perf_counter()
  save_torch(ROOT/f'state_{end}.pt',state)
  save_torch(ROOT/f'last_{end}.pt',model.state_dict())
  write_json(ROOT/f'phase_{end}.json',dict(completed=True,updates=end,train_seconds=train_seconds,
    selected_update=read('best.json')['update'],stopped_for_review=True))


@torch.inference_mode()
def final_test():
  if (ROOT/'final_test.json').exists():
    raise RuntimeError('Final paired test already exists; no automatic repeat')
  decision = read('continuation.json')
  end = 800 if decision['continue'] else 400
  assert read(f'phase_{end}.json')['completed']
  history = read('history.json')
  best = read('best.json')
  assert best==max(history,key=lambda row:score(row,history[0]))
  started = time.perf_counter()
  data = cohort(64,TEST_SEED)
  all_results,individuals = {},[]
  for name,checkpoint in (('original','source_B.pt'),('finetuned','best.pt')):
    model = load(checkpoint)
    all_results[name] = {}
    for sigma in (0,5,10,15):
      r,rows = evaluate(model,data,sigma)
      r['checkpoint_sha256'] = hashlib.sha256((ROOT/checkpoint).read_bytes()).hexdigest()
      all_results[name][str(sigma)] = r
      individuals.extend(dict(model=name,sigma_degrees=sigma,**row) for row in rows)
      print('FINAL',name,sigma,r['overall'],flush=True)
  torch.cuda.synchronize()
  write_json(ROOT/'final_test.json',dict(results=all_results,individuals=individuals,
    source_sha256=SHA,selected_update=best['update'],total_updates=end,seed=TEST_SEED,
    elapsed_seconds=time.perf_counter()-started,steps=128,samples_per_sigma=64,trajectories=512,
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
