"""Paired, independent training with global or target-neighborhood angle loss."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import time

import torch

from evaluate import assess
from model import SteerableNCA, initial
import j_targets
import targets as f_targets
from reference_train import Trainer as ReferenceTrainer, SUPERVISION, write_report


TRAIN_SEEDS = (105720, 105721, 105722)
VALIDATION_SEED = 85730
TEST_SEED = 105740
DOSES = (0., .001, .01, .1, 1.)


def coordinates_for(glyph, device):
  return (f_targets if glyph=="F" else j_targets).offsets(device)


def neighborhood(mask):
  return mask | mask.roll(1,1) | mask.roll(-1,1) | mask.roll(1,2) | mask.roll(-1,2)


def angle_cost(increment, mask=None):
  square = (increment / .2).square()
  return square.mean() if mask is None else (square*mask).sum()/mask.sum()


class Trainer(ReferenceTrainer):
  def __init__(self, model, coordinates, dose, scope, batch, capture):
    self.dose, self.scope = dose, scope
    super().__init__(model, coordinates, batch, "fixed", .001, capture, False)

  def body(self):
    self.optimizer.zero_grad(set_to_none=True)
    h, theta, pos = initial(self.batch, self.coordinates.device, "fixed")
    target = f_targets.targets(pos, self.coordinates, 1)
    mask = neighborhood(target[:,0].bool()) if self.scope=="local" else None
    if self.dose==0 and self.scope=="local":
      raise ValueError("Reuse the identical global zero-dose training")
    snapshots, increments = [], []
    for t in range(1, SUPERVISION[-1]+1):
      h, theta, delta = self.model.step(h, theta, return_increment=True)
      if t in SUPERVISION:
        snapshots.append(self.model.logits(h))
      increments.append(delta.detach() if self.dose==0 else delta)
    morph = f_targets.loss(torch.stack(snapshots,dim=1),target)
    increments = torch.stack(increments,dim=1)
    angular = angle_cost(increments,mask[:,None].expand_as(increments) if mask is not None else None)
    world = angle_cost(increments.detach()) if mask is not None else angular.detach()
    objective = morph if self.dose==0 else morph + self.dose*angular
    self.last_loss = objective.detach()
    self.last_log = torch.stack((morph.detach(),angular.detach(),world,self.last_loss))
    objective.backward()
    self.last_norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(),1.)
    self.optimizer.step()


def audit():
  dev = "cuda"
  coordinates = coordinates_for("F",dev)
  torch.manual_seed(105719)
  model = SteerableNCA().to(dev)
  other = SteerableNCA().to(dev)
  other.load_state_dict(model.state_dict())
  a = ReferenceTrainer(model,coordinates,8,"fixed",.001,True,False)
  b = Trainer(other,coordinates,0.,"global",8,True)
  rng = torch.cuda.get_rng_state()
  values = []
  for _ in range(8):
    a()
    values.append(a.last_loss.clone())
  torch.cuda.set_rng_state(rng)
  for expected in values:
    b()
    torch.testing.assert_close(expected,b.last_loss,atol=0,rtol=0)
  for x,y in zip(model.parameters(),other.parameters()):
    torch.testing.assert_close(x,y,atol=0,rtol=0)
  print("Zero-dose losses and weights bitwise identical to original CUDA training after 8 updates.")
  h,theta,pos = initial(8,dev,"fixed")
  model.update[-1].bias.data[-1] = 1.
  theta.fill_(2*math.pi-.01)
  _,nxt,delta = model.step(h,theta,return_increment=True)
  assert (nxt<theta).all() and (delta>0).all() and (delta<=.2).all()
  for mask in (None,neighborhood(f_targets.targets(pos,coordinates,1)[:,0].bool())):
    value = angle_cost(delta,mask)
    grad, = torch.autograd.grad(value,model.update[-1].bias,retain_graph=True)
    assert 0<float(value)<1 and grad[-1].isfinite() and grad[-1]!=0
  print("Both angular costs cross 2π without a jump and differentiate through the update.")


def run(directory, glyph, dose, scope, replica, updates=6000, device="cuda", capture=True,
        validate_every=200, validation=64):
  directory.mkdir(parents=True,exist_ok=False)
  seed = TRAIN_SEEDS[replica]+(100 if glyph=="J" else 0)
  write_report(directory/"config.json",dict(glyph=glyph,dose=dose,scope=scope,replica=replica,
    train_seed=seed,validation_seed=VALIDATION_SEED,test_seed=TEST_SEED,updates=updates,batch=8,
    validate_every=validate_every,validation=validation,device=device,capture=capture,
    torch=str(torch.__version__),supervision=SUPERVISION,lr=.001,gradient_clip=1.))
  coordinates = coordinates_for(glyph,device)
  torch.manual_seed(seed)
  model = SteerableNCA().to(device)
  fingerprint = hashlib.sha256()
  for value in model.state_dict().values():
    fingerprint.update(value.detach().cpu().numpy().tobytes())
  (directory/"initial.sha256").write_text(fingerprint.hexdigest()+"\n")
  trainer = Trainer(model,coordinates,dose,scope,8,capture)
  begin = time.monotonic()
  best = (-1,-1.)
  with (directory/"validation.jsonl").open("w",encoding="utf-8") as stream:
    for i in range(updates+1):
      if i:
        trainer()
      if i%validate_every and i!=updates:
        continue
      report = assess(model,coordinates,samples=validation,seed=VALIDATION_SEED,steps=48)
      if i:
        morph,angular,world,total = trainer.last_log.tolist()
        grad = float(trainer.last_norm)
        if not all(map(math.isfinite,(morph,angular,world,total,grad))):
          raise FloatingPointError(f"Nonfinite training at update {i}")
        report.update(loss_morph=morph,loss_angle=angular,loss_angle_global=world,loss_total=total,
                      angle_rms_scope=.2*math.sqrt(angular),angle_rms_global=.2*math.sqrt(world),grad_norm=grad)
      report.update(update=i,seconds=round(time.monotonic()-begin,2))
      stream.write(json.dumps(report)+"\n")
      stream.flush()
      exact = report["times"]["48"]["exact_fixed_pose_since_32"]
      key = exact,report["mean_soft_iou_32_48"]
      if key>best:
        best = key
        torch.save(model.state_dict(),directory/"best.pt")
        write_report(directory/"best.json",report)
      print(f"{directory.name} {i}/{updates}: stable={exact}/{validation} IoU={key[1]:.4f} {report['seconds']}s",
            flush=True)
  torch.save(model.state_dict(),directory/"last.pt")
  sha = {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in directory.glob("*.pt")}
  write_report(directory/"hashes.json",sha)
  (directory/"training_complete").touch()


if __name__=="__main__":
  torch.set_num_threads(2)
  p = argparse.ArgumentParser()
  p.add_argument("--audit",action="store_true")
  p.add_argument("--output",type=Path)
  p.add_argument("--glyph",choices=("F","J"),default="F")
  p.add_argument("--scope",choices=("global","local"),default="global")
  p.add_argument("--dose",type=float,default=0.)
  p.add_argument("--replica",type=int,default=0)
  p.add_argument("--updates",type=int,default=6000)
  p.add_argument("--device",default="cuda")
  p.add_argument("--eager",action="store_true")
  a = p.parse_args()
  if a.audit:
    audit()
  else:
    run(a.output,a.glyph,a.dose,a.scope,a.replica,a.updates,a.device,not a.eager)
