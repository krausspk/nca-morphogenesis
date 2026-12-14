"""Conditional Task-3-style seeded long-horizon extension across all doses."""

import hashlib
import json
from pathlib import Path

import torch
from torch.nn.functional import binary_cross_entropy_with_logits

from core import Rollout
from model import SteerableNCA, initial
from reference_train import Trainer as ReferenceTrainer
from targets import targets
from train import angle_cost, coordinates_for, neighborhood, write_report


PLAN = ((64,400,.0002),(96,500,.0002),(128,900,.00012))
SUPERVISION = (32,40,48,56,64,80,96,112,128)
VALIDATION_SEED = 105743
EXTENSION_SEED_OFFSET = 1000


class Trainer(ReferenceTrainer):
  def __init__(self,model,coords,horizon,lr,dose,scope):
    self.horizon,self.dose,self.scope = horizon,dose,scope
    super().__init__(model,coords,8,"fixed",lr,True,False)

  def body(self):
    self.optimizer.zero_grad(set_to_none=True)
    h,a,pos = initial(self.batch,self.coordinates.device,"fixed")
    target = targets(pos,self.coordinates,1)[:,0]
    weights = 1+3*target
    mask = neighborhood(target.bool()) if self.scope=="local" else None
    snapshots,increments = [],[]
    for t in range(1,self.horizon+1):
      h,a,d = self.model.step(h,a,return_increment=True)
      increments.append(d if self.dose else d.detach())
      if t in SUPERVISION:
        error = binary_cross_entropy_with_logits(self.model.logits(h),target,reduction="none")
        snapshots.append((weights*error).mean((1,2)))
    errors = torch.stack(snapshots,dim=1)
    morph = errors.mean()+.5*errors.amax(dim=1).mean()
    delta = torch.stack(increments,dim=1)
    penalty = angle_cost(delta,mask[:,None].expand_as(delta) if mask is not None else None)
    objective = morph+self.dose*penalty if self.dose else morph
    self.metrics = torch.stack((morph.detach(),penalty.detach(),angle_cost(delta.detach()),objective.detach()))
    objective.backward()
    self.grad = torch.nn.utils.clip_grad_norm_(self.model.parameters(),1.)
    self.optimizer.step()


@torch.inference_mode()
def validation(model,coords):
  rng = torch.Generator(device="cuda").manual_seed(VALIDATION_SEED)
  h,a,pos = initial(64,"cuda","fixed",rng)
  worker = Rollout(model,64,"cuda",True)
  _,scores,_ = worker.record(h,a,targets(pos,coords,1)[:,0].bool(),512)
  exact = scores[32:,:,0]==0
  values = exact.to(torch.int32).cumprod(dim=0)
  counts = {str(t):int(values[t-32].sum()) for t in (48,96,128,256,512)}
  iou = float(scores[...,1].mean())
  key = (counts["48"]>=.9*64,*(counts[str(t)] for t in (512,256,128,96)),iou)
  return key,dict(stable_since_32=counts,mean_soft_iou_all=iou)


def extend(source):
  output = source/"extension"
  if (output/"training_complete").exists():
    return output
  output.mkdir(exist_ok=False)
  cfg = json.loads((source/"config.json").read_text())
  seed = cfg["train_seed"]+EXTENSION_SEED_OFFSET
  write_report(output/"config.json",dict(cfg,extension_plan=PLAN,extension_seed=seed,
                source_checkpoint=source.name,extension_validation_seed=VALIDATION_SEED))
  coords = coordinates_for(cfg["glyph"],"cuda")
  model = SteerableNCA().cuda()
  model.load_state_dict(torch.load(source/"best.pt",weights_only=True))
  torch.manual_seed(seed)
  best = None
  total = 0
  with (output/"validation.jsonl").open("w",encoding="utf-8") as log:
    def record(trainer=None):
      nonlocal best
      key,row = validation(model,coords)
      row["update"] = total
      if trainer is not None:
        values = trainer.metrics.cpu().tolist()+[float(trainer.grad)]
        if not torch.isfinite(torch.tensor(values)).all():
          raise FloatingPointError(f"{source} extension update {total}")
        row.update(zip(("loss_morph","loss_angle","loss_angle_global","loss_total","grad_norm"),values))
      log.write(json.dumps(row)+"\n")
      log.flush()
      if best is None or key>best:
        best = key
        torch.save(model.state_dict(),output/"best.pt")
        write_report(output/"best.json",row)
      print(source.name,"extension",total,key,flush=True)
    record()
    for horizon,budget,lr in PLAN:
      worker = Trainer(model,coords,horizon,lr,cfg["dose"],cfg["scope"])
      for step in range(1,budget+1):
        worker()
        total += 1
        if step%100==0 or step==budget:
          record(worker)
      del worker
      torch.cuda.empty_cache()
  torch.save(model.state_dict(),output/"last.pt")
  write_report(output/"hashes.json",{p.name:hashlib.sha256(p.read_bytes()).hexdigest()
               for p in output.glob("*.pt")})
  (output/"training_complete").touch()
  return output
