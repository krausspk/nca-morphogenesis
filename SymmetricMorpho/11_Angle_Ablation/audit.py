"""Phase 0 checks, including optimizer/RNG resume and a 50-update GPU benchmark."""

import copy
from pathlib import Path
import time

import numpy as np
import torch

from model import SteerableNCA, TAU, initial
from reference_model import SteerableNCA as Reference
from targets import offsets, targets, loss
from train import Trainer, draw, weight_hash, write_json, DATA_OFFSET, ANGLE_OFFSET


def run():
  torch.set_num_threads(2)
  dev = "cuda"
  coordinates = offsets(dev)
  torch.manual_seed(115701)
  original = Reference().to(dev)
  state = copy.deepcopy(original.state_dict())
  reports = {}
  inputs = {}
  for variant in ("A","B","C"):
    data = torch.Generator(device=dev).manual_seed(115702)
    angle = torch.Generator(device=dev).manual_seed(115703)
    model = SteerableNCA(variant).to(dev)
    model.load_state_dict(state)
    h,a,pos = draw(8,dev,variant,data,angle)
    inputs[variant] = (h.clone(),pos.clone(),data.get_state().clone())
    initial_angle = a.clone()
    h1,a1 = h,a
    href,aref = h.clone(),a.clone()
    logits,reference_logits = [],[]
    for t in range(48):
      expected_h,expected_a = original.step(href,aref)
      h1,a1 = model.step(h1,a1)
      # At identical incoming states h is identical for every condition.
      equivalent_h,_ = original.step(h,a)
      test_h,_ = model.step(h,a)
      torch.testing.assert_close(equivalent_h,test_h,rtol=0,atol=0)
      if variant=="A":
        torch.testing.assert_close(h1,expected_h,rtol=0,atol=0)
        torch.testing.assert_close(a1,expected_a,rtol=0,atol=0)
      else:
        assert torch.equal(a1,initial_angle)
      if t+1 in (32,36,40,44,48):
        logits.append(model.logits(h1))
        reference_logits.append(original.logits(expected_h))
      href,aref = expected_h,expected_a
    target = targets(pos,coordinates,1)
    value = loss(torch.stack(logits,dim=1),target)
    if variant=="A":
      torch.testing.assert_close(value,loss(torch.stack(reference_logits,dim=1),target),rtol=0,atol=0)
    value.backward()
    final_layer = model.update[-1]
    grad_unused = float(final_layer.weight.grad[-1].abs().max()+final_layer.bias.grad[-1].abs())
    if variant in ("B","C"):
      assert grad_unused==0 and final_layer.weight.grad[:-1].abs().sum()>0
      assert torch.equal(a1,initial_angle)
    if variant=="B":
      assert torch.count_nonzero(a1)==0
    param_count = sum(p.numel() for p in model.parameters())
    reports[variant] = dict(parameters=param_count,functional_parameters=param_count-(65 if variant!="A" else 0),
                           angle_output_gradient=grad_unused,initial_sha256=weight_hash(model))
  for variant in ("B","C"):
    for x,y in zip(inputs["A"],inputs[variant]):
      assert torch.equal(x,y)
  # Many independent initial fields, with a uniform KS discrepancy and angular moment.
  theta = torch.rand(128,24,24,device=dev,generator=angle)*TAU
  sample = np.sort(theta.flatten().cpu().numpy()/TAU)
  count = len(sample)
  discrepancy = max(np.max(np.arange(1,count+1)/count-sample),np.max(sample-np.arange(count)/count))
  resultant = float(torch.complex(theta.cos(),theta.sin()).mean().abs())
  assert discrepancy<.02 and resultant<.02
  reports["C_uniform"] = dict(n=count,ks_discrepancy=float(discrepancy),resultant=resultant)
  # Graph setup must leave weights untouched and match eager Adam over all conditions.
  for variant in ("A","B","C"):
    first = SteerableNCA(variant).to(dev)
    second = SteerableNCA(variant).to(dev)
    first.load_state_dict(state)
    second.load_state_dict(state)
    eager = Trainer(first,capture=False)
    graph = Trainer(second,capture=True)
    assert weight_hash(first)==weight_hash(second)
    data = torch.Generator(device=dev).manual_seed(115704)
    angle = torch.Generator(device=dev).manual_seed(115705)
    for _ in range(4):
      h,a,pos = draw(8,dev,variant,data,angle)
      target = targets(pos,coordinates,1)[:,0]
      eager.step(h,a,target)
      graph.step(h,a,target)
      torch.testing.assert_close(eager.objective,graph.objective,rtol=0,atol=0)
      for x,y in zip(first.parameters(),second.parameters()):
        torch.testing.assert_close(x,y,rtol=0,atol=0)
    # Rebuild graph from a serialized optimizer and restore both separate data streams.
    snapshot = copy.deepcopy(dict(weights=second.state_dict(),optimizer=graph.optimizer.state_dict(),
                                  data=data.get_state(),angle=angle.get_state()))
    h,a,pos = draw(8,dev,variant,data,angle)
    target = targets(pos,coordinates,1)[:,0]
    graph.step(h,a,target)
    third = SteerableNCA(variant).to(dev)
    resumed = Trainer(third,capture=True)
    third.load_state_dict(snapshot["weights"])
    resumed.restore_optimizer(snapshot["optimizer"])
    data.set_state(snapshot["data"])
    angle.set_state(snapshot["angle"])
    hh,aa,pp = draw(8,dev,variant,data,angle)
    assert torch.equal(hh,h) and torch.equal(aa,a) and torch.equal(pp,pos)
    resumed.step(hh,aa,targets(pp,coordinates,1)[:,0])
    assert weight_hash(third)==weight_hash(second)
    reports[variant]["graph_eager_bitwise"] = True
    reports[variant]["resume_bitwise"] = True
    del first,second,third,eager,graph,resumed
    torch.cuda.empty_cache()
  # Phase 0 performance smoke includes exactly 50 effective updates, separately from study.
  model = SteerableNCA("A").to(dev)
  trainer = Trainer(model,capture=True)
  data = torch.Generator(device=dev).manual_seed(115706+DATA_OFFSET)
  angle = torch.Generator(device=dev).manual_seed(115706+ANGLE_OFFSET)
  torch.cuda.reset_peak_memory_stats()
  torch.cuda.synchronize()
  begin = time.perf_counter()
  for _ in range(50):
    h,a,pos = draw(8,dev,"A",data,angle)
    trainer.step(h,a,targets(pos,coordinates,1)[:,0])
  torch.cuda.synchronize()
  seconds = time.perf_counter()-begin
  reports["smoke"] = dict(updates=50,seconds=seconds,seconds_per_update=seconds/50,
    peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
    peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20,
    gpu=torch.cuda.get_device_name(),torch=str(torch.__version__),
    proceed=seconds/50<.2)
  write_json(Path("phase0.json"),reports)
  print(reports,flush=True)


if __name__=="__main__":
  run()
