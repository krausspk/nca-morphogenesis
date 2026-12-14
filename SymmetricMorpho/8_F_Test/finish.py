"""Select by F validation alone, then analyze orientation on new starts."""

import argparse
import hashlib
import json
from pathlib import Path

import torch

from angles import diagnose, model_from
from stability import A_PLAN, B_PLAN, AGES, POOL_TIMES, SEED_TIMES, Pool, criterion, phase, write_json
from stability_evaluate import assess
from targets import offsets


def main(formation,output,device):
  torch.set_num_threads(2)
  if not (formation/"completed").is_file():
    raise RuntimeError("The independent F formation run is incomplete")
  base = formation/"control/best.pt"
  model = model_from(base,device)
  coordinates = offsets(device)
  validation = assess(model,coordinates,64,85830,512)
  initial_key = criterion(validation)
  output.mkdir(parents=True,exist_ok=False)
  write_json(output/"config.json",{
    "phase_a":A_PLAN,"phase_b":B_PLAN,"seed_times":SEED_TIMES,"pool_times":POOL_TIMES,
    "pool_ages":AGES,"training_seeds":[85820,85821],"pool_seed":85822,
    "validation_seed":85830,"f_source_sha256":hashlib.sha256(base.read_bytes()).hexdigest(),
    "validation":64,"batch":8,"validate_every":100,"device":device,
    "early_stop": "64/64 validation starts exact in every step 32–512",
  })
  versions = {"formation":validation}
  selected = base
  best = initial_key
  if initial_key is not None and initial_key[0]<0.9*64:
    work = argparse.Namespace(validation=64,validate_every=100,batch=8,capture=False)
    torch.manual_seed(85820)
    a = phase(work,coordinates,model,A_PLAN,output/"phase_a",stop_at_512=True)
    versions["phase_a"] = a
    best = criterion(a)
    if best > initial_key:
      selected = output/"phase_a/best.pt"
    if best[0]<0.9*64:
      torch.manual_seed(85821)
      b = phase(work,coordinates,model,(B_PLAN,),output/"phase_b",Pool(coordinates),stop_at_512=True)
      versions["phase_b"] = b
      if criterion(b)>best:
        selected = output/"phase_b/best.pt"
  write_json(output/"selection.json",{"selected":str(selected),"validation":versions})
  if selected!=base:
    directory = output/"formation_test"
    directory.mkdir()
    diagnose(model_from(base,device),base,directory,device,256,512,128)
  for end,window,name in ((4096,1024,"long_test"),(512,128,"early_test")):
    directory = output/name
    directory.mkdir()
    diagnose(model_from(selected,device),selected,directory,device,256,end,window)
    result = json.loads((directory/"results.json").read_text())
    if result["exact_whole_analysis_window"]>0:
      break
  (output/"completed").touch()


if __name__=="__main__":
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("formation",type=Path)
  parser.add_argument("output",type=Path)
  parser.add_argument("--device",default="cuda")
  options = parser.parse_args()
  main(options.formation,options.output,options.device)
