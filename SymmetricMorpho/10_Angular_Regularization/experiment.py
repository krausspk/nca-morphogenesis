"""Complete the F pilot, select doses, then run the regional and J studies."""

import json
from pathlib import Path
import time

import numpy as np
import torch

from causal import assay
from extension import extend
from longitudinal import REGIONS, evaluate
from pilot import directory, train_group
from train import DOSES, TRAIN_SEEDS, write_report


RUNS = Path("runs")
REPLICAS = range(len(TRAIN_SEEDS))
CALIBRATION_SEED = 105741


def paths(glyph,scope,dose):
  return [directory(glyph,scope,dose,r) for r in REPLICAS]


def read(path):
  return json.loads(path.read_text(encoding="utf-8"))


def ensure_test(path):
  if not (path/"test.json").exists():
    evaluate(path)
    torch.cuda.empty_cache()
  return read(path/"test.json")


def early_pass(path):
  data = read(path/"best.json")
  return data["times"]["48"]["exact_fixed_pose_since_32"]/data["samples"]>=.9


def robust(data):
  return data["metrics"]["4096"]["continuous"]/data["samples"]>=.95


def angular_score(data):
  return max(data["regions"][region]["angle_rms"] for region in REGIONS[:2])


def dose_info(doses):
  info = {}
  for dose in doses:
    group = paths("F","global",dose)
    data = [ensure_test(path) for path in group]
    ratios = [row["loss_morph"]/max(1e-12,row["loss_angle"]) for path in group
              for row in [json.loads(line) for line in (path/"validation.jsonl").read_text().splitlines()][-5:]]
    region_rms = {region:float(np.median([row["regions"][region]["angle_rms"] for row in data]))
                  for region in REGIONS}
    info[dose] = dict(early_replicas=sum(early_pass(path) for path in group),
                      robust_replicas=sum(robust(row) for row in data),
                      region_rms=region_rms,core_score=float(np.median([angular_score(row) for row in data])),
                      recent_loss_ratio=float(np.median(ratios)))
  return info


def select():
  record = RUNS/"dose_selection.json"
  if record.exists():
    return read(record)["selected"]
  doses = list(DOSES)
  info = dose_info(doses)
  zeros = info[0.]["region_rms"]
  reasons = []
  candidates = doses[1:]
  resolved = [d for d in candidates if info[d]["early_replicas"] and
              any(info[d]["region_rms"][r]<.5*zeros[r] and zeros[r]>=1e-5 for r in REGIONS)]
  if not resolved:
    eligible = [d for d in candidates if info[d]["early_replicas"]>=2]
    failed = [d for d in candidates if info[d]["early_replicas"]<2]
    guess = info[0.]["recent_loss_ratio"]
    if eligible and failed and max(eligible)<min(failed):
      lo,hi = max(eligible),min(failed)
      extra = [lo*(hi/lo)**fraction for fraction in (1/3,2/3)]
    elif all(info[d]["early_replicas"]>=2 for d in candidates):
      extra = [min(100.,max(2.,guess*.1)),min(100.,max(4.,guess))]
    else:
      extra = [max(1e-6,min(.0007,guess*.1)),max(1e-6,min(.0003,guess*.02))]
    extra = sorted({float(f"{d:.6g}") for d in extra}-set(doses))
    reasons.append("No initial dose halved mature RMS in any moving region while retaining at least one model with early formation.")
    for dose in extra:
      train_group("F","global",dose)
    doses += extra
    info.update(dose_info(extra))
  baseline = max(1e-12,info[0.]["core_score"])
  viable = [d for d in doses if d and info[d]["early_replicas"]]
  pool = viable or [d for d in doses if d]
  winner = min(pool,key=lambda d:(-info[d]["robust_replicas"],info[d]["core_score"]/baseline,d))
  rest = [d for d in pool if d!=winner] or [d for d in doses if d not in (0.,winner)]
  contrast = min(rest,key=lambda d:(info[d]["core_score"]/baseline,-info[d]["early_replicas"],d))
  selected = sorted([winner,contrast])
  write_report(record,dict(pilot=info,selected=selected,adaptive_reasons=reasons,
    rule="Select best robust replicate count then minimum mature figure/rim RMS; add minimum core RMS among the other early-viable doses, falling back to all tested doses."))
  return selected


def long_protocol(glyph,groups):
  control = paths(glyph,"global",0.)
  for path in control:
    if not (path/"calibration.json").exists():
      evaluate(path,samples=64,dynamics=0,seed=CALIBRATION_SEED,prefix="calibration")
  need = not any(read(p/"calibration.json")["metrics"]["4096"]["continuous"]>=.9*64 for p in control)
  write_report(RUNS/f"{glyph}_long_protocol.json",dict(extension=need,seed=CALIBRATION_SEED,
    criterion="Extend every dose and replicate if no zero-dose control maintains an exact figure to 4096 on at least 90% of 64 independent calibration starts."))
  if need:
    for path in groups:
      extended = extend(path)
      ensure_test(extended)


def controls(groups):
  evaluated = [(p,read(p/"config.json"),ensure_test(p)) for p in groups]
  assays = []
  for glyph in ("F","J"):
    for scope in ("zero","global","local"):
      options = [(p,data) for p,cfg,data in evaluated if cfg["glyph"]==glyph and robust(data) and
                ((cfg["dose"]==0) if scope=="zero" else (cfg["scope"]==scope and cfg["dose"]>0))]
      if options:
        best = min(options,key=lambda item:(angular_score(item[1]),str(item[0])))[0]
        assays.append(str(best))
        if not (best/"causal.json").exists():
          assay(best)
  write_report(RUNS/"causal_selection.json",dict(runs=assays,
    rule="For each glyph and zero/global/local group, select the robust model with the lowest mature maximum of figure and first-rim RMS."))


def main():
  torch.set_num_threads(2)
  while not (RUNS/"pilot_training_complete").exists():
    if any(RUNS.glob("*/training_failure.txt")):
      raise RuntimeError("Pilot failure documented in run directory")
    time.sleep(45)
  selected = select()
  f_runs = sorted(p for p in RUNS.glob("F_global_*") if (p/"training_complete").exists())
  for dose in selected:
    train_group("F","local",dose)
    f_runs.extend(paths("F","local",dose))
  for path in f_runs:
    ensure_test(path)
  long_protocol("F",f_runs)
  j_runs = []
  for scope,doses in (("global",[0.,*selected]),("local",selected)):
    for dose in doses:
      train_group("J",scope,dose)
      group = paths("J",scope,dose)
      j_runs.extend(group)
      for path in group:
        ensure_test(path)
  long_protocol("J",j_runs)
  final = [p/"extension" if (p/"extension"/"test.json").exists() else p for p in f_runs+j_runs]
  controls(final)
  write_report(RUNS/"manifest.json",dict(base=[str(p) for p in f_runs+j_runs],analysis=[str(p) for p in final]))
  (RUNS/"experiment_complete").touch()


if __name__=="__main__":
  main()
