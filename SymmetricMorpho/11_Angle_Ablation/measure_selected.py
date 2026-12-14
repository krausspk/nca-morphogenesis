from pathlib import Path
import torch
from assess import refresh_metrics
from dynamics import analyze
torch.set_num_threads(2)
refresh_metrics()
for run in sorted(Path("runs").glob("F_*_r*")):
  analyze(run)
  torch.cuda.empty_cache()
analyze(Path("runs/F_B_r1"),1024,4096)
