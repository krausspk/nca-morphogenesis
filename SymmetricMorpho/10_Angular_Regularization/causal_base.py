from pathlib import Path
import torch
from causal import assay
from train import write_report
torch.set_num_threads(2)
paths = [Path("runs/F_global_0.001_r3"), Path("runs/F_local_1_r1")]
for p in paths:
  assay(p)
write_report(Path("runs/causal_base_selection.json"), {
 "runs": [str(p) for p in paths],
 "rule": "Exploratory contrast of two robust base-models, displaying high versus low figure angular RMS."})
