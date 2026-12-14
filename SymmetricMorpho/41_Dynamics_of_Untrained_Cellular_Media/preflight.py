"""Read-only inspection of the original sources and private compute resources."""
from pathlib import Path
import json
import shutil
import subprocess
import torch
import numpy as np
ROOT=Path('/home/claus/projects/SymmetricMorpho')
SOURCE=ROOT/'20_Frozen_Robustness_From_Scratch'
print('torch',torch.__version__,'numpy',np.__version__,'CUDA',torch.cuda.is_available(),'tmux',shutil.which('tmux'),flush=True)
for name in ['init.pt','state_0.pt','best.pt']:
  a=torch.load(SOURCE/'runs/R1'/name,map_location='cpu',weights_only=False)
  print(name,type(a),list(a)[:12],flush=True)
print('private_disk',shutil.disk_usage('/data/claus/private'),flush=True)
subprocess.run(['nvidia-smi','--query-gpu=index,uuid,name,memory.used,utilization.gpu','--format=csv,noheader'],check=True)
