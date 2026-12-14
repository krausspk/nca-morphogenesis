from pathlib import Path
import torch
from dynamics import analyze
torch.set_num_threads(2)
analyze(Path("runs/F_r1"),256,512)
torch.cuda.empty_cache()
analyze(Path("runs/F_r2"),256,512)
torch.cuda.empty_cache()
analyze(Path("runs/F_r2"),1024,4096)
