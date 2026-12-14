"""Task40 immutable sources, original dynamics, low-rank actions and safe outputs."""
from pathlib import Path
import os,json,hashlib,time,shutil
import numpy as np
import torch
from model import SteerableNCA
ROOT=Path(__file__).resolve().parent
PROJECT=ROOT.parent if (ROOT.parent/'20_Frozen_Robustness_From_Scratch').exists() else Path('/home/claus/projects/SymmetricMorpho')
T35=PROJECT/'35_Fixed_Point_Verification_and_Spectral_Stability';T36=PROJECT/'36_Spatial_Structure_of_Morphogenetic_Eigenmodes';T34=PROJECT/'34_Localized_Excitations_and_Background_Competence'
PLAN=json.loads((ROOT/'plan.json').read_text());torch.set_num_threads(2)
def sha(p):
  h=hashlib.sha256()
  with Path(p).open('rb') as f:
    for b in iter(lambda:f.read(2**20),b''):h.update(b)
  return h.hexdigest()
def write(name,data):
  path=ROOT/name;path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n');os.replace(tmp,path)
def save(name,**arrays):
  path=ROOT/name;path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_name(path.stem+'.tmp.npz');np.savez_compressed(tmp,**arrays);os.replace(tmp,path)
def safe():
  free=shutil.disk_usage(ROOT).free;assert free>PLAN['resources']['reserve_GiB']*2**30
  return dict(free_bytes=free,path=str(ROOT),inodes_free=os.statvfs(ROOT).f_favail if hasattr(os,'statvfs') else None)
def model_for(device='cpu'):
  m=SteerableNCA('B').double();m.load_state_dict(torch.load(PROJECT/'20_Frozen_Robustness_From_Scratch/runs/R1/best.pt',map_location='cpu',weights_only=True));return m.to(device).eval().requires_grad_(False)
def G(m,h):return m.step(h,h.new_zeros(h.shape[:-1]))[0]
def numpy_pre(h,m):
  w=m.state_dict();e,v=np.roll(h,-1,axis=-2),np.roll(h,1,axis=-2);n,s=np.roll(h,1,axis=-3),np.roll(h,-1,axis=-3);p=np.concatenate((h,.25*((e+v)+(n+s))-h,.5*(e-v),.5*(n-s)),axis=-1)
  return p@w['update.0.weight'].cpu().numpy().T+w['update.0.bias'].cpu().numpy()
def arrays():
  r=np.load(T35/'roots.npz');m=np.load(T36/'modes.npz');return r['W'],r['F'][0],m['target'].astype(bool)
def progress(stage,status,**kwargs):write(stage+'_status.json',dict(stage=stage,status=status,time_unix=time.time(),**kwargs))
