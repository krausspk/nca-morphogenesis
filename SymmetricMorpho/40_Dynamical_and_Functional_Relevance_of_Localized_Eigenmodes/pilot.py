"""Runtime-only pilot and frozen budget-based StageB screen selection."""
import time,subprocess,platform
import numpy as np
import torch
from common import *
def main():
  assert not (ROOT/'pilot.json').exists();safe();W,F,target=arrays();gpu=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True);lines=[list(map(int,line.split(','))) for line in gpu.strip().splitlines()];physical1=next(x for x in lines if x[0]==1);device='cuda:0' if torch.cuda.is_available() and physical1[1]<256 and physical1[2]<5 else 'cpu';m=model_for(device);result=[]
  with torch.inference_mode():
    for batch in ([16,32,64,128] if device.startswith('cuda') else [16,32]):
      h=torch.from_numpy(np.repeat(F[None],batch,axis=0)).to(device);theta=h.new_zeros(batch,24,24)
      for _ in range(8):h,_=m.step(h,theta)
      if device.startswith('cuda'):torch.cuda.synchronize()
      t=time.perf_counter()
      for _ in range(64):h,_=m.step(h,theta)
      if device.startswith('cuda'):torch.cuda.synchronize()
      elapsed=time.perf_counter()-t;result.append(dict(batch=batch,seconds=elapsed,seconds_per_trial_step=elapsed/(64*batch)))
  best=min(result,key=lambda r:r['seconds_per_trial_step']);choices=[];selected=None
  for choice in PLAN['B']['selection_by_runtime_only']['priority']:
    n=576*len(choice['amplitudes'])*choice['directions'];estimated=1.5*n*1024*best['seconds_per_trial_step'];row=dict(**choice,trials=n,estimated_seconds=estimated);choices.append(row)
    if selected is None and estimated<=1500:selected=row
  rng=np.random.default_rng(PLAN['B']['direction_seed']);directions=rng.normal(size=(8,16));directions/=np.linalg.norm(directions,axis=1)[:,None];save('directions.npz',unit_L2=directions,unit_component_RMS=directions*4)
  report=dict(device=device,CUDA_VISIBLE_DEVICES=os.environ.get('CUDA_VISIBLE_DEVICES'),physical_gpu1=physical1,gpu_inventory=gpu,benchmarks=result,best=best,choices=choices,selected=selected,resources=safe(),versions=dict(torch=torch.__version__,numpy=np.__version__,host=platform.node()),selection_rule='runtime only; no perturbation outcomes read');write('pilot.json',report);print(json.dumps(report,indent=2))
if __name__=='__main__':main()
