"""Prospective plan, resource inspection and immutable input provenance."""
import platform
import subprocess
import numpy as np
import torch
from common import ROOT,PROJECT,PREV,SOURCE,EXPECTED,sha,write,safe,roots,model_for,G

def main():
  assert not (ROOT/'plan.json').exists()
  assert sha(SOURCE/'runs/R1/best.pt')==EXPECTED
  assert sha(ROOT/'model.py')==sha(SOURCE/'model.py')
  z=np.load(PREV/'roots.npz')
  keys={k:list(z[k].shape) for k in z.files}
  W,F,target=roots()
  assert W.shape==F.shape==(24,24,16) and target.sum()==20
  manifests={p.parent.name:sha(p) for p in PROJECT.glob('*/manifest.sha256') if p.parent.name.split('_')[0].isdigit() and 20<=int(p.parent.name.split('_')[0])<=36}
  write('plan.json',dict(task=37,checkpoint_sha256=EXPECTED,sources={n:sha(PREV/n) for n in ['roots.npz','target.npz','common.py','verification.json','manifest.sha256']},previous_manifests=manifests,
    roots_keys=keys,grid=[24,24,16],theta=0,dtype='float64',device='CPU',threads=2,
    interpolation='(1-alpha)*W+alpha*F0; exact stored endpoints, no clipping/seed/noise',coarse_alphas=np.linspace(0,1,101).tolist(),
    horizon=4096,unresolved_horizon=10000,early_stop='only primary microscopic return for32 consecutive updates',
    criteria=dict(primary=[1e-10,1e-8],loose=[1e-9,1e-7],strict=[1e-11,1e-9],consecutive=32),
    refinement=dict(primary='lowest-alpha adjacent resolved W/F0 coarse pair',width=1e-6,max_midpoints=24,unresolved_subdivision_max=16,other_transitions_max=2,other_width=1e-4),
    selected_pair='narrowest resolved opposite pair with identical initial mask from primary history, else narrowest primary pair; retain primary independently',
    robustness='independent Torch originalfloat64 and independently validated Task35 NumPy from exact saved starts, no early stop; classifications and full scalar/checkpoint comparisons; if sensitive choose nearest wider primary-history pair with successful repeat',
    comparison_tolerances=dict(checkpoint_rms=1e-7,scalar_abs=1e-6,mask_exact=True),
    separation_growth='first t with pair RMS >= max(10*initial_pair_RMS,1e-8)',numerical_plot_floor=1e-13,
    snapshot_rule='0, last frame before first mask divergence, first mask divergence, halfway from divergence to convergence, max convergence; fill gaps by equally spaced actual times to 5..7 unique; same timecolumns',
    common_horizon='max selected return horizons, cap10000; actual trajectories rerun without earlystop',
    shifted_F='all576 translations explicitly at final state; primary criterion for final32 states, preserve row/col shift; only stationary candidates examined',
    other_stationary='final32 outgoing step RMS<=1e-10 AND max<=1e-8; candidate only, no stability claim',
    unresolved_diagnostics='last512 mask changes, exact packed-mask period candidates1..128, step and rootdistance ranges; no forced attractor label',
    resources=dict(output_target_MiB=256,hard_limit_MiB=512,peak_estimate_MiB=200,RAM_estimate_GiB=2,reserve_GiB=5,reserve_inodes=5000,storage=str(ROOT)),
    no_followup='noTask38; no manuscript edits; no training'))
  env=dict(python=platform.python_version(),numpy=np.__version__,torch=torch.__version__,host=platform.node(),resources=safe())
  for label,cmd in [('mounts',['df','-h','/','/data/claus/private']),('inodes',['df','-i','/','/data/claus/private']),('RAM',['free','-h']),('GPU',['nvidia-smi','--query-gpu=index,name,memory.used,memory.total,utilization.gpu','--format=csv'])]:
    env[label]=subprocess.check_output(cmd,text=True)
  write('environment.json',env)
  print('Plan frozen; input shapes inspected; resources checked.',flush=True)

if __name__=='__main__':
  main()
