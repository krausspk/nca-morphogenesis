# -*- coding: utf-8 -*-
"""Prospective numerical tolerances, spectral budgets and perturbation seeds."""
from common import ROOT,PREV,SOURCE,EXPECTED,sha,write
import numpy as np


def main():
  assert not (ROOT/'plan.json').exists()
  assert sha(SOURCE/'runs/R1/best.pt')==EXPECTED
  for name in ['model.py','targets.py']:
    assert sha(ROOT/name)==sha(SOURCE/name)
  np.savez_compressed(ROOT/'target.npz',target=np.load(PREV/'reference.npz')['target'])
  manifests={p.parent.name:sha(p) for p in sorted(ROOT.parent.glob('*/manifest.sha256')) if 20<=int(p.parent.name.split('_')[0])<=34}
  write('plan.json',dict(checkpoint_sha256=EXPECTED,model='SteerableNCA B update2500, original G, theta fixed0, no forcing',
    shape=[24,24,16],flatten='C-order: ((row*24+col)*16+channel); orientation excluded from9216 dimensions',
    coordinates='seed row0,col0; x=u=col,y=v=-row; five source offsets self,E,W,N,S',
    dtype='all primary parameters, intermediate arrays, roots, derivatives and trajectories float64; complex128 eigenanalysis',
    sources={name:sha(PREV/name) for name in ['reconstruction64.npz','reference.npz','root.json','verification.json','manifest.sha256']},
    previous_manifests=manifests,root_accept_RMS=1e-12,root_accept_infinity=1e-10,
    root_refine='uniform dampedNewton <=30 iterations targetL2<1e-13; F accept original if tolerances met, otherwise max20000 originaliterations then NewtonKrylov if needed; never substitute state',
    root_cluster_infinity_tolerance=1e-10,root_cluster_RMS_tolerance=1e-12,
    kink_ambiguous_absolute=1e-12,FD_steps=[1e-3,1e-5,1e-7,1e-9],derivative_seeds=[350100,350101,350102],
    Fourier='all576 exact24x24 modes kx,ky=2pi*n/24; source factor exp(+i*k dot offset); all16 eigenvalues each',
    Arnoldi_configs=[dict(k=32,ncv=160,seed=350200),dict(k=64,ncv=256,seed=350201),dict(k=128,ncv=400,seed=350202)],
    Arnoldi_tolerance=1e-10,Arnoldi_maxiter=10000,Arnoldi_budget_seconds_per_config=300,
    independent_upper_bound='try weighted infinity bound using |J| and positive Collatz vectors; if fails report no certificate; additionally optional full dense eigenvalues under600s/8GiB/4CPUthreads',
    dense_budget_seconds=600,dense_memory_GiB=8,dense_threads=4,
    nonlinear=dict(random_seeds=list(range(350300,350308)),random_directions=8,amplitudes=[1e-7,1e-5,1e-3],
      extra_directions='both signs real dominantF; if complex use real andimag invariant-subspace vectors. W both signs k0 andslowest nonzeroFouriermode, phase rotates eigenvector largestcomponent real',
      normalize='global component RMS=1 before multiplying amplitude; actual initial L2/RMS/infinity archived',
      dense_times=list(range(129)),checkpoints=[256,512,1024,2048,4096],primary_horizon=4096,
      unresolved_extension=10000,return_RMS=1e-10,return_infinity=1e-8,return_sustained=32,
      sensitivity_RMS=[1e-9,1e-10,1e-11],sensitivity_infinity=[1e-7,1e-8,1e-9],
      linear_window=128,precision_floor='max(1e-13,100*max unperturbed absolute root-drift RMS in observed window); exclude belowfloor for relative agreement',
      ReLU='record root-relative changed activation counts every update for all trajectories, full preactivation at roots',
      no_selection='all24 random andall chosen mode/sign/amplitude trials; no droppedfailed runs; shared unperturbed branch perroot'),
    device='CPU originalTorch2.5.1; main2threads, eigen/dense4threads; persistent tmux',
    stop='Task35 only; no seed, seed removal, interpolation, lesions, training or Task36'))
  write('seeds.json',dict(derivatives=[350100,350101,350102],Arnoldi=[350200,350201,350202],nonlinear=list(range(350300,350308))))


if __name__=='__main__':
  main()
