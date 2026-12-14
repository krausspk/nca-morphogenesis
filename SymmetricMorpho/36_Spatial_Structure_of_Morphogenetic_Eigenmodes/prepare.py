# -*- coding: utf-8 -*-
"""Freeze selection, diagnostics and bounded minimal demonstrations before tests."""
import numpy as np
from common import ROOT,PREV,TASK34,SOURCE,EXPECTED,sha,write


def main():
  assert not (ROOT/'plan.json').exists()
  assert sha(SOURCE/'runs/R1/best.pt')==EXPECTED and sha(ROOT/'model.py')==sha(SOURCE/'model.py')
  files=['roots.npz','W_fourier.npz','F0_arnoldi32.npz','F0_arnoldi64.npz','F0_arnoldi128.npz','F0_dense.npz','F0_jacobian.npz',
    'W_jacobian.npz','target.npz','F0_relaxation.npz','F0_trials.json','verification.json','manifest.sha256']
  values=np.load(PREV/'F0_arnoldi128.npz')['eigenvalues'];dense=np.load(PREV/'F0_dense.npz')['eigenvalues']
  rhoW=float(abs(np.load(PREV/'W_fourier.npz')['eigenvalues']).max())
  write('plan.json',dict(model_sha256=EXPECTED,Task35_sources={n:sha(PREV/n) for n in files},
    Task34_sources={n:sha(TASK34/n) for n in ['reconstruction64.npz','manifest.sha256']},
    previous_manifests={p.parent.name:sha(p) for p in sorted(PROJECT_MANIFESTS())},
    fixed_state='Task35 F0,W, theta0,24x24x16; C-order channel fastest; u=col,v=-row; same originalG',
    dtype='float64,complex128',primary_threshold=.98,secondary_threshold=rhoW,
    expected_primary_algebraic=int((abs(dense)>=.98).sum()),expected_secondary_algebraic=int((abs(dense)>rhoW).sum()),
    available_secondary_algebraic=int((abs(values)>rhoW).sum()),eigenpair_residual_tolerance=1e-9,
    matching_tolerance=1e-8,real_imaginary_tolerance=1e-10,conjugate_tolerance=1e-8,
    phase='globalcomplexL2=1, firstflatargmax magnitude pivot realpositive; exact ties smallestflatindex',
    near_cluster_threshold=1e-4,subspace='real span of Re/Im, conjugate closure; SVD orthonormal basis, normalized projector cell diagonal/rank; compare Arnoldi64/128 principal angles',
    spatial='fixed20black,39adjacentwhite,517remainingwhite, toroidal Manhattan nearestF; cumulative0,1,2,3,4,6,8; IPR,Neff,energy-weighted distance,d50,d90,d95',
    stationary='Task35 F0-W normalized cellenergy, and Task34 fullyreconstructedfloat64pair0 difference, no fixedpoint/eigenvector conflation',
    overlap='Pearson centeredenergy maps, Bhattacharyya sumsqrt(e1e2), minenergy intersection; descriptive only',
    readout='original w, u=w/L2w; parallel=sum|uT v|², orthogonal remainder, channelenergies, Hermitian16x16 covariance entropy effective rank',
    display_log_floor_energy=1e-12,phase_mask_fraction_of_peak=1e-8,region_alignment='local signedcosine with highestenergy cell forreal modes; squaredHermitian cosines phase-invariant forcomplex; energyweighted withinregions',
    demonstration=dict(units='three slowest distinct real modes/conjugatepairs from primary set',amplitudes=[1e-7,1e-5],horizon=512,
      dominant_reuse='Reuse originalTask35 positive dominant starts/dense0..128; fill missing129..512 by continuation from archived128, validate256/512 againstoriginal, no fresh dominant initialization',
      other_units='single real quadrature afterphasefix, globalcomponentRMS1; new trials onlyremaining two units',
      complex='real2D dual basis via SVD/least squares, reconstruction and invariance checked; do notproject withsimpledotv',
      lower_amplitude_trigger='if1e-7 has anyReLUswitch or first32meanrelativeerror>1e-2 abovefloor, addonly1e-8 tosameunit; no sweep',
      precision_floor='max(1e-13,100*max unperturbed rootdriftRMS)',snapshots=[0,1,4,16,32,64,128,256,512],
      checkpoint_match_tolerance=1e-12,source_start_direction_match_tolerance=1e-9),
    resources=dict(main_CPU_threads=2,peak_storage_estimate_MiB=128,peak_RAM_estimate_GiB=2,maximum_output_MiB=512,data_reserve_GiB=5,inode_reserve=5000,
      server_storage='/data/claus/private/SymmetricMorpho/36_Spatial_Structure_of_Morphogenetic_Eigenmodes',
      layout='entire Task36 serverfolder on data mount, projectdirectory symlink; no bigsystem writes, no dense trajectories or denseeigencalculation'),
    optional_skipped='No retraining, basinexploration, fullbattery or full dense spectrum repeat; no infinite-lattice boundstate claim; stopTask36'))


def PROJECT_MANIFESTS():
  from common import PROJECT
  return [p for p in PROJECT.glob('*/manifest.sha256') if 20<=int(p.parent.name.split('_')[0])<=35]


if __name__=='__main__':
  main()
