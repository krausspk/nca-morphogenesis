# -*- coding: utf-8 -*-
"""Aggregate numerical root, complete Fourier, F spectrum and nonlinear evidence."""
import csv
import json
import platform
import numpy as np
import scipy
from scipy import sparse
import matplotlib
from common import ROOT,write


def table(name,rows):
  with (ROOT/name).open('w',encoding='utf-8',newline='') as f:
    out=csv.DictWriter(f,fieldnames=list(rows[0]),delimiter='\t');out.writeheader();out.writerows(rows)


def complex_description(value):
  return dict(real=float(value.real),imag=float(value.imag),modulus=float(abs(value)))


def main():
  roots=dict(np.load(ROOT/'roots.npz'));root_report=json.loads((ROOT/'roots.json').read_text());fourier=dict(np.load(ROOT/'W_fourier.npz'))
  write('analysis_environment.json',dict(python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__,matplotlib=matplotlib.__version__,host=platform.node()))
  wvals=fourier['eigenvalues'];wmax=np.unravel_index(np.argmax(abs(wvals)),wvals.shape)
  mode_rows=[]
  for ny,nx in np.ndindex(24,24):
    signedx=nx if nx<=12 else nx-24;signedy=ny if ny<=12 else ny-24
    for j,value in enumerate(wvals[ny,nx]):
      mode_rows.append(dict(nx=nx,ny=ny,signed_nx=signedx,signed_ny=signedy,eigen_index=j,real=value.real,imag=value.imag,modulus=abs(value)))
  table('W_all_modes.tsv',mode_rows)
  Wrho=float(abs(wvals).max());Wsummary=dict(rho=Wrho,margin=1-Wrho,dominant_mode=dict(nx=int(wmax[1]),ny=int(wmax[0]),eigen_index=int(wmax[2]),
    **complex_description(wvals[wmax])),maximum_nonzero_mode=float(np.max(np.where(np.indices((24,24))[0]+np.indices((24,24))[1]>0,fourier['rho'],-1))),
    all9216_inside=bool((abs(wvals)<1).all()),k0_rho=float(abs(wvals[0,0]).max()),
    eigenvalues_with_abs_ge098=int((abs(wvals)>=.98).sum()),
    directional_max_rho_kx_only=float(fourier['rho'][0,1:].max()),directional_max_rho_ky_only=float(fourier['rho'][1:,0].max()))
  spatial_rho=fourier['rho'].copy();spatial_rho[0,0]=-1;ny,nx=np.unravel_index(np.argmax(spatial_rho),spatial_rho.shape)
  sx=nx if nx<=12 else nx-24;sy=ny if ny<=12 else ny-24
  Wsummary['slowest_nonzero_mode']=dict(nx=int(nx),ny=int(ny),signed_nx=int(sx),signed_ny=int(sy),
    wavelength_lattice_spacings=float(24/np.hypot(sx,sy)),**complex_description(wvals[ny,nx,0]))
  Fsummary={};eigen_rows=[]
  for representative in roots['representative_ids']:
    name=f'F{representative}';J=sparse.load_npz(ROOT/f'{name}_jacobian.npz');configs=[];arrays=[]
    for path in sorted(ROOT.glob(f'{name}_arnoldi*.npz'),key=lambda p:int(p.stem.split('arnoldi')[1])):
      data=dict(np.load(path));meta=json.loads(path.with_suffix('.json').read_text());configs.append(meta);arrays.append(data)
      for j,(value,res) in enumerate(zip(data['eigenvalues'],data['residuals'])):
        eigen_rows.append(dict(root=name,source=path.stem,index=j,real=value.real,imag=value.imag,modulus=abs(value),normalized_residual=res))
    chosen=max(arrays,key=lambda a:len(a['eigenvalues']));nearest=[]
    for j in range(len(arrays)-1):
      a=arrays[j]['eigenvalues'][:32];b=arrays[j+1]['eigenvalues']
      nearest.append(float(np.min(abs(a[:,None]-b[None]),axis=1).max()))
    dense_path=ROOT/f'{name}_dense.npz';dense=None
    if dense_path.exists():
      dvals=np.load(dense_path)['eigenvalues'];rho=float(abs(dvals).max());dense=json.loads((ROOT/f'{name}_dense.json').read_text())
      dense['all9216_inside']=bool((abs(dvals)<1).all());dense['count_abs_ge098']=int((abs(dvals)>=.98).sum())
      dense['nearest_Arnoldi_to_dense']=float(np.min(abs(chosen['eigenvalues'][:,None]-dvals[None,:]),axis=1).max())
    else:
      rho=float(abs(chosen['eigenvalues']).max())
    commutator=J.T@J-J@J.T;non_normal=float(np.sqrt(np.sum(commutator.data**2))/np.sum(J.data**2))
    Fsummary[name]=dict(rho=rho,margin=1-rho,Arnoldi_configs=configs,top32_cluster_nearest_differences=nearest,dense=dense,
      spectrum_status='complete dense numerical spectrum plus multipleArnoldi' if dense else 'iterative partial spectral evidence, not a global upperbound',
      dominant=complex_description(chosen['eigenvalues'][0]),nonnormal_commutator_Frobenius_over_JF_squared=non_normal,
      weighted_infinity=json.loads((ROOT/f'{name}_norm_bound.json').read_text()),
      ReLU=json.loads((ROOT/f'{name}_local.json').read_text())['ReLU'])
  table('F_eigenpairs.tsv',eigen_rows)
  trial_rows=[];group_rows=[];nonlinear={};precision={};time_rows=[]
  names=['W']+[f'F{i}' for i in roots['representative_ids']]
  from common import model_for,weights
  w=weights(model_for());A=w['update.0.weight']
  Q=[A[:,:16]-A[:,16:32],.25*A[:,16:32]+.5*A[:,32:48],.25*A[:,16:32]-.5*A[:,32:48],
    .25*A[:,16:32]+.5*A[:,48:64],.25*A[:,16:32]-.5*A[:,48:64]]
  pre_lipschitz=sum(abs(q).sum(1) for q in Q)
  region_radii={}
  for name in names:
    pre=np.load(ROOT/f'{name}_blocks.npz')['preactivation']
    region_radii[name]=float((abs(pre)/pre_lipschitz[None,None,:]).min())
  for name in names:
    data=dict(np.load(ROOT/f'{name}_relaxation.npz'));records=json.loads((ROOT/f'{name}_trials.json').read_text());control=records['control_index']
    floor=max(1e-13,100*float(np.nanmax(data['RMS'][:,control])))
    precision[name]=dict(precision_floor_component_RMS=floor,unperturbed_max_RMS=float(np.nanmax(data['RMS'][:,control])),
      unperturbed_max_infinity=float(np.nanmax(data['infinity'][:,control])))
    root_rows=[]
    for i,rec in enumerate(records['trials']):
      if i==control:
        continue
      horizon=int(data['horizon'][i]);valid=slice(0,horizon+1);tail=slice(horizon-31,horizon+1)
      good=bool(((data['RMS'][tail,i]<=1e-10)&(data['infinity'][tail,i]<=1e-8)).all())
      alternatives=[]
      for rms,inf in [(1e-9,1e-7),(1e-10,1e-8),(1e-11,1e-9)]:
        alternatives.append(bool(((data['RMS'][tail,i]<=rms)&(data['infinity'][tail,i]<=inf)).all()))
      resolvable=(np.arange(129)>0)&(data['linear_RMS'][:129,i]>floor)
      early=resolvable&(np.arange(129)<=32)
      ratio=data['RMS'][valid,i]/records['actual_initial_norms'][i]['RMS']
      row=dict(root=name,trial=i,name=rec['name'],kind=rec['kind'],amplitude=rec['amplitude'],horizon=horizon,
        actual_initial_RMS=records['actual_initial_norms'][i]['RMS'],first_sustained_return=int(data['first_return'][i]) if data['first_return'][i]>=0 else None,
        returned_at_end=good,return_looser=alternatives[0],return_stricter=alternatives[2],
        final_RMS=float(data['RMS'][horizon,i]),final_infinity=float(data['infinity'][horizon,i]),
        final_max_cell_L2=float(data['max_cell_L2'][horizon,i]),final_step_RMS=float(data['step_RMS'][horizon,i]),
        max_mask_error=int(data['mask_errors'][valid,i].max()),min_readout_margin=float(data['margin'][valid,i].min()),
        amplification_max_RMS_ratio=float(ratio.max()),peak_update=int(np.argmax(ratio)),
        ever_changed_ReLUs=int(data['ever_changed_counts'][i]),max_changed_ReLUs=int(data['changed_activations'][valid,i].max()),
        resolvable_linear_times=int(resolvable.sum()),early32_relative_error_mean=float(data['linear_relative_error'][:129,i][early].mean()) if early.any() else None,
        early32_paired_relative_error_mean=float(data['linear_paired_relative_error'][:129,i][early].mean()) if early.any() else None,
        eigenvalue_real=rec.get('eigenvalue_real'),eigenvalue_imag=rec.get('eigenvalue_imag'))
      trial_rows.append(row);root_rows.append(row)
      for t in list(range(129))+[256,512,1024,2048,4096,10000]:
        if t>horizon:
          continue
        time_rows.append(dict(root=name,trial=i,name=rec['name'],amplitude=rec['amplitude'],t=t,RMS=data['RMS'][t,i],
          infinity=data['infinity'][t,i],max_cell_L2=data['max_cell_L2'][t,i],paired_RMS=data['paired_RMS'][t,i],step_RMS=data['step_RMS'][t,i],
          mask_error=data['mask_errors'][t,i],margin=data['margin'][t,i],changed_ReLUs=data['changed_activations'][t,i]))
    nonlinear[name]=dict(trials=len(root_rows),returned=sum(r['returned_at_end'] for r in root_rows),returned_looser=sum(r['return_looser'] for r in root_rows),
      returned_stricter=sum(r['return_stricter'] for r in root_rows),horizons=sorted(set(r['horizon'] for r in root_rows)),
      max_final_RMS=max(r['final_RMS'] for r in root_rows),max_final_infinity=max(r['final_infinity'] for r in root_rows),
      max_amplification=max(r['amplification_max_RMS_ratio'] for r in root_rows),
      max_mask_error=max(r['max_mask_error'] for r in root_rows),trials_crossing_ReLU=sum(r['ever_changed_ReLUs']>0 for r in root_rows))
    for amplitude in [1e-7,1e-5,1e-3]:
      rows=[r for r in root_rows if r['kind']=='random' and r['amplitude']==amplitude]
      group_rows.append(dict(root=name,amplitude=amplitude,n_random=8,returned=sum(r['returned_at_end'] for r in rows),
        median_early32_relative_error=float(np.median([r['early32_relative_error_mean'] for r in rows])),
        median_early32_paired_relative_error=float(np.median([r['early32_paired_relative_error_mean'] for r in rows])),
        trials_crossing_ReLU=sum(r['ever_changed_ReLUs']>0 for r in rows),max_amplification=max(r['amplification_max_RMS_ratio'] for r in rows)))
  table('nonlinear_per_trial.tsv',trial_rows);table('nonlinear_sampled_times.tsv',time_rows);table('small_signal_amplitude_comparison.tsv',group_rows)
  write('summary.json',dict(completed=True,roots=root_report,W=Wsummary,F=Fsummary,nonlinear=nonlinear,precision=precision,
    F_pairwise_max_L2=float(roots['pair_L2'].max()),F_pairwise_max_RMS=float(roots['pair_RMS'].max()),
    F_pairwise_max_infinity=float(roots['pair_infinity'].max()),F_pairwise_max_cell_L2=float(roots['pair_max_cell_L2'].max()),
    root_representative_ids=list(map(int,roots['representative_ids'])),small_signal_groups=group_rows,
    activation_region_safe_infinity_radius=region_radii,
    epistemic_status='numerical evidence, not interval-certified existence/stability proof or global attraction'))
  print(json.dumps(dict(W=Wsummary,F=Fsummary,nonlinear=nonlinear,precision=precision),indent=2))


if __name__=='__main__':
  main()
