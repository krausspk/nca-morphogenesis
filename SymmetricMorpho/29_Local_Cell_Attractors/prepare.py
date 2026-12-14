"""Freeze the exact local conditions and numerical conventions before trial."""
import csv
import json
import hashlib
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent
OLD=ROOT.parent/'25_Hidden_Morphogenetic_Fields'
SOURCE=ROOT.parent/'20_Frozen_Robustness_From_Scratch'
CHECKPOINT='09893dfd28749e473fd4219c84f1aa7e984b59f0b797156e8aebda32eb0b26bc'
BASIS='8a89a77e1ab523aacb755dbc43e0233eb1809d2099a6076a0d70478ebe5ffe69'
RAW='b617c1b3cbc055ab02f301711055ecf3a7e5a0883e2f28adb1daca8ef78f16b7'
def sha(p):
  return hashlib.sha256(p.read_bytes()).hexdigest()
def write(name,obj):
  (ROOT/name).write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n',encoding='utf-8')
def tsv(name,rows):
  with (ROOT/name).open('w',newline='',encoding='utf-8') as f:
    w=csv.DictWriter(f,list(rows[0]),delimiter='\t');w.writeheader();w.writerows(rows)
def main():
  assert not (ROOT/'plan.json').exists()
  assert sha(SOURCE/'runs/R1/best.pt')==CHECKPOINT and sha(OLD/'pca_basis.npz')==BASIS and sha(OLD/'raw_full.npz')==RAW
  positions=[('A',0,1,1),('B',-1,1,1),('C',-3,1,1),('D',-4,1,1),('E',-1,4,1),('F',-4,-3,1),
    ('G',0,0,0),('H',0,2,0),('I',2,1,0),('J',-3,0,0),('K',5,5,0),('L',-6,-6,0)]
  rows=[dict(position=i,name=name,u=u,v=v,black_target=bool(black)) for i,(name,u,v,black) in enumerate(positions)]
  raw=np.load(OLD/'raw_full.npz');target=raw['target_mask'];basis=np.load(OLD/'pca_basis.npz');w=basis['readout_w'];P=w/np.linalg.norm(w)
  for row in rows:
    assert bool(target[-row['v']%24,row['u']%24])==row['black_target']
  projected=basis['eigenvectors'][:,1]-(P@basis['eigenvectors'][:,1])*P;pn=float(np.linalg.norm(projected));assert pn>=1e-6
  rng=np.random.default_rng(290029);rr=rng.standard_normal(16);rr-=P@rr*P;assert np.linalg.norm(rr)>=1e-6
  directions={'P':P,'O2':projected/pn,'OR':rr/np.linalg.norm(rr)}
  for name,d in directions.items():
    assert abs(np.linalg.norm(d)-1)<1e-12
    assert abs(d@w-np.linalg.norm(w))<1e-12 if name=='P' else abs(d@w)/np.linalg.norm(w)<1e-6
  np.savez_compressed(ROOT/'directions.npz',**directions,w=w,b=basis['readout_b'])
  conditions=[dict(condition=0,name='control',epsilon=0.,family='control',sign=0)]
  for epsilon in (.10,.40):
    for family in ('P','O2','OR'):
      for sign in (1,-1):
        conditions.append(dict(condition=len(conditions),name=f'{family}_{epsilon:.2f}_{"plus" if sign>0 else "minus"}',epsilon=epsilon,family=family,sign=sign))
  tsv('positions.tsv',rows);tsv('conditions.tsv',conditions)
  write('plan.json',dict(checkpoint_sha256=CHECKPOINT,basis_sha256=BASIS,raw_sha256=RAW,organism_ids=list(range(24,32)),positions=rows,
    doses=[.10,.40],conditions=conditions,directions_sha256=sha(ROOT/'directions.npz'),OR_seed=290029,OR_generator='NumPy PCG64 default_rng standard_normal16, project orthogonal, normalize',
    O2_projection_norm=pn,original_PC2_signed_angle_to_w=float(np.degrees(np.arccos(np.clip(P@basis['eigenvectors'][:,1],-1,1)))),
    tau=list(range(65)),local_contexts=96,controls=96,pulses=1152,total_local_trajectories=1248,
    neighbors='all8 extracted once, frozen; only N/S/E/W used',north='row minus1, north=h.roll(+1,row)',theta=0,
    local_formula='exact original float32 grouping, lap=.25*((east+west)+(north+south))-h;4*tanh((h+.2*delta[:16])/4)',
    full_grid_reference='one ordinary full-grid step on8 existing t48 states for mandatory local rule check; no morphogenesis rollout',
    first_step_abs_tolerance=2e-6,immediate_O_abs_tolerance=1e-5,immediate_P_abs_tolerance=1e-5,impulse_norm_tolerance=2e-6,
    strong_synchronization='R(tau)<.01 for every tau49..64, strict',R_denominator='actual applied float32 impulse norm, not nominal dose',
    nonmonotone='any successive R increase>1e-5, also report maximum and its time; numerical descriptor not biological threshold',
    readout_h_difference='same binary readout at64 AND R64>=.01; also count any nonzero difference separately',
    control_near_stationary='max step norm over tau48..63<1e-5, descriptive numerical criterion; no automatic fixed-point claim',
    Jacobians=dict(times=[0,64],method='exact16x16 input Jacobian via torch.autograd.functional.jacobian',
      no_parameter_gradients=True,spectral_radius=True,largest_singular_value=True,ReLU_kink_flag='minabs hidden preactivation<=1e-6',
      stationary_residual='evaluate F_N(h_control64)-h_control64 once for Jacobian/point diagnostic; not a new trajectory sample'),
    figure_curves=dict(epsilon=.4,families=['P','O2','OR'],signs=[1,-1],all12_positions=True,mean_and_sample_SD_over8=True),
    compute='Research-PC CPU only,2 torch threads',no_training=True,no_PCA_refit=True,no_global_rollout=True,no_adaptive_extension=True,stop_after_report=True))
if __name__=='__main__':
  main()
