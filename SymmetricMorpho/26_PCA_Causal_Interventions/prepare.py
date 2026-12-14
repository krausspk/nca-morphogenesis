"""Freeze dose and directions using Task25 only, before any new trajectory."""
import csv
import json
import hashlib
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parent
OLD=ROOT.parent/'25_Hidden_Morphogenetic_Fields'
CHECKPOINT='09893dfd28749e473fd4219c84f1aa7e984b59f0b797156e8aebda32eb0b26bc'
BASIS='8a89a77e1ab523aacb755dbc43e0233eb1809d2099a6076a0d70478ebe5ffe69'
RAW='b617c1b3cbc055ab02f301711055ecf3a7e5a0883e2f28adb1daca8ef78f16b7'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(name,value):(ROOT/name).write_text(json.dumps(value,indent=2,allow_nan=False)+'\n',encoding='utf-8')

def main():
    assert not (ROOT/'plan.json').exists(),'Do not change a frozen plan'
    assert sha(OLD/'pca_basis.npz')==BASIS and sha(OLD/'raw_full.npz')==RAW
    assert sha(ROOT.parent/'20_Frozen_Robustness_From_Scratch/runs/R1/best.pt')==CHECKPOINT
    basis=np.load(OLD/'pca_basis.npz');raw=np.load(OLD/'raw_full.npz')
    E=basis['eigenvectors'];w=basis['readout_w'];b=float(basis['readout_b']);wnorm=float(np.linalg.norm(w));parallel=w/wnorm
    assert np.allclose(E.T@E,np.eye(16),atol=1e-12)
    assert np.allclose(w@E,basis['readout_loading'],atol=1e-12)
    assert abs(float(basis['b_eff'])-(b+w@basis['mu']))<1e-12
    directions={'P':parallel};infos={}
    for name,k in (('O2',1),('O3',2)):
        projected=E[:,k]-np.dot(parallel,E[:,k])*parallel;norm=float(np.linalg.norm(projected));assert norm>=1e-6
        directions[name]=projected/norm
        infos[name]=dict(original_pc=k+1,projection_norm=norm,signed_angle_to_readout_degrees=float(np.degrees(np.arccos(np.clip(parallel@E[:,k],-1,1)))),
            unsigned_axis_angle_degrees=float(np.degrees(np.arccos(abs(np.clip(parallel@E[:,k],-1,1))))))
    rng=np.random.default_rng(260026);random=rng.standard_normal(16);random-=np.dot(random,parallel)*parallel
    assert np.linalg.norm(random)>1e-6;directions['OR']=random/np.linalg.norm(random)
    for name,vector in directions.items():
        assert abs(np.linalg.norm(vector)-1)<1e-12
        assert abs(vector@w-wnorm)<1e-12 if name=='P' else abs(vector@w)/wnorm<1e-6
        infos.setdefault(name,{})
        infos[name].update(norm=float(np.linalg.norm(vector)),dot_w=float(vector@w),relative_dot_w=float(vector@w/wnorm))
    delta=raw['h'][:24,2].reshape(24,576,16).astype('float64')-raw['h'][:24,1].reshape(24,576,16).astype('float64')
    norms=np.linalg.norm(delta[:,[552,0]],axis=-1);epsilon=float(.25*np.median(norms))
    assert epsilon>0 and norms.shape==(24,2)
    np.savez_compressed(ROOT/'directions.npz',**directions,epsilon=epsilon,w=w,b=b,E=E,mu=basis['mu'],dose_reference_norms=norms)
    conditions=[dict(branch=0,name='control',site='none',u=0,v=0,family='none',sign=0),dict(branch=1,name='sham',site='none',u=0,v=0,family='sham',sign=0)]
    for site,u,v in (('A',0,1),('S',0,0)):
        for family in ('P','O2','O3','OR'):
            for sign in (1,-1):conditions.append(dict(branch=len(conditions),name=f'{site}_{family}_{"plus" if sign>0 else "minus"}',site=site,u=u,v=v,family=family,sign=sign))
    with (ROOT/'conditions.tsv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,list(conditions[0]),delimiter='\t');writer.writeheader();writer.writerows(conditions)
    plan=dict(checkpoint_sha256=CHECKPOINT,basis_sha256=BASIS,dose_source_raw_sha256=RAW,organisms=24,seed_formula='261000 + organism ID 0..23, individual CUDA generator',
        phi=0,sigma=0,initial_h_noise_sd=.05,seed_marker=2,marker_channels=[0,1,2,3],
        pulse='after ordinary t=1 update; single cell, once, before1->2',epsilon=epsilon,
        dose_definition='.25 * median of48 normal ||h(2)-h(1)|| norms,24 Task25 fit organisms x A,S',
        dose_summary=dict(min=float(norms.min()),q10=float(np.quantile(norms,.1)),median=float(np.median(norms)),q90=float(np.quantile(norms,.9)),max=float(norms.max()),mean=float(norms.mean()),sd=float(norms.std(ddof=1))),
        direction_info=infos,random_direction_seed=260026,random_generator='NumPy default_rng PCG64, standard_normal16, orthogonalize and normalize',
        directions_sha256=sha(ROOT/'directions.npz'),conditions_sha256=sha(ROOT/'conditions.tsv'),branches=18,max_branch_trajectories=432,max_time=48,
        hidden_times=[2,3,5,8,16,32,48],shell_metric='toroidal Manhattan L1 distance from perturbed site',shells=[0,1,2,3,'4+'],
        original_logit_threshold='>0',orthogonal_logit_abs_tolerance=1e-5,P_logit_abs_tolerance=1e-5,
        first_missing=-1,first_missing_never_imputed=True,paired_unit='organism',signs_separate=True,
        figures='all organism means; no selected best cases',gpu_uuid='GPU-36058b18-22bc-3286-d28a-c517d3d9b4d4',training=False,refit_PCA=False,extra_conditions=False,stop_after_report=True)
    write('plan.json',plan)
    print(json.dumps(dict(epsilon=epsilon,dose_summary=plan['dose_summary'],directions=infos),indent=2))

if __name__=='__main__':main()
