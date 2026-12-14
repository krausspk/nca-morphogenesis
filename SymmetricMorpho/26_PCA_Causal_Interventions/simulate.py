"""Paired one-shot pulses. One common t1 state, 18 clones, no adaptation."""
import csv
import json
import time
import traceback
import hashlib
from pathlib import Path
import numpy as np
import torch
from model import SteerableNCA
from protocol import draw,canonical_indices,prescribed
from targets import offsets
from prepare import sha,write,CHECKPOINT,BASIS,ROOT

def main():
    assert not (ROOT/'RUN_STARTED.json').exists(),'No automatic repeat after a partial run'
    start=time.perf_counter();plan=json.loads((ROOT/'plan.json').read_text())
    assert sha(ROOT/'directions.npz')==plan['directions_sha256'] and sha(ROOT/'conditions.tsv')==plan['conditions_sha256']
    old=ROOT.parent/'25_Hidden_Morphogenetic_Fields';source=ROOT.parent/'20_Frozen_Robustness_From_Scratch'
    assert sha(source/'runs/R1/best.pt')==CHECKPOINT and sha(old/'pca_basis.npz')==BASIS
    assert sha(old/'raw_full.npz')==plan['dose_source_raw_sha256']
    selection=json.loads((source/'selection.json').read_text())['runs']['R1'];assert selection['update']==2500 and selection['sha256']==CHECKPOINT
    hashes={name:sha(ROOT/name) for name in ('model.py','protocol.py','targets.py')};assert all(value==sha(source/name) for name,value in hashes.items())
    basis=np.load(old/'pca_basis.npz');vectors=np.load(ROOT/'directions.npz');E=basis['eigenvectors'];w=basis['readout_w'];eps=float(vectors['epsilon']);wnorm=np.linalg.norm(w)
    assert eps==plan['epsilon'] and np.allclose(E.T@E,np.eye(16),atol=1e-12)
    assert np.allclose(w@E,basis['readout_loading'],atol=1e-12)
    assert abs(float(basis['b_eff'])-(float(basis['readout_b'])+w@basis['mu']))<1e-12
    torch.set_num_threads(2);device='cuda'
    model=SteerableNCA('B').to(device);model.load_state_dict(torch.load(source/'runs/R1/best.pt',map_location=device,weights_only=True));model.eval();model.requires_grad_(False)
    before={key:value.cpu().clone() for key,value in model.state_dict().items()}
    assert np.array_equal(w,before['readout.weight'].numpy().reshape(16)) and float(basis['readout_b'])==float(before['readout.bias'][0])
    with (ROOT/'conditions.tsv').open() as f:conditions=list(csv.DictReader(f,delimiter='\t'))
    assert len(conditions)==18
    for row in conditions:
        for key in ('branch','u','v','sign'):row[key]=int(row[key])
    targetidx=offsets('cpu')[0].numpy();targetidx=(targetidx[0]%24)*24+targetidx[1]%24
    target=np.zeros(576,bool);target[targetidx]=True;assert target[552] and not target[0] and target.sum()==20
    # Geometry audit for every seed, same canonical gather as all prior tasks.
    positions=torch.arange(576,device=device);pose=torch.zeros_like(positions)
    index=canonical_indices(positions.cpu().numpy(),pose.cpu().numpy())
    assert bool((prescribed(positions,pose,offsets(device)).flatten(1).gather(1,torch.tensor(index,device=device))==torch.tensor(target,device=device)).all())
    # Existing Task25 states audit the unchanged reconstruction; no new rollout.
    raw25=np.load(old/'raw_full.npz');sample=raw25['h'][24:25,:3].astype('float64');ll25=raw25['logits'][24:25,:3]
    z=(sample-basis['mu'])@E;errh=float(np.max(abs(z@E.T+basis['mu']-sample)))
    errl=float(np.max(abs(float(basis['b_eff'])+(z*basis['readout_loading']).sum(-1)-ll25)))
    assert errh<1e-10 and errl<2e-5
    for name in ('P','O2','O3','OR'):
        assert abs(np.linalg.norm(vectors[name])-1)<1e-12
        assert abs(vectors[name]@w-wnorm)<1e-12 if name=='P' else abs(vectors[name]@w)/wnorm<1e-6
    audit=dict(passed=True,checkpoint_sha256=CHECKPOINT,basis_sha256=BASIS,plan_sha256=sha(ROOT/'plan.json'),source_hashes=hashes,
        basis_h_reconstruction_max_abs=errh,basis_logit_reconstruction_max_abs=errl,w_b_match_checkpoint=True,
        geometry_all576_seed_positions=True,orthogonal_projection_conditions_passed=True,
        epsilon=eps,torch=torch.__version__,cuda_visible_devices=__import__('os').environ.get('CUDA_VISIBLE_DEVICES'))
    write('audit.json',audit);write('RUN_STARTED.json',dict(plan_sha256=sha(ROOT/'plan.json'),organisms=24,branches=18,max_time=48))
    (ROOT/'raw').mkdir(exist_ok=False)
    allhashes=[];rawhashes={};records=[];max_neutral=0.;max_P_error=0.;max_impulse_norm_error=0.;min_post=float('inf');max_post=-float('inf')
    for i in range(24):
        seed=261000+i;gen=torch.Generator(device=device).manual_seed(seed)
        h0,a0,pos,pose=draw(1,device,gen,torch.Generator(device=device).manual_seed(seed+1000000),zero=True)
        assert h0.shape==(1,24,24,16) and not bool(a0.any())
        h0hash=hashlib.sha256(h0.cpu().numpy().tobytes()).hexdigest();allhashes.append(h0hash)
        gather=torch.tensor(canonical_indices(pos.cpu().numpy(),np.array([0]))[0],device=device)
        absolute_sites=[]
        for row in conditions:absolute_sites.append(((int(pos[0])//24-row['v'])%24)*24+(int(pos[0])%24+row['u'])%24)
        logits=np.empty((18,49,24,24),dtype='float32');control_h=np.empty((49,24,24,16),dtype='float32')
        delta_h=np.empty((18,7,24,24,16),dtype='float32');actual_impulses=np.zeros((18,16),dtype='float32');site_before=np.zeros((18,16),dtype='float32');site_after=np.zeros((18,16),dtype='float32')
        with torch.inference_mode():
            initial_ll=model.logits(h0).flatten(1)[:,gather].reshape(24,24).cpu().numpy()
            logits[:,0]=initial_ll;control_h[0]=h0.reshape(576,16)[gather].reshape(24,24,16).cpu().numpy()
            h1,a1=model.step(h0,a0);assert torch.equal(a1,a0)
            h=h1.expand(18,-1,-1,-1).clone();a=a1.expand(18,-1,-1).clone();frozen=a.clone()
            assert torch.equal(h,h[0:1].expand_as(h))
            h1before=h1.reshape(576,16)[gather].reshape(24,24,16).cpu().numpy()
            for row,index in zip(conditions,absolute_sites):
                bid=row['branch'];rr,cc=divmod(index,24);site_before[bid]=h[bid,rr,cc].cpu().numpy()
                if bid>=2:h[bid,rr,cc]+=row['sign']*eps*torch.tensor(vectors[row['family']],device=device,dtype=h.dtype)
                site_after[bid]=h[bid,rr,cc].cpu().numpy();actual_impulses[bid]=site_after[bid]-site_before[bid]
                if bid>=2:
                    max_impulse_norm_error=max(max_impulse_norm_error,abs(float(np.linalg.norm(actual_impulses[bid]))-eps))
                    assert abs(float(np.linalg.norm(actual_impulses[bid]))-eps)<2e-6
                    min_post=min(min_post,float(site_after[bid].min()));max_post=max(max_post,float(site_after[bid].max()))
            difference=h-h1.expand_as(h)
            for row,index in zip(conditions,absolute_sites):
                changed=difference[row['branch']].reshape(576,16).abs().sum(-1)>0
                assert not bool(changed.any()) if row['branch']<2 else int(changed.sum())==1 and bool(changed[index])
            ll=model.logits(h).reshape(18,576)[:,gather]
            for row in conditions:
                bid=row['branch'];index=(-row['v']%24)*24+(row['u']%24)
                immediate=float(ll[bid,index]-ll[0,index])
                if row['family'] in ('O2','O3','OR'):
                    max_neutral=max(max_neutral,abs(immediate));assert abs(immediate)<1e-5
                    assert torch.equal(ll[bid]>0,ll[0]>0)
                if row['family']=='P':
                    error=abs(immediate-row['sign']*eps*wnorm);max_P_error=max(max_P_error,error);assert error<1e-5
            for t in range(1,49):
                if t>1:h,a=model.step(h,a)
                assert torch.equal(a,frozen) and torch.equal(h[0],h[1]) and bool(torch.isfinite(h).all())
                ll=model.logits(h).reshape(18,576)[:,gather]
                assert torch.equal(ll[0],ll[1]) and bool(torch.isfinite(ll).all())
                logits[:,t]=ll.reshape(18,24,24).cpu().numpy()
                control_h[t]=h[0].reshape(576,16)[gather].reshape(24,24,16).cpu().numpy()
                if t in plan['hidden_times']:
                    dh=h-h[0:1];delta_h[:,plan['hidden_times'].index(t)]=dh.reshape(18,576,16)[:,gather].reshape(18,24,24,16).cpu().numpy()
        assert np.array_equal(logits[0],logits[1]) and not delta_h[1].any()
        np.savez_compressed(ROOT/'raw'/f'organism_{i:02d}.npz',logits=logits,control_h=control_h,delta_h=delta_h,
            hidden_times=np.array(plan['hidden_times']),h0=control_h[0],h1_before=h1before,actual_impulses=actual_impulses,
            site_before=site_before,site_after=site_after,seed_position=int(pos[0]),data_seed=seed,h0_sha256=h0hash,
            target_mask=target.reshape(24,24),target_indices=targetidx,times=np.arange(49))
        rawhashes[f'raw/organism_{i:02d}.npz']=sha(ROOT/'raw'/f'organism_{i:02d}.npz')
        records.append(dict(organism=i,data_seed=seed,seed_position=int(pos[0]),h0_sha256=h0hash))
        write('progress.json',dict(completed_organisms=i+1,branch_trajectories=(i+1)*18,max_time=48))
        print('ORGANISM',i,'branches',(i+1)*18,flush=True)
    assert len(set(allhashes))==24 and all(torch.equal(value,model.state_dict()[key].cpu()) for key,value in before.items())
    assert sha(source/'runs/R1/best.pt')==CHECKPOINT and sha(old/'pca_basis.npz')==BASIS
    write('organisms.json',records)
    write('simulation.json',dict(complete=True,organisms=24,branches_per_organism=18,branch_trajectories=432,max_time=48,
        all_pre_pulse_clones_bitwise=True,sham_full_h_and_logit_trajectories_bitwise=True,theta_all_steps_bitwise_frozen=True,
        nca_weights_bitwise_unchanged=True,max_orthogonal_immediate_logit_abs=max_neutral,max_P_immediate_error_abs=max_P_error,
        max_impulse_norm_error=max_impulse_norm_error,post_pulse_site_min=min_post,post_pulse_site_max=max_post,
        raw_sha256=rawhashes,plan_sha256=sha(ROOT/'plan.json'),elapsed_seconds=time.perf_counter()-start))
    print('COMPLETE',time.perf_counter()-start,flush=True)

if __name__=='__main__':
    try:main()
    except Exception as exc:
        write('failure.json',dict(error=repr(exc),traceback=traceback.format_exc()));raise
