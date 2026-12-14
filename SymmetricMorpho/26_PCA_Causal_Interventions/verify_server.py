"""Recompute all principal endpoints from stored impulses/readouts/delta-h.
No model.step, rollout, fitting, or adjustment of plan parameters.
"""
import csv
import json
import hashlib
import sys
from pathlib import Path
import numpy as np
import torch
from prepare import ROOT,sha,CHECKPOINT,BASIS,write
from analyze import distances,index

def rows(name):
    with (ROOT/name).open(encoding='utf-8') as f:return list(csv.DictReader(f,delimiter='\t'))

def main():
    plan=json.loads((ROOT/'plan.json').read_text());sim=json.loads((ROOT/'simulation.json').read_text());result=json.loads((ROOT/'results.json').read_text());audit=json.loads((ROOT/'audit.json').read_text())
    source=ROOT.parent/'20_Frozen_Robustness_From_Scratch';old=ROOT.parent/'25_Hidden_Morphogenetic_Fields'
    assert sha(source/'runs/R1/best.pt')==CHECKPOINT and sha(old/'pca_basis.npz')==BASIS
    assert sha(old/'raw_full.npz')==plan['dose_source_raw_sha256']
    assert sha(ROOT/'plan.json')==audit['plan_sha256']==sim['plan_sha256']==result['plan_sha256']
    assert sha(ROOT/'directions.npz')==plan['directions_sha256'] and sha(ROOT/'conditions.tsv')==plan['conditions_sha256']
    for name,value in audit['source_hashes'].items():assert sha(source/name)==sha(ROOT/name)==value
    assert sim['complete'] and sim['organisms']==24 and sim['branches_per_organism']==18 and sim['branch_trajectories']==432 and sim['max_time']==48
    assert sim['all_pre_pulse_clones_bitwise'] and sim['sham_full_h_and_logit_trajectories_bitwise'] and sim['theta_all_steps_bitwise_frozen'] and sim['nca_weights_bitwise_unchanged']
    state=torch.load(source/'runs/R1/best.pt',map_location='cpu',weights_only=True);w=state['readout.weight'].numpy().reshape(16).astype('float64');b=float(state['readout.bias'][0]);wnorm=np.linalg.norm(w)
    vectors=np.load(ROOT/'directions.npz');assert np.array_equal(vectors['w'],w)
    assert float(vectors['epsilon'])==plan['epsilon']==.25*np.median(vectors['dose_reference_norms'])
    for family in ('P','O2','O3','OR'):
        assert abs(np.linalg.norm(vectors[family])-1)<1e-12
        assert abs(vectors[family]@w-wnorm)<1e-12 if family=='P' else abs(vectors[family]@w)/wnorm<1e-6
    cond=rows('conditions.tsv');effect={(int(v['organism']),int(v['branch'])):v for v in rows('organism_effects.tsv')}
    activation={(int(v['organism']),int(v['branch']),int(v['pixel'])):v for v in rows('activation_shifts.tsv')}
    hidden={(int(v['organism']),int(v['branch']),int(v['time']),v['shell']):v for v in rows('hidden_response.tsv')}
    counts={int(v['branch']):v for v in result['counts']};computed={j:dict(first=0,pairs=0,flips=0,later=0,hiddenonly=0,exact48=0) for j in range(18)}
    max_linear_error=0.;activation_checks=0;hidden_checks=0;hashes=[]
    for i in range(24):
        name=f'raw/organism_{i:02d}.npz';assert sha(ROOT/name)==sim['raw_sha256'][name]
        raw=np.load(ROOT/name);ll=raw['logits'].reshape(18,49,576);on=ll>0;dh=raw['delta_h'].astype('float64');ch=raw['control_h'].astype('float64');ti=raw['target_indices'];target=raw['target_mask'].ravel()
        assert ll.shape==(18,49,576) and dh.shape==(18,7,24,24,16) and ch.shape==(49,24,24,16)
        assert np.array_equal(ll[0],ll[1]) and not dh[0].any() and not dh[1].any()
        assert np.array_equal(raw['h1_before'],raw['control_h'][1]) and np.array_equal(raw['h0'],raw['control_h'][0])
        pos=int(raw['seed_position']);absolute_h0=np.roll(raw['h0'],(pos//24,pos%24),axis=(0,1))
        hhash=hashlib.sha256(absolute_h0.tobytes()).hexdigest();assert hhash==str(raw['h0_sha256']);hashes.append(hhash)
        assert int(raw['data_seed'])==261000+i
        lin=ch@w+b;max_linear_error=max(max_linear_error,float(np.max(abs(lin-ll[0].reshape(49,24,24)))))
        for jj,t in enumerate(raw['hidden_times']):
            lin=(ch[int(t)][None]+dh[:,jj])@w+b
            max_linear_error=max(max_linear_error,float(np.max(abs(lin-ll[:,int(t)].reshape(18,24,24)))))
        fo=np.full((18,20),-1,dtype=int)
        for bid in range(18):
            for j,pixel in enumerate(ti):
                observed=np.flatnonzero(on[bid,:,pixel]);fo[bid,j]=int(observed[0]) if len(observed) else -1
        exact=np.all(on==target,axis=-1)
        for c in cond:
            bid=int(c['branch']);uu,vv=int(c['u']),int(c['v']);site=index(uu,vv);family=c['family'];sign=int(c['sign']);e=effect[(i,bid)]
            assert np.allclose(raw['site_after'][bid]-raw['site_before'][bid],raw['actual_impulses'][bid],atol=0,rtol=0)
            before=raw['h1_before'].reshape(576,16)[site]
            assert np.array_equal(before,raw['site_before'][bid])
            if bid>=2:
                assert abs(np.linalg.norm(raw['actual_impulses'][bid])-plan['epsilon'])<2e-6
                assert np.allclose(raw['actual_impulses'][bid],sign*plan['epsilon']*vectors[family],atol=3e-7,rtol=0)
            expected=sign*plan['epsilon']*wnorm if family=='P' else 0.
            immediate=float(ll[bid,1,site]-ll[0,1,site]);assert abs(immediate-expected)<1e-5
            if family in ('O2','O3','OR'):assert np.array_equal(on[bid,1],on[0,1])
            assert abs(float(raw['site_after'][bid].astype('float64')@w+b)-float(ll[bid,1,site]))<2e-5
            changed=fo[bid]!=fo[0];computed[bid]['first']+=int(changed.any());computed[bid]['pairs']+=int(changed.sum())
            assert int(e['changed_target_first_count'])==int(changed.sum())
            for j in range(20):
                a=activation[(i,bid,j+1)];assert int(a['first_on_control'])==fo[0,j] and int(a['first_on_intervention'])==fo[bid,j]
                assert int(a['delta_first_on'])==fo[bid,j]-fo[0,j] if fo[bid,j]>=0 and fo[0,j]>=0 else a['delta_first_on']==''
                activation_checks+=1
            diff=on[bid]!=on[0];computed[bid]['flips']+=int(diff[1,site]);computed[bid]['later']+=int(diff[2:].any())
            computed[bid]['hiddenonly']+=int(dh[bid].any() and not diff.any());computed[bid]['exact48']+=int(exact[bid,-1])
            assert int(e['max_pixel_difference'])==int(diff.sum(1).max()) and int(e['integrated_pixel_difference'])==int(diff.sum())
            assert int(e['pixel_difference48'])==int(diff[-1].sum())
            observed=np.flatnonzero(exact[bid]);assert int(e['first_exact'])==(int(observed[0]) if len(observed) else -1)
            bg=on[bid][:,~target];assert int(e['transient_background_count'])==int((bg.any(0)&~bg[-1]).sum())
            anchor=(0,1) if c['site']=='none' else (uu,vv);dist=distances(*anchor)
            for jj,t in enumerate(raw['hidden_times']):
                n2=np.sum(dh[bid,jj]**2,axis=-1);nonzero=np.any(dh[bid,jj]!=0,axis=-1)
                if bid>=2 and t in (2,3,5):assert not nonzero[dist>int(t)-1].any()
                for shell in (0,1,2,3,'4+'):
                    select=dist>=4 if shell=='4+' else dist==shell;row=hidden[(i,bid,int(t),str(shell))]
                    assert int(row['n_cells'])==int(select.sum())
                    assert np.isclose(float(row['rms_delta_h']),np.sqrt(n2[select].mean()),atol=1e-12)
                    assert int(row['nonzero_cells'])==int(nonzero[select].sum());hidden_checks+=1
    assert len(set(hashes))==24 and max_linear_error<2e-5
    for bid,values in computed.items():
        c=counts[bid]
        assert (values['first'],values['pairs'],values['flips'],values['later'],values['hiddenonly'],values['exact48'])==(c['changed_first_organisms'],c['changed_first_pixel_organism_pairs'],c['immediate_flip_organisms'],c['later_pixel_difference_organisms'],c['hidden_only_organisms'],c['exact48_organisms'])
    verification=dict(passed=True,organisms=24,branches=18,max_time=48,activation_checks=activation_checks,hidden_shell_checks=hidden_checks,
        max_saved_h_linear_readout_error=max_linear_error,sham_saved_logits_and_hidden_snapshots_bitwise=True,
        runtime_sham_all_times_bitwise=sim['sham_full_h_and_logit_trajectories_bitwise'],counts_independently_recomputed=True,
        support_light_cone=True,impulses_and_immediate_effects_verified=True,no_additional_rollouts_or_refits=True,
        checkpoint_sha256=CHECKPOINT,basis_sha256=BASIS,plan_sha256=sha(ROOT/'plan.json'))
    if '--read-only' not in sys.argv:write('verification.json',verification)
    print('PASS: 24 paired organisms,8640 activation entries,15120 hidden shells; source/dose/impulses/immediate effects/control-SHAM and all principal counts verified without rollout.')

if __name__=='__main__':main()
