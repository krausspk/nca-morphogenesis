"""Exactly 96 short CPU reproductions; abort rather than mix new organisms."""
import json
import time
from pathlib import Path
import numpy as np
import torch
from model import SteerableNCA,TAU
from protocol import draw,canonical_indices,prescribed,rotate_position
from targets import offsets
from probe_reference import EXPECTED,sha

ROOT=Path(__file__).resolve().parent
OLD=ROOT.parent/'22_Relative_Position_Probes'

def main():
    assert not (ROOT/'audit.json').exists(),'Do not repeat short rollouts'
    start=time.perf_counter(); torch.set_num_threads(2)
    source=ROOT.parent/'20_Frozen_Robustness_From_Scratch'
    assert sha(source/'runs/R1/best.pt')==EXPECTED
    assert json.loads((source/'selection.json').read_text())['runs']['R1']['sha256']==EXPECTED
    hashes={name:sha(ROOT/name) for name in ('model.py','protocol.py','targets.py')}
    assert all(value==sha(source/name)==sha(OLD/name) for name,value in hashes.items())
    assert sha(ROOT/'probe_reference.py')==sha(OLD/'pilot.py')
    model=SteerableNCA('B'); model.load_state_dict(torch.load(source/'runs/R1/best.pt',map_location='cpu',weights_only=True))
    model.requires_grad_(False); model.eval()
    before={k:v.clone() for k,v in model.state_dict().items()}
    checks=[]; splitrows=[]; inputhashes={}
    # Audit all seed locations and poses against the unchanged canonical convention.
    allpos=torch.arange(576).repeat_interleave(4); allpose=torch.arange(4).repeat(576)
    y=np.load(OLD/'cohort_sigma0_train.npz')['uv']
    canonical=(-y[:,1].astype(int)%24)*24+(y[:,0].astype(int)%24)
    idx=canonical_indices(allpos.numpy(),allpose.numpy())[:,canonical]
    for k in range(4):
        r,c=-y[:,1],y[:,0]
        for _ in range(k):r,c=-c,r
        select=allpose.numpy()==k
        dr=(idx[select]//24-allpos.numpy()[select,None]//24+12)%24-12
        dc=(idx[select]%24-allpos.numpy()[select,None]%24+12)%24-12
        assert np.array_equal(dr,np.broadcast_to(r,dr.shape)) and np.array_equal(dc,np.broadcast_to(c,dc.shape))
    bank=prescribed(allpos,allpose,offsets('cpu'))
    for k in range(4):
        assert torch.equal(bank.rot90(k,(-2,-1)),prescribed(rotate_position(allpos,k),(allpose+k)%4,offsets('cpu')))
    for sigma in (0,10):
        for si,(split,n) in enumerate((('train',24),('validation',8),('test',16))):
            filename=f'cohort_sigma{sigma}_{split}.npz'; old=np.load(OLD/filename)
            inputhashes[filename]=sha(OLD/filename)
            base=225000+sigma*1000+si*100
            gen=lambda seed:torch.Generator(device='cpu').manual_seed(seed)
            h,a,p,k=draw(n,'cpu',gen(base),gen(base+1),balanced=True)
            z=torch.randn(a.shape,generator=gen(base+2)); a=(a+np.deg2rad(sigma)*z).remainder(TAU); a0=a.clone()
            assert np.array_equal(p.numpy(),old['seed_position']) and np.array_equal(k.numpy()*90,old['pose'])
            assert h.shape==(n,24,24,16)
            gather=canonical_indices(p.numpy(),k.numpy())[:,canonical]
            index=torch.tensor(gather)[...,None].expand(-1,-1,16)
            mask=prescribed(p,k,offsets('cpu')).flatten(1).gather(1,torch.tensor(gather)).bool().numpy()
            assert np.array_equal(mask,old['local_target_F']) and np.all(mask.sum(1)==20)
            assert np.array_equal(y,old['uv']) and np.all(y[84]==0)
            early={}
            with torch.inference_mode():
                for t in range(1,25):
                    h,a=model.step(h,a); assert torch.equal(a,a0)
                    if t in (8,16,24):
                        local=h.reshape(n,576,16).gather(1,index).numpy().copy()
                        if t==16:assert np.array_equal(local,old['h16']),'h16 not bit-identical: STOP'
                        else:early[f'h{t}']=local
            # Persist start fields for an auditable organism identity and frozen theta.
            np.savez_compressed(ROOT/f'early_sigma{sigma}_{split}.npz',**early,
                seed_position=p.numpy(),pose=k.numpy()*90,theta=a0.numpy(),z=z.numpy(),uv=y,local_target_F=mask)
            checks.append(dict(sigma=sigma,split=split,n=n,h16_bitwise=True,position_pose_mask_labels_exact=True))
            for i in range(n):splitrows.append(dict(id=f's{sigma}_{split}_{i}',sigma=sigma,split=split,organism=i,
                phi=int(k[i])*90,seed_position=int(p[i]),data_seed=base,pose_seed=base+1,z_seed=base+2))
            print('EXACT',sigma,split,n,flush=True)
    assert all(torch.equal(value,model.state_dict()[key]) for key,value in before.items())
    assert sha(source/'runs/R1/best.pt')==EXPECTED
    audit=dict(passed=True,checkpoint_sha256=EXPECTED,source_hashes=hashes,source_cohort_hashes=inputhashes,
        short_rollouts=96,max_new_time=24,all_h16_bitwise=True,all_steps_theta_bitwise_frozen=True,
        nca_weights_unchanged=True,all576_seed_positions_all4_poses_verified=True,cohort='exact Task22',
        checks=checks,torch=torch.__version__,device='cpu',threads=2,elapsed_seconds=time.perf_counter()-start,
        plan_sha256=sha(ROOT/'plan.json'),probe_reference_sha256=sha(ROOT/'probe_reference.py'))
    (ROOT/'audit.json').write_text(json.dumps(audit,indent=2)+'\n',encoding='utf-8')
    (ROOT/'splits.json').write_text(json.dumps(splitrows,indent=2)+'\n',encoding='utf-8')
    print('COMPLETE: exact historical cohort, no fallback or extra rollouts.',flush=True)

if __name__=='__main__':main()
