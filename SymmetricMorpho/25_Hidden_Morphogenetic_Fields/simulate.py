"""Exactly 32 read-only F-R1 trajectories; complete h/logit grids through48."""
import json
import hashlib
import time
import traceback
from pathlib import Path
import numpy as np
import torch
from model import SteerableNCA
from protocol import draw,canonical_indices,prescribed,rotate_position
from targets import offsets,GLYPH

ROOT=Path(__file__).resolve().parent
SOURCE=ROOT.parent/'20_Frozen_Robustness_From_Scratch'
EXPECTED='09893dfd28749e473fd4219c84f1aa7e984b59f0b797156e8aebda32eb0b26bc'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(name,obj):(ROOT/name).write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n',encoding='utf-8')

def main():
    assert not (ROOT/'RUN_STARTED.json').exists(),'No automatic repeat, including partial runs'
    start=time.perf_counter();plan=json.loads((ROOT/'plan.json').read_text())
    assert sha(SOURCE/'runs/R1/best.pt')==EXPECTED==plan['sha256']
    selected=json.loads((SOURCE/'selection.json').read_text())['runs']['R1']
    assert selected['update']==2500 and selected['sha256']==EXPECTED
    hashes={f:sha(ROOT/f) for f in ('model.py','protocol.py','targets.py')}
    assert all(value==sha(SOURCE/f) for f,value in hashes.items())
    torch.set_num_threads(2);device='cuda'
    model=SteerableNCA('B').to(device);model.load_state_dict(torch.load(SOURCE/'runs/R1/best.pt',map_location=device,weights_only=True));model.eval();model.requires_grad_(False)
    before={k:v.cpu().clone() for k,v in model.state_dict().items()}
    coords=offsets('cpu')[0].numpy();ti=(coords[0]%24)*24+coords[1]%24
    target=np.zeros(576,bool);target[ti]=True
    assert len(ti)==20 and target[552] and not target[0]
    allpos=torch.arange(576,device=device);pose=torch.zeros_like(allpos)
    idx=canonical_indices(allpos.cpu().numpy(),pose.cpu().numpy())
    targetbank=prescribed(allpos,pose,offsets(device))
    assert bool((targetbank.flatten(1).gather(1,torch.tensor(idx,device=device))==torch.tensor(target,device=device)).all())
    for k in range(4):assert torch.equal(targetbank.rot90(k,(-2,-1)),prescribed(rotate_position(allpos,k),(pose+k)%4,offsets(device)))
    write('audit.json',dict(passed=True,checkpoint_sha256=EXPECTED,checkpoint_update=2500,variant='B',source_hashes=hashes,
        geometry_all576_seeds=True,C4_mask_rotations=True,above_seed_target=True,seed_is_background=True,
        target_count=20,plan_sha256=sha(ROOT/'plan.json'),torch=torch.__version__,
        cuda_visible_devices=__import__('os').environ.get('CUDA_VISIBLE_DEVICES')))
    write('RUN_STARTED.json',dict(plan_sha256=sha(ROOT/'plan.json'),max_rollouts=32,max_time=48))
    hfull=np.empty((32,49,24,24,16),dtype='float32');logits=np.empty((32,49,24,24),dtype='float32')
    positions=[];initialhashes=[];records=[]
    for begin in range(0,32,8):
        hs=[];ps=[]
        for i in range(begin,begin+8):
            seed=251000+i;rng=torch.Generator(device=device).manual_seed(seed)
            h,a,p,k=draw(1,device,rng,torch.Generator(device=device).manual_seed(seed+1000000),zero=True)
            assert h.shape==(1,24,24,16) and int(k[0])==0 and not bool(a.any())
            hs.append(h);ps.append(p);positions.append(int(p[0]));initialhashes.append(hashlib.sha256(h.cpu().numpy().tobytes()).hexdigest())
            records.append(dict(organism=i,split='fit' if i<24 else 'test',test_id=i-24 if i>=24 else None,data_seed=seed,seed_position=int(p[0]),phi=0,sigma=0))
        h=torch.cat(hs);p=torch.cat(ps);a=torch.zeros((8,24,24),device=device);a0=a.clone()
        gather=torch.tensor(canonical_indices(p.cpu().numpy(),np.zeros(8,int)),device=device)
        with torch.inference_mode():
            for t in range(49):
                if t:h,a=model.step(h,a)
                assert torch.equal(a,a0) and bool(torch.isfinite(h).all())
                ll=model.logits(h);assert bool(torch.isfinite(ll).all())
                hfull[begin:begin+8,t]=h.reshape(8,576,16).gather(1,gather[...,None].expand(-1,-1,16)).reshape(8,24,24,16).cpu().numpy()
                logits[begin:begin+8,t]=ll.flatten(1).gather(1,gather).reshape(8,24,24).cpu().numpy()
        write('progress.json',dict(completed_rollouts=begin+8,max_time=48))
        print('BATCH',begin,'completed',begin+8,flush=True)
    assert len(set(initialhashes))==32 and all(torch.equal(v,model.state_dict()[k].cpu()) for k,v in before.items())
    assert sha(SOURCE/'runs/R1/best.pt')==EXPECTED
    np.savez_compressed(ROOT/'raw_full.npz',h=hfull,logits=logits,target_indices=ti,target_rowcol=coords,target_mask=target.reshape(24,24),
        readout_w=before['readout.weight'].numpy().reshape(16),readout_b=before['readout.bias'].numpy().reshape(()),
        seed_positions=np.array(positions),data_seeds=np.arange(251000,251032),h0_sha256=np.array(initialhashes),times=np.arange(49))
    write('organisms.json',records)
    write('simulation.json',dict(complete=True,rollouts=32,max_time=48,h_shape=list(hfull.shape),logit_shape=list(logits.shape),
        nca_weights_bitwise_unchanged=True,theta_bitwise_frozen_all_steps=True,unique_h0=32,
        raw_sha256=sha(ROOT/'raw_full.npz'),plan_sha256=sha(ROOT/'plan.json'),elapsed_seconds=time.perf_counter()-start))
    print('COMPLETE',time.perf_counter()-start,flush=True)

if __name__=='__main__':
    try:main()
    except Exception as exc:
        write('failure.json',dict(error=repr(exc),traceback=traceback.format_exc()));raise
