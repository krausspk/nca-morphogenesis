"""Fixed, read-only diagnostic of the original frozen F-R1 model."""
import hashlib
import json
import time
import traceback
from pathlib import Path
import numpy as np
import torch
from model import SteerableNCA,TAU
from protocol import draw,canonical_indices,prescribed,rotate_position
from targets import offsets,GLYPH

ROOT=Path(__file__).resolve().parent
SOURCE=ROOT.parent/'20_Frozen_Robustness_From_Scratch'
EXPECTED='09893dfd28749e473fd4219c84f1aa7e984b59f0b797156e8aebda32eb0b26bc'
NEIGHBORS={'seed':0,'above':23*24,'below':24,'left':23,'right':1}

def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def write(name,obj):(ROOT/name).write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n',encoding='utf-8')

def main():
    assert not (ROOT/'RUN_STARTED.json').exists(),'No automatic reruns, including partial runs'
    plan=json.loads((ROOT/'plan.json').read_text());start=time.perf_counter()
    assert sha(SOURCE/'runs/R1/best.pt')==EXPECTED==plan['sha256']
    selection=json.loads((SOURCE/'selection.json').read_text())['runs']['R1']
    assert selection['sha256']==EXPECTED and selection['update']==2500
    hashes={name:sha(ROOT/name) for name in ('model.py','protocol.py','targets.py')}
    assert all(value==sha(SOURCE/name) for name,value in hashes.items())
    assert GLYPH==('11111111','10000000','10000000','11111100','10000000','10000000','10000000','10000000')
    device='cuda';torch.set_num_threads(2)
    assert torch.cuda.get_device_name()=='NVIDIA GeForce GTX TITAN X'
    model=SteerableNCA('B').to(device);model.load_state_dict(torch.load(SOURCE/'runs/R1/best.pt',map_location=device,weights_only=True))
    model.eval();model.requires_grad_(False)
    before={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    coordinates=offsets('cpu')[0].numpy();targetidx=(coordinates[0]%24)*24+coordinates[1]%24
    assert len(targetidx)==20 and int(np.sum(targetidx==NEIGHBORS['above']))==1
    # The middle bar is row=-1, u=-4..1, including (u=0,v=+1).
    middle=coordinates[:,coordinates[0]==-1]
    assert np.array_equal(middle[1],np.arange(-4,2)) and GLYPH[3][4]=='1'
    assert np.array_equal(coordinates[:,np.flatnonzero(targetidx==NEIGHBORS['above'])[0]],[-1,0])
    target=np.zeros(576,bool);target[targetidx]=True
    watchidx=np.array(list(dict.fromkeys(targetidx.tolist()+list(NEIGHBORS.values()))))
    pos=torch.arange(576,device=device);pose=torch.zeros_like(pos)
    indices=canonical_indices(pos.cpu().numpy(),pose.cpu().numpy())
    relative=prescribed(pos,pose,offsets(device)).flatten(1).gather(1,torch.tensor(indices,device=device)).bool()
    assert bool((relative==torch.from_numpy(target).to(device)).all())
    for k in range(4):
        assert torch.equal(prescribed(pos,pose,offsets(device)).rot90(k,(-2,-1)),prescribed(rotate_position(pos,k),(pose+k)%4,offsets(device)))
    # Every torus seed translates each canonical cell by the same offset.
    rows=np.arange(576)//24;cols=np.arange(576)%24
    assert np.array_equal(indices//24,(rows[None,:]+np.arange(576)[:,None]//24)%24)
    assert np.array_equal(indices%24,(cols[None,:]+np.arange(576)[:,None]%24)%24)
    audit=dict(passed=True,checkpoint_sha256=EXPECTED,checkpoint_update=2500,variant='B',source_hashes=hashes,
        geometry_all576_seeds=True,C4_target_rotations=True,above_seed_uv=[0,1],above_seed_canonical_index=552,
        above_seed_is_middle_bar=True,target_count=20,background_count=556,
        black_threshold='logit>0, including t=0',no_gradients=True,plan_sha256=sha(ROOT/'plan.json'),
        torch=torch.__version__,cuda_visible_devices=__import__('os').environ.get('CUDA_VISIBLE_DEVICES'))
    write('audit.json',audit)
    write('RUN_STARTED.json',dict(plan_sha256=sha(ROOT/'plan.json'),max_rollouts=192,max_time=128))
    organism_rows=[];all_h0_hashes=[];completed=0;noise_sum=0.;noise_sq=0.;noise_count=0
    for cohort in plan['cohorts']:
        sigma,n=cohort['sigma_degrees'],cohort['n']
        packed=np.zeros((n,129,72),dtype='uint8');watchlogits=np.zeros((n,129,len(watchidx)),dtype='float32')
        seed_positions=np.zeros(n,dtype='int64');theta_hashes=[];h0_hashes=[];t0_counts=[]
        for begin in range(0,n,16):
            hs=[];angles=[];positions=[]
            for i in range(begin,min(begin+16,n)):
                data_seed=cohort['data_seed_base']+i;zseed=cohort['z_seed_base']+i
                rng=torch.Generator(device=device).manual_seed(data_seed)
                h,a,p,pose=draw(1,device,rng,torch.Generator(device=device).manual_seed(data_seed+1000000),zero=True)
                assert h.shape==(1,24,24,16) and int(pose[0])==0
                z=torch.randn(a.shape,device=device,generator=torch.Generator(device=device).manual_seed(zseed))
                a=(a+np.deg2rad(sigma)*z).remainder(TAU)
                noise=h.clone();noise[0,int(p[0])//24,int(p[0])%24,:4]-=2
                noise_sum+=float(noise.double().sum());noise_sq+=float(noise.double().square().sum());noise_count+=noise.numel()
                hs.append(h);angles.append(a);positions.append(p)
                seed_positions[i]=int(p[0])
                h0_hashes.append(hashlib.sha256(h.cpu().numpy().tobytes()).hexdigest())
                theta_hashes.append(hashlib.sha256(a.cpu().numpy().tobytes()).hexdigest())
                organism_rows.append(dict(sigma=sigma,organism=i,data_seed=data_seed,z_seed=zseed,seed_position=int(p[0]),phi=0))
            h=torch.cat(hs);a=torch.cat(angles);p=torch.cat(positions);a0=a.clone()
            index=torch.tensor(canonical_indices(p.cpu().numpy(),np.zeros(len(p),dtype=int)),device=device)
            if completed==0:
                with torch.inference_mode():start_logits=model.logits(h)
                assert bool(torch.isfinite(start_logits).all()) and h.shape==(16,24,24,16)
                audit.update(first_batch_h_shape=list(h.shape),t0_readout_checked_before_first_step=True,
                    t0_first_batch_black_counts=(start_logits>0).flatten(1).sum(1).cpu().tolist(),
                    t0_above_seed_logits=start_logits.flatten(1).gather(1,index)[:,NEIGHBORS['above']].cpu().tolist())
                write('audit.json',audit)
            black=[];logits_selected=[]
            with torch.inference_mode():
                for t in range(129):
                    if t:
                        h,a=model.step(h,a)
                    assert torch.equal(a,a0)
                    logit=model.logits(h).flatten(1).gather(1,index)
                    assert bool(torch.isfinite(logit).all())
                    black.append((logit>0).cpu().numpy())
                    logits_selected.append(logit[:,watchidx].cpu().numpy())
            black=np.stack(black,axis=1)
            packed[begin:begin+len(p)]=np.packbits(black,axis=-1,bitorder='little')
            watchlogits[begin:begin+len(p)]=np.stack(logits_selected,axis=1)
            t0_counts.extend(black[:,0].sum(1).tolist())
            completed+=len(p)
            write('progress.json',dict(completed_rollouts=completed,max_time=128,planned_rollouts=192))
            print('BATCH',sigma,begin,'completed',completed,flush=True)
        assert len(set(h0_hashes))==n
        all_h0_hashes.extend(h0_hashes)
        np.savez_compressed(ROOT/f'raw_sigma{sigma}.npz',black_packed=packed,watch_logits=watchlogits,
            watch_indices=watchidx,target_indices=targetidx,target_mask=target,seed_positions=seed_positions,
            h0_sha256=np.array(h0_hashes),theta0_sha256=np.array(theta_hashes),target_rowcol=coordinates,
            data_seeds=np.arange(cohort['data_seed_base'],cohort['data_seed_base']+n),
            z_seeds=np.arange(cohort['z_seed_base'],cohort['z_seed_base']+n),times=np.arange(129))
        print('COHORT',sigma,n,'t0black',min(t0_counts),max(t0_counts),flush=True)
    assert completed==192 and len(set(all_h0_hashes))==192
    assert all(torch.equal(value,model.state_dict()[key].cpu()) for key,value in before.items())
    assert sha(SOURCE/'runs/R1/best.pt')==EXPECTED
    write('organisms.json',organism_rows)
    write('simulation.json',dict(complete=True,rollouts=completed,max_time=128,nca_weights_bitwise_unchanged=True,
        theta_bitwise_frozen_all_steps=True,all_readouts_finite=True,initial_noise_mean=noise_sum/noise_count,
        initial_noise_sd=float(np.sqrt(noise_sq/noise_count-(noise_sum/noise_count)**2)),
        h0_unique_count=len(set(all_h0_hashes)),elapsed_seconds=time.perf_counter()-start,plan_sha256=sha(ROOT/'plan.json')))
    print('COMPLETE',time.perf_counter()-start,flush=True)

if __name__=='__main__':
    try:main()
    except Exception as exc:
        write('failure.json',dict(error=repr(exc),traceback=traceback.format_exc()))
        raise
