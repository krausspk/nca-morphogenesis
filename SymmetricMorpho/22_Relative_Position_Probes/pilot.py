"""Bounded, organism-split position probes; no NCA optimization."""
import copy
import csv
import hashlib
import json
import time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from model import SteerableNCA, SIZE, TAU, rotate
from protocol import draw, canonical_indices, rotate_position, prescribed
from targets import GLYPH, offsets

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT.parent/'20_Frozen_Robustness_From_Scratch'
TIMES = (16,32,48,128)
SPLITS = {'train':24,'validation':8,'test':16}
EXPECTED = '09893dfd28749e473fd4219c84f1aa7e984b59f0b797156e8aebda32eb0b26bc'

def save(name,obj):
    (ROOT/name).write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n',encoding='utf-8')

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def metrics(pred,y,mask):
    e = (pred-y)[mask]
    truth = y[mask]
    return dict(MAE_u=float(abs(e[:,0]).mean()),MAE_v=float(abs(e[:,1]).mean()),
        mean_distance=float(np.linalg.norm(e,axis=1).mean()),
        R2_u=float(1-(e[:,0]**2).sum()/((truth[:,0]-truth[:,0].mean())**2).sum()),
        R2_v=float(1-(e[:,1]**2).sum()/((truth[:,1]-truth[:,1].mean())**2).sum()))

def ridge(x,y,valx,valy):
    a = torch.cat((x,torch.ones(len(x),1,device=x.device)),1).double()
    b = torch.cat((valx,torch.ones(len(valx),1,device=x.device)),1).double()
    penalty = torch.eye(17,device=x.device,dtype=torch.float64); penalty[-1,-1]=0
    trials=[]; choices=[]
    for alpha in (.01,1.,100.):
        w=torch.linalg.solve(a.T@a+alpha*penalty,a.T@y.double())
        loss=float(((b@w-valy)**2).mean())
        trials.append(dict(alpha=alpha,validation_mse=loss)); choices.append(w)
    k=min(range(3),key=lambda i:trials[i]['validation_mse'])
    return choices[k].float(),dict(chosen_alpha=trials[k]['alpha'],trials=trials)

def mlp(x,y,vx,vy,seed):
    torch.manual_seed(seed)
    net=nn.Sequential(nn.Linear(16,32),nn.ReLU(),nn.Linear(32,32),nn.ReLU(),nn.Linear(32,2)).to(x.device)
    opt=torch.optim.Adam(net.parameters(),lr=.001)
    rng=torch.Generator(device=x.device).manual_seed(seed+1)
    best=float('inf'); patience=0; history=[]; state=None
    for epoch in range(1,101):
        net.train(); order=torch.randperm(len(x),generator=rng,device=x.device)
        for ids in order.split(512):
            opt.zero_grad(); loss=((net(x[ids])-y[ids])**2).mean(); loss.backward(); opt.step()
        net.eval()
        with torch.no_grad():
            train=float(((net(x)-y)**2).mean()); valid=float(((net(vx)-vy)**2).mean())
        assert np.isfinite(train+valid)
        history.append(dict(epoch=epoch,train_mse=train,validation_mse=valid))
        if valid<best-1e-6:
            best=valid; state=copy.deepcopy(net.state_dict()); patience=0; best_epoch=epoch
        else: patience+=1
        if patience>=10: break
    net.load_state_dict(state)
    return net,dict(seed=seed,epochs=epoch,best_epoch=best_epoch,history=history)

def main():
    assert not (ROOT/'results.json').exists(),'Completed pilot: no automatic reruns'
    start=time.perf_counter(); torch.set_num_threads(2)
    device='cuda' if torch.cuda.is_available() else 'cpu'; checkpoint=SOURCE/'runs/R1/best.pt'
    assert sha(checkpoint)==EXPECTED==json.loads((SOURCE/'selection.json').read_text())['runs']['R1']['sha256']
    hashes={p:sha(ROOT/p) for p in ('model.py','protocol.py','targets.py')}
    assert all(hashes[p]==sha(SOURCE/p) for p in hashes)
    assert GLYPH==('11111111','10000000','10000000','11111100','10000000','10000000','10000000','10000000')
    model=SteerableNCA('B').to(device); model.load_state_dict(torch.load(checkpoint,map_location=device,weights_only=True))
    model.eval(); model.requires_grad_(False)
    before={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    # u points right, v points up in zero-pose; protocol uses (row,col)=(-v,u).
    u,v=np.meshgrid(np.arange(-6,7),np.arange(-6,7)); y=np.stack((u.ravel(),v.ravel()),1).astype('float32')
    canonical=((-y[:,1].astype(int))%24)*24+(y[:,0].astype(int)%24)
    pos=torch.arange(576,device=device).repeat_interleave(4); pose=torch.arange(4,device=device).repeat(576)
    idx=canonical_indices(pos.cpu().numpy(),pose.cpu().numpy())[:,canonical]
    rr=idx//24; cc=idx%24
    dr=(rr-pos.cpu().numpy()[:,None]//24+12)%24-12
    dc=(cc-pos.cpu().numpy()[:,None]%24+12)%24-12
    for k in range(4):
        select=pose.cpu().numpy()==k
        r,c=-y[:,1],y[:,0]
        for _ in range(k): r,c=-c,r
        assert np.array_equal(dr[select],np.broadcast_to(r,dr[select].shape))
        assert np.array_equal(dc[select],np.broadcast_to(c,dc[select].shape))
    bank=prescribed(pos,pose,offsets(device))
    aligned=bank.flatten(1).gather(1,torch.tensor(idx,device=device))
    assert bool((aligned==aligned[0]).all()) and int(aligned[0].sum())==20
    for k in range(4):
        rot=prescribed(rotate_position(pos,k),(pose+k)%4,offsets(device))
        assert torch.equal(bank.rot90(k,(-2,-1)),rot)
    audit=dict(passed=True,checkpoint_sha256=EXPECTED,variant='B',source_hashes=hashes,
        all_576_seeds_all_4_poses_verified=True,u='right',v='up',seed_uv=[0,0],
        shape=[24,24,16],minimal_image_interval='[-12,12)',local_window='[-6,6]^2',
        nca_parameters_require_grad=False,hypothesis='Nonlinear probes may decode positions better than linear probes; not presumed true.')
    save('audit.json',audit)
    records=[]; configs={}; cohorts={}; figure_data={}; formations=[]
    for sigma in (0,10):
        cohorts[sigma]={}
        for si,(split,n) in enumerate(SPLITS.items()):
            base=225000+sigma*1000+si*100
            gen=lambda seed:torch.Generator(device=device).manual_seed(seed)
            h,a,p,k=draw(n,device,gen(base),gen(base+1),balanced=True)
            z=torch.randn(a.shape,device=device,generator=gen(base+2)); a=(a+np.deg2rad(sigma)*z).remainder(TAU)
            a0=a.clone(); assert h.shape==(n,24,24,16)
            gather=canonical_indices(p.cpu().numpy(),k.cpu().numpy())[:,canonical]
            localmask=prescribed(p,k,offsets(device)).flatten(1).gather(1,torch.tensor(gather,device=device)).bool().cpu().numpy()
            hs={}; exact={}
            with torch.inference_mode():
                for t in range(1,129):
                    h,a=model.step(h,a); assert torch.equal(a,a0)
                    if t in TIMES:
                        hs[t]=h.reshape(n,576,16).gather(1,torch.tensor(gather,device=device)[...,None].expand(-1,-1,16)).cpu()
                    if t in (48,128):
                        exact[t]=((model.logits(h)>0)==prescribed(p,k,offsets(device)).bool()).flatten(1).all(1).cpu().numpy()
            cohorts[sigma][split]=dict(h=hs,pose=k.cpu().numpy()*90,pos=p.cpu().numpy(),mask=localmask,exact=exact,seed=base)
            np.savez_compressed(ROOT/f'cohort_sigma{sigma}_{split}.npz',**{f'h{t}':hs[t].numpy() for t in TIMES},
                pose=k.cpu().numpy()*90,seed_position=p.cpu().numpy(),local_target_F=localmask,exact48=exact[48],exact128=exact[128],uv=y)
            print('ROLLOUT',sigma,split,n,flush=True)
        train=cohorts[sigma]['train']; val=cohorts[sigma]['validation']; test=cohorts[sigma]['test']
        x=torch.cat([train['h'][t].reshape(-1,16) for t in (32,48,128)]).to(device)
        vx=torch.cat([val['h'][t].reshape(-1,16) for t in (32,48,128)]).to(device)
        ty=torch.tensor(np.tile(y,(24*3,1)),device=device); vy=torch.tensor(np.tile(y,(8*3,1)),device=device)
        mean=x.mean(0); sd=x.std(0,unbiased=False).clamp_min(1e-6); x=(x-mean)/sd; vx=(vx-mean)/sd
        w,rc=ridge(x,ty,vx,vy)
        net,mc=mlp(x,ty,vx,vy,227000+sigma)
        permutation=torch.randperm(len(ty),generator=torch.Generator(device=device).manual_seed(228000+sigma),device=device)
        sw,sc=ridge(x,ty[permutation],vx,vy)
        configs[str(sigma)]=dict(ridge=rc,MLP=mc,shuffle=sc,shuffle_seed=228000+sigma,
            shuffle_description='All pooled training cell-time labels randomly permuted; validation labels remain true.')
        torch.save(dict(mean=mean.cpu(),sd=sd.cpu(),ridge=w.cpu(),shuffle_ridge=sw.cpu(),MLP={k:v.cpu() for k,v in net.state_dict().items()}),ROOT/f'probes_sigma{sigma}.pt')
        predictions={}
        with torch.no_grad():
            for t in TIMES:
                xx=(test['h'][t].to(device)-mean)/sd
                extended=torch.cat((xx,torch.ones(*xx.shape[:-1],1,device=device)),-1)
                pp={'Ridge':(extended@w).cpu().numpy(),'MLP':net(xx).cpu().numpy(),
                    'ShuffleRidge':(extended@sw).cpu().numpy(),'Mean':np.broadcast_to(ty.mean(0).cpu().numpy(),(16,169,2))}
                for name,pred in pp.items():
                    predictions[f'{name}_{t}']=pred
                    for i in range(16):
                        for region,mask in (('all',np.ones(169,bool)),('inside_F',test['mask'][i]),('outside_F',~test['mask'][i])):
                            records.append(dict(sigma=sigma,time=t,probe=name,organism=i,phi=int(test['pose'][i]),region=region,**metrics(pred[i],y,mask)))
                if t in (32,128):
                    # First test organism (phi=0) fixed before any prediction inspection.
                    figure_data[f'{sigma}_{t}']={name:pp[name][0].tolist() for name in ('Ridge','MLP')}
        np.savez_compressed(ROOT/f'predictions_sigma{sigma}.npz',**predictions)
        for t in (48,128):
            for phi in ('all',0,90,180,270):
                select=np.ones(16,bool) if phi=='all' else test['pose']==phi
                formations.append(dict(sigma=sigma,time=t,phi=phi,n=int(select.sum()),exact=int(test['exact'][t][select].sum())))
        print('PROBES',sigma,'MLP epochs',mc['epochs'],'best',mc['best_epoch'],flush=True)
    assert all(torch.equal(before[k],v.cpu()) for k,v in model.state_dict().items()) and sha(checkpoint)==EXPECTED
    keys=('MAE_u','MAE_v','mean_distance','R2_u','R2_v'); aggregate=[]
    for sigma in (0,10):
        for t in TIMES:
            for name in ('Ridge','MLP','ShuffleRidge','Mean'):
                for region in ('all','inside_F','outside_F'):
                    for phi in ('all',0,90,180,270):
                        rows=[r for r in records if r['sigma']==sigma and r['time']==t and r['probe']==name and r['region']==region and (phi=='all' or r['phi']==phi)]
                        entry=dict(sigma=sigma,time=t,probe=name,region=region,phi=phi,n_organisms=len(rows))
                        for key in keys:
                            values=[r[key] for r in rows]; entry[key]=float(np.mean(values)); entry[key+'_sd']=float(np.std(values,ddof=1))
                        aggregate.append(entry)
    for filename,rows in (('metrics.tsv',aggregate),('organism_metrics.tsv',records),('formation.tsv',formations)):
        with (ROOT/filename).open('w',newline='',encoding='utf-8') as f:
            writer=csv.DictWriter(f,list(rows[0]),delimiter='\t'); writer.writeheader(); writer.writerows(rows)
    save('results.json',dict(complete=True,rollouts=96,max_time=128,nca_weights_unchanged=True,angles_frozen_every_step=True,
        configs=configs,metrics=aggregate,formation=formations,figure_organism=0,figure_data=figure_data,
        elapsed_seconds=time.perf_counter()-start,torch=torch.__version__,device=device,
        gpu=torch.cuda.get_device_name() if device=='cuda' else None))
    print('COMPLETE',time.perf_counter()-start,flush=True)

if __name__=='__main__': main()
