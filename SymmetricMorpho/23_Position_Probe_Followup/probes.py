"""Time-specific and background-only probes. No NCA rollout in this module."""
import csv
import json
import time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from probe_reference import ridge,mlp,metrics,sha,EXPECTED

ROOT=Path(__file__).resolve().parent
OLD=ROOT.parent/'22_Relative_Position_Probes'
TIMES=(8,16,24,32,48,128)

def tsv(name,rows):
    with (ROOT/name).open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,list(rows[0]),delimiter='\t');w.writeheader();w.writerows(rows)

def load(sigma,split):
    old=np.load(OLD/f'cohort_sigma{sigma}_{split}.npz');early=np.load(ROOT/f'early_sigma{sigma}_{split}.npz')
    result={k:old[k] for k in old.files}
    assert np.array_equal(old['seed_position'],early['seed_position']) and np.array_equal(old['pose'],early['pose'])
    result.update(h8=early['h8'],h24=early['h24'])
    return result

def predict(kind,probe,mean,sd,h):
    x=(torch.from_numpy(h)-mean)/sd
    with torch.no_grad():
        if kind=='Ridge':out=torch.cat((x,torch.ones(*x.shape[:-1],1)),-1)@probe
        else:out=probe(x)
    return out.numpy()

def main():
    assert not (ROOT/'results.json').exists(),'No repeat fitting'
    start=time.perf_counter();torch.set_num_threads(2)
    audit=json.loads((ROOT/'audit.json').read_text())
    assert audit['passed'] and audit['all_h16_bitwise'] and audit['plan_sha256']==sha(ROOT/'plan.json')
    assert sha(ROOT.parent/'20_Frozen_Robustness_From_Scratch/runs/R1/best.pt')==EXPECTED
    for name,value in audit['source_cohort_hashes'].items():assert sha(OLD/name)==value
    assert sha(ROOT/'probe_reference.py')==audit['probe_reference_sha256']==sha(OLD/'pilot.py')
    allrows=[];cross=[];configs={};maps={};predictions={};formations=[]
    radii=[]
    for sigma in (0,10):
        cohorts={s:load(sigma,s) for s in ('train','validation','test')}
        train,val,test=[cohorts[s] for s in ('train','validation','test')]
        y=train['uv']; ty=torch.from_numpy(np.tile(y,(24,1)));vy=torch.from_numpy(np.tile(y,(8,1)))
        assert np.all(y==test['uv']) and np.all(y.mean(0)==0)
        trained={}
        def record(pname,t,pred,group):
            for i in range(16):
                for region,mask in (('all',np.ones(169,bool)),('inside_F',test['local_target_F'][i]),('outside_F',~test['local_target_F'][i])):
                    allrows.append(dict(analysis=group,sigma=sigma,time=t,probe=pname,organism=i,phi=int(test['pose'][i]),region=region,
                        n_cells=int(mask.sum()),**metrics(pred[i],y,mask)))
                if t in (32,128):
                    norm=np.max(abs(y),axis=1)
                    for name,lo,hi in (('0-2',0,2),('3-4',3,4),('5-6',5,6)):
                        mask=(~test['local_target_F'][i])&(norm>=lo)&(norm<=hi)
                        radii.append(dict(analysis=group,sigma=sigma,time=t,probe=pname,organism=i,phi=int(test['pose'][i]),radius=name,
                            n_cells=int(mask.sum()),**metrics(pred[i],y,mask)))
        for t in TIMES:
            x=torch.from_numpy(train[f'h{t}'].reshape(-1,16));vx=torch.from_numpy(val[f'h{t}'].reshape(-1,16))
            mean=x.mean(0);sd=x.std(0,unbiased=False).clamp_min(1e-6);x=(x-mean)/sd;vx=(vx-mean)/sd
            w,rc=ridge(x,ty,vx,vy)
            seed=231000+100*sigma+t;net,mc=mlp(x,ty,vx,vy,seed)
            name=f's{sigma}_t{t}'
            configs[name]=dict(ridge=rc,MLP=mc,train_cells=len(x),validation_cells=len(vx),standardization='own time train only')
            torch.save(dict(mean=mean,sd=sd,Ridge=w,MLP=net.state_dict()),ROOT/f'probe_{name}.pt')
            trained[t]=(net,mean,sd)
            for pname,probe in (('Ridge',w),('MLP',net),('Mean',None)):
                pred=np.zeros((16,169,2),dtype='float32') if pname=='Mean' else predict(pname,probe,mean,sd,test[f'h{t}'])
                record(pname,t,pred,'time')
                predictions[f'{name}_{pname}']=pred
                error=np.linalg.norm(pred-y,axis=-1)
                maps[f'{name}_{pname}_mean_error']=error.mean(0).reshape(13,13)
                maps[f'{name}_{pname}_sd_error']=error.std(0,ddof=1).reshape(13,13)
                if pname=='MLP':
                    maps[f'{name}_representative_pred']=pred[0].reshape(13,13,2)
                    maps[f'{name}_representative_error']=error[0].reshape(13,13)
            print('TIME',sigma,t,'epochs',mc['epochs'],'best',mc['best_epoch'],flush=True)
        for t in (32,128):
            mask=train['local_target_F'];vmask=val['local_target_F']
            x=torch.from_numpy(train[f'h{t}'][~mask]);vx=torch.from_numpy(val[f'h{t}'][~vmask])
            yy=torch.from_numpy(np.tile(y,(24,1,1))[~mask]);vyy=torch.from_numpy(np.tile(y,(8,1,1))[~vmask])
            assert len(x)==24*149 and len(vx)==8*149
            mean=x.mean(0);sd=x.std(0,unbiased=False).clamp_min(1e-6)
            seed=234000+100*sigma+t;net,mc=mlp((x-mean)/sd,yy,(vx-mean)/sd,vyy,seed)
            name=f's{sigma}_t{t}_background'
            configs[name]=dict(MLP=mc,train_cells=len(x),validation_cells=len(vx),standardization='background train only')
            torch.save(dict(mean=mean,sd=sd,MLP=net.state_dict()),ROOT/f'probe_{name}.pt')
            pred=predict('MLP',net,mean,sd,test[f'h{t}']);predictions[name]=pred
            record('MLP_background',t,pred,'background')
            for pname in ('MLP','Mean'):
                record(pname,t,predictions[f's{sigma}_t{t}_{pname}'],'background')
            error=np.linalg.norm(pred-y,axis=-1)
            maps[name+'_mean_error']=error.mean(0).reshape(13,13)
            print('BACKGROUND',sigma,t,'epochs',mc['epochs'],'best',mc['best_epoch'],flush=True)
        # Cross-time inference only; no extra training or selection.
        for source_t,(net,mean,sd) in trained.items():
            for target_t in TIMES:
                pred=predict('MLP',net,mean,sd,test[f'h{target_t}'])
                for i in range(16):cross.append(dict(sigma=sigma,train_time=source_t,test_time=target_t,organism=i,phi=int(test['pose'][i]),
                    **metrics(pred[i],y,np.ones(169,bool))))
        for t in (48,128):
            for phi in ('all',0,90,180,270):
                mask=np.ones(16,bool) if phi=='all' else test['pose']==phi
                formations.append(dict(sigma=sigma,time=t,phi=phi,n=int(mask.sum()),exact=int(test[f'exact{t}'][mask].sum())))
        maps[f's{sigma}_true_uv']=y.reshape(13,13,2)
        maps[f's{sigma}_F_mask']=test['local_target_F'][0].reshape(13,13)
    aggregates=[]
    for analysis in ('time','background'):
        subset=[row for row in allrows if row['analysis']==analysis]
        combos=sorted(set((r['sigma'],r['time'],r['probe'],r['region']) for r in subset))
        for sigma,t,probe,region in combos:
            rows=[r for r in subset if (r['sigma'],r['time'],r['probe'],r['region'])==(sigma,t,probe,region)]
            for phi in ('all',0,90,180,270):
                selected=rows if phi=='all' else [r for r in rows if r['phi']==phi]
                entry=dict(analysis=analysis,sigma=sigma,time=t,probe=probe,region=region,phi=phi,
                    n_organisms=len(selected),n_cells_per_organism=selected[0]['n_cells'])
                for key in ('MAE_u','MAE_v','mean_distance','R2_u','R2_v'):
                    values=[r[key] for r in selected];entry[key]=float(np.mean(values));entry[key+'_sd']=float(np.std(values,ddof=1))
                aggregates.append(entry)
        tsv(f'metrics_{analysis}.tsv',[r for r in aggregates if r['analysis']==analysis])
    tsv('organism_metrics.tsv',allrows);tsv('cross_time.tsv',cross);tsv('radius_organism_metrics.tsv',radii);tsv('formation.tsv',formations)
    np.savez_compressed(ROOT/'spatial_error_maps.npz',**maps)
    np.savez_compressed(ROOT/'predictions.npz',**predictions)
    result=dict(complete=True,configs=configs,metrics=aggregates,formation=formations,short_rollouts=96,max_new_time=24,
        historical_times=[16,32,48,128],time_MLPs=12,ridge_probes=12,background_MLPs=4,additional_shuffle=0,
        torch=torch.__version__,device='cpu',threads=2,elapsed_seconds=time.perf_counter()-start,
        plan_sha256=sha(ROOT/'plan.json'),source_audit_sha256=sha(ROOT/'audit.json'))
    (ROOT/'results.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    print('COMPLETE',result['elapsed_seconds'],flush=True)

if __name__=='__main__':main()
