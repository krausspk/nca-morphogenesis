"""Paired organism-level intervention effects from saved trajectories only."""
import csv
import json
from pathlib import Path
import numpy as np
from prepare import ROOT,sha,CHECKPOINT,BASIS,write

def tsv(name,rows):
    with (ROOT/name).open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,list(rows[0]),delimiter='\t');writer.writeheader();writer.writerows(rows)

def first(on):return np.where(on.any(1),on.argmax(1),-1)
def index(u,v):return (-v%24)*24+(u%24)
def distances(u,v):
    rr,cc=np.meshgrid(np.arange(24),np.arange(24),indexing='ij')
    return abs((rr+v+12)%24-12)+abs((cc-u+12)%24-12)

def aggregate(rows,keys,groupkeys):
    output=[]
    groups={}
    for row in rows:groups.setdefault(tuple(row[k] for k in groupkeys),[]).append(row)
    for combo,subset in groups.items():
        entry=dict(zip(groupkeys,combo));entry['n_organisms']=len(subset)
        for key in keys:
            vals=np.array([row[key] for row in subset if row[key] is not None],dtype='float64')
            entry[key+'_n']=len(vals)
            for metric,value in (('mean',vals.mean() if len(vals) else None),('median',np.median(vals) if len(vals) else None),
                ('sd',vals.std(ddof=1) if len(vals)>1 else None),('min',vals.min() if len(vals) else None),('max',vals.max() if len(vals) else None)):
                entry[key+'_'+metric]=float(value) if value is not None else None
        output.append(entry)
    return output

def main():
    assert not (ROOT/'results.json').exists(),'No automatic second analysis'
    plan=json.loads((ROOT/'plan.json').read_text());sim=json.loads((ROOT/'simulation.json').read_text());vectors=np.load(ROOT/'directions.npz')
    assert sim['complete'] and sim['organisms']==24 and sim['branch_trajectories']==432 and sim['max_time']==48
    assert sim['plan_sha256']==sha(ROOT/'plan.json')
    with (ROOT/'conditions.tsv').open() as f:conds=list(csv.DictReader(f,delimiter='\t'))
    for c in conds:
        for key in ('branch','u','v','sign'):c[key]=int(c[key])
    effects=[];shifts=[];hidden=[];nextstep=[];series=[];support_verified=True
    for i in range(24):
        name=f'raw/organism_{i:02d}.npz';assert sha(ROOT/name)==sim['raw_sha256'][name]
        raw=np.load(ROOT/name);ll=raw['logits'].reshape(18,49,576);on=ll>0;target=raw['target_mask'].ravel();ti=raw['target_indices']
        dh=raw['delta_h'].astype('float64');assert dh.shape==(18,7,24,24,16)
        assert np.array_equal(ll[0],ll[1]) and not dh[1].any()
        fo=first(on[:,:,ti]);whole_first=first(on)
        exact=(on==target).all(-1);ef=first(exact[:,:,None])[:,0]
        control_f=fo[0];base_ever_bg=on[0,:,~target].any(1)
        for c in conds:
            bid=c['branch'];site=index(c['u'],c['v']);anchor='A' if c['site']=='none' else c['site']
            su,sv=(0,1) if anchor=='A' else (0,0);dist=distances(su,sv)
            delta_on=on[bid]!=on[0];counts=delta_on.sum(-1)
            valid=(fo[bid]>=0)&(control_f>=0);changed=(fo[bid]!=control_f)
            background=on[bid][:,~target];bg_ever=background.any(0);transient=bg_ever&~background[-1]
            above_first=int(whole_first[bid,552]);observed=whole_first[bid][whole_first[bid]>=0];earliest=int(observed.min()) if len(observed) else -1
            immediate=float(ll[bid,1,site]-ll[0,1,site])
            expected=c['sign']*plan['epsilon']*np.linalg.norm(vectors['w']) if c['family']=='P' else 0.
            later_diff=bool(delta_on[2:].any());hidden_nonzero=bool(dh[bid].any())
            e=dict(organism=i,branch=bid,condition=c['name'],site=c['site'],family=c['family'],sign=c['sign'],
                immediate_logit_before=float(ll[0,1,site]),immediate_logit_after=float(ll[bid,1,site]),immediate_logit_delta=immediate,
                immediate_expected=float(expected),immediate_threshold_flip=bool(on[bid,1,site]!=on[0,1,site]),
                immediate_full_mask_changed=bool(delta_on[1].any()),t2_site_logit_delta=float(ll[bid,2,site]-ll[0,2,site]),
                changed_target_first_count=int(changed.sum()),shift_valid_count=int(valid.sum()),missing_branch=int((fo[bid]<0).sum()),missing_control=int((control_f<0).sum()),
                mean_first_shift=float((fo[bid,valid]-control_f[valid]).mean()) if valid.any() else None,
                max_abs_first_shift=int(abs(fo[bid,valid]-control_f[valid]).max()) if valid.any() else None,
                first_exact=int(ef[bid]),control_first_exact=int(ef[0]),delta_first_exact=int(ef[bid]-ef[0]) if ef[bid]>=0 and ef[0]>=0 else None,
                exact48=bool(exact[bid,-1]),control_exact48=bool(exact[0,-1]),continuous_exact_after_first=bool(ef[bid]>=0 and exact[bid,ef[bid]:].all()),
                max_pixel_difference=int(counts.max()),integrated_pixel_difference=int(counts.sum()),max_later_pixel_difference=int(counts[2:].max()),
                integrated_later_pixel_difference=int(counts[2:].sum()),pixel_difference48=int(counts[-1]),
                any_later_readout_difference=later_diff,any_readout_difference=bool(delta_on.any()),hidden_nonzero=hidden_nonzero,
                hidden_without_any_pixel_difference=bool(hidden_nonzero and not delta_on.any()),
                transient_background_count=int(transient.sum()),ever_black_background_count=int(bg_ever.sum()),
                delta_ever_background_count=int(bg_ever.sum()-base_ever_bg.sum()),
                above_first_on=above_first,control_above_first_on=int(whole_first[0,552]),
                above_unique_first_grid=bool(above_first>=0 and above_first==earliest and (whole_first[bid]==earliest).sum()==1))
            effects.append(e)
            for j,index0 in enumerate(ti):
                rr,cc=divmod(int(index0),24);u=(cc+12)%24-12;v=-((rr+12)%24-12)
                shifts.append(dict(organism=i,branch=bid,condition=c['name'],site=c['site'],family=c['family'],sign=c['sign'],pixel=j+1,u=u,v=v,
                    first_on_control=int(control_f[j]),first_on_intervention=int(fo[bid,j]),delta_first_on=int(fo[bid,j]-control_f[j]) if valid[j] else None,
                    changed=bool(changed[j]),control_missing=bool(control_f[j]<0),intervention_missing=bool(fo[bid,j]<0)))
            for jj,t in enumerate(raw['hidden_times']):
                norms2=np.sum(dh[bid,jj]**2,axis=-1);nonzero=np.any(dh[bid,jj]!=0,axis=-1)
                if bid>=2 and t in (2,3,5):
                    support_verified &= not bool(nonzero[dist>int(t)-1].any())
                for shell in (0,1,2,3,'4+'):
                    select=dist>=4 if shell=='4+' else dist==shell
                    hidden.append(dict(organism=i,branch=bid,condition=c['name'],site=c['site'],family=c['family'],sign=c['sign'],time=int(t),shell=shell,
                        n_cells=int(select.sum()),rms_delta_h=float(np.sqrt(norms2[select].mean())),
                        max_delta_h_norm=float(np.sqrt(norms2[select].max())),nonzero_cells=int(nonzero[select].sum()),
                        fraction_nonzero=float(nonzero[select].mean())))
            for du,dv in ((0,0),(0,1),(0,-1),(-1,0),(1,0)):
                uu,vv=c['u']+du,c['v']+dv;idx=index(uu,vv);rr,cc=divmod(idx,24)
                nextstep.append(dict(organism=i,branch=bid,condition=c['name'],site=c['site'],family=c['family'],sign=c['sign'],u=uu,v=vv,
                    relative_u=du,relative_v=dv,logit_control2=float(ll[0,2,idx]),logit_branch2=float(ll[bid,2,idx]),
                    delta_logit2=float(ll[bid,2,idx]-ll[0,2,idx]),delta_h_norm2=float(np.linalg.norm(dh[bid,0,rr,cc]))))
            for obs,idx in (('A',552),('S',0),('A_left',23*24+23)):
                for t in range(49):series.append(dict(organism=i,branch=bid,condition=c['name'],site=c['site'],family=c['family'],sign=c['sign'],observed_cell=obs,time=t,
                    logit_control=float(ll[0,t,idx]),logit_branch=float(ll[bid,t,idx]),delta_logit=float(ll[bid,t,idx]-ll[0,t,idx])))
    assert support_verified,'Hidden difference outside four-neighbor light cone'
    metric_keys=['immediate_logit_delta','t2_site_logit_delta','changed_target_first_count','mean_first_shift','max_abs_first_shift','delta_first_exact',
        'max_pixel_difference','integrated_pixel_difference','pixel_difference48','transient_background_count','delta_ever_background_count',
        'exact48','immediate_threshold_flip','any_later_readout_difference','hidden_without_any_pixel_difference','above_unique_first_grid']
    summary=aggregate(effects,metric_keys,['branch','condition','site','family','sign'])
    counts=[]
    for c in conds:
        subset=[v for v in effects if v['branch']==c['branch']]
        counts.append(dict(**c,n_organisms=24,changed_first_organisms=sum(v['changed_target_first_count']>0 for v in subset),
            changed_first_pixel_organism_pairs=sum(v['changed_target_first_count'] for v in subset),
            immediate_flip_organisms=sum(v['immediate_threshold_flip'] for v in subset),
            later_pixel_difference_organisms=sum(v['any_later_readout_difference'] for v in subset),
            hidden_only_organisms=sum(v['hidden_without_any_pixel_difference'] for v in subset),
            exact48_organisms=sum(v['exact48'] for v in subset),first_exact_changed_organisms=sum(v['delta_first_exact'] not in (0,None) for v in subset),
            missing_first_pairs=sum(v['missing_branch'] for v in subset),above_unique_first_organisms=sum(v['above_unique_first_grid'] for v in subset)))
    shift_summary=aggregate(shifts,['delta_first_on','changed'],['branch','condition','site','family','sign','pixel','u','v'])
    hidden_summary=aggregate(hidden,['rms_delta_h','nonzero_cells'],['branch','condition','site','family','sign','time','shell','n_cells'])
    series_summary=aggregate(series,['logit_control','logit_branch','delta_logit'],['branch','condition','site','family','sign','observed_cell','time'])
    next_summary=aggregate(nextstep,['delta_logit2','delta_h_norm2'],['branch','condition','site','family','sign','u','v','relative_u','relative_v'])
    for name,rows in (('organism_effects.tsv',effects),('activation_shifts.tsv',shifts),('hidden_response.tsv',hidden),('t2_neighbors.tsv',nextstep),('logit_series.tsv',series),
        ('summary.tsv',summary),('condition_counts.tsv',counts),('activation_summary.tsv',shift_summary),('hidden_summary.tsv',hidden_summary),('logit_summary.tsv',series_summary),('t2_neighbor_summary.tsv',next_summary)):
        tsv(name,rows)
    write('results.json',dict(complete=True,organisms=24,branches=18,branch_trajectories=432,max_time=48,epsilon=plan['epsilon'],counts=counts,summary=summary,
        geometric_light_cone_verified=True,plan_sha256=sha(ROOT/'plan.json'),simulation_sha256=sha(ROOT/'simulation.json'),
        no_pca_refit=True,no_training=True,unit='paired organism, signs/sites/families separate',missing=-1))
    print(json.dumps(counts,indent=2))

if __name__=='__main__':main()
