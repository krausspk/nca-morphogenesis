"""Exact activation events from saved binary readouts; no NCA inference."""
import csv
import json
from pathlib import Path
import numpy as np
from simulate import NEIGHBORS,EXPECTED,sha

ROOT=Path(__file__).resolve().parent

def tsv(name,rows):
    with (ROOT/name).open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,list(rows[0]),delimiter='\t');w.writeheader();w.writerows(rows)

def stats(x):
    values=np.asarray(x);valid=values[values>=0]
    return dict(n=len(values),n_observed=len(valid),n_missing=int((values<0).sum()),missing_rate=float((values<0).mean()),
        mean=float(valid.mean()) if len(valid) else None,sd=float(valid.std(ddof=1)) if len(valid)>1 else None,
        median=float(np.median(valid)) if len(valid) else None,q10=float(np.quantile(valid,.1)) if len(valid) else None,
        q90=float(np.quantile(valid,.9)) if len(valid) else None,min=int(valid.min()) if len(valid) else None,max=int(valid.max()) if len(valid) else None)

def events(on):
    n,t,c=on.shape
    first=np.where(on.any(1),on.argmax(1),-1)
    last_off=np.where(~on,np.arange(t)[None,:,None],-1).max(1)
    stable=np.where(on[:,-1],last_off+1,-1)
    transitions=(on[:,1:]!=on[:,:-1]).sum(1)
    return first,stable,transitions

def uv(index):
    r,c=divmod(int(index),24);r=(r+12)%24-12;c=(c+12)%24-12
    return [c,-r]

def main():
    simulation=json.loads((ROOT/'simulation.json').read_text())
    assert simulation['complete'] and simulation['rollouts']==192 and simulation['max_time']==128
    assert simulation['plan_sha256']==sha(ROOT/'plan.json')
    assert sha(ROOT.parent/'20_Frozen_Robustness_From_Scratch/runs/R1/best.pt')==EXPECTED
    results={};pixel_rows=[];target_summary=[];background_rows=[];background_summary=[];neighbor_rows=[];pair_rows=[];organism_rows=[];order_rows=[];map_arrays={}
    for sigma,n in ((0,128),(10,64)):
        raw=np.load(ROOT/f'raw_sigma{sigma}.npz')
        on=np.unpackbits(raw['black_packed'],axis=-1,count=576,bitorder='little').astype(bool)
        assert on.shape==(n,129,576)
        target=raw['target_mask'];ti=raw['target_indices'];bg=np.flatnonzero(~target)
        watch=raw['watch_indices'];logits=raw['watch_logits'];assert np.array_equal(logits>0,on[:,:,watch])
        assert target.sum()==20 and len(bg)==556 and len(set(raw['h0_sha256']))==n
        first,stable,transitions=events(on)
        target_first=first[:,ti];target_stable=stable[:,ti]
        exact=(on==target).all(-1)
        ef,es,et=events(exact[:,:,None]);ef=ef[:,0];es=es[:,0]
        above=NEIGHBORS['above'];above_slot=int(np.flatnonzero(ti==above)[0]);above_logit=logits[:,:,int(np.flatnonzero(watch==above)[0])]
        first_target=np.where(target_first>=0,target_first,129).min(1)
        first_grid=np.where(first>=0,first,129).min(1)
        first_bg=np.where(first[:,bg]>=0,first[:,bg],129).min(1)
        earliest_rows=[]
        for i in range(n):
            ft=first_target[i] if first_target[i]<129 else -1
            fg=first_grid[i] if first_grid[i]<129 else -1
            ties_target=ti[(first[i,ti]==ft)&(ft>=0)]
            ties_grid=np.flatnonzero((first[i]==fg)&(fg>=0))
            # Complete ties, no arbitrary winner.
            earliest_rows.append(dict(sigma=sigma,organism=i,first_F_time=int(ft),first_F_pixels_uv=[uv(j) for j in ties_target],
                first_grid_time=int(fg),first_grid_pixels_uv=[uv(j) for j in ties_grid],
                first_grid_has_background=bool((~target[ties_grid]).any()),
                above_first_on=int(first[i,above]),above_stable_on=int(stable[i,above]),
                above_among_first_F=bool(above in ties_target),above_unique_first_F=bool(len(ties_target)==1 and above in ties_target),
                above_among_first_grid=bool(above in ties_grid),above_unique_first_grid=bool(len(ties_grid)==1 and above in ties_grid)))
            organism_rows.append(dict(sigma=sigma,organism=i,seed_position=int(raw['seed_positions'][i]),first_exact=int(ef[i]),stable_exact=int(es[i]),
                continuous_exact_after_first=bool(ef[i]>=0 and es[i]==ef[i]),exact48=bool(exact[i,48]),exact128=bool(exact[i,128]),
                max_simultaneous_false_black=int(on[i,:,bg].sum(0).max()),
                ever_black_background_count=int(on[i,:,bg].any(1).sum()),
                background_black_samples_total=int(on[i,:,bg].sum()),t0_black_count=int(on[i,0].sum()),
                background_precedes_F=bool(first_bg[i]<first_target[i]),background_ties_first_F=bool(first_bg[i]==first_target[i] and first_bg[i]<129)))
            for j,index in enumerate(ti):
                u,v=uv(index);f=int(first[i,index]);s=int(stable[i,index])
                slot=int(np.flatnonzero(watch==index)[0])
                pixel_rows.append(dict(sigma=sigma,organism=i,pixel=j+1,u=u,v=v,first_on=f,stable_on=s,
                    transitions=int(transitions[i,index]),black_samples=int(on[i,:,index].sum()),
                    transient_before_stable=bool(f>=0 and (s<0 or f<s)),
                    logit_first_on=float(logits[i,f,slot]) if f>=0 else None,
                    logit_stable_on=float(logits[i,s,slot]) if s>=0 else None))
            for index in bg:
                u,v=uv(index)
                background_rows.append(dict(sigma=sigma,organism=i,u=u,v=v,first_on=int(first[i,index]),
                    black_samples=int(on[i,:,index].sum()),transitions=int(transitions[i,index]),black_at128=bool(on[i,128,index])))
        for j,index in enumerate(ti):
            u,v=uv(index)
            common=dict(sigma=sigma,pixel=j+1,u=u,v=v)
            for event,arr in (('first_on',first[:,index]),('stable_on',stable[:,index])):
                target_summary.append(dict(**common,event=event,**stats(arr),
                    transient_count=int(((first[:,index]>=0)&((stable[:,index]<0)|(first[:,index]<stable[:,index]))).sum()),
                    mean_transitions=float(transitions[:,index].mean()),max_transitions=int(transitions[:,index].max())))
        for index in bg:
            u,v=uv(index);duration=on[:,:,index].sum(1)
            background_summary.append(dict(sigma=sigma,u=u,v=v,n=n,ever_black_count=int((duration>0).sum()),ever_black_rate=float((duration>0).mean()),
                mean_black_samples=float(duration.mean()),max_black_samples=int(duration.max()),black128_count=int(on[:,-1,index].sum()),
                first_on_median_observed=stats(first[:,index])['median']))
        for name,index in NEIGHBORS.items():
            slot=int(np.flatnonzero(watch==index)[0])
            for t in range(129):
                ll=logits[:,t,slot];prob=1/(1+np.exp(-ll.astype('float64')))
                neighbor_rows.append(dict(sigma=sigma,cell=name,u=uv(index)[0],v=uv(index)[1],time=t,n=n,
                    black_count=int((ll>0).sum()),black_rate=float((ll>0).mean()),logit_mean=float(ll.mean()),
                    logit_sd=float(ll.std(ddof=1)),logit_median=float(np.median(ll)),logit_q10=float(np.quantile(ll,.1)),
                    logit_q90=float(np.quantile(ll,.9)),logit_min=float(ll.min()),logit_max=float(ll.max()),
                    sigmoid_mean=float(prob.mean()),sigmoid_q10=float(np.quantile(prob,.1)),sigmoid_q90=float(np.quantile(prob,.9))))
        less=np.zeros((20,20),int);equal=less.copy();greater=less.copy();validcounts=less.copy()
        for j in range(20):
            for k in range(20):
                aa=target_first[:,j];bb=target_first[:,k];valid=(aa>=0)&(bb>=0);den=int(valid.sum())
                lt=int(((aa<bb)&valid).sum());eq=int(((aa==bb)&valid).sum());gt=int(((aa>bb)&valid).sum())
                less[j,k]=lt;equal[j,k]=eq;greater[j,k]=gt;validcounts[j,k]=den
                pair_rows.append(dict(sigma=sigma,pixel_A=j+1,pixel_B=k+1,n=n,n_both_observed=den,n_missing=n-den,
                    A_before_B=lt,tie=eq,A_after_B=gt,p_less=lt/den if den else None,p_tie=eq/den if den else None,p_greater=gt/den if den else None))
        pairs=[row for row in pair_rows if row['sigma']==sigma and row['pixel_A']<row['pixel_B']]
        fixed=int(sum(max(row['A_before_B'],row['tie'],row['A_after_B'])==n for row in pairs))
        swapped=int(sum(row['A_before_B']>0 and row['A_after_B']>0 for row in pairs))
        both_ties=int(sum(row['tie']>0 for row in pairs))
        majority=np.array([max(row['A_before_B'],row['tie'],row['A_after_B'])/n for row in pairs])
        own=[row for row in organism_rows if row['sigma']==sigma]
        above_results=dict(first_on=stats(first[:,above]),stable_on=stats(stable[:,above]),
            first_on_exactly2=int((first[:,above]==2).sum()),
            black_at2=int(on[:,2,above].sum()),
            **{key:sum(row[key] for row in earliest_rows) for key in ('above_among_first_F','above_unique_first_F','above_among_first_grid','above_unique_first_grid')},
            logit2_mean=float(above_logit[:,2].mean()),logit2_q10=float(np.quantile(above_logit[:,2],.1)),
            logit2_q90=float(np.quantile(above_logit[:,2],.9)),logit2_min=float(above_logit[:,2].min()),logit2_max=float(above_logit[:,2].max()),
            sigmoid2_mean=float((1/(1+np.exp(-above_logit[:,2].astype('float64')))).mean()))
        results[str(sigma)]=dict(n=n,above=above_results,first_exact=stats(ef),stable_exact=stats(es),
            continuous_exact_after_first=sum(row['continuous_exact_after_first'] for row in own),
            exact48=int(exact[:,48].sum()),exact128=int(exact[:,128].sum()),
            t0_organisms_any_black=int(on[:,0].any(1).sum()),t0_organisms_any_F_black=int(on[:,0,ti].any(1).sum()),
            organisms_background_before_F=sum(row['background_precedes_F'] for row in own),
            organisms_background_ties_first_F=sum(row['background_ties_first_F'] for row in own),
            organisms_first_grid_contains_background=sum(row['first_grid_has_background'] for row in earliest_rows),
            first_target_time=stats(np.where(first_target<129,first_target,-1)),
            first_grid_time=stats(np.where(first_grid<129,first_grid,-1)),
            target_cells_ever_transient=int(((first[:,ti]>=0)&((stable[:,ti]<0)|(first[:,ti]<stable[:,ti]))).sum()),
            organisms_any_transient_target=int((((first[:,ti]>=0)&((stable[:,ti]<0)|(first[:,ti]<stable[:,ti]))).any(1)).sum()),
            max_simultaneous_background=stats(np.array([v['max_simultaneous_false_black'] for v in own])),
            max_simultaneous_background_fraction=float(max(v['max_simultaneous_false_black'] for v in own)/556),
            ever_background_count=stats(np.array([v['ever_black_background_count'] for v in own])),
            background_black_samples_total=int(on[:,:,bg].sum()),
            pair_order=dict(unordered_pairs=190,fixed_relation_all_organisms=fixed,pairs_any_tie=both_ties,pairs_both_strict_orders=swapped,
                mean_modal_relation_fraction=float(majority.mean()),min_modal_relation_fraction=float(majority.min())),
            earliest_events=earliest_rows)
        # Sample-time curves expose simultaneous background errors without pretending independent cells.
        for t in range(129):
            values=on[:,t,bg].sum(1)
            order_rows.append(dict(sigma=sigma,time=t,n=n,exact_F_count=int(exact[:,t].sum()),
                false_black_mean=float(values.mean()),false_black_sd=float(values.std(ddof=1)),false_black_max=int(values.max()),
                false_black_fraction_mean=float(values.mean()/556),target_on_mean=float(on[:,t,ti].sum(1).mean())))
        map_arrays[f's{sigma}_first_on']=first[:,ti];map_arrays[f's{sigma}_stable_on']=stable[:,ti]
        map_arrays[f's{sigma}_transitions']=transitions[:,ti];map_arrays[f's{sigma}_pair_less']=less
        map_arrays[f's{sigma}_pair_equal']=equal;map_arrays[f's{sigma}_pair_greater']=greater
        map_arrays[f's{sigma}_pair_valid']=validcounts
        map_arrays[f's{sigma}_background_ever_rate']=on[:,:,bg].any(1).mean(0)
        map_arrays[f's{sigma}_background_indices']=bg;map_arrays[f's{sigma}_target_indices']=ti
        map_arrays[f's{sigma}_exact']=exact
    for name,rows in (('target_organisms.tsv',pixel_rows),('target_summary.tsv',target_summary),('background_organisms.tsv',background_rows),
        ('background_summary.tsv',background_summary),('neighbors.tsv',neighbor_rows),('pair_order.tsv',pair_rows),('organism_events.tsv',organism_rows),('time_summary.tsv',order_rows)):
        tsv(name,rows)
    np.savez_compressed(ROOT/'activation_maps.npz',**map_arrays)
    result=dict(complete=True,cohorts=results,raw_sha256={str(s):sha(ROOT/f'raw_sigma{s}.npz') for s in (0,10)},
        plan_sha256=sha(ROOT/'plan.json'),simulation_sha256=sha(ROOT/'simulation.json'),
        duration_units='number of black observations among 129 samples t=0..128, not a continuous-time interval',
        missing=-1,stable_horizon=128)
    (ROOT/'results.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    print(json.dumps({s:{k:v for k,v in data.items() if k!='earliest_events'} for s,data in results.items()},indent=2))

if __name__=='__main__':main()
