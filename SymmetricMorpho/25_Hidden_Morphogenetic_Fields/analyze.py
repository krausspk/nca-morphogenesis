"""One common PCA and exact linear readout decomposition; no NCA calls."""
import csv
import json
from pathlib import Path
import numpy as np
from simulate import EXPECTED,sha

ROOT=Path(__file__).resolve().parent
TIMES=(0,1,2,3,5,8,12,16,24,32,48)
NEIGHBORS={'seed':(0,0),'above':(0,1),'below':(0,-1),'left':(-1,0),'right':(1,0)}

def tsv(name,rows):
    with (ROOT/name).open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,list(rows[0]),delimiter='\t');writer.writeheader();writer.writerows(rows)

def eigen(cov):
    vals,vec=np.linalg.eigh((cov+cov.T)/2);order=np.argsort(vals)[::-1];vals=vals[order];vec=vec[:,order]
    rawmin=float(vals.min());assert rawmin>=-1e-10*max(1,float(vals.max()))
    vals=np.maximum(vals,0)
    for j in range(16):
        i=np.argmax(abs(vec[:,j]));vec[:,j]*=1 if vec[i,j]>=0 else -1
    trace=vals.sum();pr=float(trace**2/(vals@vals)) if trace>0 else 0
    near=[j+1 for j in range(15) if vals[j]-vals[j+1]<=1e-6*vals[0]]
    return vals,vec,dict(trace=float(trace),participation_ratio=pr,near_degenerate_adjacent_pc_pairs=[[j,j+1] for j in near],min_raw_eigenvalue=rawmin)

def covariance(x):
    flat=x.reshape(-1,16);mean=flat.mean(0);centered=flat-mean
    return mean,centered.T@centered/len(flat)

def event(on):return np.where(on.any(1),on.argmax(1),-1)
def local_index(u,v):return (v+6)*13+u+6

def dominant(values):
    positive=np.flatnonzero(values>0);negative=np.flatnonzero(values<0)
    pos=positive[np.argsort(values[positive])[::-1]][:3];neg=negative[np.argsort(values[negative])][:3]
    return json.dumps([[int(i)+1,float(values[i])] for i in pos]),json.dumps([[int(i)+1,float(values[i])] for i in neg])

def main():
    assert not (ROOT/'results.json').exists(),'No automatic second PCA analysis'
    simulation=json.loads((ROOT/'simulation.json').read_text());plan=json.loads((ROOT/'plan.json').read_text())
    assert simulation['complete'] and simulation['rollouts']==32 and simulation['max_time']==48
    assert simulation['plan_sha256']==sha(ROOT/'plan.json') and simulation['raw_sha256']==sha(ROOT/'raw_full.npz')
    assert sha(ROOT.parent/'20_Frozen_Robustness_From_Scratch/runs/R1/best.pt')==EXPECTED
    raw=np.load(ROOT/'raw_full.npz');h=raw['h'];ll=raw['logits'];assert h.shape==(32,49,24,24,16) and ll.shape==(32,49,24,24)
    assert len(set(raw['h0_sha256']))==32 and np.array_equal(raw['data_seeds'],np.arange(251000,251032))
    u,v=np.meshgrid(np.arange(-6,7),np.arange(-6,7));uv=np.stack((u.ravel(),v.ravel()),1)
    indices=(-uv[:,1]%24)*24+(uv[:,0]%24)
    x=h.reshape(32,49,576,16)[:,:,indices].astype('float64');logit=ll.reshape(32,49,576)[:,:,indices].astype('float64')
    localmask=raw['target_mask'].ravel()[indices];assert localmask.sum()==20 and not localmask[local_index(0,0)] and localmask[local_index(0,1)]
    fit=x[:24];mu,cov=covariance(fit);vals,vec,global_info=eigen(cov)
    z=(x-mu)@vec;w=raw['readout_w'].astype('float64');b=float(raw['readout_b']);a=w@vec;b_eff=float(b+w@mu)
    contribution=z*a;reconstructed_h=z@vec.T+mu;reconstructed_logit=b_eff+contribution.sum(-1)
    wnorm=float(np.linalg.norm(w));parallel=w/wnorm;q=x@parallel;orth=np.sqrt(np.maximum((x*x).sum(-1)-q*q,0))
    err_h=float(np.max(abs(reconstructed_h-x)));err_logit=float(np.max(abs(reconstructed_logit-logit)))
    err_parallel=float(np.max(abs((b+wnorm*q)-logit)))
    assert err_h<1e-10 and err_logit<2e-5 and err_parallel<2e-5
    eigrows=[];readoutrows=[]
    readvar=(a*a)*vals;readvarsum=readvar.sum()
    for j in range(16):
        eigrows.append(dict(pc=j+1,eigenvalue=float(vals[j]),variance_fraction=float(vals[j]/vals.sum()),cumulative_variance=float(vals[:j+1].sum()/vals.sum())))
        readoutrows.append(dict(pc=j+1,variance_fraction=float(vals[j]/vals.sum()),readout_loading=float(a[j]),
            loading_cosine=float(a[j]/wnorm),fit_contribution_variance=float(readvar[j]),fit_logit_variance_fraction=float(readvar[j]/readvarsum)))
    np.savez_compressed(ROOT/'pca_basis.npz',mu=mu,covariance=cov,eigenvalues=vals,eigenvectors=vec,readout_w=w,readout_b=b,readout_loading=a,b_eff=b_eff,e_parallel=parallel)
    np.savez_compressed(ROOT/'pc_fields.npz',scores=z.astype('float32').reshape(32,49,13,13,16),
        contributions=contribution.astype('float32').reshape(32,49,13,13,16),q_parallel=q.astype('float32').reshape(32,49,13,13),
        orthogonal_norm=orth.astype('float32').reshape(32,49,13,13),logits=logit.astype('float32').reshape(32,49,13,13),uv=uv,local_target_mask=localmask.reshape(13,13),
        test_score_mean=z[24:].mean(0).reshape(49,13,13,16),test_score_sd=z[24:].std(0,ddof=1).reshape(49,13,13,16))
    # All first activations, exact F formation, no selection of successful organisms.
    whole_on=ll.reshape(32,49,576)>0;targetindices=raw['target_indices'];tf=event(whole_on[:,:,targetindices]);gf=event(whole_on)
    exact=(whole_on==raw['target_mask'].ravel()).all(-1);firstexact=event(exact[:,:,None])[:,0]
    activation=[];organisms=[]
    coords=raw['target_rowcol'];targetlocal=np.array([local_index(int(c),int(-r)) for r,c in coords.T])
    for i in range(32):
        observed=gf[i][gf[i]>=0];earliest=int(observed.min()) if len(observed) else -1
        organisms.append(dict(organism=i,split='fit' if i<24 else 'test',test_id=i-24 if i>=24 else None,
            first_above=int(gf[i,552]),above_unique_first_grid=bool(gf[i,552]==earliest and np.sum(gf[i]==earliest)==1),
            first_exact=int(firstexact[i]),exact48=bool(exact[i,-1]),continuous_exact_after_first=bool(firstexact[i]>=0 and exact[i,firstexact[i]:].all())))
        for j in range(20):activation.append(dict(organism=i,split='fit' if i<24 else 'test',pixel=j+1,u=int(coords[1,j]),v=int(-coords[0,j]),first_on=int(tf[i,j])))
    crossings=[];crossingaggregate=[]
    for i in range(24,32):
        for j,index in enumerate(targetlocal):
            first=int(tf[i,j]);assert first>0
            before=contribution[i,first-1,index];after=contribution[i,first,index]
            pb,nb=dominant(before);pa,na=dominant(after)
            row=dict(test_id=i-24,organism=i,pixel=j+1,u=int(uv[index,0]),v=int(uv[index,1]),first_on=first,
                logit_before=float(logit[i,first-1,index]),logit_first=float(logit[i,first,index]),b_eff=b_eff,
                positive_before=pb,negative_before=nb,positive_first=pa,negative_first=na)
            for k in range(16):
                row[f'PC{k+1}_before']=float(before[k]);row[f'PC{k+1}_first']=float(after[k]);row[f'PC{k+1}_delta']=float(after[k]-before[k])
            crossings.append(row)
    for j,index in enumerate(targetlocal):
        times=tf[24:,j];before=np.stack([contribution[i,int(tf[i,j])-1,index] for i in range(24,32)])
        after=np.stack([contribution[i,int(tf[i,j]),index] for i in range(24,32)])
        for stage,values in (('before',before),('first',after),('delta',after-before)):
            for k in range(16):crossingaggregate.append(dict(pixel=j+1,u=int(uv[index,0]),v=int(uv[index,1]),stage=stage,pc=k+1,n_organisms=8,
                first_on_median=float(np.median(times)),first_on_q10=float(np.quantile(times,.1)),first_on_q90=float(np.quantile(times,.9)),
                contribution_mean=float(values[:,k].mean()),contribution_sd=float(values[:,k].std(ddof=1))))
    neighborrows=[];deltarows=[]
    for name,(uu,vv) in NEIGHBORS.items():
        idx=local_index(uu,vv)
        for t in range(49):
            yy=logit[24:,t,idx];qq=q[24:,t,idx];cc=contribution[24:,t,idx]
            row=dict(cell=name,u=uu,v=vv,time=t,n_organisms=8,b_eff=b_eff,
                logit_mean=float(yy.mean()),logit_sd=float(yy.std(ddof=1)),logit_q10=float(np.quantile(yy,.1)),logit_q90=float(np.quantile(yy,.9)),black_count=int((yy>0).sum()),
                q_parallel_mean=float(qq.mean()),orthogonal_norm_mean=float(orth[24:,t,idx].mean()))
            for k in range(16):row[f'PC{k+1}_mean']=float(cc[:,k].mean());row[f'PC{k+1}_sd']=float(cc[:,k].std(ddof=1))
            neighborrows.append(row)
        dd=contribution[24:,2,idx]-contribution[24:,1,idx]
        for k in range(16):deltarows.append(dict(cell=name,pc=k+1,n_organisms=8,delta_mean=float(dd[:,k].mean()),delta_sd=float(dd[:,k].std(ddof=1)),
            delta_logit_mean=float((logit[24:,2,idx]-logit[24:,1,idx]).mean()),baseline_delta=0))
    np.savez_compressed(ROOT/'target_series.npz',logits=logit[24:,:,targetlocal],contributions=contribution[24:,:,targetlocal],first_on=tf[24:],
        target_uv=uv[targetlocal],test_ids=np.arange(8),organism_ids=np.arange(24,32),b_eff=b_eff)
    # Four disjoint predeclared regions. Components obey total population covariance.
    early=np.isin(np.arange(169),[local_index(uu,1) for uu in (-1,0,1)])
    remaining=np.isin(np.arange(169),[local_index(uu,1) for uu in (-4,-3,-2)])
    masks={'early_middle':early,'remaining_middle':remaining,'upper_and_stem':localmask&~(early|remaining),'background':~localmask}
    assert [int(mask.sum()) for mask in masks.values()]==[3,3,14,149]
    assert np.all(np.stack(list(masks.values())).sum(0)==1)
    regions={};regional_arrays={};regionalrows=[];angles=[];regional_eigen=[];decomp_errors=[]
    for name,mask in masks.items():
        xx=fit[:,:,mask,:];regionmean,totalcov=covariance(xx)
        mtc=xx.mean(0);mc=mtc.mean(0)
        dt=mtc-mc;do=xx-mtc;ds=mc-regionmean
        tc=dt.reshape(-1,16).T@dt.reshape(-1,16)/dt.reshape(-1,16).shape[0]
        oc=do.reshape(-1,16).T@do.reshape(-1,16)/do.reshape(-1,16).shape[0]
        sc=ds.T@ds/len(ds)
        decomposition_error=float(np.max(abs(totalcov-(tc+oc+sc))));assert decomposition_error<1e-10;decomp_errors.append(decomposition_error)
        regions[name]=dict(coordinates_uv=uv[mask].tolist(),cells=int(mask.sum()),fit_organisms=24,times=49,pooled_observations=int(xx.size//16),components={})
        for component,covariance_matrix in (('pooled',totalcov),('time_mean_trajectory',tc),('between_organisms_given_cell_time',oc),('spatial_mean_differences',sc)):
            ev,ee,info=eigen(covariance_matrix)
            regions[name]['components'][component]=info
            regional_arrays[f'{name}_{component}_eigenvalues']=ev;regional_arrays[f'{name}_{component}_axes']=ee
            regional_arrays[f'{name}_{component}_covariance']=covariance_matrix
            regionalrows.append(dict(region=name,component=component,cells=int(mask.sum()),fit_organisms=24,times=49,
                trace=info['trace'],trace_fraction_of_pooled=float(info['trace']/np.trace(totalcov)),participation_ratio=info['participation_ratio'],
                variance_PC1=float(ev[0]/ev.sum()),variance_PC1_2=float(ev[:2].sum()/ev.sum()),variance_PC1_3=float(ev[:3].sum()/ev.sum()),
                near_degenerate_pairs=json.dumps(info['near_degenerate_adjacent_pc_pairs'])))
            for k in range(16):regional_eigen.append(dict(region=name,component=component,pc=k+1,eigenvalue=float(ev[k]),variance_fraction=float(ev[k]/ev.sum())))
    for i,(name,mask) in enumerate(masks.items()):
        for other in list(masks)[i+1:]:
            aa=regional_arrays[name+'_pooled_axes'][:,:2];bb=regional_arrays[other+'_pooled_axes'][:,:2]
            va=regional_arrays[name+'_pooled_eigenvalues'];vb=regional_arrays[other+'_pooled_eigenvalues']
            effective=bool(va[1]>1e-8*va.sum() and vb[1]>1e-8*vb.sum())
            ss=np.linalg.svd(aa.T@bb,compute_uv=False);angle=np.degrees(np.arccos(np.clip(ss,0,1)))
            angles.append(dict(region_A=name,region_B=other,k=2,effective_variance=effective,singular_value1=float(ss[0]),singular_value2=float(ss[1]),
                angle1_degrees=float(angle[0]),angle2_degrees=float(angle[1]),projector_overlap=float(np.sum(ss**2)/2)))
    np.savez_compressed(ROOT/'local_subspace_axes.npz',**regional_arrays)
    for name,rows in (('eigenvalues.tsv',eigrows),('readout_pc.tsv',readoutrows),('first_crossings.tsv',crossings),('crossing_summary.tsv',crossingaggregate),
        ('activation_events.tsv',activation),('organism_events.tsv',organisms),('neighbor_series.tsv',neighborrows),('neighbor_delta_1_2.tsv',deltarows),
        ('local_subspaces.tsv',regionalrows),('regional_eigenvalues.tsv',regional_eigen),('principal_angles.tsv',angles)):
        tsv(name,rows)
    saved=np.load(ROOT/'pc_fields.npz');storedz=saved['scores'].reshape(32,49,169,16).astype('float64')
    storedcon=saved['contributions'].reshape(32,49,169,16).astype('float64')
    stored_h_error=float(np.max(abs(storedz@vec.T+mu-x)));stored_l_error=float(np.max(abs(b_eff+storedcon.sum(-1)-logit)))
    assert stored_h_error<2e-6 and stored_l_error<2e-5
    result=dict(complete=True,fit_ids=list(range(24)),test_ids=list(range(24,32)),global_pca=global_info,
        eigenvalues=eigrows,readout_pc=readoutrows,b=float(b),b_eff=b_eff,readout_norm=wnorm,
        checks=dict(h_reconstruction_max_abs=err_h,logit_reconstruction_max_abs=err_logit,parallel_logit_max_abs=err_parallel,
            saved_float32_score_h_max_abs=stored_h_error,saved_float32_contributions_logit_max_abs=stored_l_error,
            black_disagreements_pca=int(np.count_nonzero((reconstructed_logit>0)!=(logit>0))),covariance_component_max_abs=float(max(decomp_errors))),
        regions=regions,principal_angles=angles,activation=dict(above_first2=int((gf[:,552]==2).sum()),above_unique_first=int(sum(v['above_unique_first_grid'] for v in organisms)),
            all32_exact48=int(exact[:,-1].sum()),test8_exact48=int(exact[24:,-1].sum()),first_exact_median=float(np.median(firstexact)),
            test_first_exact_median=float(np.median(firstexact[24:])),first_exact_min=int(firstexact.min()),first_exact_max=int(firstexact.max())),
        plan_sha256=sha(ROOT/'plan.json'),raw_sha256=sha(ROOT/'raw_full.npz'),display_times=list(TIMES),
        readout_weight_from_unmodified_checkpoint=True,pca_fit_observations=24*49*169)
    (ROOT/'results.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    print(json.dumps(dict(global_pca=global_info,checks=result['checks'],activation=result['activation'],b_eff=b_eff),indent=2))

if __name__=='__main__':main()
