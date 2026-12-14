"""Original readouts and event statistics for Figure3; no simulation or fitting."""
import csv
import hashlib
import json
from pathlib import Path
import shutil
import numpy as np

HERE=Path(__file__).resolve().parent
PROJECT=next(p for p in list(HERE.parents)+[a/'SymmetricMorpho' for a in HERE.parents] if (p/'24_F_Activation_Timing').exists())
SOURCE=PROJECT/'24_F_Activation_Timing'
CONFIRM=PROJECT/'33_Seedless_Background_and_Seed_Propagation'

def sha(p):
  h=hashlib.sha256()
  with p.open('rb') as f:
    for b in iter(lambda:f.read(2**20),b''):
      h.update(b)
  return h.hexdigest()

def rows(p):
  with p.open(encoding='utf-8-sig') as f:
    return list(csv.DictReader(f,delimiter='\t'))

def main():
  (HERE/'data').mkdir(exist_ok=True);sources={};arrays={};stats={};hashes=[]
  def record(p):
    sources[str(p.relative_to(PROJECT))]=sha(p)
  for name in ['target_summary.tsv','pair_order.tsv','neighbors.tsv','organism_events.tsv','time_summary.tsv','target_organisms.tsv','background_summary.tsv','plan.json','README.md','verification.json']:
    record(SOURCE/name);shutil.copy2(SOURCE/name,HERE/'data'/name)
  checkpoint=PROJECT/'20_Frozen_Robustness_From_Scratch/runs/R1/best.pt';record(checkpoint);expected='09893dfd28749e473fd4219c84f1aa7e984b59f0b797156e8aebda32eb0b26bc';assert sha(checkpoint)==expected
  assert json.loads((SOURCE/'plan.json').read_text())['sha256']==expected
  summary=rows(SOURCE/'target_summary.tsv');pairs=rows(SOURCE/'pair_order.tsv')
  for sigma,n in [(0,128),(10,64)]:
    path=SOURCE/f'raw_sigma{sigma}.npz';record(path);raw={k:v for k,v in np.load(path).items()};packed=raw['black_packed'];mask=np.unpackbits(packed,axis=-1,count=576,bitorder='little').astype(bool);target=raw['target_mask'];indices=raw['target_indices'];T=mask[:,:,indices]
    assert mask.shape==(n,129,576) and not mask[:,0].any() and not mask[:,:,0].any()
    assert np.array_equal(raw['watch_logits']>0,mask[:,:,raw['watch_indices']])
    coords=np.stack((((indices%24+12)%24)-12,-(((indices//24+12)%24)-12)),axis=1)
    first=np.where(T.any(1),T.argmax(1),-1);stable=np.where(T[:,-1],np.max(np.where(~T,np.arange(129)[None,:,None],-1),axis=1)+1,-1)
    medians=np.quantile(first,[.1,.5,.9],axis=0);stable_q=np.array([np.quantile(stable[stable[:,j]>=0,j],[.1,.5,.9]) for j in range(20)]).T
    for j in range(20):
      for event,values in [('first_on',first[:,j]),('stable_on',stable[:,j])]:
        r=next(r for r in summary if int(r['sigma'])==sigma and int(r['pixel'])==j+1 and r['event']==event);observed=values[values>=0];assert len(observed)==int(r['n_observed'])
        assert np.allclose(np.quantile(observed,[.1,.5,.9]),[float(r[k]) for k in ['q10','median','q90']],rtol=0,atol=1e-12)
    less=np.sum(first[:,:,None]<first[:,None,:],axis=0);equal=np.sum(first[:,:,None]==first[:,None,:],axis=0);greater=n-less-equal
    assert (first>=0).all()
    for r in [r for r in pairs if int(r['sigma'])==sigma]:
      a=int(r['pixel_A'])-1;b=int(r['pixel_B'])-1;assert int(r['n_both_observed'])==n and int(r['n_missing'])==0
      assert [less[a,b],equal[a,b],greater[a,b]]==[int(r[k]) for k in ['A_before_B','tie','A_after_B']]
    mode=np.maximum.reduce((less,equal,greater))[np.triu_indices(20,1)]/n
    bg=mask[:,:,~target];bg_count=bg.sum(-1);exact=np.all(mask==target,axis=-1);first_exact=np.where(exact.any(1),exact.argmax(1),-1);stable_exact=np.where(exact[:,-1],np.max(np.where(~exact,np.arange(129)[None,:],-1),axis=1)+1,-1)
    allfirst=np.where(mask.any(1),mask.argmax(1),9999);earliest=allfirst.min(1);first_indices=[np.flatnonzero(row==v).tolist() for row,v in zip(allfirst,earliest)]
    assert all(i==[552] for i in first_indices)
    prefix=f's{sigma}_';out=dict(packed=packed,watch_logits=raw['watch_logits'],watch_indices=raw['watch_indices'],first=first,stable=stable,first_q=medians,stable_q=stable_q,less=less/n,tie=equal/n,greater=greater/n,bg_count=bg_count,bg_ever_rate=np.where(target,np.nan,mask.any(1).mean(0)),bg_ever_per_run=bg.any(1).sum(1),bg_samples_per_run=bg.sum((1,2)),exact=exact,first_exact=first_exact,stable_exact=stable_exact,coords=coords,target=target,target_indices=indices,data_seeds=raw['data_seeds'],h0_sha256=raw['h0_sha256'])
    arrays.update({prefix+k:v for k,v in out.items()});hashes.extend(raw['h0_sha256'].tolist())
    stats[str(sigma)]=dict(n=n,invariant_pairs=int((mode==1).sum()),mean_modal_relation=float(mode.mean()),first_unique_cell=[0,1],first_t2=int((earliest==2).sum()),first_t1=int((earliest==1).sum()),organizer_ever_black=int(mask[:,:,0].any(1).sum()),stable_missing_cells=np.argwhere(stable<0).tolist(),background_ever_range=[int(bg.any(1).sum(1).min()),int(bg.any(1).sum(1).max())],background_black_at128=int(bg[:,-1].sum()),first_exact_range=[int(first_exact[first_exact>=0].min()),int(first_exact.max())])
  assert len(set(hashes))==192
  arrays['order']=np.lexsort((np.arange(20),arrays['s0_first_q'][1]));arrays['times_A']=np.array([2,6,12,20,28]);arrays['example_ids']=np.array([0,1,2]);arrays['times']=np.arange(129)
  assert stats['0']['invariant_pairs']==153 and stats['10']['invariant_pairs']==131
  assert stats['0']['first_t2']==128 and stats['10']['first_t2']==63 and stats['10']['first_t1']==1
  # Additional independent cohort, using all-cell first binary arrivals.
  arrival=CONFIRM/'arrival_summary.npz';record(arrival);arr=np.load(arrival)['binary'].reshape(64,576);arr=np.where(arr>=0,arr,9999)
  assert np.all(arr.min(1)==2) and all(np.array_equal(np.flatnonzero(row==2),[552]) for row in arr)
  p=CONFIRM/'summary.json';record(p);assert json.loads(p.read_text())['NO_SEED_max_black']==0
  stats['independent_confirmation']=dict(n=64,first_cell=[0,1],first_time=2,source='Task33')
  np.savez_compressed(HERE/'figure_data.npz',**arrays)
  order=arrays['order'];mapping=[dict(original_ID=int(j+1),u=int(arrays['s0_coords'][j,0]),v=int(arrays['s0_coords'][j,1]),median_first0=float(arrays['s0_first_q'][1,j]),display_rank=k+1) for k,j in enumerate(order)]
  meta=dict(checkpoint_sha256=expected,sources=sources,cohorts=stats,selection='first three original sigma0 organism indices, no outcome selection',order_rule='one common order by sigma0 median first activation, ties by original pixel ID; original IDs retained',cell_mapping=mapping,black_definition='strict logit>0; zero white',stable_definition='earliest time from which every sampled state through128 remains black; missing=-1, never replaced by128',packed_bitorder='little',figure_data_sha256=sha(HERE/'figure_data.npz'),new_simulations=False)
  (HERE/'provenance.json').write_text(json.dumps(meta,indent=2)+'\n',encoding='utf-8');(HERE/'cell_ids.json').write_text(json.dumps(mapping,indent=2)+'\n',encoding='utf-8');print(json.dumps(stats,indent=2))

if __name__=='__main__':
  main()
