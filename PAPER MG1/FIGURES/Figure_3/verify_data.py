"""Independent audit of raw events, tables, package and vector PDFs."""
from pathlib import Path
import csv,json,hashlib
import numpy as np
import fitz
HERE=Path(__file__).resolve().parent
PROJECT=next(p for p in list(HERE.parents)+[a/'SymmetricMorpho' for a in HERE.parents] if (p/'24_F_Activation_Timing').exists())
SOURCE=PROJECT/'24_F_Activation_Timing'
def rows(name):
  with (SOURCE/name).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f,delimiter='\t'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
  meta=json.loads((HERE/'provenance.json').read_text());z=np.load(HERE/'figure_data.npz');checks={}
  for name,digest in meta['sources'].items():assert sha(PROJECT/name)==digest
  assert sha(HERE/'figure_data.npz')==meta['figure_data_sha256']
  pairs=rows('pair_order.tsv');bgrows=rows('background_summary.tsv');events=rows('organism_events.tsv');targets=rows('target_summary.tsv')
  for sigma,n in [(0,128),(10,64)]:
    raw=np.load(SOURCE/f'raw_sigma{sigma}.npz');b=np.unpackbits(raw['black_packed'],axis=-1,count=576,bitorder='little').astype(bool);ind=raw['target_indices'];target=raw['target_mask'];prefix=f's{sigma}_'
    first=np.full((n,20),-1);stable=np.full((n,20),-1)
    for i in range(n):
      for j,index in enumerate(ind):
        on=np.flatnonzero(b[i,:,index]);off=np.flatnonzero(~b[i,:,index])
        if len(on):first[i,j]=on[0]
        if b[i,-1,index]:stable[i,j]=off[-1]+1 if len(off) else 0
    assert np.array_equal(first,z[prefix+'first']) and np.array_equal(stable,z[prefix+'stable'])
    assert np.array_equal(raw['watch_logits']>0,b[:,:,raw['watch_indices']])
    assert not b[:,:,0].any() and not b[:,0].any()
    for j in range(20):
      for event,values in [('first_on',first[:,j]),('stable_on',stable[:,j])]:
        observed=values[values>=0];r=next(r for r in targets if int(r['sigma'])==sigma and int(r['pixel'])==j+1 and r['event']==event)
        assert len(observed)==int(r['n_observed']) and n-len(observed)==int(r['n_missing'])
        assert np.allclose(np.quantile(observed,[.1,.5,.9]),[float(r[x]) for x in ['q10','median','q90']])
    modal=[]
    for a in range(20):
      for c in range(20):
        counts=[sum(first[:,a]<first[:,c]),sum(first[:,a]==first[:,c]),sum(first[:,a]>first[:,c])]
        r=next(r for r in pairs if int(r['sigma'])==sigma and int(r['pixel_A'])==a+1 and int(r['pixel_B'])==c+1)
        assert counts==[int(r[k]) for k in ['A_before_B','tie','A_after_B']]
        for key,value,field in zip(['less','tie','greater'],counts,['p_less','p_tie','p_greater']):
          assert z[prefix+key][a,c]==value/n==float(r[field])
        if a<c:modal.append(max(counts)/n)
    assert np.isclose(np.mean(modal),meta['cohorts'][str(sigma)]['mean_modal_relation'])
    assert sum(x==1 for x in modal)==meta['cohorts'][str(sigma)]['invariant_pairs']
    bg=b[:,:,~target];assert np.array_equal(bg.sum(2),z[prefix+'bg_count'])
    for r in [r for r in bgrows if int(r['sigma'])==sigma]:
      u,v=int(r['u']),int(r['v']);idx=((-v)%24)*24+(u%24);values=b[:,:,idx]
      assert not target[idx] and int(r['ever_black_count'])==values.any(1).sum()
      assert float(r['ever_black_rate'])==values.any(1).mean()
      assert np.isclose(float(r['mean_black_samples']),values.sum(1).mean())
      assert int(r['black128_count'])==values[:,-1].sum()
    exact=np.all(b==target,axis=2);assert np.array_equal(exact,z[prefix+'exact'])
    for i in range(n):
      on=np.flatnonzero(exact[i]);off=np.flatnonzero(~exact[i]);fst=int(on[0]) if len(on) else -1;st=int(off[-1]+1) if exact[i,-1] else -1
      r=next(r for r in events if int(r['sigma'])==sigma and int(r['organism'])==i)
      assert fst==int(r['first_exact'])==z[prefix+'first_exact'][i] and st==int(r['stable_exact'])==z[prefix+'stable_exact'][i]
      assert int(r['ever_black_background_count'])==bg[i].any(0).sum()
      assert int(r['background_black_samples_total'])==bg[i].sum()
      earliest=np.flatnonzero(b[i].any(1))[0];assert np.array_equal(np.flatnonzero(b[i,earliest]),[552])
    assert not bg[:,-1].any()
    checks[str(sigma)]=dict(organisms=n,cell_events=n*20,pair_table_entries=400,background_positions=556,all_raw_and_table_comparisons_passed=True)
  assert np.array_equal(z['times_A'],[2,6,12,20,28]) and np.array_equal(z['example_ids'],[0,1,2])
  assert np.array_equal(z['order'],np.lexsort((np.arange(20),np.median(z['s0_first'],axis=0))))
  assert np.array_equal(np.argwhere(z['s10_stable']<0),[[3,19],[58,19]])
  assert not (z['s0_stable']<0).any()
  pdfs={}
  for p in [HERE/'Fig_3.pdf']+list((HERE/'supplementary').glob('*.pdf')):
    doc=fitz.open(p);assert len(doc)==1 and not doc[0].get_images();assert abs(doc[0].rect.width/72*25.4-180)<.01
    pdfs[str(p.relative_to(HERE))]=dict(sha256=sha(p),raster_images=0,width_mm=180)
  out=dict(status='passed',checks=checks,pdfs=pdfs,source_hashes_unchanged=True,missing_sustained_events_preserved=True,original_cell_IDs_preserved=True,no_new_rollouts=True)
  (HERE/'verification.json').write_text(json.dumps(out,indent=2)+'\n',encoding='utf-8');print(json.dumps(out,indent=2))
if __name__=='__main__':main()
