"""Independent read-only source, counts, coordinates, activity and export checks."""
from pathlib import Path
from collections import Counter
import json,hashlib,re
import numpy as np
import fitz
from PIL import Image
HERE=Path(__file__).resolve().parent
def read(name):return json.loads((HERE/name).read_text())
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def main():
  provenance=read('provenance.json');project=Path(provenance['source_project']);source=project/'38_Seedless_Morphogenesis_and_Attractor_Discovery';z=np.load(HERE/'figure_data.npz');cats=read('catalog.json');conditions=read('conditions.json');original=json.loads((source/'runs_analysis.json').read_text());conf=np.load(source/'confirmations.npz');stats=json.loads((source/'initial_statistics.json').read_text());statsbyid={r['id']:r for r in stats};checked=0;frames=0
  for path,digest in provenance['source_hashes'].items():assert sha(path)==digest,path
  # Every screen endpoint and final32 mask frames are checked, not a chosen subset.
  for path in sorted((source/'screen').glob('*.npz')):
    raw=np.load(path);masks=np.unpackbits(raw['tail_masks'],axis=-1,count=576).reshape(32,len(raw['ids']),24,24);counts=masks.sum((2,3));assert np.array_equal(counts,raw['tail_metrics'][:,:,0])
    assert np.array_equal(raw['tail_metrics'],z['screen_tail_metrics'][:,raw['ids']])
    for j,i0 in enumerate(raw['ids']):
      i=int(i0);r=original[i];assert np.array_equal(masks[-1,j],z['screen_final_masks'][i]);aligned=np.roll(masks[-1,j],r['screen']['alignment_shift'],(0,1));key=np.packbits(aligned).tobytes().hex();assert key==r['screen']['canonical_key'];ci=next(k for k,c in enumerate(cats) if c['id']==r['screen']['mask_class']);assert np.array_equal(aligned,z['catalog_masks'][ci]);assert int(raw['horizon'][j])==r['screen_horizon'];checked+=1
    frames+=len(raw['ids'])*32
  assert checked==1120 and len(cats)==109 and sum(c['count'] for c in cats)==1120
  assert sum(r['screen']['exact_F'] for r in original)==0;assert sum(r['screen']['complete_F_with_extra'] for r in original)==23
  for c in conditions:
    group=[r for r in original if r['condition']==c['condition']];assert len(group)==c['n'];assert dict(Counter(r['screen']['category'] for r in group))==c['counts']
    summary=next(s for s in read('condition_statistics.json') if s['condition']==c['condition']);ss=[statsbyid[r['id']] for r in group]
    for key in ['mean','variance','fraction_outside4']:
      expected=np.mean([s[key] for s in ss]);assert np.isclose(summary['outside4' if key=='fraction_outside4' else key],expected,rtol=1e-14,atol=1e-20)
  assert sum(c['n'] for c in conditions)==1120
  initial=np.load(source/'starts.npz')['h'];indices=[int(str(id)[1:]) for id in conf['ids']];assert np.array_equal(initial[indices].astype(np.float64),conf['initial']);assert np.array_equal(conf['states'][0],conf['initial'])
  assert np.array_equal(z['all_metrics'],conf['metrics']) and np.array_equal(z['all_tail_metrics'],conf['tail_metrics']);assert len(z['times'])==15
  for j,i in enumerate(z['selected_indices']):
    assert str(conf['ids'][i])==str(z['selected_ids'][j]);assert np.array_equal(z['selected_states'][:,j],conf['states'][:,i]);assert np.array_equal(z['selected_masks'][:,j],np.unpackbits(conf['packed_masks'][:,i],axis=-1,count=576).reshape(15,24,24));assert np.array_equal(z['selected_states'][:,j]@z['readout_w']+z['readout_b']>0,z['selected_masks'][:,j])
  tails=np.unpackbits(conf['tail_masks'],axis=-1,count=576);assert np.array_equal(tails.sum(-1),conf['tail_metrics'][:,:,0]);rows=read('confirmation_rows.json')
  for j,r in enumerate(rows):
    tail=conf['tail_metrics'][:,j];stationary=bool(np.all(tail[:,1]<=1e-10)&np.all(tail[:,4]<=1e-8));assert stationary==(r['final_category']!='unresolved');assert r['last32_RMS_max']==tail[:,1].max();assert r['last32_component_max']==tail[:,4].max();assert r['last32_mask_changes']==tail[:,3].sum()
    oldmask=z['screen_final_masks'][int(r['id'][1:])];timeindex=list(conf['times']).index(r['screen_horizon']);same=np.unpackbits(conf['packed_masks'][timeindex,j],count=576).reshape(24,24);end=np.unpackbits(conf['packed_masks'][-1,j],count=576).reshape(24,24);assert r['same_horizon_mask_difference']==np.count_nonzero(oldmask!=same);assert r['screen_end_vs10000_mask_difference']==np.count_nonzero(oldmask!=end)
  assert Counter(r['final_category'] for r in rows)==Counter(W=8,stationary_nonwhite=7,unresolved=33);assert sum(r['same_horizon_mask_difference']>0 for r in rows)==3;assert sum(r['screen_end_vs10000_mask_difference']>0 for r in rows)==36
  figures=[]
  for name,pages in [('Fig_7',1),('Fig_S17',4),('Fig_S18',1),('Fig_S19',1)]:
    doc=fitz.open(str(HERE/(name+'.pdf')));assert len(doc)==pages
    for page in doc:
      assert len(page.get_images())==0;assert abs(page.rect.width*25.4/72-180)<.01
      for block in page.get_text('dict')['blocks']:
        for line in block.get('lines',[]):
          for span in line.get('spans',[]):assert span['bbox'][0]>=-1 and span['bbox'][2]<=page.rect.width+1,(name,span['text'])
    stems=[name] if pages==1 else [f'{name}_page_{i:02d}' for i in range(1,5)]
    for stem in stems:
      assert '<image' not in (HERE/(stem+'.svg')).read_text(encoding='utf-8');image=Image.open(HERE/(stem+'.png'));assert all(abs(d-360)<.1 for d in image.info['dpi'])
    figures.append(dict(name=name,pages=pages,width_mm=180,PNG_dpi=360,vector_labels_and_masks=True,sha256=sha(HERE/(name+'.pdf'))))
  inputs=read('document_inputs.json');latex=project.parent/'PAPER MG1/LATEX';docs={}
  for name,meta in inputs.items():
    old=(latex/name).read_bytes();new=(HERE/'latex_review'/name).read_bytes();assert sha(latex/name)==meta['original_sha256'];assert sha(HERE/'latex_review'/name)==meta['updated_sha256'];prefix,suffix=old.split(b'\\end{document}');assert new.startswith(prefix) and new.endswith(b'\\end{document}'+suffix)
    log=(HERE/'latex_review'/Path(name).with_suffix('.log')).read_text(errors='replace');assert 'undefined references' not in log and 'Error:' not in log
    oldlog=(latex/Path(name).with_suffix('.log')).read_text(errors='replace');pattern=r'Float too large for page by ([0-9.]+)pt';assert re.findall(pattern,log)==re.findall(pattern,oldlog),(name,'new oversized float')
    docs[name]=dict(existing_bytes_preserved=True,no_new_oversized_float_or_reference_error=True,existing_float_warnings_pt=re.findall(pattern,oldlog))
  result=dict(passed=True,source_hashes_unchanged=len(provenance['source_hashes']),screen_trials=checked,screen_tail_masks_checked=frames,all109_canonical_masks_and_frequencies_checked=True,all28_condition_sizes_and_counts_checked=True,all48_starts_exact=True,all48_actual_activity_and_stationarity_windows_checked=True,selected_masks_absolute_coordinates=True,selected_affine_readout_masks_exact=True,activity_samples=15,activity_interpolation=False,screen_exact_F=0,screen_F_with_extra=23,confirmed_counts=dict(W=8,stationary_nonwhite=7,unresolved=33),mask_difference_same_time=3,mask_difference_unequal_endtimes=36,figures=figures,documents=docs,new_simulations=0,new_training=0,script_sha256={p.name:sha(p) for p in HERE.glob('*.py')})
  (HERE/'verification.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))

if __name__=='__main__':
  main()
