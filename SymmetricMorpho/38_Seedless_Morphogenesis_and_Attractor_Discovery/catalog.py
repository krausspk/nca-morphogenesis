"""Exact toroidal masks, full-state comparisons, bounded confirmation selection."""
from collections import Counter
from common import *

def templates():
  W,F,target=roots()
  shifts=[(dr,dc) for dr in range(24) for dc in range(24)]
  masks=np.array([np.roll(target,s,(0,1)) for s in shifts])
  return shifts,masks

def shape_info(mask):
  shifts,targets=templates();black=int(mask.sum())
  overlap=(targets&mask).sum((1,2));best=int(np.argmax(overlap))
  exact=np.flatnonzero((targets==mask).all((1,2)))
  contained=np.flatnonzero(overlap==20)
  union=targets[contained].any(0) if len(contained) else np.zeros((24,24),bool)
  uncovered=mask.copy();chosen=[]
  for _ in range(len(contained)):
    if not uncovered.any():
      break
    gain=(targets[contained]&uncovered).sum((1,2));j=int(np.argmax(gain))
    if gain[j]==0:
      break
    pick=int(contained[j]);chosen.append(pick);uncovered&=~targets[pick]
  cov=targets[chosen].sum(0) if chosen else np.zeros((24,24))
  precision=float(overlap[best]/black) if black else 0.;recall=float(overlap[best]/20)
  return dict(black=black,exact_F=bool(len(exact)),F_shift=list(shifts[int(exact[0])]) if len(exact) else None,best_shift=list(shifts[best]),best_overlap=int(overlap[best]),precision=precision,recall=recall,fragment=bool(not len(contained) and precision>=.5 and recall>=.5),contains_complete_F=bool(len(contained)),complete_F_with_extra=bool(len(contained) and not len(exact)),contained_F_placements=[list(shifts[i]) for i in contained],greedy_union_placements=[list(shifts[i]) for i in chosen],union_equals_mask=bool(black and np.array_equal(union,mask)),union_extra_pixels=int((union&~mask).sum()),union_missing_pixels=int((mask&~union).sum()),greedy_overlap_pixels=int((cov>1).sum()),multiple_complete_template_cover=bool(len(chosen)>=2 and np.array_equal(union,mask)))

def load_screen():
  parts=[np.load(p) for p in sorted((ROOT/'screen').glob('b*.npz'))]
  return {name:np.concatenate([p[name] for p in parts],axis=1 if name in ['metrics','packed_masks','tail_metrics','tail_masks'] else 0) for name in ['ids','final','horizon','metrics','packed_masks','tail_metrics','tail_masks']}

def describe(h,mask,tail,precision):
  W,F,target=roots();info=shape_info(mask)
  rms,inf,shift=periodic_rms(h.astype(np.float64),F)
  tol=(1e-5,1e-3) if precision==32 else (1e-10,1e-8)
  stat=(1e-6,1e-4) if precision==32 else (1e-10,1e-8)
  stationary=bool(((tail[:,1]<=stat[0])&(tail[:,4]<=stat[1])).all())
  whiteknown=bool(not mask.any() and ((tail[:,2]<=tol[0])&(tail[:,5]<=tol[1])).all())
  if whiteknown:
    category='W'
  elif info['exact_F']:
    category='exact_F_mask'
  elif stationary:
    category='stationary_nonwhite' if mask.any() else 'stationary_white_other'
  else:
    category='unresolved'
  key,align=canonical(mask)
  return dict(category=category,stationary=stationary,canonical_key=key,alignment_shift=align,root_F_min_RMS=rms,root_F_min_inf=inf,root_F_best_shift=shift,F_root_endpoint_match=bool(info['exact_F'] and rms<=tol[0] and inf<=tol[1]),last32_step_RMS_max=float(tail[:,1].max()),last32_step_inf_max=float(tail[:,4].max()),last32_mask_changes=int(tail[:,3].sum()),**info)

def main():
  assert (ROOT/'screen_complete.json').exists() and not (ROOT/'catalog_screen.json').exists()
  records=json.loads((ROOT/'runs_plan.json').read_text());data=load_screen();rows=[]
  mask_cache={};reference={}
  for id in json.loads((ROOT/'plan.json').read_text())['Task37_reference_ids']:
    z=np.load(REF/'trajectories'/f'{id}.npz');mask=np.unpackbits(z['packed_masks'][-1]).reshape(24,24).astype(bool)
    key,_=canonical(mask);reference.setdefault(key,[]).append((id,z['final']))
  for i,r in enumerate(records):
    h=data['final'][i];mask=np.unpackbits(data['tail_masks'][-1,i]).reshape(24,24).astype(bool)
    info=describe(h,mask,data['tail_metrics'][:,i],32)
    refmatches=[]
    for id,ref in reference.get(info['canonical_key'],[]):
      rms,inf,shift=periodic_rms(h.astype(np.float64),ref)
      refmatches.append(dict(id=id,RMS=rms,infinity=inf,shift=shift))
    info['Task37_closest']=min(refmatches,key=lambda x:x['RMS']) if refmatches else None
    rows.append(dict(**r,screen_horizon=int(data['horizon'][i]),screen=info))
  groups={}
  for r in rows:
    groups.setdefault(r['screen']['canonical_key'],[]).append(r)
  ordered=sorted(groups.items(),key=lambda kv:(-len(kv[1]),kv[1][0]['id']))
  catalog=[]
  for n,(key,members) in enumerate(ordered):
    label=f'C{n:03d}';micros=[]
    for r in members:
      r['screen']['mask_class']=label;h=data['final'][int(r['id'][1:])]
      for j,rep in enumerate(micros):
        rms,inf,shift=periodic_rms(h.astype(np.float64),data['final'][int(rep[1:])].astype(np.float64))
        if rms<=1e-4:
          r['screen']['micro_class']=f'{label}.m{j:03d}';r['screen']['micro_representative_RMS']=rms;break
      else:
        micros.append(r['id']);r['screen']['micro_class']=f'{label}.m{len(micros)-1:03d}';r['screen']['micro_representative_RMS']=0.
    catalog.append(dict(id=label,canonical_key=key,count=len(members),representative=members[0]['id'],condition=members[0]['condition'],run_ids=[r['id'] for r in members],micro_representatives=micros,screen_category_counts=dict(Counter(r['screen']['category'] for r in members)),black=members[0]['screen']['black'],exact_F=members[0]['screen']['exact_F']))
  write('catalog_screen.json',catalog);write('runs_screen.json',rows)
  selected=[f'r{k:04d}' for k in range(8)]
  unresolved=[r['id'] for r in rows if r['screen']['category']=='unresolved'][:4]
  selected+=unresolved
  selected=list(dict.fromkeys(selected))
  nonwhite=[c for c in catalog if c['black']>0]
  nonwhite.sort(key=lambda c:(not c['exact_F'],-c['count'],c['representative']))
  for c in nonwhite:
    if len(selected)>=48:
      break
    if c['representative'] not in selected:
      selected.append(c['representative'])
  for r in rows:
    if r['screen']['exact_F'] and r['id'] not in selected and len(selected)<48:
      selected.append(r['id'])
  for c in nonwhite:
    for id in c['run_ids'][:3]:
      if id not in selected and len(selected)<48:
        selected.append(id)
  selected=list(dict.fromkeys(selected))
  write('confirmation_selection.json',dict(ids=selected,cap=48,baseline_ids=[f'r{k:04d}' for k in range(8)],unresolved_sample=unresolved,selected_nonwhite_classes=[c['id'] for c in nonwhite if any(id in selected for id in c['run_ids'])],unconfirmed_nonwhite_classes=[c['id'] for c in nonwhite if not any(id in selected for id in c['run_ids'])],unconfirmed_exact_F_ids=[r['id'] for r in rows if r['screen']['exact_F'] and r['id'] not in selected],reason='frozen frequency/firstID selection; no rejection of starts'))
  print('Screen categories',Counter(r['screen']['category'] for r in rows),'classes',len(catalog),'confirmations',len(selected),flush=True)

if __name__=='__main__':
  main()
