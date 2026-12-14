"""Bounded deterministic basin scan; compact scalar records, no dense trajectories."""
from collections import deque
import csv
import json
import time
import numpy as np
import torch
from common import *

torch.set_num_threads(2)
torch.use_deterministic_algorithms(True)

def classify(a):
  for k,name in enumerate(['W','F0']):
    if len(a)>=32 and ((a[-32:,k]<=1e-10)&(a[-32:,k+2]<=1e-8)).all():
      return name
  return 'unresolved'

def describe(alpha,initial,final,metrics,masks,m,tail):
  a=np.asarray(metrics);packed=np.asarray(masks,dtype=np.uint8)
  outcome=classify(a);shift=None
  if outcome=='unresolved' and ((a[-32:,6]<=1e-10)&(a[-32:,11]<=1e-8)).all():
    W,F,target=roots()
    for dr in range(24):
      for dc in range(24):
        root=np.roll(F,(dr,dc),(0,1))
        d=final-root
        if np.sqrt(np.mean(d*d))<=1e-10 and abs(d).max()<=1e-8:
          delta=np.asarray(tail)-root
          if (np.sqrt(np.mean(delta*delta,axis=(1,2,3)))<=1e-10).all() and (abs(delta).max(axis=(1,2,3))<=1e-8).all():
            outcome='shifted_F_candidate';shift=[dr,dc]
            break
      if shift is not None:
        break
    if shift is None:
      outcome='other_stationary_candidate'
  sensitivity={}
  for name,(rms,inf) in [('loose',(1e-9,1e-7)),('primary',(1e-10,1e-8)),('strict',(1e-11,1e-9))]:
    sensitivity[name]=[root for k,root in enumerate(['W','F0']) if len(a)>=32 and ((a[-32:,k]<=rms)&(a[-32:,k+2]<=inf)).all()]
  first={}
  for k,root in enumerate(['W','F0']):
    good=a[:,4+k]==0
    bad=np.flatnonzero(~good)
    first[root]=int(bad[-1]+1) if len(bad) and bad[-1]<len(good)-1 else (0 if good.all() else None)
  last=packed[-512:]
  periods=[p for p in range(1,min(129,len(last)//2)) if np.array_equal(last[p:],last[:-p])]
  logits=m.logits(torch.from_numpy(initial[None])).numpy()[0]
  W,F,target=roots()
  ref=(1-alpha)*W+alpha*F
  return dict(alpha=float(alpha),outcome=outcome,shift=shift,horizon=len(a)-1,sensitivity=sensitivity,
    first_persistent_mask=first,initial=dict(rms_W=float(a[0,0]),rms_F0=float(a[0,1]),hamming_W=int(a[0,4]),hamming_F0=int(a[0,5]),minimum_absolute_logit=float(abs(logits).min()),interpolation_max_error=float(abs(initial-ref).max())),
    final=dict(zip(COLS,a[-1].tolist())),last512=dict(mask_changes=int(a[-512:,10].sum()),exact_mask_period_candidates=periods,step_rms_min=float(a[-512:,6].min()),step_rms_max=float(a[-512:,6].max())),
    stationary_candidate=outcome in ['other_stationary_candidate','shifted_F_candidate'])

def simulate(alphas,ids):
  m=model_for();W,F,target=roots();w=torch.from_numpy(W);f=torch.from_numpy(F);tar=torch.from_numpy(target)
  initial=np.stack([(1-a)*W+a*F for a in alphas])
  h=torch.from_numpy(initial.copy());active=list(range(len(alphas)))
  histories=[[] for _ in active];masks=[[] for _ in active];tails=[deque(maxlen=32) for _ in active]
  final=np.empty_like(initial);lastmask=(m.logits(h)>0)
  completed=[];start=time.time()
  for t in range(10001):
    nxt=G(m,h);log=m.logits(h);mask=log>0
    dw=h-w;df=h-f;step=nxt-h
    values=torch.stack((dw.square().mean((1,2,3)).sqrt(),df.square().mean((1,2,3)).sqrt(),dw.abs().amax((1,2,3)),df.abs().amax((1,2,3)),mask.sum((1,2)),(mask!=tar).sum((1,2)),step.square().mean((1,2,3)).sqrt(),(-log).amin((1,2)),torch.where(tar,log,-log).amin((1,2)),log.abs().amin((1,2)),(mask!=lastmask).sum((1,2)),step.abs().amax((1,2,3))),dim=1).numpy()
    packs=np.packbits(mask.numpy().reshape(len(active),576),axis=1)
    keep=[]
    for j,i in enumerate(active):
      histories[i].append(values[j]);masks[i].append(packs[j]);tails[i].append(h[j].numpy().copy())
      resolved=t>=31 and classify(np.asarray(histories[i][-32:]))!='unresolved'
      if resolved or t==10000:
        final[i]=h[j].numpy()
        rec=describe(alphas[i],initial[i],final[i],histories[i],masks[i],m,tails[i]);rec['id']=ids[i]
        save('trajectories/'+ids[i]+'.npz',alpha=np.float64(alphas[i]),initial=initial[i],final=final[i],metrics=np.asarray(histories[i]),packed_masks=np.asarray(masks[i]),columns=np.array(COLS),tail_states=np.asarray(tails[i]) if rec['stationary_candidate'] or rec['outcome']=='unresolved' else np.empty((0,24,24,16)))
        write('trajectories/'+ids[i]+'.json',rec);completed.append(rec)
        print(ids[i],format(alphas[i],'.17g'),rec['outcome'],t,flush=True)
      else:
        keep.append(j)
    if not keep:
      break
    h=nxt[keep];lastmask=mask[keep];active=[active[j] for j in keep]
    if t and t%512==0:
      print('progress',t,'active',len(active),'seconds',round(time.time()-start,1),flush=True)
  return sorted(completed,key=lambda r:r['alpha'])

def tabulate(name,rows):
  fields=['id','alpha','outcome','horizon','shift','first_mask_W','first_mask_F0','final_rms_W','final_rms_F0','final_inf_W','final_inf_F0','strict','loose']
  with (ROOT/name).open('w',newline='',encoding='utf-8') as f:
    writer=csv.DictWriter(f,fields,delimiter='\t');writer.writeheader()
    for r in rows:
      writer.writerow(dict(id=r['id'],alpha=format(r['alpha'],'.17g'),outcome=r['outcome'],horizon=r['horizon'],shift=r['shift'],first_mask_W=r['first_persistent_mask']['W'],first_mask_F0=r['first_persistent_mask']['F0'],final_rms_W=r['final']['rms_W'],final_rms_F0=r['final']['rms_F0'],final_inf_W=r['final']['inf_W'],final_inf_F0=r['final']['inf_F0'],strict=r['sensitivity']['strict'],loose=r['sensitivity']['loose']))

def refine(left,right,width,max_steps,prefix):
  history=[dict(left=left['id'],right=right['id'],width=right['alpha']-left['alpha'])];rows=[];reason='maximum_refinements'
  for n in range(max_steps):
    if right['alpha']-left['alpha']<=width:
      reason='target_width';break
    mid=(left['alpha']+right['alpha'])/2
    row=simulate([mid],[prefix+f'{n:02d}'])[0];rows.append(row)
    if row['outcome']==left['outcome']:
      left=row
    elif row['outcome']==right['outcome']:
      right=row
    else:
      reason='intervening_'+row['outcome']
      extras=simulate(np.linspace(left['alpha'],right['alpha'],18)[1:-1],[prefix+f'sub{k:02d}' for k in range(16)])
      rows+=extras
      ordered=sorted([left,right]+extras,key=lambda r:r['alpha'])
      pairs=[(a,b) for a,b in zip(ordered[:-1],ordered[1:]) if {a['outcome'],b['outcome']}=={left['outcome'],right['outcome']}]
      if pairs:
        left,right=min(pairs,key=lambda p:(p[1]['alpha']-p[0]['alpha'],p[0]['alpha']))
        history.append(dict(left=left['id'],right=right['id'],width=right['alpha']-left['alpha']))
      break
    history.append(dict(left=left['id'],right=right['id'],width=right['alpha']-left['alpha']))
  if right['alpha']-left['alpha']<=width:
    reason='target_width'
  return rows,dict(left=left['id'],right=right['id'],width=right['alpha']-left['alpha'],reason=reason,history=history)

def main():
  assert not (ROOT/'STARTED.json').exists()
  safe();(ROOT/'trajectories').mkdir()
  write('STARTED.json',dict(plan_sha256=sha(ROOT/'plan.json'),code={n:sha(ROOT/n) for n in ['experiment.py','common.py','model.py']}))
  plan=json.loads((ROOT/'plan.json').read_text());coarse=simulate(plan['coarse_alphas'],[f'c{k:03d}' for k in range(101)])
  write('coarse.json',coarse);tabulate('alpha_scan.tsv',coarse)
  transitions=[(a,b) for a,b in zip(coarse[:-1],coarse[1:]) if a['outcome']!='unresolved' and b['outcome']!='unresolved' and a['outcome']!=b['outcome']]
  write('coarse_transitions.json',[dict(left=a['id'],right=b['id'],outcomes=[a['outcome'],b['outcome']]) for a,b in transitions])
  primary=next(((a,b) for a,b in transitions if {a['outcome'],b['outcome']}=={'W','F0'}),None)
  extra=[];refinements=[]
  if primary:
    added,record=refine(*primary,1e-6,24,'p');extra+=added;record['kind']='primary';refinements.append(record)
  for j,(a,b) in enumerate([p for p in transitions if p!=primary][:2]):
    added,record=refine(a,b,1e-4,8,f'x{j}_');extra+=added;record['kind']='secondary';refinements.append(record)
  tabulate('refinement.tsv',extra);write('refinements.json',refinements)
  allrows=coarse+extra;write('all_runs.json',allrows)
  if primary:
    primary_record=refinements[0];pairs=primary_record['history']
  else:
    candidates=[(a,b) for a in allrows for b in allrows if a['outcome']=='W' and b['outcome']=='F0']
    if not candidates:
      write('scan_complete.json',dict(no_opposite_pair=True));return
    a,b=min(candidates,key=lambda p:abs(p[1]['alpha']-p[0]['alpha']));a,b=sorted((a,b),key=lambda r:r['alpha'])
    pairs=[dict(left=a['id'],right=b['id'],width=b['alpha']-a['alpha'])]
  identical=[]
  for pair in pairs:
    a=np.load(ROOT/'trajectories'/f"{pair['left']}.npz")['packed_masks'][0]
    b=np.load(ROOT/'trajectories'/f"{pair['right']}.npz")['packed_masks'][0]
    if np.array_equal(a,b):
      identical.append(pair)
  chosen=min(identical or pairs,key=lambda p:p['width'])
  write('selection.json',dict(primary=refinements[0] if primary else None,visual=chosen,identical_mask_prioritized=bool(identical),fallback_pairs=sorted(pairs,key=lambda p:p['width']),nearest_if_no_adjacent_primary=not bool(primary)))
  write('scan_complete.json',dict(completed=True,runs=len(allrows),resource=safe()))

if __name__=='__main__':
  main()
