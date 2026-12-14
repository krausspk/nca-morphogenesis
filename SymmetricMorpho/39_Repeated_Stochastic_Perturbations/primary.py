"""Full paired float64 sweep. Atomic per-batch archives and explicit safe resume."""
import argparse
from collections import Counter
from common import *

EVENT_COLS=['local_run','t','site','pulse_norm','dF_plus','D_plus','site_logit_pre','site_logit_plus']

def one_step(m,h,t,records,schedule,W,F,target):
  fl,ints,mask=metrics(m,h,W,F,target);event=np.empty((0,8))
  if t<DRIVE:
    ids,rr,cc,old,delta=apply_pulse(m,h,t,records,schedule,F,target)
    if len(ids):
      hp=h[ids];plus=(hp-F).square().mean((1,2,3)).sqrt().numpy();dplus=((m.logits(hp)>0)!=target).sum((1,2)).numpy()
      prelog=m.readout(old).flatten().numpy();postlog=m.readout(h[ids,rr,cc]).flatten().numpy()
      event=np.column_stack((ids,np.full(len(ids),t),rr*24+cc,delta.norm(dim=1).numpy(),plus,dplus,prelog,postlog))
  else:
    ids=np.array([],dtype=int)
  nxt=G(m,h);step=nxt-h
  if len(ids):
    step[ids,rr,cc]=nxt[ids,rr,cc]-old
  fl=np.column_stack((fl,step.square().mean((1,2,3)).sqrt().numpy(),step.abs().amax((1,2,3)).numpy()))
  return nxt,fl,ints,mask,event

def partial_report(completed,allrecords,started):
  counts=Counter(r['final']['outcome'] for r in completed)
  text='# Task39 — Zwischenstand\n\n**epistemic_status: observation (partial)**\n\n'
  text+=f'Abgeschlossene Läufe: {len(completed)}/{len(allrecords)}, davon {sum(r["kind"]=="primary" for r in completed)}/672 primär. Endkategorien bisher: {dict(counts)}.\n\n'
  text+='Die gesamte Kohorte bleibt vorab festgelegt. Noch offene Parameterzellen sind keine negativen Ergebnisse. Vollständige Auswertung und Abbildungen folgen nach dem Sweep.\n'
  (ROOT/'PARTIAL_RESULTS.md').write_text(text,encoding='utf-8');(ROOT/'ERGEBNISSE.md').write_text(text,encoding='utf-8')
  write('progress.json',dict(completed=len(completed),total=len(allrecords),outcomes=dict(counts),elapsed_seconds=time.time()-started,resources=safe()))

def main(resume=False):
  plan=json.loads((ROOT/'plan.json').read_text());torch.set_num_threads(plan['CPU']['threads']);torch.use_deterministic_algorithms(True)
  records=json.loads((ROOT/'runs_plan.json').read_text());schedule={k:v for k,v in np.load(ROOT/'pulse_schedules.npz').items()};Wn,Fn,tn=roots();W=torch.from_numpy(Wn);F=torch.from_numpy(Fn);target=torch.from_numpy(tn);m=model_for()
  marker=ROOT/'PRIMARY_STARTED.json'
  if marker.exists():
    assert resume
    startdata=json.loads(marker.read_text())
    assert startdata['plan_sha256']==sha(ROOT/'plan.json') and startdata['common_sha256']==sha(ROOT/'common.py')
    if startdata['primary_code_sha256']!=sha(ROOT/'primary.py'):
      recovery=json.loads((ROOT/'IO_CACHE_RECOVERY.json').read_text())
      assert recovery['original_code_sha256']==startdata['primary_code_sha256'] and recovery['cached_code_sha256']==sha(ROOT/'primary.py') and recovery['one_step_source_unchanged']
  else:
    startdata=dict(time=time.time(),plan_sha256=sha(ROOT/'plan.json'),primary_code_sha256=sha(ROOT/'primary.py'),common_sha256=sha(ROOT/'common.py'),model_sha256=sha(ROOT/'model.py'))
    write('PRIMARY_STARTED.json',startdata);(ROOT/'batches').mkdir();(ROOT/'checkpoints').mkdir()
  started=startdata['time'];completed=[];B=plan['CPU']['batch']
  for b,begin in enumerate(range(0,len(records),B)):
    out=ROOT/f'batches/b{b:03d}.npz';meta=ROOT/f'batches/b{b:03d}.json';checkpoint=ROOT/f'checkpoints/b{b:03d}.npz'
    if meta.exists():
      old=json.loads(meta.read_text());assert sha(out)==old['archive_sha256'];completed+=old['records'];continue
    batch=records[begin:begin+B];N=len(batch);h=F[None].repeat(N,1,1,1)
    floats=np.full((MAX_END+1,N,6),np.nan);integers=np.full((MAX_END+1,N,3),-1,np.int16)
    final=np.full((N,24,24,16),np.nan);horizons=np.zeros(N,np.int64);ringh=np.zeros((32,N,24,24,16));events=[]
    fixed_labels=[None]*N;final_labels=[None]*N;t0=0
    if checkpoint.exists():
      c=np.load(checkpoint);h=torch.from_numpy(c['next_h']);t0=int(c['next_t']);floats=c['floats'].copy();integers=c['integers'].copy();final=c['final'].copy();horizons=c['horizons'].copy();ringh=c['ringh'].copy();events=[c['events']]
      labels=json.loads(str(c['labels']));fixed_labels=labels['fixed'];final_labels=labels['final']
    batch_start=time.monotonic()
    for t in range(t0,MAX_END+1):
      if t%256==0:
        assert time.time()-started<14400,'Four-hour task limit; checkpointed progress retained'
      ringh[t%32]=h.numpy()
      nxt,fl,ints,mask,event=one_step(m,h,t,batch,schedule,W,F,target)
      floats[t]=fl;integers[t]=ints
      if len(event):
        events.append(event)
      if t in [BASE_END,MAX_END]:
        index=np.arange(t-31,t+1)%32
        for j in range(N):
          if horizons[j]:
            continue
          label=return_label(floats[t-31:t+1,j],ringh[index,j],h[j].numpy(),mask[j],Fn,tn)
          if t==BASE_END:
            fixed_labels[j]=label
          if label['outcome']!='unresolved' or t==MAX_END:
            horizons[j]=t;final[j]=h[j].numpy();final_labels[j]=label
        if horizons.all():
          break
      if t and t%1024==0:
        save(f'checkpoints/b{b:03d}.npz',next_h=nxt.numpy(),next_t=np.array(t+1),floats=floats,integers=integers,final=final,horizons=horizons,ringh=ringh,events=np.concatenate(events) if events else np.empty((0,8)),labels=np.array(json.dumps(dict(fixed=fixed_labels,final=final_labels))))
      h=nxt
    length=int(horizons.max())+1;floats=floats[:length];integers=integers[:length]
    for j,end in enumerate(horizons):
      floats[end+1:,j]=np.nan;integers[end+1:,j]=-1
    ev=np.concatenate(events) if events else np.empty((0,8))
    save(f'batches/b{b:03d}.npz',ids=np.array([r['id'] for r in batch]),floats=floats,integers=integers,horizon=horizons,final=final,events=ev,float_columns=np.array(FLOAT_COLS),integer_columns=np.array(INT_COLS),event_columns=np.array(EVENT_COLS))
    results=[dict(**r,horizon=int(horizons[j]),recovery_horizon=int(horizons[j]-DRIVE),fixed=fixed_labels[j],final=final_labels[j],batch=b,local_index=j) for j,r in enumerate(batch)]
    write(f'batches/b{b:03d}.json',dict(archive_sha256=sha(out),records=results,seconds=time.monotonic()-batch_start,code_sha256=sha(ROOT/'primary.py')))
    if checkpoint.exists():
      checkpoint.unlink()
    completed+=results;partial_report(completed,records,started)
    print('batch',b,'complete',len(completed),'/',len(records),'elapsed',round(time.time()-started,1),'outcomes',dict(Counter(r['final']['outcome'] for r in results)),flush=True)
  write('runs_completed.json',completed);write('primary_complete.json',dict(completed=True,runs=len(completed),seconds=time.time()-started,resources=safe()))

if __name__=='__main__':
  p=argparse.ArgumentParser();p.add_argument('--resume',action='store_true');main(p.parse_args().resume)
