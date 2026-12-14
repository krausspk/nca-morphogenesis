"""Deterministic float32 screening with exact stored starts and restart checkpoints."""
import argparse
from common import *

def main(resume=False):
  torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
  torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.benchmark=False
  plan=json.loads((ROOT/'plan.json').read_text());records=json.loads((ROOT/'runs_plan.json').read_text());safe()
  if (ROOT/'SCREEN_STARTED.json').exists():
    assert resume,'Explicit --resume required for interrupted job'
    marker=json.loads((ROOT/'SCREEN_STARTED.json').read_text())
    assert marker['plan_sha256']==sha(ROOT/'plan.json') and marker['code_sha256']==sha(ROOT/'screen.py')
  else:
    write('SCREEN_STARTED.json',dict(plan_sha256=sha(ROOT/'plan.json'),code_sha256=sha(ROOT/'screen.py'),common_sha256=sha(ROOT/'common.py'),time=time.time()))
    (ROOT/'screen').mkdir();(ROOT/'checkpoints').mkdir()
    h0=np.stack([generate(r) for r in records]);save('starts.npz',h=h0)
    write('initial_statistics.json',[dict(id=r['id'],**initial_stats(h)) for r,h in zip(records,h0)])
  h0=np.load(ROOT/'starts.npz')['h'];device=plan['device'];m=model_for(torch.float32,device);W,F,target=roots();w=torch.tensor(W,dtype=torch.float32,device=device)
  start=time.monotonic()
  for b,begin in enumerate(range(0,len(records),64)):
    out=ROOT/f'screen/b{b:02d}.npz';check=ROOT/f'checkpoints/b{b:02d}.npz'
    if out.exists():
      continue
    ids=np.arange(begin,min(begin+64,len(records)));N=len(ids)
    samples=np.full((len(TIMES),N,6),np.nan);packs=np.zeros((len(TIMES),N,72),np.uint8)
    ring=np.zeros((32,N,6));ringm=np.zeros((32,N,72),np.uint8)
    finals=np.zeros((N,24,24,16),np.float32);horizons=np.zeros(N,np.int64);tails=np.zeros((32,N,6));tailm=np.zeros((32,N,72),np.uint8)
    h=torch.tensor(h0[ids],device=device);prev=m.logits(h)>0;begin_t=0
    if check.exists():
      c=np.load(check);h=torch.tensor(c['next_h'],device=device);begin_t=int(c['next_t']);prev=torch.tensor(c['previous_mask'],device=device)
      samples,packs,ring,ringm,finals,horizons,tails,tailm=[c[k].copy() for k in ['samples','packs','ring','ringm','finals','horizons','tails','tailm']]
    for t in range(begin_t,4097):
      assert time.time()-json.loads((ROOT/'SCREEN_STARTED.json').read_text())['time']<14400,'4hour compute budget'
      nxt=G(m,h);mask=m.logits(h)>0;step=nxt-h;dw=h-w
      a=torch.stack((mask.sum((1,2)),step.square().mean((1,2,3)).sqrt(),dw.square().mean((1,2,3)).sqrt(),(mask!=prev).sum((1,2)),step.abs().amax((1,2,3)),dw.abs().amax((1,2,3))),dim=1).cpu().numpy().astype(np.float64)
      packed=np.packbits(mask.cpu().numpy().reshape(N,576),axis=1);ring[t%32]=a;ringm[t%32]=packed
      if t in TIMES:
        k=TIMES.index(t);samples[k]=a;packs[k]=packed
      if t in [1024,4096]:
        idx=(np.arange(t-31,t+1)%32)
        stationary=((ring[idx,:,1]<=1e-6)&(ring[idx,:,4]<=1e-4)).all(0)
        known=((ring[idx,:,2]<=1e-5)&(ring[idx,:,5]<=1e-3)).all(0)
        done=(horizons==0)&(stationary|known| (t==4096))
        finals[done]=h[done].cpu().numpy();horizons[done]=t;tails[:,done]=ring[idx][:,done];tailm[:,done]=ringm[idx][:,done]
        if (horizons>0).all():
          break
      if t%256==0 and t<4096:
        save(f'checkpoints/b{b:02d}.npz',next_h=nxt.cpu().numpy(),next_t=np.array(t+1),previous_mask=mask.cpu().numpy(),samples=samples,packs=packs,ring=ring,ringm=ringm,finals=finals,horizons=horizons,tails=tails,tailm=tailm)
      h=nxt;prev=mask
    for j,end in enumerate(horizons):
      invalid=np.array(TIMES)>end;samples[invalid,j]=np.nan;packs[invalid,j]=0
    save(f'screen/b{b:02d}.npz',ids=ids,final=finals,horizon=horizons,times=np.array(TIMES),metrics=samples,packed_masks=packs,tail_metrics=tails,tail_masks=tailm,columns=np.array(COLS))
    # Keep only the final restart checkpoint per batch, not redundant state copies.
    if check.exists():
      check.unlink()
    write('screen_progress.json',dict(completed=int(ids[-1]+1),total=len(records),elapsed_seconds=time.monotonic()-start,resources=safe()))
    print('batch',b,'completed',int(ids[-1]+1),'horizons',np.unique(horizons,return_counts=True),'seconds',round(time.monotonic()-start,1),flush=True)
  write('screen_complete.json',dict(completed=True,runs=len(records),seconds=time.monotonic()-start,resources=safe()))

if __name__=='__main__':
  parser=argparse.ArgumentParser();parser.add_argument('--resume',action='store_true');main(parser.parse_args().resume)
