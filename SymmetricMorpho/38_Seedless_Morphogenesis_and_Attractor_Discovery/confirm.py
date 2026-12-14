"""At most48 independent original CPU float64 replays from exact archived starts."""
import argparse
from common import *
from catalog import describe

def main(resume=False):
  torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
  selection=json.loads((ROOT/'confirmation_selection.json').read_text());ids=selection['ids'];N=len(ids)
  assert N<=48 and not (ROOT/'confirmation_complete.json').exists()
  starts=np.load(ROOT/'starts.npz')['h'][[int(i[1:]) for i in ids]].astype(np.float64)
  marker=ROOT/'CONFIRM_STARTED.json'
  if marker.exists():
    assert resume and json.loads(marker.read_text())['code_sha256']==sha(ROOT/'confirm.py')
  else:
    write('CONFIRM_STARTED.json',dict(code_sha256=sha(ROOT/'confirm.py'),ids=ids,time=time.time(),initial_sha256=sha(ROOT/'starts.npz')))
    (ROOT/'confirm').mkdir()
  m=model_for();W,F,target=roots();w=torch.from_numpy(W)
  h=torch.from_numpy(starts.copy());prev=m.logits(h)>0;begin=0
  metrics=np.zeros((len(TIMES),N,6));packs=np.zeros((len(TIMES),N,72),np.uint8)
  states=np.zeros((len(TIMES),N,24,24,16));ring=np.zeros((32,N,6));ringm=np.zeros((32,N,72),np.uint8);ringh=np.zeros((32,N,24,24,16))
  check=ROOT/'confirm/checkpoint.npz'
  if check.exists():
    z=np.load(check);h=torch.from_numpy(z['next_h']);prev=torch.from_numpy(z['previous_mask']);begin=int(z['next_t'])
    metrics,packs,states,ring,ringm,ringh=[z[k].copy() for k in ['metrics','packs','states','ring','ringm','ringh']]
  start=time.monotonic()
  for t in range(begin,10001):
    assert time.time()-json.loads((ROOT/'SCREEN_STARTED.json').read_text())['time']<14400
    nxt=G(m,h);mask=m.logits(h)>0;step=nxt-h;dw=h-w
    a=torch.stack((mask.sum((1,2)),step.square().mean((1,2,3)).sqrt(),dw.square().mean((1,2,3)).sqrt(),(mask!=prev).sum((1,2)),step.abs().amax((1,2,3)),dw.abs().amax((1,2,3))),dim=1).numpy()
    packed=np.packbits(mask.numpy().reshape(N,576),axis=1);ring[t%32]=a;ringm[t%32]=packed;ringh[t%32]=h.numpy()
    if t in TIMES:
      k=TIMES.index(t);metrics[k]=a;packs[k]=packed;states[k]=h.numpy()
    if t and t%1024==0:
      save('confirm/checkpoint.npz',next_h=nxt.numpy(),previous_mask=mask.numpy(),next_t=np.array(t+1),metrics=metrics,packs=packs,states=states,ring=ring,ringm=ringm,ringh=ringh)
      print('float64',t,'N',N,'seconds',round(time.monotonic()-start,1),flush=True)
    h=nxt;prev=mask
  idx=np.arange(10000-31,10001)%32
  tail=ring[idx];tailmask=ringm[idx];tailh=ringh[idx]
  save('confirmations.npz',ids=np.array(ids),times=np.array(TIMES),initial=starts,final=states[-1],metrics=metrics,packed_masks=packs,states=states,tail_metrics=tail,tail_masks=tailmask,tail_states=tailh,columns=np.array(COLS))
  rows=[]
  for j,id in enumerate(ids):
    mask=np.unpackbits(tailmask[-1,j]).reshape(24,24).astype(bool)
    info=describe(states[-1,j],mask,tail[:,j],64)
    matches=[]
    if info['exact_F']:
      shift=info['F_shift'];d=tailh[:,j]-np.roll(F,shift,(0,1))
      matches=((np.sqrt(np.mean(d*d,(1,2,3)))<=1e-10)&(abs(d).max((1,2,3))<=1e-8)).tolist()
    info['F_root_full32_match']=bool(matches and all(matches))
    info['known_root']='W' if info['category']=='W' else ('translated_F0' if info['F_root_full32_match'] else None)
    info['stationarity_sensitivity']={name:bool(((tail[:,j,1]<=rms)&(tail[:,j,4]<=inf)).all()) for name,rms,inf in [('loose',1e-9,1e-7),('primary',1e-10,1e-8),('strict',1e-11,1e-9)]}
    rows.append(dict(id=id,horizon=10000,confirmation=info))
  write('runs_confirmed.json',rows)
  if check.exists():
    check.unlink()
  write('confirmation_complete.json',dict(completed=True,runs=N,horizon=10000,seconds=time.monotonic()-start,archive_sha256=sha(ROOT/'confirmations.npz'),resources=safe()))
  print('All confirmations completed',N,flush=True)

if __name__=='__main__':
  parser=argparse.ArgumentParser();parser.add_argument('--resume',action='store_true');main(parser.parse_args().resume)
