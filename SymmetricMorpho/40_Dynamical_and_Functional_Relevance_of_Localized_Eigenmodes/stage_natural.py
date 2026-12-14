"""StageA natural excitation, nonlinear residuals, and full-vector predictions."""
import time,csv
import numpy as np
from scipy.sparse import load_npz
from common import *
def main():
  assert not (ROOT/'natural_status.json').exists();progress('natural','running');start=time.time();p=np.load(ROOT/'projectors.npz');audit=json.loads((ROOT/'projector_audit.json').read_text());J=load_npz(T35/'F0_jacobian.npz');W,F,target=arrays();m=model_for();record={};hook={};m.update[0].register_forward_hook(lambda module,inputs,output:hook.update(pre=output.detach().numpy()))
  raw=np.load(T34/'reconstruction64.npz');h=torch.from_numpy(raw['h_0'].reshape(16,24,24,16).copy());root=torch.from_numpy(F[None].copy());root_next=G(m,root).numpy()[0];pre_root=hook['pre'][0].copy();control=root.clone();archive_times=sorted(int(k[2:]) for k in raw.files if k.startswith('h_'));needed=set(PLAN['A']['prediction_starts']+PLAN['A']['spatial_times']+[128,256,512]);needed.update(t+s for t in PLAN['A']['prediction_starts'] for s in PLAN['A']['prediction_horizons']);states={};checks=[];rows=[];unitrows=[];control_rms=[];control_step=[]
  keys=['RMS','Hamming','infinity','E_absolute_RMS','E_denominator_RMS','E_relative_raw','ReLU_switches','P11_RMS','P11_remainder_RMS','P11_cross_RMS2','P11_orthogonal_overlap','P11_reconstruction_relative','P45_RMS','P45_remainder_RMS','P45_cross_RMS2','P45_orthogonal_overlap','P45_reconstruction_relative','unit_sum_reconstruction_relative'];series={k:np.empty((1025,8)) for k in keys}
  def measure(field,nextfield,pre,t,out):
    x=(field-F).reshape(8,9216).T;Jx=J@x;delta=(nextfield-root_next).reshape(8,9216).T;den=np.linalg.norm(delta,axis=0)/96;absolute=np.linalg.norm(delta-Jx,axis=0)/96;norm=np.linalg.norm(x,axis=0)/96;out['RMS']=norm;out['Hamming']=np.count_nonzero((field@m.readout.weight.detach().numpy().reshape(16)+m.readout.bias.item()>0)!=target,axis=(1,2));out['infinity']=abs(x).max(0);out['E_absolute_RMS']=absolute;out['E_denominator_RMS']=den;out['E_relative_raw']=np.divide(absolute,den,out=np.full(8,np.nan),where=den>0);out['ReLU_switches']=np.count_nonzero((pre>0)!=(pre_root>0),axis=(1,2,3))
    for label in ['P11','P45']:
      Q=p[label+'_Q'];D=p[label+'_D'];a=D@x;px=Q@a;other=x-px;out[label+'_RMS']=np.linalg.norm(a,axis=0)/96;out[label+'_remainder_RMS']=np.linalg.norm(other,axis=0)/96;out[label+'_cross_RMS2']=2*np.sum(px*other,axis=0)/9216;out[label+'_orthogonal_overlap']=np.divide(np.sum((Q.T@x)**2,axis=0),np.sum(x*x,axis=0),out=np.full(8,np.nan),where=np.sum(x*x,axis=0)>0);out[label+'_reconstruction_relative']=np.divide(np.linalg.norm(x-px-other,axis=0),np.linalg.norm(x,axis=0),out=np.full(8,np.nan),where=np.linalg.norm(x,axis=0)>0)
    summed=np.zeros_like(x)
    for u in range(9):
      label=f'U{u:02d}';a=p[label+'_D']@x;part=p[label+'_Q']@a;summed+=part
      for i in range(8):unitrows.append(dict(t=t,organism=i,unit=label,contribution_RMS=float(np.linalg.norm(part[:,i])/96),source='reconstructed' if t<=1024 else 'archived'))
    expected=p['P11_Q']@(p['P11_D']@x);out['unit_sum_reconstruction_relative']=np.divide(np.linalg.norm(summed-expected,axis=0),np.linalg.norm(expected,axis=0),out=np.full(8,np.nan),where=np.linalg.norm(expected,axis=0)>0)
  for t in range(1025):
    current=h.numpy().reshape(2,8,24,24,16)[1];next_h=G(m,h);pre=hook['pre'].reshape(2,8,24,24,64)[1];measured={};measure(current,next_h.numpy().reshape(2,8,24,24,16)[1],pre,t,measured)
    for k in keys:series[k][t]=measured[k]
    if t in needed:states[t]=current.copy()
    if t in archive_times:
      original=raw[f'h_{t}'][1];d=current-original;checks.append(dict(t=t,component_RMS=float(np.sqrt(np.mean(d*d))),maximum_component=float(abs(d).max()),bitwise=bool(np.array_equal(current,original))));assert checks[-1]['component_RMS']<=1e-9
    cn=G(m,control);control_rms.append(float(torch.sqrt(torch.mean((control-root)**2))));control_step.append(float(torch.sqrt(torch.mean((cn-control)**2))));control=cn;h=next_h
    if t%128==0:print('natural t',t,flush=True)
  floor=max(1e-13,100*max(control_rms+control_step));valid=(series['RMS']>floor)&(series['E_denominator_RMS']>floor);series['E_relative']=np.where(valid,series['E_relative_raw'],np.nan)
  archived=[]
  for t in archive_times:
    field=raw[f'h_{t}'][1];nextfield=G(m,torch.from_numpy(field.copy())).numpy();pre=hook['pre'].copy();measured={};measure(field,nextfield,pre,t,measured)
    for i in range(8):
      row=dict(t=t,organism=i,source='archived');row.update({k:float(v[i]) if np.isfinite(v[i]) else None for k,v in measured.items()});row['ratio_resolvable']=bool(measured['RMS'][i]>floor and measured['E_denominator_RMS'][i]>floor);archived.append(row)
  onset=[]
  for i in range(8):
    mask=series['Hamming'][:,i]==0;first=int(np.flatnonzero(mask)[0]) if mask.any() else -1;lastbad=np.flatnonzero(~mask);stable=int(lastbad[-1]+1) if mask[-1] else -1;out=dict(organism=i,first_exact=first,stable_exact_through1024=stable)
    for threshold,label in [(.01,'E01'),(.05,'E05')]:
      possible=[]
      for t in range(max(stable,0),1025):
        tail=series['E_relative'][t:,i];tail=tail[np.isfinite(tail)]
        if len(tail)>=8 and (tail<=threshold).all():possible.append(t);break
      out['linear_onset_'+label]=possible[0] if possible else None
    onset.append(out)
  pred=[]
  for t0 in PLAN['A']['prediction_starts']:
    x=(states[t0]-F).reshape(8,9216).T;predfull=x.copy();predslow={label:p[label+'_Q']@(p[label+'_D']@x) for label in ['P11','P45']}
    for s in range(1,129):
      predfull=J@predfull;predslow={label:J@x for label,x in predslow.items()}
      if s not in PLAN['A']['prediction_horizons']:continue
      actual=(states[t0+s]-F).reshape(8,9216).T;den=np.linalg.norm(actual,axis=0)/96
      for label,estimate in [('full',predfull)]+list(predslow.items()):
        err=np.linalg.norm(estimate-actual,axis=0)/96
        for i in range(8):pred.append(dict(t=t0,s=s,organism=i,prediction=label,actual_RMS=float(den[i]),absolute_error_RMS=float(err[i]),relative_error=float(err[i]/den[i]) if den[i]>floor else None))
  maps={}
  for t in PLAN['A']['spatial_times']:
    x=(states[t]-F).reshape(8,9216).T;maps[f'actual_{t}']=np.sum(x.T.reshape(8,24,24,16)**2,axis=-1)
    for label in ['P11','P45']:
      px=p[label+'_Q']@(p[label+'_D']@x);maps[f'{label}_{t}']=np.sum(px.T.reshape(8,24,24,16)**2,axis=-1)
  def table(name,rows):
    with (ROOT/name).open('w',newline='') as f:
      w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
  table('archive_metrics.csv',archived);table('natural_units.csv',unitrows);table('prediction_metrics.csv',pred)
  save('natural_series.npz',t=np.arange(1025),**series,control_RMS=np.array(control_rms),control_step_RMS=np.array(control_step));save('natural_selected_states.npz',times=np.array(sorted(states)),states=np.stack([states[t] for t in sorted(states)]));save('natural_spatial.npz',**maps)
  write('natural_results.json',dict(floor=floor,checkpoint_checks=checks,onsets=onset,archive_times=archive_times,prediction_rows=len(pred),projector_reliability={label:audit[label]['reliable'] for label in ['P11','P45']},ratio_definition='full-vector nonlinear residual; omit ratios below unperturbed-control floor',oblique_warning='squared oblique norms not additive fractions; cross term reported',seconds=time.time()-start));progress('natural','complete',seconds=time.time()-start);print('StageA natural complete',time.time()-start,flush=True)
if __name__=='__main__':main()
