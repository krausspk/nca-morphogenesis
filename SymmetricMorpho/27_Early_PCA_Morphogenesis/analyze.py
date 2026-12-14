"""Fixed-basis observational analysis plus four tiny prespecified linear classifiers."""
import csv
import json
import numpy as np
from prepare import ROOT,sha,write,CHECKPOINT,BASIS

def tsv(name,rows):
  with (ROOT/name).open('w',newline='',encoding='utf-8') as f:
    w=csv.DictWriter(f,list(rows[0]),delimiter='\t');w.writeheader();w.writerows(rows)
def read(name):
  with open(name,encoding='utf-8') as f:
    return list(csv.DictReader(f,delimiter='\t'))
def ix(u,v):
  return (v+6)*13+u+6
def first(on):
  return np.where(on.any(1),on.argmax(1),-1)
def mean_sd(v):
  return float(np.mean(v)),float(np.std(v,ddof=1))
def aggregate(rows,groupkeys,metrics):
  groups={}
  for row in rows:
    groups.setdefault(tuple(row[k] for k in groupkeys),[]).append(row)
  out=[]
  for combo,values in groups.items():
    row=dict(zip(groupkeys,combo));row['n_organisms']=len(values)
    for key in metrics:
      v=np.array([x[key] for x in values if x[key] is not None],dtype='float64')
      row[key+'_n']=len(v);row[key+'_mean']=float(v.mean()) if len(v) else None;row[key+'_sd']=float(v.std(ddof=1)) if len(v)>1 else None
    out.append(row)
  return out

def logistic(x,y):
  mean=x.mean(0);sd=x.std(0).clip(1e-6);xx=np.c_[(x-mean)/sd,np.ones(len(x))]
  weight=np.where(y>0,.5/y.sum(),.5/(len(y)-y.sum()))
  beta=np.zeros(xx.shape[1]);reg=np.diag([.01]*(xx.shape[1]-1)+[0]);history=[]
  def loss(v):
    eta=xx@v
    return float(weight@(np.logaddexp(0,eta)-y*eta)+.5*v@reg@v)
  for step in range(50):
    eta=xx@beta;p=1/(1+np.exp(-np.clip(eta,-60,60)))
    grad=xx.T@(weight*(p-y))+reg@beta
    history.append(dict(step=step,loss=loss(beta),max_abs_gradient=float(abs(grad).max())))
    if abs(grad).max()<1e-9:
      break
    H=xx.T@(xx*(weight*p*(1-p))[:,None])+reg;delta=np.linalg.solve(H,grad)
    scale=1.;oldloss=loss(beta)
    for _ in range(20):
      if loss(beta-scale*delta)<=oldloss-1e-4*scale*(grad@delta):
        break
      scale*=.5
    beta-=scale*delta
  return mean,sd,beta,history

def classification(p,y):
  y=y.astype(bool);pred=p>=.5;pos=int(y.sum());neg=int((~y).sum())
  tp=int((pred&y).sum());fp=int((pred&~y).sum());fn=pos-tp
  auc=float(((p[y,None]>p[None,~y])+.5*(p[y,None]==p[None,~y])).mean()) if pos and neg else None
  order=np.argsort(-p,kind='stable');ss=p[order];yy=y[order];ends=np.r_[np.flatnonzero(ss[:-1]!=ss[1:]),len(ss)-1]
  cum=np.cumsum(yy)[ends];recall=cum/pos if pos else np.zeros(len(cum));precision=cum/(ends+1)
  ap=float(np.sum(np.diff(np.r_[0,recall])*precision)) if pos else None
  return dict(positive_cells=pos,negative_cells=neg,ROC_AUC=auc,AP=ap,balanced_accuracy=float(.5*(tp/pos+(neg-fp)/neg)) if pos and neg else None,
    precision=tp/(tp+fp) if tp+fp else 0.,recall=tp/pos if pos else None,F1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0.,accuracy=float((pred==y).mean()),TP=tp,FP=fp,FN=fn)

def pattern_row(organism,group,before,after):
  dz=after-before
  return dict(organism=organism,group=group,n_cell_time_events=len(dz),
    z1_decreases=float((dz[:,0]<0).mean()),z1_increases=float((dz[:,0]>0).mean()),
    z2_sign_flip=float(((before[:,1]*after[:,1])<0).mean()),z3_sign_flip=float(((before[:,2]*after[:,2])<0).mean()),
    delta_z1=float(dz[:,0].mean()),delta_z2=float(dz[:,1].mean()),delta_z3=float(dz[:,2].mean()))

def main():
  assert not (ROOT/'results.json').exists(),'No automatic repeated analysis/fitting'
  plan=json.loads((ROOT/'plan.json').read_text());sim=json.loads((ROOT/'simulation.json').read_text())
  old=ROOT.parent/'25_Hidden_Morphogenetic_Fields';timings=ROOT.parent/'24_F_Activation_Timing/target_summary.tsv'
  assert sha(ROOT/'raw_early.npz')==sim['raw_sha256'] and sim['organisms']==32 and sim['max_time']==6
  assert sha(old/'pca_basis.npz')==BASIS and sha(old/'raw_full.npz')==plan['historical_raw_sha256'] and sha(timings)==plan['task24_timing_sha256']
  basis=np.load(old/'pca_basis.npz');E=basis['eigenvectors'];mu=basis['mu'];a=basis['readout_loading'];b_eff=float(basis['b_eff'])
  raw=np.load(ROOT/'raw_early.npz');h=raw['h'].reshape(32,7,576,16).astype('float64');full_ll=raw['logits'].reshape(32,7,576)
  u,v=np.meshgrid(np.arange(-6,7),np.arange(-6,7));uv=np.stack((u.ravel(),v.ravel()),1);idx=(-uv[:,1]%24)*24+(uv[:,0]%24)
  full_z=(h-mu)@E;x=h[:,:,idx];z=full_z[:,:,idx];c=z*a;ll=full_ll[:,:,idx].astype('float64');dz=np.diff(z,axis=1);dc=np.diff(c,axis=1)
  mask=raw['target_mask'].ravel()[idx];assert mask.sum()==20 and mask[ix(0,1)] and not mask[ix(0,0)]
  errh=float(abs(full_z@E.T+mu-h).max());errl=float(abs(b_eff+(full_z*a).sum(-1)-full_ll).max())
  assert errh<1e-10 and errl<2e-5
  np.savez_compressed(ROOT/'early_fields.npz',scores=z.astype('float32').reshape(32,7,13,13,16),contributions=c.astype('float32').reshape(32,7,13,13,16),
    full_grid_PC1_3=full_z[:,:,:,:3].astype('float32').reshape(32,7,24,24,3),logits=ll.astype('float32').reshape(32,7,13,13),uv=uv,target_mask=mask.reshape(13,13),
    score_mean=z.mean(0).reshape(7,13,13,16),score_sd=z.std(0,ddof=1).reshape(7,13,13,16),delta_mean=dz.mean(0).reshape(6,13,13,16),delta_sd=dz.std(0,ddof=1).reshape(6,13,13,16),
    contribution_mean=c.mean(0).reshape(7,13,13,16),contribution_sd=c.std(0,ddof=1).reshape(7,13,13,16),black_rate=(ll>0).mean(0).reshape(7,13,13),b_eff=b_eff,a=a)
  fieldrows=[]
  for j,(uu,vv) in enumerate(uv):
    for t in range(7):
      for k in range(3):
        fieldrows.append(dict(u=int(uu),v=int(vv),time=t,PC=k+1,n_organisms=32,z_mean=float(z[:,t,j,k].mean()),z_sd=float(z[:,t,j,k].std(ddof=1)),
          contribution_mean=float(c[:,t,j,k].mean()),contribution_sd=float(c[:,t,j,k].std(ddof=1)),
          delta_to_next_mean=float(dz[:,t,j,k].mean()) if t<6 else None,delta_to_next_sd=float(dz[:,t,j,k].std(ddof=1)) if t<6 else None))
  points=[('bar_'+str(uu),uu,1) for uu in (-4,-3,-2,-1,0,1)]+[('seed',0,0),('below',0,-1),('seed_left',-1,0),('seed_right',1,0),('sensitive_upper',-1,4)]
  series=[];crossings=[];barstats=[];neigh=[];neighdelta=[]
  fon=first(ll>0)
  for name,uu,vv in points:
    j=ix(uu,vv)
    for i in range(32):
      for t in range(7):
        row=dict(organism=i,cell=name,u=uu,v=vv,time=t,first_on_to6=int(fon[i,j]),logit=float(ll[i,t,j]),black=bool(ll[i,t,j]>0),rest_contribution=float(c[i,t,j,3:].sum()),b_eff=b_eff)
        for k in range(3):
          row[f'z{k+1}']=float(z[i,t,j,k]);row[f'c{k+1}']=float(c[i,t,j,k])
        series.append(row)
    if vv==1:
      for i in range(32):
        t=int(fon[i,j]);row=dict(organism=i,u=uu,v=vv,first_on_to6=t,z1_argmax_to6=int(z[i,:,j,0].argmax()),z1_argmin_to6=int(z[i,:,j,0].argmin()),
          strongest_z1_fall_transition=int(dz[i,:,j,0].argmin()),observed_by6=bool(t>=0),logit_before=float(ll[i,t-1,j]) if t>0 else None,logit_at_first=float(ll[i,t,j]) if t>=0 else None)
        for k in range(3):
          row[f'delta_c{k+1}_at_crossing']=float(dc[i,t-1,j,k]) if t>0 else None
        row['delta_rest_at_crossing']=float(dc[i,t-1,j,3:].sum()) if t>0 else None
        crossings.append(row)
      observed=fon[:,j][fon[:,j]>=0]
      barstats.append(dict(u=uu,v=vv,n=32,n_observed_by6=len(observed),first_mean=float(observed.mean()) if len(observed) else None,first_median=float(np.median(observed)) if len(observed) else None,
        first_min=int(observed.min()) if len(observed) else None,first_max=int(observed.max()) if len(observed) else None,
        z1_argmax_median=float(np.median(z[:,:,j,0].argmax(1))),z1_argmin_median=float(np.median(z[:,:,j,0].argmin(1))),strongest_fall_transition_median=float(np.median(dz[:,:,j,0].argmin(1)))))
  neighbors=[('above',0,1),('below',0,-1),('left',-1,0),('right',1,0)]
  for name,uu,vv in neighbors:
    j=ix(uu,vv)
    for i in range(32):
      for t in range(3):
        row=dict(organism=i,neighbor=name,u=uu,v=vv,time=t,logit=float(ll[i,t,j]))
        for k in range(3):
          row[f'z{k+1}']=float(z[i,t,j,k]);row[f'c{k+1}']=float(c[i,t,j,k])
        neigh.append(row)
      for t in range(2):
        row=dict(organism=i,neighbor=name,u=uu,v=vv,transition=t,delta_logit=float(ll[i,t+1,j]-ll[i,t,j]),delta_rest=float(dc[i,t,j,3:].sum()))
        for k in range(3):
          row[f'delta_z{k+1}']=float(dz[i,t,j,k]);row[f'delta_c{k+1}']=float(dc[i,t,j,k])
        neighdelta.append(row)
  metric=['logit','z1','z2','z3','c1','c2','c3','rest_contribution','black']
  series_summary=aggregate(series,['cell','u','v','time'],metric)
  neighbor_summary=aggregate(neigh,['neighbor','u','v','time'],metric[:-2])
  nd_summary=aggregate(neighdelta,['neighbor','u','v','transition'],['delta_logit','delta_z1','delta_z2','delta_z3','delta_c1','delta_c2','delta_c3','delta_rest'])
  # Historical bridge uses ONLY Task25's held-out8 organisms, never extends the new32.
  hist=np.load(old/'raw_full.npz');hx=hist['h'][24:].reshape(8,49,576,16)[:,:,idx].astype('float64');hz=(hx-mu)@E;hc=hz*a;hl=hist['logits'][24:].reshape(8,49,576)[:,:,idx].astype('float64')
  tref=sorted([r for r in read(timings) if r['sigma']=='0' and r['event']=='first_on'],key=lambda r:int(r['pixel']))
  refrows=[];actualrows=[];patterns=[];tindices=[]
  for ref in tref:
    uu,vv=int(ref['u']),int(ref['v']);j=ix(uu,vv);tt=float(ref['median']);assert tt.is_integer();t=int(tt);tindices.append(t)
    for i in range(8):
      row=dict(historical_organism=24+i,pixel=int(ref['pixel']),u=uu,v=vv,task24_median_first=t,
        historical_actual_first=int(first((hl[i:i+1,:,j:j+1]>0))[0,0]))
      for stage,st in (('before',t-1),('at',t),('after',t+1)):
        row[f'logit_{stage}']=float(hl[i,st,j])
        for k in range(3):
          row[f'z{k+1}_{stage}']=float(hz[i,st,j,k])
      for k in range(3):
        row[f'delta_z{k+1}']=float(hz[i,t,j,k]-hz[i,t-1,j,k])
      refrows.append(row)
  for i in range(8):
    firsthist=first(hl[i:i+1]>0)[0];F=np.flatnonzero(mask);BG=np.flatnonzero(~mask)
    transient=BG[(firsthist[BG]>=1)&(hl[i,-1,BG]<=0)];never=BG[firsthist[BG]<0]
    for group,ids in (('F_actual_crossing',F),('background_transient_crossing',transient)):
      before=[];after=[]
      for j in ids:
        t=int(firsthist[j]);assert t>=1
        before.append(hz[i,t-1,j,:3]);after.append(hz[i,t,j,:3])
        row=dict(organism=24+i,group=group,u=int(uv[j,0]),v=int(uv[j,1]),first_on=t,logit_before=float(hl[i,t-1,j]),logit_at=float(hl[i,t,j]),logit_after=float(hl[i,t+1,j]) if t<48 else None)
        for k in range(3):
          row[f'z{k+1}_before']=float(hz[i,t-1,j,k]);row[f'z{k+1}_at']=float(hz[i,t,j,k]);row[f'z{k+1}_after']=float(hz[i,t+1,j,k]) if t<48 else None
          row[f'delta_z{k+1}']=float(hz[i,t,j,k]-hz[i,t-1,j,k]);row[f'delta_c{k+1}']=float(hc[i,t,j,k]-hc[i,t-1,j,k])
        row['delta_rest']=float((hc[i,t,j,3:]-hc[i,t-1,j,3:]).sum());actualrows.append(row)
      patterns.append(pattern_row(24+i,group,np.array(before),np.array(after)))
    unique_t=sorted(set(tindices));before=np.array([hz[i,t-1,j,:3] for t in unique_t for j in never]);after=np.array([hz[i,t,j,:3] for t in unique_t for j in never])
    patterns.append(pattern_row(24+i,'background_never_on_matched_reference_times',before,after))
  ref_metrics=[k for k in refrows[0] if k.startswith(('z','delta_z','logit'))]
  ref_summary=aggregate(refrows,['pixel','u','v','task24_median_first'],ref_metrics)
  pattern_summary=aggregate(patterns,['group'],['z1_decreases','z1_increases','z2_sign_flip','z3_sign_flip','delta_z1','delta_z2','delta_z3'])
  # Prespecified classifiers. No coordinates/masks, time1 features only, fixed0.5 threshold.
  target_y=(ll[:,2]>0);features={'z1':z[:,1,:,:1],'z1_z2':z[:,1,:,:2],'z1_z2_z3':z[:,1,:,:3],'c1_c2_c3':c[:,1,:,:3]}
  pred_arrays={};model_arrays={};configs={};predict_metrics=[];splitmap={'fit':range(16),'validation':range(16,24),'test':range(24,32)}
  for name,features0 in features.items():
    mean,sd,beta,history=logistic(features0[:16].reshape(-1,features0.shape[-1]),target_y[:16].reshape(-1).astype('float64'))
    eta=((features0-mean)/sd)@beta[:-1]+beta[-1];p=1/(1+np.exp(-np.clip(eta,-60,60)));pred_arrays[name]=p
    model_arrays[name+'_mean']=mean;model_arrays[name+'_sd']=sd;model_arrays[name+'_beta']=beta
    configs[name]=dict(history=history,coefficients_standardized=beta.tolist(),mean=mean.tolist(),sd=sd.tolist())
  pred_arrays['all_white']=np.zeros_like(target_y,dtype='float64')
  for split,ids in splitmap.items():
    for name,p in pred_arrays.items():
      for i in ids:
        predict_metrics.append(dict(split=split,model=name,organism=i,**classification(p[i],target_y[i])))
  pred_summary=aggregate(predict_metrics,['split','model'],['ROC_AUC','AP','balanced_accuracy','precision','recall','F1','accuracy','TP','FP','FN'])
  np.savez_compressed(ROOT/'predictors.npz',**model_arrays)
  np.savez_compressed(ROOT/'prediction_probabilities.npz',**pred_arrays,y=target_y)
  comparisons=float(np.max(abs(pred_arrays['z1_z2_z3']-pred_arrays['c1_c2_c3'])))
  for name,rows in (('field_summary.tsv',fieldrows),('early_cell_series.tsv',series),('early_cell_summary.tsv',series_summary),('bar_first_on.tsv',barstats),('bar_crossings.tsv',crossings),
    ('neighbors.tsv',neigh),('neighbor_summary.tsv',neighbor_summary),('neighbor_changes.tsv',neighdelta),('neighbor_change_summary.tsv',nd_summary),
    ('historical_reference_crossings.tsv',refrows),('historical_reference_summary.tsv',ref_summary),('historical_actual_crossings.tsv',actualrows),('pattern_organisms.tsv',patterns),('pattern_summary.tsv',pattern_summary),
    ('prediction_organisms.tsv',predict_metrics),('prediction_summary.tsv',pred_summary)):
    tsv(name,rows)
  fullfirst=first(full_ll>0);unique=[]
  for i in range(32):
    observed=fullfirst[i][fullfirst[i]>=0];earliest=int(observed.min());unique.append(bool(fullfirst[i,552]==earliest and (fullfirst[i]==earliest).sum()==1))
  write('results.json',dict(complete=True,organisms=32,max_new_time=6,global_basis_fixed=True,early_PCA=False,sigma10=False,
    checks=dict(h_reconstruction_max_abs=errh,logit_reconstruction_max_abs=errl,black_disagreements=int(np.count_nonzero((b_eff+c.sum(-1)>0)!=(ll>0))),
      c123_z123_predictor_max_abs=comparisons),primary_first=dict(above_first2=int((fullfirst[:,552]==2).sum()),above_unique_first=int(sum(unique)),
      black2_counts=target_y.sum(1).tolist(),black_by_time=(full_ll>0).sum((0,2)).tolist()),bar_first=barstats,
    predictor_configs=configs,prediction_summary=pred_summary,pattern_summary=pattern_summary,
    reference_cohort='Task25 original held-out IDs24..31,8 organisms; Task24 sigma0 timing medians',
    reference_times=tindices,plan_sha256=sha(ROOT/'plan.json'),raw_sha256=sha(ROOT/'raw_early.npz'),b_eff=b_eff,a=a.tolist()))
  print(json.dumps(dict(first_above2=int((fullfirst[:,552]==2).sum()),bar=barstats,predictor_test=[r for r in pred_summary if r['split']=='test'],patterns=pattern_summary),indent=2))

if __name__=='__main__':
  main()
