"""180mm morphology atlases, real replay storyboards and honest joint metric embedding."""
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.offsetbox import AnnotationBbox,OffsetImage
from common import ROOT,sha,safe,write

PALETTE=['#0072B2','#D55E00','#009E73','#CC79A7','#E69F00','#56B4E9','#332288','#882255']
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'axes.labelsize':8,'axes.titlesize':8,'xtick.labelsize':7,'ytick.labelsize':7,'legend.fontsize':7,'axes.linewidth':.6,'lines.linewidth':1.1,'pdf.fonttype':42,'svg.fonttype':'none','savefig.facecolor':'white'})

def binary(ax,mask,title=None,aligned=False):
  ax.imshow(np.roll(mask,(12,12),(0,1)) if aligned else mask,cmap='gray_r',vmin=0,vmax=1,interpolation='nearest',rasterized=True)
  ax.set_xticks([]);ax.set_yticks([])
  for s in ax.spines.values():
    s.set_color('#BBBBBB');s.set_linewidth(.4)
  if title:
    ax.set_title(title,fontsize=7,pad=3)

def panel(fig,y,text):
  fig.text(.018,y,text,fontsize=11,fontweight='bold',va='top')

def atlas(fig,z,cats,rect):
  x,y,w,h=rect;N=len(z['main_class_ids']);columns=4;rows=2
  for i,id in enumerate(z['main_class_ids']):
    c=next(c for c in cats if c['id']==id);row,col=divmod(i,columns)
    cellw=w/columns;cellh=h/rows;size=min(cellw*.72,cellh*.75*fig.get_figheight()/fig.get_figwidth())
    ax=fig.add_axes([x+col*cellw+(cellw-size)/2,y+h-(row+1)*cellh+.01,size,size*fig.get_figwidth()/fig.get_figheight()])
    changed=bool(c['confirmed_canonical_changes'])
    r=next(r for r in ROWS if r['id']==c['representative'])
    label=r['family'].capitalize()+r' $\sigma$='+f'{r["sigma"]:g}'
    title=f'{id} · n={c["count"]}/1120\n{label}'+(' · replay differs' if changed else '')
    binary(ax,z['main_atlas_masks'][i],title,aligned=True)
  fig.text(x,y-.01,'Screen endpoints; aligned modulo translations. Counts include all conditions.',fontsize=6.5,va='top')

def references(fig,z,rect):
  x,y,w,h=rect
  fig.text(x,y+h,'References (not new samples)',fontsize=7,va='top',color='#555555')
  masks=[np.zeros((24,24)),z['target']]+list(z['reference_masks'][:3]);labels=['W root','F$_0$ root']+[f'T37 {i+1}/9' for i in range(min(3,len(z['reference_masks'])))]
  for j,(mask,label) in enumerate(zip(masks,labels)):
    size=.052;ax=fig.add_axes([x+.24+j*.125,y,size,size*fig.get_figwidth()/fig.get_figheight()])
    binary(ax,mask,aligned=True)
    fig.text(x+.24+j*.125+size/2,y-.007,label,ha='center',va='top',fontsize=6.5)

def storyboard(fig,z,rect):
  x,y,w,h=rect;times=[0,4,16,64,256,1024,10000];ks=[list(z['snapshot_times']).index(t) for t in times]
  chosen=list(range(min(3,len(z['selected_ids']))));rows=len(chosen);gap=.008;cw=(w-.16-gap*6)/7;ch=min(cw*fig.get_figwidth()/fig.get_figheight(),h/(rows+.4))
  for row,j in enumerate(chosen):
    yy=y+h-(row+1)*(h/rows)
    fig.text(x,yy+ch/2,f'{z["main_class_ids"][j]} · {z["selected_ids"][j]}',color=PALETTE[j],fontsize=7,va='center')
    for col,k in enumerate(ks):
      ax=fig.add_axes([x+.16+col*(cw+gap),yy,cw,ch]);binary(ax,z['trajectory_logits'][k,j]>0)
      if row==0:
        ax.set_title(f'$t={times[col]}$',fontsize=7,pad=3)
  fig.text(x,y-.015,'Independent float64 replays from t=0; absolute positions, same times; no organizer.',fontsize=6.5,va='top')

def frequencies(fig,conditions,rect):
  x,y,w,h=rect;ax=fig.add_axes([x,y,w*.43,h]);primary=[c for c in conditions if c['family']=='gaussian']
  sig=np.array([c['sigma'] for c in primary]);freq=np.array([c['counts'].get('stationary_nonwhite',0)/c['n'] for c in primary]);ci=np.array([c['intervals']['stationary_nonwhite'] for c in primary])
  ax.errorbar(sig,freq,yerr=np.maximum(0,np.array([freq-ci[:,0],ci[:,1]-freq])),fmt='o-',color=PALETTE[1],ms=3,capsize=2,label='stationary nonwhite')
  ax.plot(sig,[c['counts'].get('W',0)/c['n'] for c in primary],color=PALETTE[0],marker='s',ms=2.5,label='W return')
  ax.plot(sig,[c['counts'].get('unresolved',0)/c['n'] for c in primary],color='#777777',ls=':',marker='x',ms=3,label='unresolved')
  ax.set(xscale='log',xlabel=r'Gaussian $\sigma$ (n=64 each)',ylabel='Screen frequency',ylim=(-.03,1.06));ax.set_xticks([.05,.2,1,4],['.05','.2','1','4']);ax.spines[['top','right']].set_visible(False)
  ax.legend(frameon=False,fontsize=6,loc='center right',bbox_to_anchor=(1.0,.45));ax.set_title('Primary: Wilson 95% intervals',loc='left',fontsize=7)
  bx=fig.add_axes([x+w*.61,y,w*.35,h]);families=['gaussian','uniform','laplace','spatial1','spatial2','channel'];mat=np.zeros((6,3));texts={}
  for i,family in enumerate(families):
    for j,sigma in enumerate([.5,1,2]):
      c=next(c for c in conditions if c['family']==family and c['sigma']==sigma);k=c['n']-c['counts'].get('W',0)-c['counts'].get('stationary_white_other',0)
      # Explicit endpoint nonwhite count, independent of stationarity status.
      k=c['exact_F_mask_count']+sum(1 for r in ROWS if r['condition']==c['condition'] and r['screen']['black']>0)-c['exact_F_mask_count']
      mat[i,j]=k/c['n'];texts[i,j]=f'{k}/{c["n"]}'
  bx.imshow(mat,vmin=0,vmax=1,cmap='Blues',aspect='auto')
  for (i,j),t in texts.items():
    bx.text(j,i,t,ha='center',va='center',fontsize=6.5,color='white' if mat[i,j]>.6 else '#111111')
  bx.set_xticks(range(3),['.5','1','2']);bx.set_yticks(range(6),['Gaussian','Uniform','Laplace','Spatial 1','Spatial 2','Channels .5'],fontsize=6.5);bx.set_xlabel(r'$\sigma$');bx.set_title('Nonwhite endpoints (k/n)',fontsize=7,loc='left');bx.tick_params(length=0)

def export(fig,stem):
  for ext in ['pdf','svg','png']:
    safe();fig.savefig(ROOT/'paper_figures'/f'{stem}.{ext}',dpi=360)
  plt.close(fig)

def main():
  global ROWS
  z=np.load(ROOT/'figure_data.npz');cats=json.loads((ROOT/'morphology_catalog.json').read_text());conditions=json.loads((ROOT/'conditions.json').read_text());ROWS=json.loads((ROOT/'runs_analysis.json').read_text());selection=json.loads((ROOT/'figure_selection.json').read_text())
  (ROOT/'paper_figures').mkdir(exist_ok=True)
  for layout in ['A','B']:
    fig=plt.figure(figsize=(180/25.4,220/25.4))
    fig.text(.075,.969,'1,120 seedless screens · no exact F endpoint observed',fontsize=8,va='top')
    if layout=='A':
      panel(fig,.985,'A');atlas(fig,z,cats,[.075,.625,.90,.31]);references(fig,z,[.075,.555,.88,.045])
      panel(fig,.51,'B');storyboard(fig,z,[.075,.285,.90,.20])
      panel(fig,.235,'C');frequencies(fig,conditions,[.095,.055,.85,.15])
    else:
      panel(fig,.985,'A');frequencies(fig,conditions,[.095,.765,.85,.16])
      panel(fig,.695,'B');storyboard(fig,z,[.075,.46,.90,.21])
      panel(fig,.40,'C');atlas(fig,z,cats,[.075,.10,.90,.265]);references(fig,z,[.075,.025,.88,.045])
    export(fig,f'Fig_seedless_{layout}')
  # Complete mask catalogue, without selecting only visually attractive shapes.
  for page,start in enumerate(range(0,len(cats),35)):
    subset=cats[start:start+35];nrows=(len(subset)+6)//7
    fig,axes=plt.subplots(nrows,7,figsize=(180/25.4,(37*nrows)/25.4),squeeze=False)
    for ax,c in zip(axes.flat,subset):
      mask=np.unpackbits(np.frombuffer(bytes.fromhex(c['canonical_key']),np.uint8)).reshape(24,24)
      binary(ax,mask,f'{c["id"]} · n={c["count"]}\n{c["condition"]}',aligned=True)
    for ax in list(axes.flat)[len(subset):]:
      ax.axis('off')
    fig.suptitle('Complete screen mask atlas · canonical translations',fontsize=9);fig.subplots_adjust(left=.025,right=.98,bottom=.025,top=.69 if nrows==1 else .91,wspace=.25,hspace=.60)
    export(fig,f'Atlas_page_{page+1:02d}')
  fig,axes=plt.subplots(2,6,figsize=(180/25.4,75/25.4))
  masks=[np.zeros((24,24)),z['target']]+list(z['reference_masks']);labels=['Task35 W','Task35 F$_0$']+[f'Task37 {i}' for i in z['reference_ids']]
  for ax,mask,label in zip(axes.flat,masks,labels):
    binary(ax,mask,label,aligned=True)
  for ax in list(axes.flat)[len(masks):]:
    ax.axis('off')
  fig.suptitle('Reference shapes only · not new outcomes',fontsize=9);fig.subplots_adjust(left=.025,right=.98,bottom=.04,top=.82,wspace=.25,hspace=.5);export(fig,'Supplement_reference_shapes')
  if selection['MDS_performed']:
    fig=plt.figure(figsize=(180/25.4,160/25.4));ax=fig.add_axes([.085,.36,.59,.59]);meta=selection['point_metadata'];xy=z['mds']
    for j,id in enumerate(z['selected_ids']):
      ix=[i for i,m in enumerate(meta) if m['run']==id];p=xy[ix];color=PALETTE[j]
      ax.plot(p[:,0],p[:,1],color=color,lw=.8,alpha=.8);ax.scatter(*p[0],color=color,s=10,alpha=.25);ax.scatter(*p[-1],color=color,s=45,edgecolors='white',linewidths=.6,zorder=5)
      offsets=[(-70,-7),(8,4),(5,-9),(6,8),(6,8),(-35,18),(15,-10),(-40,-20)]
      label=str(z['main_class_ids'][j])+(' / W ref' if np.linalg.norm(p[-1]-xy[-2])<.02 else '')
      ax.annotate(label,p[-1],xytext=offsets[j],textcoords='offset points',fontsize=6.5,color=color,arrowprops=dict(arrowstyle='-',color=color,lw=.4))
      if len(p)>3:
        ax.annotate('',xy=p[3],xytext=p[2],arrowprops=dict(arrowstyle='->',color=color,lw=.8))
      ia=fig.add_axes([.77,.88-j*.071,.06,.06*180/160]);binary(ia,z['confirmed_final_masks'][j]);fig.text(.84,.90-j*.071,f'{z["main_class_ids"][j]}\n{id}',fontsize=6.5,color=color,va='center')
    ax.scatter(xy[-2:,0],xy[-2:,1],marker='D',s=24,facecolors='none',edgecolors='black')
    for i,name in [(-2,'W ref'),(-1,'F$_0$ ref')]:
      if i==-2 and any(np.linalg.norm(xy[[k for k,m in enumerate(meta) if m['run']==id][-1]]-xy[-2])<.02 for id in z['selected_ids']):
        continue
      ax.annotate(name,xy[i],xytext=(4,5),textcoords='offset points',fontsize=7)
    ax.set_aspect('equal',adjustable='datalim');ax.set_xlabel('MDS 1');ax.set_ylabel('MDS 2');ax.spines[['top','right']].set_visible(False)
    best=min(selection['MDS_runs'],key=lambda q:q['normalized_stress']);ax.set_title(f'Joint metric MDS · stress={best["normalized_stress"]:.3f}; rank r={best["distance_spearman"]:.3f}',fontsize=8,loc='left')
    bx=fig.add_axes([.095,.09,.56,.18]);u=np.triu_indices(len(xy),1);d=z['distance_matrix'][u];dd=np.linalg.norm(xy[:,None]-xy[None,:],axis=-1)[u]
    bx.scatter(d,dd,s=2,color='#555555',alpha=.25,rasterized=True);v=max(d.max(),dd.max());bx.plot([0,v],[0,v],color='#BBBBBB',lw=.7);bx.set(xlabel='Raw component-RMS distance',ylabel='2D distance');bx.spines[['top','right']].set_visible(False)
    fig.text(.72,.20,'Absolute coordinates.\nNo basin boundaries inferred.\nThumbnails: actual endpoints.',fontsize=7,va='top')
    export(fig,'Fig_joint_MDS')
    # PCA provides an explicit three-component comparison when 2D MDS distorts distances.
    fig,axes=plt.subplots(1,3,figsize=(180/25.4,70/25.4));p=z['pca3']
    for ax,(a,b) in zip(axes,[(0,1),(0,2),(1,2)]):
      for j,id in enumerate(z['selected_ids']):
        ix=[i for i,m in enumerate(meta) if m['run']==id];ax.plot(p[ix,a],p[ix,b],color=PALETTE[j],lw=.8);ax.scatter(p[ix[-1],a],p[ix[-1],b],s=16,color=PALETTE[j])
      ax.set_xlabel(f'PC{a+1}');ax.set_ylabel(f'PC{b+1}');ax.spines[['top','right']].set_visible(False)
    fig.suptitle('PCA of the same joint raw fields · first three PCs explain '+f'{100*z["pca_explained"].sum():.1f}%',fontsize=9);fig.tight_layout(rect=[0,0,1,.87]);export(fig,'Supplement_PCA3')
  write('paper_figures/provenance.json',dict(figure_data_sha256=sha(ROOT/'figure_data.npz'),code_sha256=sha(ROOT/'figures.py'),width_mm=180,PNG_dpi=360,atlas='screenfloat32 canonical translations, counts all1120',trajectories='selectedfloat64 replays absolute coordinates, t0..10000, no marker',embedding='joint rawcomponentRMS, samefieldsforall seeds andPCA',recommended='A atlasfirst'))
  print('Figure layouts and complete catalogue exported.',flush=True)

if __name__=='__main__':
  main()
