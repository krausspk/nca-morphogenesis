"""Two distinct 180 mm layouts from the same measured trajectory subset."""
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import ScalarFormatter
from common import ROOT,sha,safe,write

BLUE='#0072B2';ORANGE='#D55E00'
COLORS={'W':BLUE,'F0':ORANGE,'shifted_F_candidate':'#009E73','other_stationary_candidate':'#CC79A7','unresolved':'#777777'}
LABELS={'W':'W','F0':'F$_0$','shifted_F_candidate':'shifted F candidate','other_stationary_candidate':'other stationary candidate','unresolved':'unresolved'}
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'axes.labelsize':8,'axes.titlesize':8,'xtick.labelsize':7,'ytick.labelsize':7,'legend.fontsize':7,'axes.linewidth':.6,'lines.linewidth':1.1,'svg.fonttype':'none','pdf.fonttype':42,'savefig.facecolor':'white'})

def letter(fig,x,y,s):
  fig.text(x,y,s,fontweight='bold',fontsize=11,va='top')

def centered(a):
  return np.roll(a,(12,12),(0,1))

def scan(fig,rect,z,pair,zoomrect):
  ax=fig.add_axes(rect)
  coarse=np.array([abs(a*100-round(a*100))<1e-10 for a in z['scan_alphas']])
  for outcome,color in COLORS.items():
    mask=(z['scan_outcomes']==outcome)&coarse
    if mask.any():
      ax.scatter(z['scan_alphas'][mask],np.zeros(mask.sum()),c=color,s=6,marker='x' if outcome=='unresolved' else 'o',linewidths=.4,label=LABELS[outcome],zorder=3)
  ax.set(xlim=(-.015,1.015),ylim=(-.13,.13),yticks=[],xlabel=r'Interpolation coordinate $\alpha$ (101 coarse starts)')
  for s in ['left','right','top']:
    ax.spines[s].set_visible(False)
  ax.set_xticks([0,.2,.4,.6,.8,1]);ax.set_title('One measured line through microscopic state space',loc='left',pad=8)
  ax.legend(loc='upper center',bbox_to_anchor=(.5,1.05),ncol=3,frameon=False,borderaxespad=0,columnspacing=1)
  # Endpoint masks use the same 24x24 grid; no inferred filled basin regions.
  for x,h,label in [(rect[0]-.045,z['W'],'W'),(rect[0]+rect[2]+.006,z['F0'],'F$_0$')]:
    ia=fig.add_axes([x,rect[1]+.022,.04,.04])
    logits=h@z['readout_w']+z['readout_b'] if 'readout_w' in z.files else None
    mask=np.zeros((24,24),bool) if label=='W' else z['target']
    ia.imshow(centered(mask),cmap='gray_r',vmin=0,vmax=1,interpolation='nearest');ia.axis('off');ia.set_title(label,pad=1,fontsize=7)
  zoom=fig.add_axes(zoomrect)
  aa=z['alphas'];width=abs(aa[1]-aa[0]);pad=max(width*.14,1e-12)
  for j,color in enumerate([BLUE,ORANGE]):
    # Map identity to actual outcome, independent of alpha ordering.
    c=COLORS[pair['outcomes'][j]]
    zoom.scatter(aa[j],0,c=c,s=30,zorder=4)
    zoom.text(aa[j],.045,format(float(aa[j]),'.12g'),ha='center',fontsize=7)
  zoom.plot(aa,[0,0],color='#555555',lw=.7)
  zoom.set(xlim=(aa.min()-pad,aa.max()+pad),ylim=(-.045,.09),xticks=[],yticks=[])
  zoom.set_title('Selected W / F$_0$ starts'+('; other outcomes in between' if pair.get('no_adjacent_primary') else ''),loc='left',pad=3,fontsize=7)
  for s in zoom.spines.values():
    s.set_visible(False)
  zoom.text(.5,-.12,rf'$\Delta\alpha={width:.6g}$; initial RMS separation $={pair["separation_rms"]:.3g}$',transform=zoom.transAxes,ha='center',va='top',fontsize=7)

def storyboard(fig,z,pair,left,right,bottom,top):
  times=z['snapshot_times'];N=len(times);gap=.012;width=(right-left-gap*(N-1))/N;height=min(width*(fig.get_figwidth()/fig.get_figheight()),(top-bottom-.045)/2)
  rowgap=.035
  for j in range(2):
    y=top-height-j*(height+rowgap)
    c=COLORS[pair['outcomes'][j]]
    fig.text(.027,y+height/2,rf'$\alpha={z["alphas"][j]:.12g}$'+'\n'+LABELS[pair['outcomes'][j]],color=c,fontsize=8,ha='left',va='center')
    for k,t in enumerate(times):
      ax=fig.add_axes([left+k*(width+gap),y,width,height])
      ax.imshow(centered(z['snapshot_logits'][k,j]>0),vmin=0,vmax=1,cmap='gray_r',interpolation='nearest',rasterized=True)
      ax.set_xticks([]);ax.set_yticks([])
      for s in ax.spines.values():
        s.set_color('#BBBBBB');s.set_linewidth(.4)
      if j==0:
        ax.set_title(f'$t={int(t)}$',pad=5)
  text='Identical initial binary masks' if pair['initial_different_pixels']==0 else f"Initial masks differ at {pair['initial_different_pixels']} / 576 pixels"
  fig.text(left,bottom,text+f"; first mask divergence: t={pair['first_mask_divergence']}.",fontsize=7,va='bottom')

def dynamics(fig,rect,z,pair,reference):
  ax=fig.add_axes(rect);t=np.arange(len(z['metrics']));floor=1e-13
  for j in range(2):
    outcome=pair['outcomes'][j];y=z['metrics'][:,j,reference]
    ax.plot(t,np.maximum(y,floor),color=COLORS[outcome],label=LABELS[outcome]+'-bound',ls='-' if outcome=='W' else '--')
  ax.axhline(floor,color='#AAAAAA',lw=.5,ls=':')
  ax.set_yscale('log');ax.set_ylim(5e-14,max(1,float(z['metrics'][:,:,:2].max())*2));ax.set_xlim(0,t[-1]);ax.set_xlabel('Update $t$')
  ax.set_title('RMS distance to '+('W' if reference==0 else 'F$_0$'),loc='left')
  ax.spines[['top','right']].set_visible(False)
  ax.legend(frameon=False,loc='upper right')
  ax.text(.02,.02,r'display floor $10^{-13}$',transform=ax.transAxes,fontsize=6.5,color='#555555')

def main():
  pair=json.loads((ROOT/'pair_complete.json').read_text());sel=json.loads((ROOT/'selection.json').read_text())
  pair['no_adjacent_primary']=sel['primary'] is None
  z=np.load(ROOT/'figure_data.npz');folder=ROOT/'paper_figures';folder.mkdir(exist_ok=True)
  for layout in ['A','B']:
    fig=plt.figure(figsize=(180/25.4,185/25.4 if layout=='A' else 195/25.4))
    if layout=='A':
      letter(fig,.025,.985,'A');scan(fig,[.10,.885,.80,.04],z,pair,[.24,.745,.69,.045])
      letter(fig,.025,.705,'B');storyboard(fig,z,pair,.25,.975,.395,.69)
      letter(fig,.025,.345,'C');dynamics(fig,[.10,.075,.36,.22],z,pair,0);dynamics(fig,[.60,.075,.36,.22],z,pair,1)
    else:
      letter(fig,.025,.985,'A');scan(fig,[.10,.89,.80,.04],z,pair,[.24,.755,.69,.045])
      letter(fig,.025,.715,'B');dynamics(fig,[.10,.425,.36,.26],z,pair,0);dynamics(fig,[.60,.425,.36,.26],z,pair,1)
      letter(fig,.025,.335,'C');storyboard(fig,z,pair,.25,.975,.035,.315)
    for ext in ['pdf','svg','png']:
      safe();fig.savefig(folder/f'Fig_basin_boundary_{layout}.{ext}',dpi=360)
    plt.close(fig)
  coarse=json.loads((ROOT/'coarse.json').read_text())
  other=[r for r in coarse if r['outcome'] not in ['W','F0']]
  if other:
    cols=5;rows=(len(other)+cols-1)//cols
    fig,axes=plt.subplots(rows,cols,figsize=(180/25.4,rows*1.25),squeeze=False)
    for ax,r in zip(axes.flat,other):
      final=np.load(ROOT/'trajectories'/f"{r['id']}.npz")['final']
      # Masks are read from measured final full-grid arrays archived by the scan.
      mask=np.unpackbits(np.load(ROOT/'trajectories'/f"{r['id']}.npz")['packed_masks'][-1]).reshape(24,24)
      ax.imshow(centered(mask),cmap='gray_r',vmin=0,vmax=1,interpolation='nearest')
      ax.set_title(rf'$\alpha={r["alpha"]:.2f}$; errors to F$_0$: {int(r["final"]["hamming_F0"])}',fontsize=7)
      ax.axis('off')
    for ax in list(axes.flat)[len(other):]:
      ax.axis('off')
    fig.suptitle('All coarse starts without W / F$_0$ return: final masks at $t=10000$',fontsize=9)
    fig.subplots_adjust(left=.02,right=.98,bottom=.02,top=.90,hspace=.25,wspace=.12)
    fig.savefig(folder/'Supplement_stationary_candidates.png',dpi=360)
    fig.savefig(folder/'Supplement_stationary_candidates.pdf')
    plt.close(fig)
  write('paper_figures/figure_provenance.json',dict(figure_data_sha256=sha(ROOT/'figure_data.npz'),figure_code_sha256=sha(ROOT/'figures.py'),width_mm=180,dpi=360,layouts=['A storyboard first','B quantitative first'],all_arrays='same figure_data.npz forboth layouts',measurement_floor=1e-13,orientation='row,col; centered roll12,12, u right,v up',snapshot_times=z['snapshot_times'].tolist()))
  print('Two layouts exported as PDF, SVG, 360dpi PNG.')

if __name__=='__main__':
  main()
