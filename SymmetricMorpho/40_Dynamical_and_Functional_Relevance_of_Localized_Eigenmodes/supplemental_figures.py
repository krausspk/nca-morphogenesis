"""All primary units, direction/class summaries and small-signal validation."""
from figures import *

def main():
  rows=read('natural_unit_contributions.csv');fig,a=axes(3,3,170)
  for k,ax in enumerate(a.ravel()):
    for run in range(8):
      rr=[r for r in rows if r['unit']==f'U{k:02d}' and int(r['organism'])==run and int(r['t'])<=1024]
      rr.sort(key=lambda r:int(r['t']))
      ax.plot([int(r['t']) for r in rr],[float(r['contribution_RMS']) for r in rr],lw=.6,alpha=.65,label=str(run))
    ax.set(yscale='log',title=f'({chr(97+k)}) U{k:02d}',xlabel='Time t',ylabel='Spectral contribution RMS');timeaxis(ax)
  a[0,0].legend(title='Run',frameon=False,ncol=4,fontsize=5);export(fig,'S_Primary_Units')
  rows=read('screen_siteclass_direction.csv');fig,a=axes(2,3,130);classes=['black','adjacent_white','other_white'];names=['Black\nn=20','Adj. white\nn=39','Other white\nn=517'];metrics=['damage_fraction','conditional_recovery_median','micro_return_fraction'];labels=['Damage fraction','Conditional recovery\ntime (updates)','Micro return fraction\n(at1024)']
  for row,amp in enumerate([1,2]):
    for col,key in enumerate(metrics):
      ax=a[row,col]
      for k,kind in enumerate(classes):
        rr=[r for r in rows if float(r['amplitude'])==amp and r['site_class']==kind and r[key]!=''];values=[float(r[key]) for r in rr]
        ax.scatter(k+np.linspace(-.12,.12,len(rr)),values,s=10,color=[BLUE,ORANGE,GREEN][k])
      ax.set(xticks=range(3),xticklabels=names,ylabel=labels[col],title=f'({chr(97+row*3+col)}) a={amp}');ax.tick_params(axis='x',rotation=0)
      if col!=1:ax.set_ylim(-.03,1.03)
      if col==1 and amp==1:ax.set_ylim(0,1);ax.text(1,.5,'No damaged trials',ha='center',fontsize=7)
  fig.suptitle('Each dot represents one paired direction block',fontsize=8);export(fig,'S_Siteclasses_Directions')
  rows=read('small_signal.csv');fig,a=axes(1,2,80)
  for site in sorted(set(int(r['site']) for r in rows)):
    for direction in [0,1]:
      rr=[r for r in rows if int(r['site'])==site and int(r['direction'])==direction]
      for ax,key in zip(a[0],['absolute_logit_error_L2','relative_logit_error']):
        ax.plot([int(r['t']) for r in rr],[float(r[key]) for r in rr],marker='o',ms=2,lw=.7,label=f'Cell {site}, d{direction}')
  a[0,0].set(xlabel='Prediction lead s',ylabel='L2 continuous-logit error',yscale='log',title='(a) Absolute error; cell RMS 1e−5');a[0,1].set(xlabel='Prediction lead s',ylabel='Relative continuous-logit error',yscale='log',title='(b) Full J versus nonlinear evolution');a[0,0].legend(frameon=False,fontsize=5,ncol=2);export(fig,'S_Small_Signal')
  z=np.load(ROOT/'linear_maps.npz');m=np.load(T36/'modes.npz');fig,a=axes(1,3,75)
  for ax,values,title in zip(a[0],[m['unit_projector_energy'][:9].mean(0),z['P11_right_leverage'],z['P11_excitation']],['(a) Task36 envelope\nMean of9 real units','(b) Right subspace\nQR leverage','(c) Oblique excitation\nsusceptibility']):
    im=mapplot(ax,values,z['target'],title,True,max(float(values.max())*1e-10,1e-30),float(values.max()));fig.colorbar(im,ax=ax,shrink=.5,fraction=.04,pad=.03)
  export(fig,'S_Task36_Envelope_Comparison')
  print('Supplemental unit, class/direction, precision and original-envelope figures exported.')

if __name__=='__main__':
  main()
