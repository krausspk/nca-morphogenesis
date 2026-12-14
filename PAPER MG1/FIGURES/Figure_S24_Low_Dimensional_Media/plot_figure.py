"""One vector supplemental figure, using independently audited archived tests."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE=Path(__file__).resolve().parent
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'axes.labelsize':8,'xtick.labelsize':7,'ytick.labelsize':7,
 'pdf.fonttype':42,'svg.fonttype':'none','axes.spines.top':False,'axes.spines.right':False})

def main():
  assert json.loads((HERE/'verification.json').read_text())['passed']
  z=np.load(HERE/'figure_data.npz');fig=plt.figure(figsize=(180/25.4,140/25.4))
  grid=fig.add_gridspec(2,2,left=.1,right=.97,top=.88,bottom=.14,height_ratios=[1.55,1],width_ratios=[1.7,1],hspace=.65,wspace=.4)
  ax=fig.add_subplot(grid[0,:]);colors=['#2d7ea6','#d8842d','#318f68'];x=np.arange(7);width=.23
  ax.axvspan(1.55,2.45,color='#eee9e1',zorder=0)
  ax.axvline(1.55,color='#948575',ls='--',lw=.6);ax.axvline(2.45,color='#948575',ls='--',lw=.6)
  for j,(color,angle) in enumerate(zip(colors,['0°','5°','10°'])):
    values=z['success'][:,j];positions=x+(j-1)*width
    ax.bar(positions,values/64*100,width,color=color,label=angle,zorder=3)
    for pos,value in zip(positions,values):ax.text(pos,value/64*100+2,str(int(value)),ha='center',va='bottom',fontsize=6)
  ax.set(ylim=(0,114),ylabel='Strict morphogenesis success (%)',xticks=x,xticklabels=['1D\nR1','1D\nR2','1D\nR1+','2D\nR1','2D\nR2','4D\nR1','4D\nR2'],yticks=[0,25,50,75,100])
  ax.grid(axis='y',alpha=.18,zorder=0)
  ax.text(-.09,1.1,'(a)',transform=ax.transAxes,fontweight='bold',fontsize=10)
  ax.text(0,1.1,'Strict formation and retention of the complete F',transform=ax.transAxes,fontsize=9)
  ax.legend(title='Angular SD',ncol=3,loc='lower right',bbox_to_anchor=(1,1.025),frameon=False,fontsize=7,title_fontsize=7)
  ax.text(.01,.94,'n = 64 per bar; labels show counts',transform=ax.transAxes,fontsize=6.5)
  axb=fig.add_subplot(grid[1,0]);xb=np.arange(3)
  for offset,key,color,label in [(-.18,'formation_plus','#b7c8cd','Formed by t = 48'),(.18,'success_plus','#315e70','Retained through t = 256')]:
    values=z[key];axb.bar(xb+offset,100*values/64,.34,color=color,label=label,zorder=3)
    for pos,value in zip(xb+offset,values):axb.text(pos,100*value/64+1,str(int(value)),ha='center',va='bottom',fontsize=7)
  axb.set(ylim=(0,62),xticks=xb,xticklabels=['0°','5°','10°'],xlabel='Angular SD',ylabel='Test fields (%)',yticks=[0,25,50]);axb.grid(axis='y',alpha=.18,zorder=0)
  axb.text(-.18,1.13,'(b)',transform=axb.transAxes,fontweight='bold',fontsize=10);axb.text(0,1.13,'Continued 1D R1 (R1+)',transform=axb.transAxes,fontsize=9)
  axb.legend(frameon=False,fontsize=6.5,loc='upper right',handlelength=1)
  table_ax=fig.add_subplot(grid[1,1]);table_ax.set_axis_off()
  table_ax.text(.5,1.03,'Mean endpoint Hamming error',ha='center',transform=table_ax.transAxes,fontsize=7.5)
  table_ax.text(.5,.91,'R1+, t = 256, n = 64',ha='center',transform=table_ax.transAxes,fontsize=7)
  table=table_ax.table(cellText=[[a,f'{v:.2f}'] for a,v in zip(['0°','5°','10°'],z['Hamming_plus'])],colLabels=['Angular SD','Error (cells)'],cellLoc='center',colLoc='center',bbox=[.02,.16,.96,.65])
  table.auto_set_font_size(False);table.set_fontsize(7)
  for (r,c),cell in table.get_celld().items():cell.set_edgecolor('#ddd');cell.set_linewidth(.5);cell.set_facecolor('#f0f3f4' if r==0 else 'white')
  fig.text(.53,.035,'R1+ continues the same 1D R1 for 10,000 additional training steps; it is not a third independent model.',ha='center',fontsize=6.5)
  for suffix in ['pdf','svg','png']:fig.savefig(HERE/f'Fig_S24.{suffix}',dpi=360)
  plt.close(fig)

if __name__=='__main__':main()
