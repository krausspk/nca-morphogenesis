# -*- coding: utf-8 -*-
"""Publication-style static numerical stability diagnostics from saved arrays."""
import csv
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm,TwoSlopeNorm
from common import ROOT

plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'savefig.dpi':160})


def save(fig,name,title):
  fig.suptitle(title,fontsize=14);fig.savefig(ROOT/name,bbox_inches='tight');plt.close(fig)


def centered(x):
  return np.roll(x,(12,12),(0,1))


def mapplot(ax,z,target,**kwargs):
  im=ax.imshow(centered(z),extent=(-12.5,11.5,-11.5,12.5),**kwargs)
  ax.contour(np.arange(-12,12),-np.arange(-12,12),centered(target),levels=[.5],colors=['red'],linewidths=.6)
  ax.plot(0,0,'*',color='limegreen',ms=7,mec='black',mew=.4)
  ax.set(xlabel='u [Gitterabstände]',ylabel='v [Gitterabstände]');return im


def metrics(name):
  d=np.load(ROOT/f'{name}_relaxation.npz')
  return {k:d[k] for k in d.files if k not in ['dense_h','checkpoint_h','linear_h','initial_h','final_h']}


def main():
  s=json.loads((ROOT/'summary.json').read_text());roots=dict(np.load(ROOT/'roots.npz'));fourier=dict(np.load(ROOT/'W_fourier.npz'))
  reps=list(roots['representative_ids']);name=f'F{reps[0]}';F=s['F'][name];target=np.load(ROOT/'target.npz')['target']
  valsW=fourier['eigenvalues'].ravel();paths=sorted(ROOT.glob(f'{name}_arnoldi*.npz'),key=lambda p:len(np.load(p)['eigenvalues']))
  fd=dict(np.load(paths[-1]));valsF=np.load(ROOT/f'{name}_dense.npz')['eigenvalues'] if (ROOT/f'{name}_dense.npz').exists() else fd['eigenvalues']
  fig,axs=plt.subplots(2,2,figsize=(12,10),constrained_layout=True);angle=np.linspace(0,2*np.pi,500)
  for col,(vals,label) in enumerate([(valsW,'W: sämtliche9216 Eigenwerte via Fourier'),(valsF,f"{name}: {'vollständige dichte Rechnung' if F['dense'] else 'partielle Arnoldi-Eigenwerte'}")]):
    for row in range(2):
      ax=axs[row,col];ax.plot(np.cos(angle),np.sin(angle),'k--',lw=1,label='Einheitskreis')
      ax.scatter(vals.real,vals.imag,s=6,alpha=.4);ax.set(xlabel='Re λ',ylabel='Im λ',title=label);ax.grid(alpha=.15)
      if row==0:
        ax.set_aspect('equal');ax.set(xlim=(-1.05,1.05),ylim=(-1.05,1.05))
      else:
        ax.set(xlim=(.9,1.005),ylim=(-.1,.1));ax.set_title(f'Zoom; ρ={abs(vals).max():.10f}, 1−ρ={1-abs(vals).max():.6g}')
  save(fig,'01_spectra.png','Diskrete Stabilität: vollständiger Zustandsraum bei festem θ und unveränderter Regel')
  fig,axs=plt.subplots(1,2,figsize=(13,5),constrained_layout=True)
  im=axs[0].imshow(np.fft.fftshift(fourier['rho']),origin='lower',extent=(-12.5,11.5,-12.5,11.5),cmap='viridis')
  axs[0].set(xlabel='signierter Fourierindex nₓ; kₓ=2πnₓ/24',ylabel='signierter Fourierindex nᵧ; kᵧ=2πnᵧ/24',title='max |λ(J(k))| je24×24-Mode');fig.colorbar(im,ax=axs[0],label='Spektralradius')
  x=np.arange(13);axs[1].plot(x,fourier['rho'][0,:13],'o-',label='kᵧ=0, Variation in u')
  axs[1].plot(x,fourier['rho'][:13,0],'s-',label='kₓ=0, Variation in v');axs[1].axhline(1,color='black',ls='--')
  axs[1].set(xlabel='Fourierindex0…12, k=2πn/24',ylabel='ρ der16×16-Mode',title='Richtungsabhängigkeit; uniforme Mode n=0 enthalten');axs[1].legend()
  save(fig,'02_W_Fourier_stability.png','Homogener weißer Fixpunkt: alle576 räumlichen Moden, nicht nur k=0')
  fig,axs=plt.subplots(3,2,figsize=(11,13),constrained_layout=True)
  from common import model_for
  w=model_for().readout.weight.detach().numpy()[0]
  for i in range(3):
    z=fd['eigenvectors'][:,i].copy();z*=np.exp(-1j*np.angle(z[np.argmax(abs(z))]));z=z.reshape(24,24,16)
    cell=np.sqrt((abs(z)**2).sum(-1));read=z.real@w
    im=mapplot(axs[i,0],cell,target,cmap='viridis');fig.colorbar(im,ax=axs[i,0],label='Zell-L2, komplexer Eigenvektor; globalL2=1')
    lim=max(float(abs(read).max()),1e-15);im=mapplot(axs[i,1],read,target,cmap='coolwarm',norm=TwoSlopeNorm(0,vmin=-lim,vmax=lim));fig.colorbar(im,ax=axs[i,1],label='w·Re(v), phasefixiert')
    value=fd['eigenvalues'][i];axs[i,0].set_title(f'Mode{i}: λ={value.real:.8f}{value.imag:+.8f}i');axs[i,1].set_title('Readout-Projektion; keine Zustandsänderung im Modell')
  save(fig,'03_F_dominant_modes.png','Dominante F-Eigenvektoren: Zellnorm und signierte Readout-Projektion; rote Zielkontur')
  fig,axs=plt.subplots(1,3,figsize=(16,5),constrained_layout=True)
  im=axs[0].imshow(np.maximum(roots['pair_RMS'],1e-17),cmap='magma',norm=LogNorm(1e-17,max(float(roots['pair_RMS'].max()),1e-16)))
  axs[0].set(xlabel='Task34-ID',ylabel='Task34-ID',title='F-Wurzelpaare: Komponenten-RMS; Plotboden10⁻¹⁷');fig.colorbar(im,ax=axs[0])
  for label in ['W',name]:
    pre=np.load(ROOT/f'{label}_blocks.npz')['preactivation'];values=abs(pre).ravel()
    axs[1].hist(np.log10(values),bins=60,histtype='step',density=True,label=f'{label}: min={values.min():.3g}')
  axs[1].set(xlabel='log₁₀ |ReLU-Präaktivierung|',ylabel='deskriptive Dichte',title='Abstand zu Knicken im Root');axs[1].legend()
  Froot=s['roots']['F'];axs[2].plot(range(8),[r['residual']['component_RMS'] for r in Froot],'o',label='RMS')
  axs[2].plot(range(8),[r['residual']['infinity'] for r in Froot],'s',label='∞-Norm');axs[2].axhline(1e-12,color='black',ls=':',label='RMS-Akzeptanz10⁻¹²')
  axs[2].set_yscale('symlog',linthresh=1e-20)
  axs[2].set(xlabel='Task34-ID',ylabel='Ein-Schritt-Rest [Zustandseinheiten]',title='Alle acht Kandidaten ohne erzwungenen Newton-Schritt');axs[2].legend(fontsize=8)
  save(fig,'04_roots_and_relu_margins.png','Root-Verifikation, mikroskopische Übereinstimmung und lokale Differenzierbarkeit')
  fig,axs=plt.subplots(2,2,figsize=(14,10),constrained_layout=True)
  for col,rootname in enumerate(['W',name]):
    data=metrics(rootname);trials=json.loads((ROOT/f'{rootname}_trials.json').read_text());floor=s['precision'][rootname]['precision_floor_component_RMS']
    t=np.arange(len(data['RMS']))
    for amp,color in zip([1e-7,1e-5,1e-3],['tab:blue','tab:orange','tab:green']):
      indices=[i for i,r in enumerate(trials['trials']) if r['kind']=='random' and r['amplitude']==amp]
      axs[0,col].plot(t,np.maximum(np.nanmedian(data['RMS'][:,indices],axis=1),1e-17),color=color,label=f'nichtlinear, a={amp:g}, Median8')
      axs[0,col].plot(np.arange(129),np.maximum(np.nanmedian(data['linear_RMS'][:129,indices],axis=1),1e-17),'--',color=color)
    control=trials['control_index'];axs[0,col].plot(t,np.maximum(data['RMS'][:,control],1e-17),'k:',label='ungestörter Kontrolllauf')
    axs[0,col].axhline(floor,color='grey',ls='--',label='Auswerte-Präzisionsboden');axs[0,col].axhline(1e-10,color='red',ls=':',label='Rückkehr-RMS-Kriterium')
    axs[0,col].set(xscale='symlog',yscale='log',xlabel='Updates t',ylabel='RMS zum selben Root; Plotboden10⁻¹⁷',title=f'{rootname}: volle mikroskopische Relaxation');axs[0,col].legend(fontsize=7)
    axs[0,col].set_xlim(0,int(t[-1]))
    modes=[i for i,r in enumerate(trials['trials']) if r['kind']=='mode' and r['amplitude']==1e-5][:2]
    for i in modes:
      axs[1,col].plot(np.arange(129),data['RMS'][:129,i],label=trials['trials'][i]['name'])
      axs[1,col].plot(np.arange(129),data['linear_RMS'][:129,i],'k--',alpha=.6)
      rec=trials['trials'][i]
      if abs(rec.get('eigenvalue_imag',1))<1e-12:
        pred=trials['actual_initial_norms'][i]['RMS']*abs(rec['eigenvalue_real'])**np.arange(129)
        axs[1,col].plot(np.arange(129),pred,':',color='purple',label='|λ|ᵗ, reelle Eigenmode')
    axs[1,col].set(yscale='log',xlabel='Updates t (frühes Fenster)',ylabel='Komponenten-RMS',title=f'{rootname}: Mode, beide Vorzeichen; gestrichelt JᵗδH₀');axs[1,col].legend(fontsize=7)
  save(fig,'05_relaxation_and_linear_prediction.png','Ungezwungene Störungstests: gleiche mikroskopische Referenz, keine Seed-Intervention')
  fig,axs=plt.subplots(2,2,figsize=(14,10),constrained_layout=True)
  for col,rootname in enumerate(['W',name]):
    data=metrics(rootname);trials=json.loads((ROOT/f'{rootname}_trials.json').read_text());floor=s['precision'][rootname]['precision_floor_component_RMS']
    for amp,color in zip([1e-7,1e-5,1e-3],['tab:blue','tab:orange','tab:green']):
      indices=[i for i,r in enumerate(trials['trials']) if r['kind']=='random' and r['amplitude']==amp]
      err=data['linear_paired_relative_error'][:129,indices].copy();err[data['linear_RMS'][:129,indices]<=floor]=np.nan
      axs[0,col].plot(np.arange(129),np.nanmedian(err,axis=1),color=color,label=f'a={amp:g}, 8 Zufallsrichtungen')
      axs[1,col].plot(np.arange(129),data['changed_activations'][:129,indices].max(1),color=color,label=f'a={amp:g}')
    axs[0,col].set_yscale('symlog',linthresh=1e-12)
    axs[0,col].set(xlabel='Updates t',ylabel='||δH_nl,gepaart − JᵗδH₀|| / ||JᵗδH₀||',title=f'{rootname}: Vektorvergleich oberhalb Präzisionsboden');axs[0,col].legend(fontsize=8)
    axs[1,col].set(xlabel='Updates t',ylabel='max. veränderte ReLU-Aktivierungen, über8 Fälle',title=f'{rootname}: tatsächliche Grenzüberschreitungen');axs[1,col].legend()
  save(fig,'06_small_signal_and_activation_changes.png','Kleine Signale, numerischer Boden und Wechsel der lokalen Aktivierungsregion')
  print('6 figures written')


if __name__=='__main__':
  main()
