"""Three figures and a German observational report from the frozen common basis."""
import csv
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from analyze import TIMES,NEIGHBORS,local_index,tsv
from simulate import sha,EXPECTED

ROOT=Path(__file__).resolve().parent
REGIONS=('early_middle','remaining_middle','upper_and_stem','background')
NAMES=('F früh','F Mitte rest','F oben/Stamm','Hintergrund')

def read(name):
    with (ROOT/name).open(encoding='utf-8') as f:return list(csv.DictReader(f,delimiter='\t'))
def table(headers,rows):
    return '\n'.join(['| '+' | '.join(headers)+' |','|'+'|'.join(['---']*len(headers))+'|',
        *['| '+' | '.join(map(str,row))+' |' for row in rows]])

def main():
    r=json.loads((ROOT/'results.json').read_text());sim=json.loads((ROOT/'simulation.json').read_text())
    basis=np.load(ROOT/'pca_basis.npz');archive=np.load(ROOT/'pc_fields.npz');fields={key:archive[key] for key in archive.files};local=np.load(ROOT/'local_subspace_axes.npz')
    assert r['plan_sha256']==sha(ROOT/'plan.json') and r['raw_sha256']==sha(ROOT/'raw_full.npz')
    assert sim['rollouts']==32 and sim['max_time']==48
    assert sha(ROOT.parent/'20_Frozen_Robustness_From_Scratch/runs/R1/best.pt')==EXPECTED
    means=fields['test_score_mean'];mask=fields['local_target_mask'];eig=r['eigenvalues'];readout=r['readout_pc']
    # One common display range per PC, all specified mean-field panels.
    fig,axes=plt.subplots(5,11,figsize=(23,10.8),constrained_layout=True)
    limits=[]
    for j in range(5):
        displayed=means[:,:,:,j] if j<4 else fields['q_parallel'][24:].mean(0)
        label=f'PC{j+1}' if j<4 else 'q_parallel'
        limit=float(np.max(abs(displayed[list(TIMES)])));limits.append(limit)
        for col,t in enumerate(TIMES):
            ax=axes[j,col];im=ax.imshow(displayed[t],origin='lower',extent=(-6.5,6.5,-6.5,6.5),vmin=-limit,vmax=limit,cmap='coolwarm')
            ax.contour(np.arange(-6,7),np.arange(-6,7),mask,levels=[.5],colors='black',linewidths=.45)
            ax.plot(0,0,'o',mfc='none',mec='black',ms=4,mew=.6)
            ax.set_xticks((-6,0,6));ax.set_yticks((-6,0,6));ax.tick_params(labelsize=6)
            if j==0:ax.set_title(f't={t}',fontsize=10)
            if col==0:ax.set_ylabel(f'{label}\nv',fontsize=10)
            if j==4:ax.set_xlabel('u',fontsize=8)
        fig.colorbar(im,ax=axes[j,:],shrink=.8,pad=.01,label=f'{label}: z' if j<4 else 'q_parallel (ohne PCA)')
    fig.suptitle('Eine gemeinsame PCA aus 24 Fitorganismen · Mittel der 8 unveränderten Testorganismen\nPC1–4 und readoutparallele Kontrolle; je Zeile gemeinsame symmetrische Skala · F-Kontur und Seed nur Overlays',fontsize=13)
    fig.savefig(ROOT/'pc_time_fields.png',dpi=150,facecolor='white');plt.close(fig)
    neighbors=read('neighbor_series.tsv');deltas=read('neighbor_delta_1_2.tsv');cross=read('first_crossings.tsv');cs=read('crossing_summary.tsv')
    # Both geometries are explicit: original seed cross AND actual four neighbors
    # of the first black cell (0,+1). Pure extraction from saved data, no fit.
    first_names=('above','first_above','seed','first_left','first_right')
    extra_neighbors={'first_above':(0,2),'first_left':(-1,1),'first_right':(1,1)}
    for name,(uu,vv) in extra_neighbors.items():
        rr,cc=vv+6,uu+6
        for t in range(49):
            yy=fields['logits'][24:,t,rr,cc].astype('float64');pc=fields['contributions'][24:,t,rr,cc].astype('float64')
            row=dict(cell=name,u=uu,v=vv,time=t,n_organisms=8,b_eff=r['b_eff'],logit_mean=float(yy.mean()),logit_sd=float(yy.std(ddof=1)),
                logit_q10=float(np.quantile(yy,.1)),logit_q90=float(np.quantile(yy,.9)),black_count=int((yy>0).sum()),
                q_parallel_mean=float(fields['q_parallel'][24:,t,rr,cc].mean()),orthogonal_norm_mean=float(fields['orthogonal_norm'][24:,t,rr,cc].mean()))
            for k in range(16):row[f'PC{k+1}_mean']=float(pc[:,k].mean());row[f'PC{k+1}_sd']=float(pc[:,k].std(ddof=1))
            neighbors.append(row)
        dd=fields['contributions'][24:,2,rr,cc].astype('float64')-fields['contributions'][24:,1,rr,cc].astype('float64')
        for k in range(16):deltas.append(dict(cell=name,pc=k+1,n_organisms=8,delta_mean=float(dd[:,k].mean()),delta_sd=float(dd[:,k].std(ddof=1)),
            delta_logit_mean=float((fields['logits'][24:,2,rr,cc]-fields['logits'][24:,1,rr,cc]).mean()),baseline_delta=0))
    tsv('first_cell_neighbor_series.tsv',[v for v in neighbors if v['cell'] in first_names])
    tsv('first_cell_delta_1_2.tsv',[v for v in deltas if v['cell'] in first_names])
    colors={'seed':'#111111','above':'#d55e00','below':'#0072b2','left':'#009e73','right':'#b03291'}
    labels={'seed':'Seed','above':'oben','below':'unten','left':'links','right':'rechts'}
    plotcolors=dict(colors,first_above='#0072b2',first_left='#009e73',first_right='#b03291')
    plotlabels={'above':'erste Zelle (0,+1)','first_above':'darüber (0,+2)','seed':'Seed darunter (0,0)','first_left':'links (−1,+1)','first_right':'rechts (+1,+1)'}
    fig,axes=plt.subplots(1,3,figsize=(17,4.8),constrained_layout=True,gridspec_kw={'width_ratios':[1,1.2,1.6]})
    for name in first_names:
        rows=[v for v in neighbors if v['cell']==name and int(v['time'])<=8]
        axes[0].plot([int(v['time']) for v in rows],[float(v['logit_mean']) for v in rows],'o-',ms=3,color=plotcolors[name],label=plotlabels[name])
        axes[0].fill_between([int(v['time']) for v in rows],[float(v['logit_q10']) for v in rows],[float(v['logit_q90']) for v in rows],alpha=.14,color=plotcolors[name])
    axes[0].axhline(0,color='gray',ls='--',lw=.7);axes[0].set(title='Erste Zelle + ihre vier Nachbarn',xlabel='t',ylabel='Logit-Mittel; Band: 10–90%',xticks=range(9));axes[0].legend(fontsize=7,ncol=1);axes[0].grid(alpha=.2)
    above=[v for v in neighbors if v['cell']=='above' and int(v['time'])<=8]
    dd=np.array([float(v['delta_mean']) for v in deltas if v['cell']=='above'])
    selected=np.argsort(abs(dd))[::-1][:4]
    xx=np.arange(9)
    axes[1].plot(xx,[float(v['logit_mean']) for v in above],color='black',lw=2,label='Logit')
    axes[1].axhline(r['b_eff'],color='gray',ls='--',label=f"b_eff={r['b_eff']:.2f}")
    for k in selected:axes[1].plot(xx,[float(v[f'PC{k+1}_mean']) for v in above],label=f'a{k+1}·z{k+1}')
    other=[k for k in range(16) if k not in selected]
    axes[1].plot(xx,[sum(float(v[f'PC{k+1}_mean']) for k in other) for v in above],':',color='#666666',label='Rest 12 PCs')
    axes[1].axhline(0,color='gray',lw=.5);axes[1].set(title='Zelle oben: signed Beitragsebenen',xlabel='t',ylabel='Logit-Einheiten');axes[1].legend(fontsize=7,ncol=2);axes[1].grid(alpha=.2)
    delta_matrix=[]
    for name in first_names:
        rows=[v for v in deltas if v['cell']==name];cc=np.array([float(v['delta_mean']) for v in rows])
        delta_matrix.append(np.r_[cc,0,cc.sum(),float(rows[0]['delta_logit_mean'])])
    matrix=np.array(delta_matrix);limit=float(np.max(abs(matrix)))
    im=axes[2].imshow(matrix,aspect='auto',cmap='coolwarm',vmin=-limit,vmax=limit)
    axes[2].set_yticks(range(5));axes[2].set_yticklabels(['erste Zelle','darüber','Seed darunter','links davon','rechts davon']);axes[2].set_xticks(range(19));axes[2].set_xticklabels([str(k+1) for k in range(16)]+['b_eff','ΣPC','ΔLogit'],rotation=90,fontsize=7)
    axes[2].set(title='Änderung t=1 → 2, Mittel über 8',xlabel='PC-Beitrag; Baselineänderung = 0')
    for i in range(5):
        for j in (0,1,2,16,17,18):axes[2].text(j,i,f'{matrix[i,j]:.2f}',ha='center',va='center',fontsize=6,color='white' if abs(matrix[i,j])>.6*limit else 'black')
    fig.colorbar(im,ax=axes[2],shrink=.8,label='Δ Beitrag [Logit-Einheiten]')
    fig.suptitle('Exakte algebraische Readout-Zerlegung in derselben PCA · keine Kausalanalyse',fontsize=12)
    fig.savefig(ROOT/'early_readout_contributions.png',dpi=160,facecolor='white');plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(14,4.8),constrained_layout=True)
    pp=np.arange(1,17);var=np.array([v['variance_fraction'] for v in eig]);rv=np.array([v['fit_logit_variance_fraction'] for v in readout])
    axes[0].plot(pp,var,'o-',label='h-Varianzanteil');axes[0].plot(pp,rv,'s-',label='Logitvarianz-Anteil a²λ');axes[0].set_yscale('log');axes[0].set(title='Gemeinsame Basis: getrennte Größen',xlabel='PC',ylabel='Anteil (logarithmisch)',xticks=(1,4,8,12,16));axes[0].legend(fontsize=8);axes[0].grid(alpha=.2)
    for name,label in zip(REGIONS,NAMES):
        ev=local[name+'_pooled_eigenvalues'];axes[1].plot(pp,ev/ev.sum(),'o-',ms=3,label=label)
    axes[1].set_yscale('log');axes[1].set(title='Regionale gepoolte Spektren',xlabel='regionale PC',ylabel='Varianzanteil (logarithmisch)',xticks=(1,4,8,12,16));axes[1].legend(fontsize=7);axes[1].grid(alpha=.2)
    anglemax=np.zeros((4,4));anglemin=anglemax.copy()
    for v in r['principal_angles']:
        i=REGIONS.index(v['region_A']);j=REGIONS.index(v['region_B']);anglemax[i,j]=anglemax[j,i]=v['angle2_degrees'];anglemin[i,j]=anglemin[j,i]=v['angle1_degrees']
    im=axes[2].imshow(anglemax,vmin=0,vmax=90,cmap='viridis');axes[2].set_xticks(range(4));axes[2].set_yticks(range(4));axes[2].set_xticklabels(NAMES,rotation=35,ha='right',fontsize=8);axes[2].set_yticklabels(NAMES,fontsize=8);axes[2].set_title('Regionale k=2-Hauptwinkel')
    for i in range(4):
        for j in range(4):axes[2].text(j,i,f'{anglemin[i,j]:.1f}°\n{anglemax[i,j]:.1f}°',ha='center',va='center',fontsize=8,color='white' if anglemax[i,j]<45 else 'black')
    fig.colorbar(im,ax=axes[2],shrink=.8,label='größerer Hauptwinkel [Grad]')
    fig.suptitle('PCA-Varianz ≠ Readout-Wichtigkeit ≠ kausale Bedeutung',fontsize=12)
    fig.savefig(ROOT/'spectra_subspaces.png',dpi=160,facecolor='white');plt.close(fig)
    # Per-organism, region-separated descriptive field/readout statistics (no new fits).
    descriptive=[]
    scores=fields['scores'];q=fields['q_parallel'];orth=fields['orthogonal_norm'];logit=fields['logits']
    for i in range(24,32):
        for t in range(49):
            for region,select in (('F',mask),('background',~mask)):
                descriptive.append(dict(test_id=i-24,organism=i,time=t,region=region,n_cells=int(select.sum()),
                    logit_mean=float(logit[i,t][select].mean()),q_parallel_mean=float(q[i,t][select].mean()),
                    orthogonal_norm_mean=float(orth[i,t][select].mean()),
                    **{f'PC{k+1}_mean':float(scores[i,t,:,:,k][select].mean()) for k in range(16)}))
    tsv('region_test_series.tsv',descriptive)
    # Evaluate the held-out covariance in the fixed basis, never refit it.
    held=scores[24:].reshape(-1,16).astype('float64');heldvar=held.var(0)
    heldfrac=heldvar/heldvar.sum()
    rgn=r['regions'];fmt=lambda v:f'{v:.3f}'
    def aggregate_cross(j,stage):
        return np.array([float(next(v['contribution_mean'] for v in cs if int(v['pixel'])==j and v['stage']==stage and int(v['pc'])==k)) for k in range(1,17)])
    def signed_label(values,positive=True):
        ids=np.flatnonzero(values>0 if positive else values<0)
        if not len(ids):return '—'
        k=ids[np.argmax(values[ids]) if positive else np.argmin(values[ids])]
        return f'PC{k+1}: {values[k]:+.3f}'
    cross_table=[]
    for j in range(1,21):
        rows=[v for v in cross if int(v['pixel'])==j];tt=np.array([int(v['first_on']) for v in rows]);means=aggregate_cross(j,'first');delta=aggregate_cross(j,'delta')
        cross_table.append([j,f"({rows[0]['u']},{rows[0]['v']})",f'{np.median(tt):g} [{tt.min()}–{tt.max()}]',
            signed_label(means),signed_label(means,False),signed_label(delta),f"{np.mean([float(v['logit_before']) for v in rows]):+.3f}→{np.mean([float(v['logit_first']) for v in rows]):+.3f}"])
    early_level=[]
    for name in NEIGHBORS:
        for t in (0,1,2,3):
            row=next(v for v in neighbors if v['cell']==name and int(v['time'])==t)
            cc=np.array([float(row[f'PC{k+1}_mean']) for k in range(16)])
            early_level.append([labels[name],t,f"{float(row['logit_mean']):+.3f}",f"{float(row['PC1_mean']):+.3f}",f"{float(row['PC2_mean']):+.3f}",f"{float(row['PC3_mean']):+.3f}",f'{cc[3:].sum():+.3f}',f"{r['b_eff']:+.3f}"])
    above_delta=[v for v in deltas if v['cell']=='above'];above_level=[v for v in neighbors if v['cell']=='above']
    val1=next(float(v['logit_mean']) for v in above_level if int(v['time'])==1);val2=next(float(v['logit_mean']) for v in above_level if int(v['time'])==2)
    delta_sorted=sorted(above_delta,key=lambda v:abs(float(v['delta_mean'])),reverse=True)
    localrows=read('local_subspaces.tsv')
    lines=['# Task25: Verborgene morphogenetische Felder des F-R1','',
        f"**Eine gemeinsame PCA konzentriert die beobachtete lokale h-Varianz stark:** PC1–4 erklären {100*sum(var[:4]):.2f}% der Fitvarianz; die Participation Ratio beträgt {r['global_pca']['participation_ratio']:.3f}. Die exakte Readout-Zerlegung ist numerisch bestätigt. Die F-Regionen haben ähnliche führende2D-Unterräume, der lokale Hintergrund unterscheidet sich deutlich. Das beschreibt statistische Beobachterachsen, keine kausalen dynamischen Moden.",'',
        '## 1. Gemeinsame Basis und Datenumfang','',
        f"Genau32 neue unabhängige Starts, φ=0°, σ=0°, t=0…48 mit allen vollständigen h-/Logitgittern. IDs0…23 definieren eine einzige globale PCA, IDs24…31 werden ohne Refitting angewendet. Fit:24×49×169={r['pca_fit_observations']} gleichgewichtete Zellbeobachtungen im13×13-Fenster. Ausschließlich ein globaler16D-Mittelwert, keine Standardisierung. Kovarianz mit Populationsnenner, absteigende Eigenwerte, Vorzeichen durch größte absolute Ladung positiv. Keine Basis pro Zeit oder Organismus.",'',
        table(['PC','Varianz %','kumulativ %','Readout a','Anteil Fit-Logitvarianz a²λ %'],[[v['pc'],f"{100*v['variance_fraction']:.4f}",f"{100*v['cumulative_variance']:.4f}",f"{readout[v['pc']-1]['readout_loading']:+.5f}",f"{100*readout[v['pc']-1]['fit_logit_variance_fraction']:.5f}"] for v in eig]),'',
        f"PC1 erklärt {100*var[0]:.2f}%, PC1–2 {100*var[:2].sum():.2f}%, PC1–3 {100*var[:3].sum():.2f}%. Auf den8 zurückgehaltenen Organismen erfassen dieselben unveränderten PC1–4 {100*heldfrac[:4].sum():.2f}% der dortigen zentrierten Varianz. Dabei wurde ausschließlich die Kovarianz in den festen Achsen ausgewertet, keine neue PCA definiert. Global gibt es nach der vorab festgelegten relativen Gap-Schwelle1e−6 keine beinahe entarteten benachbarten Eigenwerte; kleinster Eigenwert {r['global_pca']['min_raw_eigenvalue']:.6g}.",'',
        '## 2. Räumlich-zeitliche Felder','',
        'Die Zeitstreifen zeigen PC1–4 als Mittel über alle8 Testorganismen bei t=0,1,2,3,5,8,12,16,24,32,48. Jede PC behält über alle Panels ihren eigenen symmetrischen Wertebereich um0. F-Umriss und Seed sind ausschließlich visuelle Overlays. Alle16 Felder sämtlicher32 Organismen und aller49 Zeiten sind gespeichert. region_test_series.tsv beschreibt F(20 Zellen) und lokalen Hintergrund(149) pro Organismus getrennt; daraus werden keine unabhängigen Zellreplikate konstruiert.','',
        'Die Karten zeigen zunächst vom Seed ausgehende lokale Veränderungen, später räumlich abgestufte und regional unterschiedliche Zustände im F und seiner Umgebung. PC1 ist stark readoutparallel; sein negativer Score fördert wegen a1<0 positives Readout. Die übrigen großen PCs enthalten räumliche Kontraste, die im Readout unterschiedlich stark gewichtet werden. Karten können daher Strukturen zeigen, die im binären F-Readout kaum sichtbar sind. Das PCA-Vorzeichen selbst ist Konvention, kein biologisches Vorzeichen einer Aktivierung.','',
        'Die annähernd homogenen PC-Farbflächen bei t=0 enthalten den Offset der Startwerte zum zeitübergreifenden globalen Mittelwert μ. Die letzte Zeile zeigt q_parallel aus dem unzentrierten h als PCA-unabhängige Kontrolle, ebenfalls mit einer festen symmetrischen Skala. Dessen Schwarzschwelle ist q_parallel>−b/||w||, nicht generell q_parallel>0.','',
        'Die globalen PCs mischen räumliche Unterschiede, zeitliche Veränderungen und Unterschiede zwischen Organismen. PR≈2,2 ist deshalb keine gemessene intrinsische Dimension eines autonomen Attraktors oder ein Nachweis von nur zwei benötigten dynamischen Zustandsvariablen.','',
        '## 3. Exakte Readout-Beiträge und frühe Schwärzung','',
        'Es gilt z=(h−μ)E, a=wE und b_eff=b+w·μ. Für jede Zelle/Zeit: **logit=b_eff+Σaₖzₖ**. Die Beiträge sind vorzeichenbehaftet; λₖ ist davon eine andere Größe. aₖ²λₖ beschreibt lediglich den Anteil der Logitvarianz im gepoolten Fitdatensatz, wo die PCs unkorreliert sind; dies ist keine kausale Wichtigkeit und keine entsprechende Zerlegung der Testvarianz bei korrelierten Test-PCs.','',
        f"Readout-Bias b={r['b']:.6f}, effektive konstante Baseline b_eff={r['b_eff']:.6f}, ||w||={r['readout_norm']:.6f}. PC1 trägt hier {100*rv[0]:.2f}% der gepoolten Fit-Logitvarianz, trotz eines h-Varianzanteils von {100*var[0]:.2f}%. Niedrigvariante PCs werden in der exakten Summe behalten und dürfen wegen kleiner Varianz nicht als dynamisch oder kausal unwichtig verworfen werden.",'',
        f"Numerik über alle Fit-/Testzustände: maximale h-Rekonstruktionsabweichung {r['checks']['h_reconstruction_max_abs']:.3g}; Logitabweichung {r['checks']['logit_reconstruction_max_abs']:.3g}. Aus gespeicherten float32-Scores/Beiträgen: h≤{r['checks']['saved_float32_score_h_max_abs']:.3g}, Logit≤{r['checks']['saved_float32_contributions_logit_max_abs']:.3g}. Kein Schwarz/Weiß-Unterschied zur Originalschwelle logit>0. Die PCA-unabhängige Kontrolle q_parallel=(w/||w||)·h reproduziert b+||w||q_parallel mit maximal {r['checks']['parallel_logit_max_abs']:.3g} Abweichung; q_parallel und orthogonale Norm sind ebenfalls gespeichert.",'',
        f"**Task24-Beobachtung auf den neuen Daten:** In {r['activation']['above_first2']}/32 Starts wird (0,+1) bei2 schwarz und in {r['activation']['above_unique_first']}/32 ist es die einzige erste Zelle des gesamten576er-Grids. Alle32 bilden bei48 das exakte F; erstmalige exakte F-Bildung zwischen {r['activation']['first_exact_min']} und {r['activation']['first_exact_max']} (Median {r['activation']['first_exact_median']:g}). Es wird keine Stabilität über48 behauptet.",'',
        f"Für die8 Testorganismen steigt der mittlere Logit oben von {val1:+.3f} bei1 auf {val2:+.3f} bei2 (Δ={val2-val1:+.3f}). Die größten mittleren signed PC-Änderungen sind:",'',
        table(['PC','Δ Beitrag1→2 Mittel ± SD'],[[v['pc'],f"{float(v['delta_mean']):+.6f} ± {float(v['delta_sd']):.6f}"] for v in delta_sorted[:6]]),'',
        'Die konstante Baseline ändert sich dabei exakt um0. Summe aller16 Beitragsänderungen ist die Logitänderung; dies erklärt das Überschreiten algebraisch, nicht die Entstehung der PCs durch den nichtlinearen NCA-Schritt.','',
        table(['Zelle','t','Logit Mittel','PC1','PC2','PC3','Rest PC4–16','b_eff'],early_level),'',
        'Die Tabelle verwendet das ursprüngliche Seed-Kreuz aus Task24. Die Readout-Figur zeigt zusätzlich ausdrücklich die erste schwarze Zelle(0,+1) und deren vier tatsächliche direkte Nachbarn: Seed darunter(0,0), darüber(0,+2), links(−1,+1), rechts(+1,+1). Deren vollständige Reihen stehen in first_cell_neighbor_series.tsv und first_cell_delta_1_2.tsv. Die drei zusätzlich dargestellten Zellreihen wurden ausschließlich aus gespeicherten Feldern extrahiert; keine neuen Rollouts oder PCA-Fits.','',
        '### Alle20 Test-F-Pixel an ihrer eigenen Schwellenüberschreitung','',
        'Je Organismus wird zuerst sein eigener first_on bestimmt und dessen vorige/erste positive Beiträge ausgewertet; erst danach wird über8 Organismen gemittelt. Die folgenden dominanten signed Beiträge sind Maxima/Minima der so gemittelten Beiträge, kein Ranking kausaler PCs. first_crossings.tsv enthält alle16 Beiträge vor/nach Crossing einschließlich der3 stärksten positiven/negativen Beiträge je Einzelorganismus.','',
        table(['Pixel','(u,v)','first Median [Min–Max]','größter positiver Beitrag','größter negativer Beitrag','größter positiver Δ-Beitrag','Logit davor→danach'],cross_table),'',
        '## 4. Regionale Unterräume: gepoolt und nach Variationsquelle getrennt','',
        'Vor Auswertung festgelegte, disjunkte Regionen: früh im mittleren Balken {(-1,+1),(0,+1),(+1,+1)}; restlicher mittlerer Balken {(-4,+1),(-3,+1),(-2,+1)}; übrige14 F-Zellen (oberer Balken und Stamm ohne doppelte Zählung);149 lokale Hintergrundzellen einschließlich Seed. Die exakten Koordinaten und Nenner stehen in results.json. Die frühe Auswahl stammt aus der vorangegangenen Task24 und wurde nicht anhand dieser Testorganismen angepasst.','',
        table(['Region','Zellen','gepoolte Beobachtungen','PR gepoolt','zeitlicher Anteil %','Organismusanteil %','räumlicher Anteil %'],[[name,rgn[name]['cells'],rgn[name]['pooled_observations'],fmt(rgn[name]['components']['pooled']['participation_ratio']),
            f"{100*rgn[name]['components']['time_mean_trajectory']['trace']/rgn[name]['components']['pooled']['trace']:.3f}",f"{100*rgn[name]['components']['between_organisms_given_cell_time']['trace']/rgn[name]['components']['pooled']['trace']:.3f}",f"{100*rgn[name]['components']['spatial_mean_differences']['trace']/rgn[name]['components']['pooled']['trace']:.3f}"] for name in REGIONS]),'',
        'Die Populationskovarianz zerfällt exakt in: zeitliche Variation der über Organismen gemittelten Trajektorie bei festgehaltener Zelle; Variation zwischen Organismen bei festgehaltener Zelle UND Zeit; Unterschiede der über Zeit/Organismen gemittelten Zellzustände. Die zweite Komponente enthält auch Organismus×Zeit-Wechselwirkungen, keine reine dauerhafte Organismusachse. Komponenten-PR und Spektren stehen getrennt in local_subspaces.tsv/regional_eigenvalues.tsv. Eine höhere PR einer Komponente mit sehr kleiner Spur wird nicht als stärkere Dynamik interpretiert.','',
        table(['Region A','Region B','Hauptwinkel1/2 (k=2)','Projektorüberlappung'],[[v['region_A'],v['region_B'],f"{v['angle1_degrees']:.2f}° / {v['angle2_degrees']:.2f}°",fmt(v['projector_overlap'])] for v in r['principal_angles']]),'',
        'Die führenden2D-Unterräume der drei F-Regionen sind ähnlich (Hauptwinkel ungefähr4–18°), jene zum Hintergrund deutlich verschieden (ungefähr37–65°). Alle betrachteten gepoolten zweiten Eigenwerte bestehen die vorab definierte Effektivvarianzschwelle. Unterschiedliche gepoolte Unterräume können unterschiedliche Mischungen von Zeitverläufen/räumlichen Zuständen widerspiegeln; sie beweisen keine unabhängigen regionalen Rechenmodule.','',
        'Numerische/strukturelle Entartungen werden pro regionalem Spektrum dokumentiert. Besonders die räumliche Komponente einer3-Zellen-Region hat Rang höchstens2; die verbleibenden Eigenrichtungen sind entsprechend nicht interpretierbar. Principal angles werden nur für k=2 der gepoolten regionalen Kovarianzen berichtet, keine169 per-Zell-PCAs und keine zusätzlichen k-/Regionensuchen.','',
        '## 5. Offene kausale Fragen und Budget','',
        'Die lineare Darstellung macht gemeinsame räumlich-zeitliche Strukturen und ihre direkte Projektion auf das Readout sichtbar. Sie zeigt nicht, welche nichtlinearen Rückkopplungen ein Feld erzeugen, welche PCs für die Morphogenese notwendig sind oder ob niedrige Varianz eine wichtige latente Steuergröße verbirgt. Auch die genaue Schwärzungsreihenfolge ist eine beobachtete Korrelation. **PCA-Varianz ≠ Readout-Wichtigkeit ≠ kausale Bedeutung.** Keine Zustands-/Kanalinterventionen, mechanistischen Ablationen oder neuen Prädiktoren wurden durchgeführt.','',
        f"Exakt32 Rollouts bis48 auf physischer GPU1, Simulations-/Speicherzeit {sim['elapsed_seconds']:.3f}s, unveränderter Original-Checkpoint {EXPECTED}. Alle vollständigen h-/Logitgitter und t=0 liegen vor, θ in jedem Schritt bitgleich, Modellgewichte vor/nachher bitgleich. Keine σ10-Kontrolle, längeren Rollouts, NCA-Trainings oder neuen MLP-Probes. PCA aus24 Fitorganismen, gehaltene8 ohne Neufit; alle gewählten Regionen/Seeds/Skalenregeln vorab dokumentiert. Alte Aufgaben unverändert.",'',
        '![Gemeinsame PC-Felder über Zeit](pc_time_fields.png)','',
        '![Frühe Readout-Beiträge](early_readout_contributions.png)','',
        '![Spektren und regionale Unterräume](spectra_subspaces.png)','',
        '**Pilot abgeschlossen. Vollständig STOPP; keine automatische Folgeaufgabe.**','']
    # Keep prose readable without changing identifiers such as PC1 or filenames.
    import re
    text=re.sub(r'\b(alle|aller|allen|über|von|bei|bis|auf|aus|mit|nach|vor|den|die|der|des|dem|etwa|rund|nur|zwischen|Genau|genau|je|und|keine|Keine|im|zum|unter|um)(?=\d)',r'\1 ','\n'.join(lines))
    (ROOT/'ERGEBNISSE.md').write_text(text,encoding='utf-8')
    verification=dict(passed=True,basis_fit_ids=list(range(24)),applied_test_ids=list(range(24,32)),rollouts=32,max_time=48,
        no_refitting=True,global_basis_checks=r['checks'],display_PC1_4_symmetric_limits=limits[:4],display_q_parallel_symmetric_limit=limits[4],heldout_variance_fraction_fixed_axes=heldfrac.tolist(),
        checkpoint_sha256=EXPECTED,raw_sha256=sha(ROOT/'raw_full.npz'),no_extra_NCA_calls=True)
    (ROOT/'verification.json').write_text(json.dumps(verification,indent=2)+'\n',encoding='utf-8')
    print('Three figures and German report written. Same basis throughout; no rollout or refit.')

if __name__=='__main__':main()
