"""Artifact-only verification, two figures, and a bounded scientific report."""
import csv
import json
from pathlib import Path
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from probes import ROOT,OLD,TIMES,load,predict,tsv
from probe_reference import metrics,sha,EXPECTED

def readrows(name):
    with (ROOT/name).open(encoding='utf-8') as f:return list(csv.DictReader(f,delimiter='\t'))

def table(headers,rows):
    return '\n'.join(['| '+' | '.join(headers)+' |','|'+'|'.join(['---']*len(headers))+'|',
        *['| '+' | '.join(map(str,row))+' |' for row in rows]])

def main():
    torch.set_num_threads(2)
    r=json.loads((ROOT/'results.json').read_text());a=json.loads((ROOT/'audit.json').read_text())
    assert r['complete'] and r['plan_sha256']==sha(ROOT/'plan.json') and r['source_audit_sha256']==sha(ROOT/'audit.json')
    assert a['all_h16_bitwise'] and a['short_rollouts']==96 and a['max_new_time']==24
    assert sha(ROOT.parent/'20_Frozen_Robustness_From_Scratch/runs/R1/best.pt')==EXPECTED
    for name,value in a['source_cohort_hashes'].items():assert sha(OLD/name)==value
    records=readrows('organism_metrics.tsv');lookup={(v['analysis'],int(v['sigma']),int(v['time']),v['probe'],int(v['organism']),v['region']):v for v in records}
    pp=np.load(ROOT/'predictions.npz');maps=np.load(ROOT/'spatial_error_maps.npz');checks=0
    spatial=[];ring=[];radial=[]
    for s in (0,10):
        train=load(s,'train');test=load(s,'test');y=test['uv'];mask=test['local_target_F']
        for t in TIMES:
            for bg in (False,True) if t in (32,128) else (False,):
                suffix=f's{s}_t{t}'+('_background' if bg else '')
                state=torch.load(ROOT/f'probe_{suffix}.pt',map_location='cpu',weights_only=True)
                trainh=train[f'h{t}'][~train['local_target_F']] if bg else train[f'h{t}'].reshape(-1,16)
                x=torch.from_numpy(trainh)
                assert torch.allclose(x.mean(0),state['mean'],atol=1e-6)
                assert torch.allclose(x.std(0,unbiased=False).clamp_min(1e-6),state['sd'],atol=1e-6)
                net=torch.nn.Sequential(torch.nn.Linear(16,32),torch.nn.ReLU(),torch.nn.Linear(32,32),torch.nn.ReLU(),torch.nn.Linear(32,2))
                net.load_state_dict(state['MLP']);net.eval()
                name='MLP_background' if bg else 'MLP'
                saved=pp[suffix] if bg else pp[suffix+'_MLP']
                actual=predict('MLP',net,state['mean'],state['sd'],test[f'h{t}'])
                assert np.allclose(actual,saved,atol=1e-4,rtol=1e-5)
                if not bg:
                    pred=predict('Ridge',state['Ridge'],state['mean'],state['sd'],test[f'h{t}'])
                    assert np.allclose(pred,pp[suffix+'_Ridge'],atol=1e-4,rtol=1e-5)
            for analysis,names in (('time',('Ridge','MLP','Mean')),('background',('MLP_background','MLP','Mean'))):
                if analysis=='background' and t not in (32,128):continue
                for name in names:
                    key=f's{s}_t{t}_background' if name=='MLP_background' else f's{s}_t{t}_{name}'
                    pred=pp[key]
                    for i in range(16):
                        for region,select in (('all',np.ones(169,bool)),('inside_F',mask[i]),('outside_F',~mask[i])):
                            values=metrics(pred[i],y,select);row=lookup[(analysis,s,t,name,i,region)]
                            assert int(row['n_cells'])==int(select.sum())
                            assert all(np.isclose(float(row[k]),v,atol=1e-6) for k,v in values.items());checks+=1
                    if analysis=='time' or name=='MLP_background':
                        errors=np.linalg.norm(pred-y,axis=-1)
                        avg=errors.mean(0);sd=errors.std(0,ddof=1)
                        for i in range(169):spatial.append(dict(sigma=s,time=t,probe=name,u=int(y[i,0]),v=int(y[i,1]),inside_F=bool(mask[0,i]),
                            n_organisms=16,mean_error=float(avg[i]),error_sd=float(sd[i])))
                        if name=='MLP':
                            assert np.allclose(avg.reshape(13,13),maps[f's{s}_t{t}_MLP_mean_error'])
                            rad=np.max(abs(y),axis=1);selected=~mask[0]
                            corr=np.corrcoef(rad[selected],avg[selected])[0,1]
                            radial.append(dict(sigma=s,time=t,background_cells=149,pearson_error_vs_max_radius=float(corr)))
    for row in r['metrics']:
        selected=[v for v in records if v['analysis']==row['analysis'] and int(v['sigma'])==row['sigma'] and int(v['time'])==row['time'] and v['probe']==row['probe'] and v['region']==row['region'] and (row['phi']=='all' or int(v['phi'])==row['phi'])]
        assert len(selected)==row['n_organisms']
        for k in ('MAE_u','MAE_v','mean_distance','R2_u','R2_v'):
            values=[float(v[k]) for v in selected]
            assert np.isclose(np.mean(values),row[k]) and np.isclose(np.std(values,ddof=1),row[k+'_sd'])
    rings=readrows('radius_organism_metrics.tsv')
    for combo in sorted(set((v['sigma'],v['time'],v['probe'],v['radius']) for v in rings)):
        selected=[v for v in rings if (v['sigma'],v['time'],v['probe'],v['radius'])==combo]
        values=[float(v['mean_distance']) for v in selected]
        ring.append(dict(sigma=int(combo[0]),time=int(combo[1]),probe=combo[2],radius=combo[3],n_organisms=16,
            n_cells_per_organism=int(selected[0]['n_cells']),mean_distance=float(np.mean(values)),mean_distance_sd=float(np.std(values,ddof=1))))
    tsv('spatial_maps.tsv',spatial);tsv('metrics_radius.tsv',ring);tsv('metrics_spatial.tsv',radial)
    cross=readrows('cross_time.tsv');crossrows=[]
    for s in (0,10):
        for train_t in TIMES:
            for test_t in TIMES:
                values=[float(v['mean_distance']) for v in cross if (int(v['sigma']),int(v['train_time']),int(v['test_time']))==(s,train_t,test_t)]
                crossrows.append(dict(sigma=s,train_time=train_t,test_time=test_t,n_organisms=16,mean_distance=float(np.mean(values)),mean_distance_sd=float(np.std(values,ddof=1))))
    tsv('metrics_cross_time.tsv',crossrows)
    def get(s,t,p,region='all',analysis='time',phi='all'):
        return next(v for v in r['metrics'] if (v['sigma'],v['time'],v['probe'],v['region'],v['analysis'],v['phi'])==(s,t,p,region,analysis,phi))
    # Figure 1, with organism SD (not SEM).
    fig,axes=plt.subplots(1,3,figsize=(14,4.5),constrained_layout=True)
    for ax,s in zip(axes[:2],(0,10)):
        for pname,color in (('Mean','#777777'),('Ridge','#0072b2'),('MLP','#b02988')):
            yy=np.array([get(s,t,pname)['mean_distance'] for t in TIMES]);sd=np.array([get(s,t,pname)['mean_distance_sd'] for t in TIMES])
            ax.plot(TIMES,yy,'o-',color=color,label=pname);ax.fill_between(TIMES,yy-sd,yy+sd,color=color,alpha=.13)
        ax.set_xscale('log',base=2);ax.set_xticks(TIMES);ax.set_xticklabels(TIMES)
        ax.set(title=f'Zeitpunktspezifisch · σ={s}°',xlabel='Zeitpunkt t (logarithmisch)',ylabel='Mittlere Positionsdistanz [Zellen]',ylim=(0,5.5));ax.legend(fontsize=8);ax.grid(alpha=.2)
    conditions=((0,32),(0,128),(10,32),(10,128))
    for j,(name,label,color) in enumerate((('Mean','Nullbaseline','#777777'),('MLP','Alle-Zellen-MLP','#b02988'),('MLP_background','Hintergrund-MLP','#009e73'))):
        yy=[get(s,t,name,'outside_F','background')['mean_distance'] for s,t in conditions]
        sd=[get(s,t,name,'outside_F','background')['mean_distance_sd'] for s,t in conditions]
        axes[2].bar(np.arange(4)+(j-1)*.25,yy,.24,color=color,label=label,yerr=sd,capsize=2)
    axes[2].set_xticks(range(4));axes[2].set_xticklabels([f'{s}°\nt={t}' for s,t in conditions]);axes[2].set(title='Identische Hintergrund-Testzellen',ylabel='Mittlere Positionsdistanz [Zellen]',ylim=(0,6));axes[2].legend(fontsize=8);axes[2].grid(axis='y',alpha=.2)
    fig.suptitle('F-R1: einzelne 16D-Zellzustände · 16 Testorganismen · Streuung zwischen Organismen',fontsize=12)
    fig.savefig(ROOT/'time_background.png',dpi=160,facecolor='white');plt.close(fig)
    # Figure 2, common scales; no selection based on observed performance.
    conditions=((0,16),(0,32),(0,128),(10,16),(10,32),(10,128))
    vmax=float(np.ceil(max(np.max(maps[f's{s}_t{t}_representative_error']) for s,t in conditions)))
    fig,axes=plt.subplots(6,6,figsize=(14,13),constrained_layout=True)
    for row,(s,t) in enumerate(conditions):
        true=maps[f's{s}_true_uv'];pred=maps[f's{s}_t{t}_representative_pred'];mask=maps[f's{s}_F_mask']
        data=(true[...,0],true[...,1],pred[...,0],pred[...,1],maps[f's{s}_t{t}_representative_error'],maps[f's{s}_t{t}_MLP_mean_error'])
        for col,values in enumerate(data):
            ax=axes[row,col];image=ax.imshow(values,origin='lower',extent=(-6.5,6.5,-6.5,6.5),cmap='coolwarm' if col<4 else 'magma',vmin=-6 if col<4 else 0,vmax=6 if col<4 else vmax)
            ax.contour(np.arange(-6,7),np.arange(-6,7),mask,levels=[.5],colors='black',linewidths=.6)
            ax.set_xticks((-6,0,6));ax.set_yticks((-6,0,6));ax.set_aspect('equal')
            if row==0:ax.set_title(('Wahres u','Wahres v','MLP û','MLP v̂','Fehler ID0','Fehler Mittel 16')[col],fontsize=10)
            if col==0:ax.set_ylabel(f'σ={s}°, t={t}\nv')
            if row==5:ax.set_xlabel('u')
            if col==0:coord_image=image
            if col==5:err_image=image
    fig.colorbar(coord_image,ax=axes[:,:4],location='bottom',shrink=.55,label='Koordinate [Zellen], Sättigung außerhalb ±6')
    fig.colorbar(err_image,ax=axes[:,4:],location='bottom',shrink=.65,label='Positionsfehler [Zellen]')
    fig.suptitle('Zeitpunktspezifische MLP-Karten · vorab ID0 je σ, Pose 0°\nF-Kontur nur zur Orientierung; letzte Spalte: Mittel über alle 16 Testorganismen',fontsize=12)
    fig.savefig(ROOT/'position_error_maps.png',dpi=150,facecolor='white');plt.close(fig)
    old=json.loads((OLD/'results.json').read_text());oldget=lambda s,t,p:next(v for v in old['metrics'] if (v['sigma'],v['time'],v['probe'],v['region'],v['phi'])==(s,t,p,'all','all'))
    fmt=lambda x:f'{x:.3f}'
    score=lambda s,t,p:f"{get(s,t,p)['mean_distance']:.3f} ± {get(s,t,p)['mean_distance_sd']:.3f}"
    early=[s for s in (0,10) if get(s,8,'MLP')['mean_distance']<get(s,8,'Mean')['mean_distance']]
    assert early==[0,10]
    lines=['# Task23: Frühe Ortsinformation und Hintergrunddekodierung','',
        '**Ja: Bereits bei t=16 ist Ortsinformation mit einer eigens dafür trainierten Probe auslesbar.** Der Testfehler fällt gegenüber dem alten rückwärts angewandten MLP stark. Ein kleiner Vorteil gegenüber der Nullbaseline ist bereits bei t=8 sichtbar, dem frühesten hier getesteten Zeitpunkt. Auch ausschließlich auf Hintergrundzellen trainierte Probes dekodieren Positionen außerhalb des F. Die Rekonstruktion bleibt räumlich ungleichmäßig und deutlich von einer exakten Karte entfernt.','',
        '## 1. Zeitliche Dekodierbarkeit','',
        'Alle Distanzwerte in Zellabständen, Mittel ± Stichproben-SD über 16 Testorganismen. Zuerst werden die 169 Zellen pro Organismus zusammengefasst. Die Testorganismen entsprechen exakt Task22 und wurden dort bereits ausgewertet; sie sind von Probe-Train/Validation getrennt, aber keine neue externe Testpopulation.','',
        table(['σ','t','Nullbaseline','Ridge','MLP','MLP R² u/v'],[[s,t,score(s,t,'Mean'),score(s,t,'Ridge'),score(s,t,'MLP'),f"{get(s,t,'MLP')['R2_u']:.3f} / {get(s,t,'MLP')['R2_v']:.3f}"] for s in (0,10) for t in TIMES]),'',
        '**t=16 direkt gegenüber Task22:**','',
        table(['σ','Task22: Cross-Time-MLP bei16','Task23: eigenes16er-MLP','Eigenes16er-Ridge'],[[s,fmt(oldget(s,16,'MLP')['mean_distance']),fmt(get(s,16,'MLP')['mean_distance']),fmt(get(s,16,'Ridge')['mean_distance'])] for s in (0,10)]),'',
        'Task22 trainierte ein gemeinsames MLP auf32/48/128. Sein Versagen bei16 war daher kein Beleg für fehlende frühe Information. Die jetzigen 16er-Probes werden dagegen ausschließlich mit h16 trainiert. Es ändern sich nicht nur die Trainingszeitverteilung, sondern auch Stichprobenmenge, Optimierungsweg und Probe-Seed; der Vergleich isoliert keinen einzelnen dieser Faktoren.','',
        '**Erstes beobachtetes Signal:** Bei t=8 verbessert sich das MLP von4,961 auf etwa4,72 Zellen; R²_u/v liegen nur um0,02. Das ist schwache, grobe Information, keine präzise Koordinatenkarte. t<8 wurde nicht getestet. Ohne weitere Kontrollen wird kein exakter Entstehungszeitpunkt und keine statistisch abgesicherte Schwelle behauptet. Bei16 und24 nimmt der Vorteil deutlich zu.','',
        'Die Fehlerentwicklung ist nicht strikt monoton: Die separat und begrenzt trainierte128er-Probe ist teilweise schlechter als die48er-Probe. Dies belegt keine spätere Löschung der Ortsinformation. Alle 16 MLPs erreichen das100-Epochen-Limit; viele beste Zustände liegen am Ende. Verschiedene Probes/Seeds, begrenzte Optimierung und unterschiedlich auslesbare Repräsentationen verhindern eine solche Schlussfolgerung. Es wurde nicht nachtrainiert.','',
        '## 2. Hintergrund-only-Kontrolle','',
        'Gleiche149 vorgeschriebene Hintergrund-Testzellen pro Organismus für jeden Vergleich. Die Hintergrundprobes sehen auch beim Training/der Validierung ausschließlich Hintergrundzellen; die Alle-Zellen-MLPs stammen vom identischen Zeitpunkt aus TeilA.','',
        table(['σ','t','Nullbaseline','Alle-Zellen-MLP','Hintergrund-only-MLP','Hintergrund-MLP R² u/v'],[[s,t,*[f"{get(s,t,p,'outside_F','background')['mean_distance']:.3f} ± {get(s,t,p,'outside_F','background')['mean_distance_sd']:.3f}" for p in ('Mean','MLP','MLP_background')],f"{get(s,t,'MLP_background','outside_F','background')['R2_u']:.3f} / {get(s,t,'MLP_background','outside_F','background')['R2_v']:.3f}"] for s,t in ((0,32),(0,128),(10,32),(10,128))]),'',
        'Die Hintergrund-only-Probes bleiben bei beidenσ deutlich besser als die konstante Nullbaseline. Hier schlagen sie sogar die auf allen Zellen trainierten Zeitprobes im Hintergrundtest. Dies ist ein diagnostischer Vergleich unterschiedlicher Probe-Trainingsverteilungen, kein allgemeiner Optimalitätsbeweis. Eine bloße F/Background-Klassifikation genügt nicht als Erklärung, weil die gesamte Trainings-/Testhauptregion außerhalb des F liegt. Regionale Zustandskorrelationen bleiben als Quelle der Ortsinformation möglich.','',
        '**Rein diagnostischer OOD-Test auf den20 F-Zellen:**','',
        table(['σ','t','Alle-Zellen-MLP innen','Hintergrund-MLP innen'],[[s,t,*[fmt(get(s,t,p,'inside_F','background')['mean_distance']) for p in ('MLP','MLP_background')]] for s,t in ((0,32),(0,128),(10,32),(10,128))]),'',
        'Die F-Zellen waren nicht in der Trainings-/Validierungsverteilung der Hintergrundprobe. Diese Zahlen dürfen deren Hintergrunddekodierung weder ersetzen noch als gleichartige Generalisierung interpretiert werden.','',
        '## 3. Winkelunordnung','',
        '10° verschlechtert die Rekonstruktion meist moderat, hebt den Effekt aber nicht auf. Bereits das16er-MLP schlägt die Nullbaseline bei beidenσ. Bei128 bleibt die Hintergrund-only-Probe mit rund2,37 Zellen gegenüber2,16 bei0° klar auslesbar. Dieσ-Kohorten sind verschiedene Organismen, und jede Probe wird eigenständig trainiert; keine gepaarte Signifikanzbehauptung zwischenσ.','',
        '## 4. Räumliche Fehlerstruktur','',
        'Die Fehler sind weder homogen noch nur auf F-Abschnitte begrenzt: Sie wachsen überwiegend mit dem Seedabstand und enthalten zusätzlich regionale Asymmetrien. Die Hintergrund-Korrelation von mittlerem Fehler und maximalem Seedabstand liegt bei t=16 um 0,88–0,89 und bei t=32/128 um 0,59–0,64. Besonders die äußeren Ecken bleiben schlecht rekonstruiert; nahe dem Seed ist die Vorhersage meist genauer. Die u/v-Karten zeigen regionale Gradienten, aber auch Zusammenziehungen, Sättigung und lokale Verzerrungen statt einer überall präzisen Koordinatenkarte. Mittlere Fehlerkarten werden aus denselben kanonischen Positionen über 16 Testorganismen gebildet. Zur Prüfung radialer Struktur dient die folgende, auf tatsächlich vorhandene Hintergrundzellen begrenzte Ringdiagnostik (maximale Koordinatennorm):','',
        table(['σ','t','Probe','Ring','Zellen/Organismus','Fehler ± SD'],[[v['sigma'],v['time'],v['probe'],v['radius'],v['n_cells_per_organism'],f"{v['mean_distance']:.3f} ± {v['mean_distance_sd']:.3f}"] for v in ring if v['probe'] in ('MLP','MLP_background')]),'',
        'Die Nullbaseline ist auf denselben Ringen in metrics_radius.tsv enthalten: Größere Rohfehler außen sind teilweise schon geometrisch zu erwarten. Eine radiale Fehlerzunahme allein beweist deshalb keine radiale Kodierung. metrics_spatial.tsv nennt ergänzend die deskriptive Korrelation zwischen mittlerem Fehler und maximalem Seedabstand. Lokale Abweichungen von diesem Muster sind anhand der gemittelten Karten sichtbar. Weder eine nur grobe Seed-Richtung noch regionale Domänen oder kontinuierliche Positionskodierung lassen sich durch diese Probes eindeutig als interner Mechanismus identifizieren. Teilweise Koordinateninformation ist auslesbar; eine exakte oder kausal verwendete Karte ist nicht nachgewiesen.','',
        'spatial_error_maps.npz und spatial_maps.tsv liefern Karten für alle sechs Zeiten und beideσ, einschließlich Ridge/Nullbaseline sowie Hintergrundprobes. Die zweite Figur beschränkt sich wie vorab festgelegt auf16/32/128, ID0 jeσ, Pose0°. F ist ausschließlich eine Kontur, kein Input.','',
        '## 5. Orientierung, Cross-Time und F-Korrektheit','',
        table(['σ','t','MLP φ0°','90°','180°','270°'],[[s,t,*[fmt(get(s,t,'MLP',phi=phi)['mean_distance']) for phi in (0,90,180,270)]] for s in (0,10) for t in TIMES]),'',
        'Vier Testorganismen pro Pose erlauben nur eine grobe Orientierungskontrolle. Alle16/16 Testorganismen bilden bei beidenσ sowohl bei48 als auch128 exakt das vorgeschriebene F, jede Pose4/4. Dies sind die gespeicherten Einzelzeitprüfungen aus Task22, kein neuer Vollrollout und kein Nachweis durchgehender Erhaltung.','',
        'Die kostenfreie Cross-Time-Auswertung steht als6×6-Zahlentabelle jeσ in metrics_cross_time.tsv; Einzelorganismen in cross_time.tsv. Diagonalen sind zeitpunktspezifische Auslesbarkeit, Nebendiagonalen Generalisierung über Repräsentationsveränderungen. Gute/schlechte Nebendiagonalen ersetzen nicht die separat trainierte Zeitprobe.','',
        '## Reproduktion, Budget und Grenzen','',
        f"Exakt96 kurze lokale CPU-Rollouts bis24, keine neuen128er-Rollouts. Vollständige h16-/Seed-/Pose-/Masken-Reproduktion bitgleich zu Task22. Frühdatenerhebung {a['elapsed_seconds']:.3f}s, PyTorch {a['torch']}; sämtliche12 Ridge-,12 Zeit-MLP- und4 Hintergrund-MLP-Fits seriell auf Server-CPU mit PyTorch {r['torch']} in {r['elapsed_seconds']:.3f}s. Maximal100 Epochen, unveränderte Trainingsregeln, keine zusätzliche Shuffle-Serie, keine NCA-Parameteränderung. Checkpoint-SHA in audit.json; plan.json vorab festgelegt. Geschlossene Daten-/Split-/Budgetprüfung und Reproduktion gespeicherter Vorhersagen ohne neue Fits/Rollouts in verification.json.",'',
        'Historische Task22-Werte sind gepaart nach denselben Organismen, aber die Analyseprobes verwenden hier die Server-CPU/PyTorch-Version und andere vorab festgelegte Probe-Seeds. Deshalb sind Optimierungsunterschiede, etwa ein schlechterer zeitpunktspezifischer Decoder gegenüber dem alten gepoolten Decoder bei128, keine direkte Aussage über den Informationsgehalt der NCA-Zustände.','',
        'Die historische Shuffle-Kontrolle liefert ab32 etwa triviale Testleistung. Die jetzigen frühen Effekte sind klein, die späteren Rekonstruktionen keineswegs nahezu perfekt; keine neue Shuffle-Kontrolle wurde hinzugefügt. Keine Konfidenzintervalle über Zellen, keine Hypothesentests oder nachträgliche Auswahl besonders guter Beispiele. **Statistische Auslesbarkeit, Cross-Time-Generalisation und Hintergrund-only-Dekodierung bleiben getrennte Aussagen; keine davon belegt kausale Verwendung durch das NCA.**','',
        '![Zeitkurven und Hintergrundkontrolle](time_background.png)','',
        '![Positions- und Fehlerkarten](position_error_maps.png)','',
        '**Pilot vollständig abgeschlossen. Keine weitere Trainingsrunde, Intervention oder automatische Folgeaufgabe.**','']
    (ROOT/'ERGEBNISSE.md').write_text('\n'.join(lines),encoding='utf-8')
    verification=dict(passed=True,individual_metric_checks=checks,aggregate_rows=len(r['metrics']),all_16_probe_predictions_reproduced=True,
        all_standardization_train_only=True,checkpoint_sha256=EXPECTED,short_rollouts=96,max_new_time=24,
        historical_cohort_bitwise=True,no_extra_training_or_rollouts_for_verification=True)
    (ROOT/'verification.json').write_text(json.dumps(verification,indent=2)+'\n',encoding='utf-8')
    print('PASS: probes, metrics and spatial maps verified. Two figures and report written.')

if __name__=='__main__':main()
