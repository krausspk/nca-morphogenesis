"""Recompute summaries from saved predictions; render one scientific figure."""
import csv
import json
from pathlib import Path
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pilot import metrics, sha, EXPECTED, SOURCE

ROOT=Path(__file__).resolve().parent

def table(headers,rows):
    return '\n'.join(['| '+' | '.join(headers)+' |','|'+'|'.join(['---']*len(headers))+'|',
        *['| '+' | '.join(map(str,row))+' |' for row in rows]])

def main():
    r=json.loads((ROOT/'results.json').read_text(encoding='utf-8'))
    assert r['rollouts']==96 and r['max_time']==128 and r['nca_weights_unchanged']
    assert sha(SOURCE/'runs/R1/best.pt')==EXPECTED
    records=list(csv.DictReader((ROOT/'organism_metrics.tsv').open(encoding='utf-8'),delimiter='\t'))
    checked=0
    for s in (0,10):
        splits={split:np.load(ROOT/f'cohort_sigma{s}_{split}.npz') for split in ('train','validation','test')}
        for split,n in (('train',24),('validation',8),('test',16)):
            c=splits[split]
            assert c['h16'].shape==(n,169,16)
            assert all(np.sum(c['pose']==phi)==n//4 for phi in (0,90,180,270))
            assert np.all(c['uv'][84]==0)
        weights=torch.load(ROOT/f'probes_sigma{s}.pt',map_location='cpu',weights_only=True)
        train=torch.cat([torch.from_numpy(splits['train'][f'h{t}']).reshape(-1,16) for t in (32,48,128)])
        assert torch.equal(train.mean(0),weights['mean'])
        assert torch.equal(train.std(0,unbiased=False).clamp_min(1e-6),weights['sd'])
        net=torch.nn.Sequential(torch.nn.Linear(16,32),torch.nn.ReLU(),torch.nn.Linear(32,32),torch.nn.ReLU(),torch.nn.Linear(32,2))
        net.load_state_dict(weights['MLP']); net.eval()
        predictions=np.load(ROOT/f'predictions_sigma{s}.npz'); c=splits['test']; y=c['uv']
        with torch.no_grad():
            for t in (16,32,48,128):
                xx=(torch.from_numpy(c[f'h{t}'])-weights['mean'])/weights['sd']
                ext=torch.cat((xx,torch.ones(16,169,1)),-1)
                assert np.allclose(net(xx).numpy(),predictions[f'MLP_{t}'],atol=1e-5)
                assert np.allclose((ext@weights['ridge']).numpy(),predictions[f'Ridge_{t}'],atol=1e-5)
                for name in ('Ridge','MLP','ShuffleRidge','Mean'):
                    pred=predictions[f'{name}_{t}']
                    for i in range(16):
                        for region,mask in (('all',np.ones(169,bool)),('inside_F',c['local_target_F'][i]),('outside_F',~c['local_target_F'][i])):
                            actual=metrics(pred[i],y,mask)
                            row=next(v for v in records if int(v['sigma'])==s and int(v['time'])==t and v['probe']==name and int(v['organism'])==i and v['region']==region)
                            assert all(np.isclose(val,float(row[key]),atol=1e-6) for key,val in actual.items()); checked+=1
    summary=r['metrics']
    for row in summary:
        subset=[v for v in records if int(v['sigma'])==row['sigma'] and int(v['time'])==row['time'] and v['probe']==row['probe'] and v['region']==row['region'] and (row['phi']=='all' or int(v['phi'])==row['phi'])]
        assert len(subset)==row['n_organisms']
        for key in ('MAE_u','MAE_v','mean_distance','R2_u','R2_v'):
            values=[float(v[key]) for v in subset]
            assert np.isclose(np.mean(values),row[key]) and np.isclose(np.std(values,ddof=1),row[key+'_sd'])
    def get(s,t,p,region='all',phi='all'):
        return next(x for x in summary if (x['sigma'],x['time'],x['probe'],x['region'],x['phi'])==(s,t,p,region,phi))
    # No selection by quality: organism 0 of each sigma test cohort, fixed in pilot.
    fig,axes=plt.subplots(4,3,figsize=(10,12),constrained_layout=True)
    conditions=((0,32),(0,128),(10,32),(10,128))
    for row,(s,t) in enumerate(conditions):
        c=np.load(ROOT/f'cohort_sigma{s}_test.npz'); y=c['uv']; mask=c['local_target_F'][0]
        pp=np.load(ROOT/f'predictions_sigma{s}.npz')
        for col,name in enumerate(('True','Ridge','MLP')):
            ax=axes[row,col]; pred=y if name=='True' else pp[f'{name}_{t}'][0]
            ax.scatter(y[:,0],y[:,1],s=5,c='lightgray',zorder=1)
            ax.scatter(y[mask,0],y[mask,1],s=25,facecolors='none',edgecolors='black',linewidths=.4,zorder=2)
            if name!='True':
                ax.quiver(y[:,0],y[:,1],pred[:,0]-y[:,0],pred[:,1]-y[:,1],angles='xy',scale_units='xy',scale=1,width=.002,color='gray',alpha=.4,zorder=1)
            scatter=ax.scatter(pred[:,0],pred[:,1],c=y[:,0],cmap='viridis',vmin=-6,vmax=6,s=10,zorder=3)
            error=np.linalg.norm(pred-y,axis=1).mean()
            ax.set(title=f'{name}'+('' if name=='True' else f' · Fehler {error:.2f} Zellen'),xlim=(-8,8),ylim=(-8,8),aspect='equal',xticks=(-6,0,6),yticks=(-6,0,6))
            assert np.max(abs(pred))<8,'Figure range would crop predictions'
            ax.axhline(0,color='gray',lw=.3); ax.axvline(0,color='gray',lw=.3)
            if col==0: ax.set_ylabel(f'σ={s}°, t={t}\nv (oben positiv)')
            if row==3: ax.set_xlabel('u (rechts positiv)')
    fig.colorbar(scatter,ax=axes,label='Wahres u der jeweiligen Zelle',shrink=.65,pad=.02)
    fig.suptitle('Positionen aus einzelnen 16D-Zellzuständen\nVorab festgelegt: Testorganismus 0 je σ, Pose 0°; Pfeile: wahr → vorhergesagt',fontsize=12)
    fig.savefig(ROOT/'position_probes.png',dpi=160,facecolor='white'); plt.close(fig)
    f2=lambda x:f'{x:.3f}'
    lines=['# Task22: Seedrelative Positionen aus 16D-Zellzuständen','',
        '**Ergebnis:** Position ist teilweise linear auslesbar; das kleine MLP verbessert die Positionsfehler deutlich. Eine präzise Koordinatenkarte wird damit nicht nachgewiesen. Die Hypothese „nur nichtlinear gut auslesbar“ wird durch einen graduellen Unterschied ersetzt.','',
        '## Unabhängige Testorganismen','',
        'Alle Werte sind zuerst über die 169 Zellen eines Organismus berechnet und danach über 16 Organismen gemittelt. ± bezeichnet die Standardabweichung zwischen Organismen, keine Unsicherheit aus Tausenden vermeintlich unabhängigen Zellen. R² wird ebenfalls zuerst je Organismus berechnet.','',
        table(['σ','t','Probe','MAE u','MAE v','Mittlere Distanz ± SD','R² u','R² v'],
            [[s,t,p,f2(get(s,t,p)['MAE_u']),f2(get(s,t,p)['MAE_v']),f"{get(s,t,p)['mean_distance']:.3f} ± {get(s,t,p)['mean_distance_sd']:.3f}",f2(get(s,t,p)['R2_u']),f2(get(s,t,p)['R2_v'])]
             for s in (0,10) for t in (16,32,48,128) for p in ('Mean','Ridge','MLP','ShuffleRidge')]),'',
        '## Antworten auf die sechs Pilotfragen','',
        '1. **Lineare Auslesbarkeit:** Ja, teilweise. Ab t=32 liegt Ridge im gesamten lokalen Fenster bei etwa 3,9–4,0 Zellen mittlerer Distanz statt 4,961 für die konstante Nullbaseline. Bei t=128 erklärt Ridge für u/v rund 24%/29% (0°) bzw. 23%/27% (10°) der Varianz. Das ist schwache bis mäßige Ortsinformation, keine genaue Positionsrekonstruktion.','',
        f"2. **Mehrwert des MLP:** Bei t=128 fällt die Distanz von {get(0,128,'Ridge')['mean_distance']:.3f} auf {get(0,128,'MLP')['mean_distance']:.3f} Zellen bei 0° und von {get(10,128,'Ridge')['mean_distance']:.3f} auf {get(10,128,'MLP')['mean_distance']:.3f} bei 10° ({100*(1-get(0,128,'MLP')['mean_distance']/get(0,128,'Ridge')['mean_distance']):.1f}% bzw. {100*(1-get(10,128,'MLP')['mean_distance']/get(10,128,'Ridge')['mean_distance']):.1f}% weniger Fehler). MLP-R² beträgt rund 0,78/0,69 bzw. 0,70/0,67. Beide MLPs erreichen das vorgegebene Limit von 100 Epochen mit bestem Validierungswert in Epoche 100; keine Budgeterweiterung. Der Effekt ist spezifisch für diese begrenzten Probes.",'',
        '3. **Zeitliches Auftreten:** Die auf t=32,48,128 trainierten Decoder liefern erstmals bei dem getesteten Zeitpunkt t=32 Ergebnisse besser als die Nullbaseline. Bei t=16 versagen beide mit stark negativem R². Das zeigt fehlende zeitliche Rückwärtsgeneralisierung dieser Decoder; es beweist nicht, dass bei t=16 keinerlei Ortsinformation vorhanden ist. Es wurde bewusst kein zusätzlicher t=16-Decoder trainiert. Zwischenzeitpunkte wurden nicht untersucht.','',
        f"4. **Winkelunordnung:** 10° verschlechtert insbesondere die nichtlineare Rekonstruktion: bei t=128 {get(0,128,'MLP')['mean_distance']:.3f}→{get(10,128,'MLP')['mean_distance']:.3f} Zellen; die lineare Distanz ändert sich nur wenig. Unterschiedliche Organismen und eigenständige Decoder je σ; keine gepaarten Signifikanzbehauptungen.",'',
        '5. **Innerhalb/außerhalb F:** Innerhalb ist die Rekonstruktion besser. Auch außerhalb des F verbessert das MLP gegenüber der konstanten und linearen Baseline deutlich; der Befund reduziert sich daher nicht auf eine reine Foreground-Klassifikation. Unterschiedliche Ortsverteilungen und h-Zustände der beiden Regionen bleiben mögliche Erklärungen; daraus folgt keine kausale Karte.','',
        '6. **Kausalität bleibt offen:** Auslesbarkeit beschreibt statistische Information in h. Sie zeigt weder, dass das NCA diese Koordinaten ausliest, noch dass eine explizite Karte entsteht oder für die Morphogenese notwendig ist. Keine Interventionen, Ablationen oder zusätzlichen NCA-Läufe wurden durchgeführt.','',
        '## Innerhalb und außerhalb der vorgeschriebenen F-Maske','',
        'Die Region basiert ausschließlich auf der vorgegebenen Zielmaske (20 innen, 149 außen), nicht auf Aktivität oder Vorhersage. Sie beeinflusst kein Probe-Training. Distanzfehler in Zellen:','',
        table(['σ','t','Region','Konstant','Ridge','MLP'],[[s,t,region,*[f2(get(s,t,p,region)['mean_distance']) for p in ('Mean','Ridge','MLP')]] for s in (0,10) for t in (32,128) for region in ('inside_F','outside_F')]),'',
        '## Orientierung und Formbildung','',
        table(['σ','t','Probe','φ=0°','90°','180°','270°'],[[s,t,p,*[f2(get(s,t,p,phi=phi)['mean_distance']) for phi in (0,90,180,270)]] for s in (0,10) for t in (16,32,48,128) for p in ('Ridge','MLP')]),'',
        'Vier Testorganismen je Pose sind eine grobe Kontrolle und erlauben keine belastbare Rangfolge der Orientierungen. In beiden σ-Gruppen sind alle 16/16 Testorganismen sowohl bei t=48 als auch bei t=128 pixelgenau das vorgeschriebene F (je Pose 4/4). Dies sind Zeitpunktprüfungen, kein Nachweis durchgehender Erhaltung zwischen diesen Zeiten. Fehlende Dekodierbarkeit bei t=16 ist daher nicht einfach ein Versagen der späteren F-Bildung.','',
        '## Kontrollen, Budget und Grenzen','',
        'Die Shuffle-Ridge-Probes verwenden dieselben Trainingsinputs, permutieren aber die gepoolten Trainingslabels über Zell-/Zeit-/Organismusbeobachtungen. Validierungslabels bleiben wahr; α wird nach derselben Regel gewählt. Ihre Testdistanz liegt ab t=32 auf dem trivialen Niveau von etwa 4,96 Zellen und R² nahe null. Die Regression benötigt also die richtige Zuordnung von h und Position.','',
        'Standardisierung ausschließlich aus Trainings-h; gemeinsame Trainingszeiten t=32,48,128; keine Zeit-/Winkel-/Nachbar-/Maskeninputs. Ridge-Interzept unbestraft, α∈{0,01;1;100} nur nach Validierungs-MSE. Vier eigenständige Hauptdecoder insgesamt, dazu zwei lineare Shuffle-Kontrollen. Details, Lernkurven und alle Hyperparameter stehen in README.md/results.json. Keine Tests zur Modellwahl.','',
        f"Die Berechnung erfolgte während der kurzzeitigen Server-Nichterreichbarkeit lokal auf CPU (PyTorch {r['torch']}) in {r['elapsed_seconds']:.2f} s. Bei Eingang der Bitte zu warten war sie bereits abgeschlossen. Nach Wiedererreichbarkeit wurden die Artefakte in den geforderten Serverordner übertragen, ohne Neuberechnung. Genau 96 Organismen bis maximal t=128; h ausschließlich zu t=16,32,48,128 gespeichert. Ein einziges NCA, Original-Task20-R1-Checkpoint; Parameter unverändert, sämtliche Winkel in jedem Schritt bitgenau statisch. Kein NCA-Training. Quellordner unverändert.",'',
        'Die Figur zeigt ausschließlich den vorab festgelegten Testorganismus 0 je σ (Pose 0°), keine Auswahl nach Ergebnis. Grau sind wahre Positionen, Pfeile zeigen den Fehler, schwarze Umrandungen markieren nur zur Illustration die wahre F-Region. Farbe kodiert wahres u. Sie ist kein Probe-Input.','',
        '![Positionsprobes](position_probes.png)','',
        '**Pilot abgeschlossen. Keine automatische Folgeaufgabe.**','']
    (ROOT/'ERGEBNISSE.md').write_text('\n'.join(lines),encoding='utf-8')
    (ROOT/'verification.json').write_text(json.dumps(dict(passed=True,organism_region_metric_checks=checked,
        aggregate_rows_checked=len(summary),saved_probes_reproduce_predictions=True,train_only_standardization=True,
        checkpoint_sha256=EXPECTED,no_additional_NCA_rollouts=True),indent=2)+'\n',encoding='utf-8')
    print('Verified saved predictions, organism metrics and aggregate statistics; report and figure written.')

if __name__=='__main__': main()
