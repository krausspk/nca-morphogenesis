"""Prepare Fig4 integration and append S9--S10, preserving existing manuscript."""
from pathlib import Path
import shutil,json,hashlib
HERE=Path(__file__).resolve().parent
PROJECT=next(p for p in list(HERE.parents)+[a/'SymmetricMorpho' for a in HERE.parents] if (p/'34_Localized_Excitations_and_Background_Competence').exists())
LATEX=PROJECT.parent/'PAPER MG1/LATEX'
MAIN=r'''\textbf{State-dependent developmental competence despite an identical white phenotype.}
The unchanged F-R1 model has fixed $\theta_i=0$ and Gaussian initial state SD
$0.05$. Tissue age $T$ precedes the intervention; $\tau=0$ is immediately after
adding $+2$ to the organizer's first four state components.
\textbf{(a)} Actual whole-grid binary masks for original realization 0, with
intervention at $T=0$ or after unseeded relaxation to $T=16$. Both arms derive
from the same initial field. Among tested ages, $T=16$ is the earliest with
white endpoints in all 64 backgrounds; ages 5--15 were not tested. Orange outlines mark the pulse site, not a black
phenotype; every black cell is retained in the fixed periodic display cut.
\textbf{(b)} Exact 576-cell F formation at least once by $\tau=1024$:
64/64 at $T=0,1$ and 0/64 at every tested $T\geq4$. Bars are pointwise Wilson
95\% intervals. The same 64 independent initial fields are followed across
ages. Conditions are discrete and unconnected; $T=2,3$ were not tested.
\textbf{(c)} Unseeded hidden maturation: $\|576^{-1}\sum_i\mathbf h_i(T)\|_2$
computed per organism, then averaged over 64 organisms; shading is sample SD.
All 523 archived times are used (every update through 512, then ten late
checkpoints through 10,000). The horizontal reference is the norm of the
refined homogeneous white fixed point. The age axis is linear near zero and
logarithmic thereafter.
\textbf{(d)} Actual paired response
$S(\tau;T)=\sum_i\|\mathbf h_i^{\rm pulse}(\tau;T)-\mathbf h_i^{\rm control}(\tau;T)\|_2^2$,
relative to a time-matched unpulsed arm: median and 10--90\% organism quantiles.
Both float64 series start at $S\simeq16$; early data have $n=4$ through
$\tau=128$, late data $n=8$ through $\tau=1024$. Curves stop at their recorded
horizons. Supplementary Figures~S9--S10 show alternative interventions,
long observations, and precision controls.'''
CAPTIONS={9:r'''\textbf{Tested late interventions do not restore F-forming competence.}
$S$ is the squared state difference from the paired, time-matched unpulsed
control, as defined in main Figure~4(d). Curves and bands are median and
10--90\% organism quantiles; they show an internal response despite failure
to produce an exact F by $\tau=1024$.
\textbf{(a)} Additive standard pulse versus replacement of the entire
organizer's 16D state by its own original seeded initial vector, at $T=512$
and 10,000; $n=64$ backgrounds per condition, all float32.
\textbf{(b)} Pulse amplitude $a=0.5,1,2,3,4$ in each of the first four
components, at $T=10{,}000$; $n=8$ (original IDs 0--7) per condition.
\textbf{(c)} Independent Gaussian noise with component SD 0.01 or 0.05,
added to the mature field before the standard pulse; the same noise array is
used in the paired control, $n=8$ per condition. Standard-dose and zero-noise
curves reuse the existing $a=2$ cohort, not additional replicates.
\textbf{(d)} The refined homogeneous white fixed point, float64: one
deterministic additive-pulse case and eight original organizer vectors for
replacement. These eight vectors are not eight independent tissues, and no
binomial interval is assigned. No tested case forms an exact F. These finite,
restricted interventions do not prove restoration fundamentally impossible.''',
10:r'''\textbf{Precision and long-observation controls for developmental competence.}
Energy curves and bands are median and 10--90\% organism quantiles of the
paired squared response $S$; all stored updates are plotted.
\textbf{(a)} Standard pulse at $T=0$: float32 and float64 histories of the
same four initial fields (IDs 0--3), through $\tau=128$.
\textbf{(b,c)} Additive and whole-organizer replacement pulses at
$T=10{,}000$: float32 and float64 histories for the same eight original IDs,
through $\tau=10{,}000$. The float64 fields were reconstructed from the original
promoted initial values, rather than promoted only at the late endpoint.
The precision-dependent residual plateaus do not establish exact extinction
or asymptotic behavior. \textbf{(d)} Mean whole-grid Hamming error for the
four float64 late-intervention conditions ($T=512$ or 10,000, additive or
replacement); each retains all eight cases through $\tau=10{,}000$ and none
forms an exact F. All displayed curves overlap at error 20. The first eight
float32 cases in (b,c) were also observed to this horizon; other float32
cases ended at 1024 and are excluded from long-tail summaries. Padding beyond
an individual horizon is never interpreted as an observed white field.
Precision reconstructions are controls of the same backgrounds, not new
independent biological replicates.'''}
def main():
 preview=HERE/'latex_preview';preview.mkdir(exist_ok=True)
 names=['main.tex','suplemental.tex','references.bib']+[f'Fig_{i}.pdf' for i in range(1,4)]+[f'Fig_S{i}.pdf' for i in range(1,9)]
 inputs={name:hashlib.sha256((LATEX/name).read_bytes()).hexdigest() for name in names}
 (HERE/'document_inputs.json').write_text(json.dumps(inputs,indent=2)+'\n')
 text=(LATEX/'main.tex').read_text(encoding='utf-8');assert '\\label{fig:developmental_competence}' not in text
 # Only the figure reference and caption are added, without rewriting existing prose.
 anchor='\\section{Discussion}'
 assert text.count(anchor)==1
 reference=r'''\NI Responses to the same organizer pulse at different tissue ages are compared
in Fig.~\ref{fig:developmental_competence}; alternative interventions and
long-observation precision controls are provided in Supplementary
Figures~S9--S10.

'''
 text=text.replace(anchor,reference+anchor)
 block='\n\\clearpage\n\\begin{figure}[p]\n\\centering\n\\includegraphics[width=\\textwidth]{Fig_4.pdf}\n\\captionsetup{font=small}\n\\caption{'+MAIN+'}\n\\label{fig:developmental_competence}\n\\end{figure}\n\n'
 (preview/'main.tex').write_text(text.replace('\\end{document}',block+'\\end{document}'),encoding='utf-8')
 supp=(LATEX/'suplemental.tex').read_text(encoding='utf-8');assert '\\label{fig:S9}' not in supp
 block='\n'
 for k in [9,10]:block+='\\begin{figure}[p]\n\\centering\n\\includegraphics[width=\\linewidth,height=.66\\textheight,keepaspectratio]{Fig_S'+str(k)+'.pdf}\n\\caption{'+CAPTIONS[k]+'}\n\\label{fig:S'+str(k)+'}\n\\end{figure}\n\\clearpage\n\n'
 (preview/'suplemental.tex').write_text(supp.replace('\\end{document}',block+'\\end{document}'),encoding='utf-8')
 for name in names[2:]+['main.bbl','frontiers_suppmat.cls','logo1.eps','logo1-eps-converted-to.pdf']:
  if (LATEX/name).exists():shutil.copy2(LATEX/name,preview/name)
 shutil.copy2(HERE/'Fig_4.pdf',preview/'Fig_4.pdf')
 for k in [9,10]:shutil.copy2(HERE/'supplementary'/f'Fig_S{k}.pdf',preview/f'Fig_S{k}.pdf')
 (HERE/'captions.json').write_text(json.dumps(dict(main=MAIN,supplementary=CAPTIONS),indent=2)+'\n',encoding='utf-8')
 print('Prepared integration; existing Figures1--3 and S1--S8 preserved.')
if __name__=='__main__':main()
