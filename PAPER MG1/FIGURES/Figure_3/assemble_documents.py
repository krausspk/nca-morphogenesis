"""Append Figure 3 and S6--S8 without changing existing figure blocks."""
from pathlib import Path
import shutil,json
HERE=Path(__file__).resolve().parent
PROJECT=next(p for p in list(HERE.parents)+[a/'SymmetricMorpho' for a in HERE.parents] if (p/'24_F_Activation_Timing').exists())
LATEX=PROJECT.parent/'PAPER MG1/LATEX'
MAIN=r'''\textbf{Reproducible partial temporal order during F morphogenesis.}
Black denotes readout logit $>0$. Independent Gaussian starts ($\sigma_h=0.05$)
have fixed orientations with angular SD $0^\circ$ ($n=128$) or $10^\circ$ ($n=64$).
\textbf{(a)} The first three archived $0^\circ$ starts, without outcome selection,
at identical times. Each snapshot retains the entire $24\times24$ grid and all
black cells, including transient background cells. Orange outlines mark the
phenotypically white organizer; the periodic display cut is fixed.
\textbf{(b)} Median first activation times of the 20 F-target cells in the
$0^\circ$ cohort, printed and color-coded in organizer-relative coordinates
($u$ rightward, $v$ upward).
\textbf{(c)} First activation: median and 10--90\% organism quantiles for both
cohorts, not confidence intervals or paired comparisons. Original cell IDs and
coordinates are retained; rows are sorted by the $0^\circ$ median, breaking ties
by original ID.
\textbf{(d)} Pair-order matrices $P(T_i<T_j)$ and separate tie probabilities
$P(T_i=T_j)$, using the same cell order; $i$ denotes row and $j$ column.
All first activations are observed. Across the 190 unordered pairs, the mean
frequency of the modal relation (before, tied, or after) is 96.8\% and 95.0\%;
153 and 131 pairs, respectively, have an invariant observed relation.
These descriptive pairs are not independent replicates and do not imply a strict
total order. Supplementary Figures~S6--S8 show local logits, sustained activation,
and transient background readouts.'''
CAPTIONS={
6:r'''\textbf{Local readout dynamics around the organizer.}
The two independent cohorts have $n=128$ ($0^\circ$ angular SD) and $n=64$
($10^\circ$); initial state SD is $0.05$. Curves and bands are median and
10--90\% organism quantiles of the linear readout logit, not probabilities or
confidence intervals. Black phenotype requires logit $>0$ (dashed zero line).
The organizer is $(u,v)=(0,0)$; north, south, west and east are $(0,1)$,
$(0,-1)$, $(-1,0)$ and $(1,0)$. \textbf{(a,b)} Early samples through $t=8$.
\textbf{(c,d)} All samples through $t=128$, with matched vertical limits within
each row. The north cell is the unique first black cell in every organism:
$t=2$ in all 128 starts at $0^\circ$, and in 63 of 64 at $10^\circ$ (one at
$t=1$). The 10--90\% bands need not reveal this single early event. The
organizer remains white throughout all stored trajectories.''',
7:r'''\textbf{First activation versus activation sustained through the observation window.}
Cohorts and original cell IDs are as in main Figure~3. \textbf{(a,b)} Median
and 10--90\% organism quantiles for the 20 F-target cells in the same common
order as main Figure~3. First activation is the earliest black sample;
sustained activation is the earliest sample from which every subsequent sample
through $t=128$ is black. Quantiles are conditional on the event being observed.
The star marks cell 20 at $10^\circ$: sustained activation is absent in two
of 64 starts, which are excluded from its sustained-time quantiles, never
assigned $t=128$. All first activations are observed.
\textbf{(c)} Fraction of organisms in which a target cell becomes black and
later has a white sample. \textbf{(d)} Cumulative fractions first attaining the
exact whole-grid F (solid) or attaining it continuously through $t=128$
(dashed). Exactness includes all 556 prescribed white background cells.
Sustained behavior refers only to this finite observation window.''',
8:r'''\textbf{Transient black readouts outside the prescribed F target.}
The 556 background cells include the organizer. Cohorts are independent,
with $n=128$ at $0^\circ$ and $n=64$ at $10^\circ$ angular SD.
\textbf{(a,b)} Per-cell fraction of starts with at least one black sample
between $t=0$ and 128, on a common logarithmic scale. Never-black cells are
white; the 20 excluded F-target cells are gray. Orange outlines mark the
organizer. Both maps retain the entire $24\times24$ field in the same periodic
cut as main Figure~3(a). \textbf{(c)} Median and 10--90\% organism quantiles
of the number of black background cells at each time.
\textbf{(d)} The same count for all 192 organisms and all 129 samples;
the orange line separates cohorts. \textbf{(e)} Distinct background cells ever
black per organism (ranges 9--10 and 9--17).
\textbf{(f)} Black background cell-samples summed over all cells and sampled
times, rather than physical duration. Points in (e,f) are individual organisms;
black bars are medians. All background cells are white at $t=128$.'''}
RESULT=r'''\NI Although training constrains the morphology rather than an exact developmental
sequence, the independently initialized fields exhibit a reproducible partial
temporal order (Fig.~\ref{fig:temporal_differentiation}). In all 128 starts with
uniform orientations, the cell immediately above the organizer, $(u,v)=(0,1)$,
is uniquely first to become black, at $t=2$; this also holds in 64 additional
independent starts. The organizer itself stays white. Angular disorder of
$10^\circ$ broadens some activation-time distributions, while substantial
pairwise order remains. Across the 190 unordered target-cell pairs, the mean
frequency of the modal temporal relation is 96.8\% without disorder and 95.0\%
with disorder. These observations describe a partial order, not an invariant
total ranking or a separately trained temporal program. Morphogenesis includes
transient structures: some target cells return temporarily to white, and cells
outside the final F can become temporarily black (Supplementary Figures~S6--S8).

'''
def main():
  preview=HERE/'latex_preview';preview.mkdir(exist_ok=True)
  text=(LATEX/'main.tex').read_text(encoding='utf-8')
  assert '\\label{fig:temporal_differentiation}' not in text
  anchor='\\section{Discussion}'
  assert text.count(anchor)==1
  text=text.replace(anchor,RESULT+anchor)
  block='\n\\clearpage\n\\begin{figure}[p]\n\\centering\n\\includegraphics[width=\\textwidth]{Fig_3.pdf}\n\\captionsetup{font=small}\n\\caption{'+MAIN+'}\n\\label{fig:temporal_differentiation}\n\\end{figure}\n\n'
  (preview/'main.tex').write_text(text.replace('\\end{document}',block+'\\end{document}'),encoding='utf-8')
  supp=(LATEX/'suplemental.tex').read_text(encoding='utf-8')
  assert '\\label{fig:S6}' not in supp
  block='\n'
  for k in range(6,9):
    block+='\\begin{figure}[p]\n\\centering\n\\includegraphics[width=\\linewidth,height=.66\\textheight,keepaspectratio]{Fig_S'+str(k)+'.pdf}\n\\caption{'+CAPTIONS[k]+'}\n\\label{fig:S'+str(k)+'}\n\\end{figure}\n\\clearpage\n\n'
  (preview/'suplemental.tex').write_text(supp.replace('\\end{document}',block+'\\end{document}'),encoding='utf-8')
  for name in ['references.bib','main.bbl','Fig_1.pdf','Fig_2.pdf','frontiers_suppmat.cls','logo1.eps','logo1-eps-converted-to.pdf']+[f'Fig_S{k}.pdf' for k in range(1,6)]:
    if (LATEX/name).exists():shutil.copy2(LATEX/name,preview/name)
  shutil.copy2(HERE/'Fig_3.pdf',preview/'Fig_3.pdf')
  for k in range(6,9):shutil.copy2(HERE/'supplementary'/f'Fig_S{k}.pdf',preview/f'Fig_S{k}.pdf')
  (HERE/'captions.json').write_text(json.dumps(dict(main=MAIN,supplementary=CAPTIONS),indent=2)+'\n',encoding='utf-8')
  print('Prepared both documents, preserving Figures 1--2 and S1--S5.')
if __name__=='__main__':main()
