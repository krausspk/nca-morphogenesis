"""Prepare review copies of main.tex and the independent supplementary document."""
from pathlib import Path
import shutil
import json

HERE=Path(__file__).resolve().parent
PROJECT=next(p for p in list(HERE.parents)+[a/'SymmetricMorpho' for a in HERE.parents] if (p/'33_Seedless_Background_and_Seed_Propagation').exists())
LATEX=PROJECT.parent/'PAPER MG1/LATEX'

MAIN_CAPTION=r'''\textbf{Spatial propagation and hidden organization induced by the organizer.}
The response is the cellwise Euclidean distance
$d_i(t)=\|\mathbf{h}^{\mathrm{seed}}_i(t)-\mathbf{h}^{\mathrm{no\ seed}}_i(t)\|_2$
between otherwise identically initialized trajectories. Initial state components
have Gaussian standard deviation $0.05$; orientations are fixed at zero.
Early trajectories are archived float32 runs; fixed-point references are float64.
\textbf{(a)} Six snapshots of one prespecified paired realization. Orange crosses
mark the organizer. Coordinates are organizer-relative, with $u$ rightward and
$v$ upward; the same periodic display cut is used throughout.
\textbf{(b)} Immediate neighbor responses after one update: mean and sample
standard deviation across 64 independent pairs. Directional differences precede
the formation of the F phenotype.
\textbf{(c)} Maximum $d_i(t)$ within each toroidal Manhattan-distance shell for
the same realization as (a). The dashed boundary $d_{\mathrm T}=t$ follows from
the nearest-neighbor architecture; all stored responses outside it are exactly
zero. Signal amplitudes within the cone are measured, not prescribed by this bound.
\textbf{(d)} Binary phenotype of the verified F fixed point $F_0$ and its cellwise
distance to the verified white fixed point $W$. The white contour denotes the
F target. Of 556 phenotypically white cells, 375 have distance at least $10^{-3}$.
Nevertheless, 95.8\% of $\sum_i\|F_{0,i}-W_i\|_2^2$ lies on the F or within one
toroidal Manhattan step of it. Thus spatial extent and magnitude concentration
describe different aspects of the hidden organization.
All colored norm maps share a logarithmic scale from $10^{-5}$ to 32; exact
zeros are white and positive values below $10^{-5}$ use the lowest color.
Norms are over the 16 components of a single cell, not component RMS distances.'''

CAPTIONS={
1:r'''\textbf{Position decoding from single-cell states with pooled-time probes.}
Each probe receives only the 16 internal components of one cell and predicts its
organizer-relative coordinates $(u,v)$ in the $13\times13$ window $[-6,6]^2$.
Separate cohorts have angular standard deviations $\sigma_\theta=0^\circ$ and
$10^\circ$. There are 24 training, 8 validation and 16 held-out test organisms
per cohort; four global orientations are balanced, with four test organisms each.
The displayed error is first averaged over cells within an organism and then
across the 16 organisms. Bands and error bars show sample SD across organisms.
\textbf{(a,b)} Ridge and MLP probes trained jointly on $t=32,48,128$, with a
shuffled-training-label Ridge control and constant $(0,0)$ baseline.
Evaluation at $t=16$ is backward temporal generalization, outside the training
times. \textbf{(c,d)} Error at $t=128$ on all 169 cells, the 20 prescribed F cells,
and the 149 white-target cells, using the same trained probes and unchanged
constant baseline. Hyperparameters and early stopping used validation data only.
All times and regions of an organism remain in the same split. Statistical
decodability alone does not establish a causally used positional map.''',
2:r'''\textbf{Temporal specificity and background-cell decoding.}
The cohorts, single-cell inputs, coordinate window and organism-level error
definition are as in Figure~\ref{fig:S1}. Shading and error bars are sample SD
over 16 test organisms, not over independent cells or times.
\textbf{(a,b)} Separately trained Ridge and MLP probes at each indicated time,
compared with the constant baseline. \textbf{(c)} All-cell-trained and
white-target-cell-trained MLPs evaluated on exactly the same 149 white-target
test cells. \textbf{(d)} Their errors at $t=128$ grouped by
$\max(|u|,|v|)$; the three rings contain 21, 40 and 88 white-target cells per
organism. Solid and dashed lines denote $0^\circ$ and $10^\circ$ angular SD.
\textbf{(e,f)} Cross-time generalization of the finished time-specific MLPs:
row denotes training time and column testing time. Both matrices share one
linear color scale. Test-time states are never used to refit a probe.
The four global orientations are pooled. No additional probe training or
cellular-automaton simulation was performed for these figures.''',
3:r'''\textbf{Spatial structure of position-decoding errors.}
\textbf{(a,b)} Mean Euclidean decoding error at each cell of the $13\times13$
organizer-relative window, averaged over the 16 test organisms, for the
time-specific MLPs at all six archived times. The upper and lower rows show
$0^\circ$ and $10^\circ$ angular SD and share a linear color scale. White
contours indicate the prescribed F target, not the visible phenotype at early
times. \textbf{(c,d)} Arrows from true to decoded coordinates for the first
prespecified test organism in each cohort at $t=128$. The square indicates the
true coordinate window; complete predicted endpoints are retained, including
predictions outside that window. Arrows are decoding errors, not temporal
trajectories or measured cellular motion. Coordinates are aligned to the
organizer and global reference orientation as in the original probe analysis.''',
4:r'''\textbf{Detailed spatial decay and localization of mature organizer responses.}
$D_i$ is the cellwise 16D distance between paired seeded and unseeded fields
at $t=10{,}000$: 64 float32 pairs and matched float64 reconstructions for eight
pairs, distinct from the refined roots in main Figure~2(d).
\textbf{(a--c)} Minimal toroidal distances to the F or organizer. Blue and
orange: run-mean shell medians and means. Shading: run-averaged within-shell
10--90\% cell range, not a confidence interval. Dotted black: float64 shell
medians. Gray: empirical float32 precision-control floor, not a universal
error bound. \textbf{(d)} Cumulative fraction of squared distance within each
Manhattan radius of the F. \textbf{(e)} Mean profiles along the four cardinal
rays, excluding the antipodal distance 12. \textbf{(f)} Previously fitted
exponential, power-law and exponential-with-offset descriptions of the same
float64 profile above the control floor. These descriptive fits do not
establish a universal decay law.''',
5:r'''\textbf{Variability of propagation across independent initial fields.}
All panels use the same 64 independent paired Gaussian initializations
($\sigma_h=0.05$), with identical initial fields within each seeded/unseeded
pair and fixed $\theta_i=0$. \textbf{(a)} Individual first-neighbor norms
$d_i(1)$; black marks show mean $\pm$ sample SD. \textbf{(b)} Neighbor norms
over time, mean $\pm$ sample SD. \textbf{(c)} All paired whole-grid Euclidean
norm histories, with their mean in black; overlapping curves remain plotted.
\textbf{(d)} Number of cells exceeding $d_i=10^{-3}$: mean and 5--95\%
quantiles across runs. \textbf{(e)} Number of mismatching binary cells in the
two branches: mean and full range. The unseeded masks remain entirely white;
all seeded masks first match the complete F target at $t=26$--29.
\textbf{(f)} First time at which at least half the cells in a distance shell
have individually crossed the threshold at least once. Thin lines are runs;
the heavy line and band are median and 5--95\% run quantiles. All shown
shells are reached in all 64 runs. The dashed line is the earliest causal
time, not an estimated propagation speed. Only distances through 11 are
shown; crossings after $t=12$ may already involve periodic wraparound.
Variability across runs is not a confidence interval for a universal front.'''
}

def main():
  preview=HERE/'latex_preview';preview.mkdir(exist_ok=True)
  main=(LATEX/'main.tex').read_text(encoding='utf-8')
  assert '\\label{fig:organizer_propagation}' not in main
  intro=r'''\NI The spatial response to the organizer is examined by comparing paired,
otherwise identically initialized trajectories with and without the initial
perturbation (Fig.~\ref{fig:organizer_propagation}). Position-decoding analyses
are provided in Supplementary Figures~S1--S3, detailed spatial decay profiles
in Supplementary Figure~S4, and variability across initial fields in
Supplementary Figure~S5.

'''
  anchor='\\section{Results}\n% *******************************************************\n'
  assert main.count(anchor)==1
  main=main.replace(anchor,anchor+'\n'+intro)
  block='\n\\clearpage\n\\begin{figure}[p]\n\\centering\n\\includegraphics[width=\\textwidth]{Fig_2.pdf}\n\\captionsetup{font=small}\n\\caption{'+MAIN_CAPTION+'}\n\\label{fig:organizer_propagation}\n\\end{figure}\n\n'
  main=main.replace('\\end{document}',block+'\\end{document}')
  (preview/'main.tex').write_text(main,encoding='utf-8')
  supplemental=(LATEX/'suplemental.tex').read_text(encoding='utf-8');begin=supplemental.index('% Add selected supplementary figures below.');end=supplemental.index('\\end{document}',begin)
  chunks=[]
  for k in range(1,6):
    placement='htbp' if k==1 else 'p';height='.51' if k==1 else '.69'
    chunks.append('\\begin{figure}['+placement+']\n\\centering\n\\includegraphics[width=\\linewidth,height='+height+'\\textheight,keepaspectratio]{Fig_S'+str(k)+'.pdf}\n\\caption{'+CAPTIONS[k]+'}\n\\label{fig:S'+str(k)+'}\n\\end{figure}\n\\clearpage\n')
  supplemental=supplemental[:begin]+'\n\n'.join(chunks)+'\n'+supplemental[end:]
  (preview/'suplemental.tex').write_text(supplemental,encoding='utf-8')
  for name in ['references.bib','main.bbl','Fig_1.pdf','frontiers_suppmat.cls','logo1.eps','logo1-eps-converted-to.pdf']:
    if (LATEX/name).exists():
      shutil.copy2(LATEX/name,preview/name)
  shutil.copy2(HERE/'Fig_2.pdf',preview/'Fig_2.pdf')
  for k in range(1,6):
    shutil.copy2(HERE/'supplementary'/f'Fig_S{k}.pdf',preview/f'Fig_S{k}.pdf')
  (HERE/'captions.json').write_text(json.dumps(dict(main=MAIN_CAPTION,supplementary=CAPTIONS),indent=2)+'\n',encoding='utf-8')
  print('Review copies prepared in',preview)

if __name__=='__main__':
  main()
