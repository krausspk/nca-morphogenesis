"""Review copies for the seven-panel Figure5 revision, preserving current prose."""
from pathlib import Path
import json,hashlib,shutil
HERE=Path(__file__).resolve().parent
PROJECT=next(p for p in list(HERE.parents)+[a/'SymmetricMorpho' for a in HERE.parents] if (p/'35_Fixed_Point_Verification_and_Spectral_Stability').exists())
LATEX=PROJECT.parent/'PAPER MG1/LATEX'
SHORT=r'''\textbf{Morphogenetic attractors, microscopic individuality, and stability.}
Detailed caption on the following page.'''
MAIN=r'''\textbf{Morphogenetic attractors, microscopic individuality, and stability.}
All panels use identical F-R1 weights, fixed $\theta=0$, and the same
$24\times24$ torus with 16 state components per cell.
\textbf{(a)} White ($W$) and organized ($F^*$) phenotypes and their actual
$576\times16$ state matrices, in canonical row-major cell order, with a common
diverging color scale. The fixed-point residual is
$R=\|G(H^*)-H^*\|_2/96$.
\textbf{(b)} Whole-grid Hamming error and component RMS distance to $F^*$ for
eight archived float64 trajectories at 14 common checkpoints. All sampled masks
from $t=32$ onward are correct. Shading between 16 and 32 brackets the sampled
transition; the exact intervening formation time is not archived for all eight
runs. Zero RMS distances are downward triangles at the lower boundary.
Microscopic relaxation continues after phenotypic stabilization; the maximum
pairwise endpoint RMS is $4.32\times10^{-16}$.
\textbf{(c)} Original joint PCA of all 112 organism/time states, equally
weighted and centered without component scaling. PC1 and PC2 explain 97.59\%
and 1.69\% (99.27\% combined) of total state variation. Gray and green points
have incorrect and correct F masks; the orange star marks the projected $F^*$.
All eight trajectories are retained despite their near-complete overlap.
\textbf{(d)} A separate, common PCA after subtracting the eight-run ensemble
mean at each time, $\delta H_k(t)=H_k(t)-\overline H(t)$. Colors identify runs
0--7; open circles, diamonds and squares mark $t=0,16,10000$. No individual
PCA, artificial offset, feature standardization or time-dependent normalization
is used. The first two residual PCs explain 10.91\% and 10.47\%
(21.38\% combined) of residual variance, rather than all microscopic
individuality. The black plus is the residual mean, zero by construction,
not a fixed point in absolute state space.
\textbf{(e)} Full microscopic dispersion,
$V(t)=\sum_{k=1}^{8}\|\delta H_k(t)\|_2^2/(8ND)$, with $N=576$ and $D=16$,
without Bessel correction. The largest stored value is at $t=16$, 80.8\% above
$V(0)$, followed by decay at all later recorded times. At $t=10000$,
$V=5.72\times10^{-32}$ and $\sqrt V=2.39\times10^{-16}$, on the float64
rounding scale. The dashed late one-ULP-squared reference describes
representation resolution, not a certified error bound. No exact zero occurs.
Panels (c--e) use the same 14 times: 0, 1, 2, 4, 8, 16, 32, 64, 128, 256,
512, 1024, 9999 and 10000, with equal weight per organism/time state.
Connections guide the eye between archived samples, without interpolated
measurements; $t=16$ is not asserted to be a continuously resolved peak.
Residual coordinates measure deviations from a moving mean, not direct root
distances or attractor-basin boundaries.
\textbf{(f)} All 9216 eigenvalues per root and the unit circle: complete Fourier
analysis for $W$ and dense LAPACK calculation for $F^*$. Every modulus is below
one; slowest modal times $-1/\ln\rho$ are 21.8 and 91.5 updates.
\textbf{(g)} All 72 nonlinear perturbation tests at initial RMS
$10^{-7},10^{-5},10^{-3}$: random directions (solid), selected eigenmode
components and signs (dashed). All 42 $W$ and 30 $F^*$ tests return to the same
root, satisfying RMS $\leq10^{-10}$ and maximum component $\leq10^{-8}$ for
32 consecutive updates by 4096. The dotted line marks the RMS criterion.
This numerical local-stability evidence establishes neither global attraction
nor a formal stability certificate. Supplementary Figures~S11--S14 give
Fourier, verification, linear-response and long-observation controls.'''
def main():
 preview=HERE/'latex_preview';preview.mkdir(exist_ok=True)
 assets=['main.tex','suplemental.tex','references.bib']+[f'Fig_{i}.pdf' for i in range(1,6)]+[f'Fig_S{i}.pdf' for i in range(1,15)]
 (HERE/'revision_inputs.json').write_text(json.dumps({name:hashlib.sha256((LATEX/name).read_bytes()).hexdigest() for name in assets},indent=2)+'\n')
 text=(LATEX/'main.tex').read_text(encoding='utf-8');label='\\label{fig:morphogenetic_attractors}';assert text.count(label)==1
 end=text.index('\\end{figure}',text.index(label))+len('\\end{figure}');start=text.rfind('\\clearpage',0,text.index(label));assert 'Fig_5.pdf' in text[start:end]
 block='\\clearpage\n\\begin{figure}[p]\n\\centering\n\\includegraphics[width=\\textwidth,height=.90\\textheight,keepaspectratio]{Fig_5.pdf}\n\\captionsetup{font=small,singlelinecheck=false}\n\\caption{'+SHORT+'}\n'+label+'\n\\end{figure}\n\\clearpage\n\\noindent\\begin{minipage}{\\textwidth}\n\\captionsetup{font=small,singlelinecheck=false}\n\\captionof*{figure}{\\textbf{Figure~\\ref*{fig:morphogenetic_attractors} (continued).} '+MAIN+'}\n\\end{minipage}'
 # A previously revised source would have an existing continued-caption block.
 remainder=text[end:]
 if '\\captionof*{figure}' in remainder:
  continued_end=remainder.index('\\end{minipage}')+len('\\end{minipage}');remainder=remainder[continued_end:]
 text=text[:start]+block+remainder
 old='\\NI Coexisting microscopic fixed points, their full linear stability spectra,\nand nonlinear return tests are shown in Fig.~\\ref{fig:morphogenetic_attractors}.'
 new='\\NI Coexisting microscopic fixed points, shared developmental trajectories,\nindividual microscopic deviations, full linear stability spectra, and nonlinear\nreturn tests are shown in Fig.~\\ref{fig:morphogenetic_attractors}.'
 if old in text:text=text.replace(old,new)
 (preview/'main.tex').write_text(text,encoding='utf-8')
 supp=(LATEX/'suplemental.tex').read_text(encoding='utf-8');assert supp.count('main Figure~5(e)')+supp.count('main Figure~5(g)')==1;supp=supp.replace('main Figure~5(e)','main Figure~5(g)');(preview/'suplemental.tex').write_text(supp,encoding='utf-8')
 for name in assets[2:]+['main.bbl','frontiers_suppmat.cls','logo1.eps','logo1-eps-converted-to.pdf']:
  if (LATEX/name).exists():shutil.copy2(LATEX/name,preview/name)
 shutil.copy2(HERE/'Fig_5.pdf',preview/'Fig_5.pdf')
 captions=json.loads((HERE/'captions.json').read_text());captions.update(main=MAIN,main_short=SHORT,caption_placement='full-width graphic with short caption; detailed caption on next page');captions['supplementary']['13']=captions['supplementary']['13'].replace('Figure~5(e)','Figure~5(g)');(HERE/'captions.json').write_text(json.dumps(captions,indent=2)+'\n')
 print('Prepared current manuscript revision, continued caption and S13 cross-reference.')
if __name__=='__main__':main()
