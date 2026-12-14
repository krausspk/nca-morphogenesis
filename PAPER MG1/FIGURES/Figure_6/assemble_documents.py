"""Append Figure6 and S15/S16 to review copies, preserving all existing prose."""
from pathlib import Path
import json,shutil,hashlib

HERE=Path(__file__).resolve().parent
MAIN=r'''\textbf{Alternative stationary morphologies in the same trained medium.}
\textbf{(a)} Microscopic interpolation $H(\alpha)=(1-\alpha)W+\alpha F$:
101 equally spaced starts at $\alpha=0,0.01,\ldots,1$, followed by the
original autonomous update at fixed $\theta=0$. All 9216 state coordinates
are interpolated; the binary masks are readouts only. Here $F$ denotes
$F^*$ of Figure~5. \textbf{(b)} Individual coarse-scan observations:
40 returns to $W$, 36 to $F$, and 25 additional stationary candidates.
No connecting curves are inferred. \textbf{(c)} All nine distinct additional
coarse-scan masks, alongside $W$ and $F$, sorted by black-cell count.
Identical full $24\times24$ fields and centering are used throughout.
Alpha labels specify discrete sampled sets (start:step:stop), not continuous
basin intervals. Additional candidates satisfy numerical stationarity at
$t=10000$; their local stability is untested. Microscopic differences,
refinements and replay checks appear in Supplementary Figures~S15/S16.
This finite slice establishes neither global basin geometry, a unique
separatrix, nor nested masks.'''
S15=r'''\textbf{Microscopic characterization of the interpolated-state scan.}
\textbf{(a)} Final component RMS distances to $W$ and $F$ for all 101 coarse
(filled) and 14 refined (open) starts. \textbf{(b)} Maximum outgoing step RMS
and maximum component step over the final 32 updates; dashed lines mark
$10^{-10}$ and $10^{-8}$. Exact zeros are downward triangles.
Root-returning runs stop after 32 consecutive updates with RMS distance
$\leq10^{-10}$ and maximum component distance $\leq10^{-8}$; other
candidates run to 10000 updates. \textbf{(c)} Starts at $\alpha=0.50$ and
0.57 share the 16-cell M7 mask but have stationary endpoint RMS separation
0.013399. The heatmap gives their per-cell component RMS difference.
\textbf{(d)} Full-field atlas including the five- and six-cell refined-only
masks R1/R2. Each alpha label identifies one actual representative; full
sampled sets and endpoint tables accompany the plotting source. Binary
identity is distinct from microscopic identity. Numerical stationarity
does not establish local stability of the additional candidates.'''
S16=r'''\textbf{Sampled transitions, mask histories and independent replay.}
\textbf{(a)} Coarse (filled) and refined (open) observations near the W/other
and other/F transitions. Dotted lines and printed values identify the final
sampled brackets; neither is a direct W/F boundary.
\textbf{(b)} Actual archived masks at both bracket endpoints. All fields are
$24\times24$ with identical centering; the final-column times differ and are
explicitly labeled. \textbf{(c)} Corresponding full RMS histories to $W$ and
$F$; colors and line styles match the row labels in (b).
Curves stop at their recorded horizons and are not extended artificially.
\textbf{(d)} Archived independent Torch/NumPy replay of the W- and F-returning
starts ($\alpha=0.390078125,0.6434375$), through 1722 updates. Maximum
checkpoint RMS disagreement is $1.13\times10^{-13}$; all replayed binary
masks agree exactly. Exact-zero differences are triangles. This replay
does not test local stability of the additional stationary candidates or
imply a tiny W/F initial-state difference.'''

def block(name,caption,label,height):
  return ('\n\\clearpage\n\\begin{figure}[p]\n\\centering\n'
    +f'\\includegraphics[width=\\linewidth,height={height}\\textheight,keepaspectratio]{{{name}.pdf}}\n'
    +('\\captionsetup{font=small,singlelinecheck=false}\n' if name=='Fig_6' else '')
    +'\\caption{'+caption+'}\n\\label{'+label+'}\n\\end{figure}\n')

def main():
  project=Path(json.loads((HERE/'provenance.json').read_text())['source_project']);latex=project.parent/'PAPER MG1/LATEX';review=HERE/'latex_review';review.mkdir(exist_ok=True)
  for p in latex.iterdir():
    if p.is_file() and (p.suffix in ['.tex','.cls','.sty','.eps','.bbl','.bib'] or p.name.startswith('Fig_') and p.suffix=='.pdf'):
      shutil.copy2(p,review/p.name)
  for name in ['Fig_6','Fig_S15','Fig_S16']:shutil.copy2(HERE/(name+'.pdf'),review/(name+'.pdf'))
  inputs={}
  for filename,extra in [('main.tex',block('Fig_6',MAIN,'fig:alternative_morphologies','.82')),('suplemental.tex',block('Fig_S15',S15,'fig:S15','.77')+block('Fig_S16',S16,'fig:S16','.77'))]:
    original=(latex/filename).read_bytes();assert original.count(b'\\end{document}')==1;assert b'Fig_6.pdf' not in original if filename=='main.tex' else b'Fig_S15.pdf' not in original
    updated=original.replace(b'\\end{document}',extra.encode('utf-8')+b'\n\\end{document}')
    (review/filename).write_bytes(updated);inputs[filename]=dict(original_sha256=hashlib.sha256(original).hexdigest(),updated_sha256=hashlib.sha256(updated).hexdigest(),change='insert new figure blocks immediately before end document; original bytes preserved')
  (HERE/'document_inputs.json').write_text(json.dumps(inputs,indent=2)+'\n',encoding='utf-8');(HERE/'captions.json').write_text(json.dumps(dict(Fig_6=MAIN,Fig_S15=S15,Fig_S16=S16),indent=2)+'\n',encoding='utf-8')
  (HERE/'captions.tex').write_text(block('Fig_6',MAIN,'fig:alternative_morphologies','.82')+'\n% Supplementary document additions\n'+block('Fig_S15',S15,'fig:S15','.77')+block('Fig_S16',S16,'fig:S16','.77'),encoding='utf-8')
  print('Review copies and English captions prepared; previous manuscript prose unchanged.')

if __name__=='__main__':
  main()
