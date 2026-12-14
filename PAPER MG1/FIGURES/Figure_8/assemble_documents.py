"""Append only Figure8 and S20--S22; preserve all preceding manuscript bytes."""
from pathlib import Path
import json,shutil,hashlib
HERE=Path(__file__).resolve().parent
MAIN=r'''\textbf{Morphological homeostasis under repeated perturbations.}
The developed F can retain its shape despite continual internal disturbance. \textbf{(a)} Random pulses perturb individual
cells before the tissue is allowed to recover without further forcing;
$P$ controls pulse frequency and $\sigma$ their strength.
\textbf{(b)} Examples show shape retention,
repair of temporary damage, and failure to return within the common
observation window. Orange points distinguish the immediate pulse effect
from the subsequent tissue response. \textbf{(c)} Discrete parameter maps summarize microscopic deviation,
phenotypic retention and return to the original F* state after the same
recovery duration. Colored outlines identify the example conditions.
\textbf{(d)} Each point summarizes a condition: a correct morphology can
coexist with ongoing microscopic deviation. Shape preservation and return
to the original internal state are therefore distinct properties.
Examples are illustrative, and finite observations do not establish
unlimited robustness. Detailed statistics and alternative outcomes are
provided in Supplementary Figures~S20--S22.'''
S20=r'''\textbf{Quantitative retention and microscopic return across all conditions.}
Each row contains 16 paired replicate seeds. Gray points show individual
run summaries; small vertical offsets separate replicates for display
only. Colored squares and intervals show the median per-run mean driven
RMS with its archived paired-replicate bootstrap interval (left), mean
exact-phenotype time fraction with its archived bootstrap interval
(middle), and confirmed F* return fraction with pointwise Wilson 95\%
intervals (right). Ordinary driven states are $H_1,\ldots,H_{4096}$;
instantaneous post-pulse states are excluded from these time fractions.
All return comparisons use the same 4096 unforced updates. Seeds are
paired across parameter conditions, and time points are not independent
replicates. Complete individual summaries and all archived intervals
accompany the plotting source. These finite-exposure statistics do not
estimate infinite-time robustness.'''
S21=r'''\textbf{Visible damage, repair episodes and measurement timing.}
\textbf{(a)} Fractions of runs with ordinary-state damage and instantaneous
post-pulse damage, and median maximum ordinary Hamming error, across all
42 conditions. \textbf{(b)} All 804 ordinary-state damage episodes during
driving: 713 end before drive-off, while 91 are right-censored there.
An episode is a consecutive sequence of incorrect ordinary masks;
completion means return to an exact F mask, not microscopic F* return.
Censored durations are observed lower bounds.
\textbf{(c)} Mutually exclusive run groups: no damage in either measurement,
ordinary-only, post-pulse-only, or both. Overall 138/672 have ordinary
errors, 131/672 post-pulse errors, and 528/672 remain correct in both.
Forty-four runs have completed driven damage and confirmed F* return at
the common recovery horizon. Episodes within a run are not independent
organisms; instantaneous pulse errors are not ordinary-state durations.'''
S22=r'''\textbf{Microscopic recovery and alternative finite-time outcomes.}
\textbf{(a)} Cumulative confirmed F* returns divided by all 672 runs,
using the common recovery horizon. Confirmation requires 32 consecutive
states with component RMS $\leq10^{-10}$ and maximum component error
$\leq10^{-8}$ relative to F*. Nonreturns remain censored.
\textbf{(b)} At 4096 recovery updates: 570 F*, 97 other stationary
candidates and five unresolved cases. Only the five unresolved cases are
extended, yielding 570 F* and 102 other stationary candidates by at most
10000 recovery updates. \textbf{(c)} Endpoint RMS versus Hamming error at
individual final horizons. Exact F masks occur in 581 runs, including
11 with a different microscopic stationary candidate; these are not
additional confirmed F* returns. \textbf{(d)} Actual outgoing-step RMS
during the five conditional extensions; the dashed line is the RMS
stationarity threshold. Full classification also checks maximum component
steps over 32 updates. Finite nonreturn does not prove basin escape, and
numerical stationarity does not prove local stability.'''

def block(name,caption,label,main=False):
  return '\n\\clearpage\n\\begin{figure}[p]\n\\centering\n'+f'\\includegraphics[width=\\linewidth,height={".82" if main else ".77"}\\textheight,keepaspectratio]{{{name}.pdf}}\n'+('\\captionsetup{font=small,singlelinecheck=false}\n' if main else '')+'\\caption{'+caption+'}\n\\label{'+label+'}\n\\end{figure}\n'

def main():
  provenance=json.loads((HERE/'provenance.json').read_text());project=Path(provenance['source_project']);latex=project.parent/'PAPER MG1/LATEX';review=HERE/'latex_review';review.mkdir(exist_ok=True)
  for path in latex.iterdir():
    if path.is_file() and (path.suffix in ['.tex','.cls','.sty','.eps','.bbl','.bib'] or path.name.startswith('Fig_') and path.suffix=='.pdf'):shutil.copy2(path,review/path.name)
  names=['Fig_8','Fig_S20','Fig_S21','Fig_S22']
  for name in names:shutil.copy2(HERE/(name+'.pdf'),review/(name+'.pdf'))
  supplement=block('Fig_S20',S20,'fig:S20')+block('Fig_S21',S21,'fig:S21')+block('Fig_S22',S22,'fig:S22');inputs={}
  for filename,extra in [('main.tex',block('Fig_8',MAIN,'fig:morphological_homeostasis',True)),('suplemental.tex',supplement)]:
    original=(latex/filename).read_bytes();assert original.count(b'\\end{document}')==1;assert (b'Fig_8.pdf' if filename=='main.tex' else b'Fig_S20.pdf') not in original
    updated=original.replace(b'\\end{document}',extra.encode()+b'\n\\end{document}');(review/filename).write_bytes(updated);inputs[filename]=dict(original_sha256=hashlib.sha256(original).hexdigest(),updated_sha256=hashlib.sha256(updated).hexdigest())
  (HERE/'document_inputs.json').write_text(json.dumps(inputs,indent=2)+'\n');(HERE/'captions.json').write_text(json.dumps(dict(Fig_8=MAIN,Fig_S20=S20,Fig_S21=S21,Fig_S22=S22),indent=2)+'\n');(HERE/'captions.tex').write_text(block('Fig_8',MAIN,'fig:morphological_homeostasis',True)+'\n% Supplement additions\n'+supplement);print('Prepared figure-only manuscript additions and English captions.')

if __name__=='__main__':
  main()
