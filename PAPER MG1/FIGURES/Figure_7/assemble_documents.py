"""Append only Figure7 and S17--S19 to current manuscript review copies."""
from pathlib import Path
import json,shutil,hashlib
HERE=Path(__file__).resolve().parent
MAIN=r'''\textbf{Spontaneous spatial organization without an organizer.}
The learned medium organizes random initial fields into spatial patterns
without a designated organizer.
\textbf{(a)} Examples show three outcomes: return to white tissue, formation
of a stationary pattern, and persistent dynamics.
\textbf{(b)} The outcome depends on the starting state. Stronger fluctuations
often generate patterns, whereas perturbations around mature white tissue
return to white.
\textbf{(c)} Horizontal stripes dominate the repertoire, accompanied by
irregular arrangements and small localized structures. The target F does
not reappear as an isolated, exact pattern.
\textbf{(d)} Microscopic activity distinguishes settled patterns from
ongoing dynamics. These selected examples illustrate possible behaviors
rather than their relative frequencies. The trained rules thus support a
broader repertoire of self-organization than the target prescribed during
training, while the preferred orientation remains externally specified.
Further examples and numerical details are provided in Supplementary
Figures~S17--S19.'''
S17=r'''\textbf{Complete repertoire of screening endpoint masks.}
All 109 classes modulo periodic translations are shown across four pages,
in catalog order with class IDs and frequencies among 1120 endpoints.
Each image is the archived canonical mask, displayed with the same fixed
translation and full $24\times24$ geometry. Rotations and reflections are
not identified. Separate $W$ and $F$ root references are not additional
samples. Screening uses float32 on GPU and ends after 1024 or 4096 updates;
classes include provisional stationary and unresolved endpoints. These
are binary mask classes, not demonstrated stable attractors, and their
pooled frequencies are not basin-volume estimates.'''
S18=r'''\textbf{Dependence on the statistics of the initial field.}
All 1120 starts are retained, with condition-specific sample sizes and
float32 screening frequencies. Initial-field mean, variance, fraction
outside $[-4,4]$, spatial-neighbor correlation and mean first-four-channel
correlation are averaged over the actual stored fields. For W-centered
controls these statistics include the W channel offsets. Spatial filters
have widths 1/2; channel-correlated fields use correlation 0.5 in the first
four channels. Only explicitly clipped controls truncate values at
$\pm4$. Standardized fields are paired across noise levels within each
family; clipping controls are paired with their Gaussian originals.
Per-start statistics and pair IDs accompany the source data. Different
initialization distributions must not be pooled into one basin-volume
estimate. Screening stationarity is provisional: final-32-update step
RMS $\leq10^{-6}$ and maximum component step $\leq10^{-4}$.'''
S19=r'''\textbf{Long-term activity and numerical comparisons for all selected replays.}
\textbf{(a)} Actual archived activity samples for all 48 purposively selected
float64 CPU replays; blue/purple/orange denote W/stationary/open outcomes.
Filled/open triangles mark zero/positive values below $10^{-20}$.
\textbf{(b)} Every ID, noise level, final category and final-window metric.
W/S/U denote 8 white, 7 stationary nonwhite and 33 unresolved cases.
Maxima and accumulated mask changes refer to the final 32 outgoing
updates. Strict stationarity requires both RMS $\leq10^{-10}$ and maximum
component step $\leq10^{-8}$ throughout that window; all 33 open cases
have late mask changes. ``d same'' compares binary masks at the same
1024/4096-update horizon (3/48 differ); ``d end'' compares screening-end
masks with the 10000-update endpoints (36/48 differ). GPU/CPU hardware
and precision differ, and the latter comparison also changes duration;
neither isolates precision causality. Selection is not representative
sampling, and open dynamics does not establish cycles or chaos.'''

def block(name,caption,label,height='.77',page=None):
  options='width=\\linewidth,height='+height+'\\textheight,keepaspectratio'+(f',page={page}' if page else '')
  return '\n\\clearpage\n\\begin{figure}[p]\n\\centering\n\\includegraphics['+options+']{'+name+'.pdf}\n'+('\\captionsetup{font=small,singlelinecheck=false}\n' if name=='Fig_7' else '')+'\\caption{'+caption+'}\n\\label{'+label+'}\n\\end{figure}\n'

def main():
  project=Path(read('provenance.json')['source_project']);latex=project.parent/'PAPER MG1/LATEX';review=HERE/'latex_review';review.mkdir(exist_ok=True)
  for p in latex.iterdir():
    if p.is_file() and (p.suffix in ['.tex','.cls','.sty','.eps','.bbl','.bib'] or p.name.startswith('Fig_') and p.suffix=='.pdf'):shutil.copy2(p,review/p.name)
  for name in ['Fig_7','Fig_S17','Fig_S18','Fig_S19']:shutil.copy2(HERE/(name+'.pdf'),review/(name+'.pdf'))
  supp=block('Fig_S17',S17,'fig:S17',page=1)
  for page in [2,3,4]:
    supp+='\n\\clearpage\n\\begin{figure}[p]\n\\centering\n'+f'\\includegraphics[page={page},width=\\linewidth,height=.77\\textheight,keepaspectratio]{{Fig_S17.pdf}}\n'+r'\par\vspace{13pt}\noindent\textbf{Figure S17 (continued).} '+f'Complete screening morphology atlas, page {page}/4. Class IDs and frequencies retain the original catalog order; the reference roots are not additional samples. Binary classes are not demonstrated attractors.\n\\end{{figure}}\n'
  supp+=block('Fig_S18',S18,'fig:S18')+block('Fig_S19',S19,'fig:S19')
  inputs={}
  for filename,extra in [('main.tex',block('Fig_7',MAIN,'fig:spontaneous_morphogenesis','.82')),('suplemental.tex',supp)]:
    original=(latex/filename).read_bytes();assert original.count(b'\\end{document}')==1;assert (b'Fig_7.pdf' if filename=='main.tex' else b'Fig_S17.pdf') not in original
    updated=original.replace(b'\\end{document}',extra.encode('utf-8')+b'\n\\end{document}');(review/filename).write_bytes(updated);inputs[filename]=dict(original_sha256=hashlib.sha256(original).hexdigest(),updated_sha256=hashlib.sha256(updated).hexdigest())
  (HERE/'document_inputs.json').write_text(json.dumps(inputs,indent=2)+'\n');(HERE/'captions.json').write_text(json.dumps(dict(Fig_7=MAIN,Fig_S17=S17,Fig_S18=S18,Fig_S19=S19),indent=2)+'\n');(HERE/'captions.tex').write_text(block('Fig_7',MAIN,'fig:spontaneous_morphogenesis','.82')+'\n% Supplement additions\n'+supp,encoding='utf-8');print('Prepared review copies, preserving every existing manuscript byte.')

def read(name):return json.loads((HERE/name).read_text())

if __name__=='__main__':
  main()
