"""Install the audited figure and additive manuscript changes after layout review."""
from pathlib import Path
import hashlib
import json
import os
import re
import shutil
import fitz
from PIL import Image

HERE=Path(__file__).resolve().parent
PROJECT=HERE.parent
LATEX=PROJECT.parent/'PAPER MG1/LATEX'
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def read(name):return json.loads((HERE/name).read_text())
def write(name,obj):(HERE/name).write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')
def copy(source,target):
  temporary=target.with_name(target.name+'.lowD.tmp');shutil.copy2(source,temporary);os.replace(temporary,target);assert sha(source)==sha(target)

def main():
  v=read('verification.json');assert v['passed'];p=read('provenance.json');inputs=read('document_inputs.json');review=HERE/'latex_review'
  for name,digest in p['source_hashes'].items():assert sha(PROJECT/name)==digest,name
  for name,meta in inputs.items():
    assert sha(LATEX/name) in [meta['original_sha256'],meta['updated_sha256']],'Concurrent manuscript edit: '+name
    old=(HERE/'before_integration'/name).read_bytes();updated=(review/name).read_bytes();assert sha(review/name)==meta['updated_sha256']
    fragments=['main_paragraph.tex'] if name=='main.tex' else ['supplement_section.tex','caption.tex']
    restored=updated
    for fragment in fragments:
      addition=(HERE/fragment).read_bytes().replace(b'\r\n',b'\n').rstrip()+b'\n\n';restored=restored.replace(addition,b'',1)
    assert restored==old,'Existing text changed'
    if name=='main.tex':assert b'\\NI\\todo{The state dimension' in updated
    log=(review/Path(name).with_suffix('.log')).read_text(errors='replace');oldlog=(HERE/'before_integration'/Path(name).with_suffix('.log')).read_text(errors='replace')
    assert not re.search('undefined references|undefined citations|^!',log,re.M|re.I)
    for pat in [r'Overfull \\hbox \(([\d.]+)pt',r'Float too large for page by ([\d.]+)pt']:assert re.findall(pat,log)==re.findall(pat,oldlog)
    graphics=re.findall(rb'\\includegraphics(?:\[[^]]*\])?\{([^}]+)\}',old)
    for graphic in graphics:
      filename=graphic.decode();assert sha(LATEX/filename)==sha(review/filename),filename
  figure=fitz.open(HERE/'Fig_S24.pdf');assert len(figure)==1 and len(figure[0].get_images())==0
  assert abs(figure[0].rect.width*25.4/72-180)<.01
  for block in figure[0].get_text('dict')['blocks']:
    for line in block.get('lines',[]):
      for span in line.get('spans',[]):
        assert span['bbox'][0]>=-1 and span['bbox'][2]<=figure[0].rect.width+1,span['text']
        assert span['bbox'][1]>=-1 and span['bbox'][3]<=figure[0].rect.height+1,span['text']
  assert '<image' not in (HERE/'Fig_S24.svg').read_text(encoding='utf-8')
  im=Image.open(HERE/'Fig_S24.png');assert all(abs(d-360)<.1 for d in im.info['dpi'])
  main=fitz.open(review/'main.pdf');supp=fitz.open(review/'suplemental.pdf');assert len(main)==21 and len(supp)==35
  assert 'Figure S24.' in supp[-1].get_text() and 'Supplementary Methods 1.10' in supp[-1].get_text()
  main.close();supp.close()
  brief=Path('C:/Users/Claus/Desktop/MG1_Low_Dimensional_NCA_Supplement_Codex.pdf')
  p['brief_sha256']=sha(brief);p['scientific_audit_script_sha256']=sha(HERE/'prepare_data.py');p['plot_script_sha256']=sha(HERE/'plot_figure.py');write('provenance.json',p)
  write('technical_events.json',dict(CUDA_RNG_regeneration_not_performed=True,observed_error='NVML driver/library version mismatch, library580.196; CUDA initialization forward compatibility error',
    resolution='No system changes. CPU archive audit only. Complete test input fields were not saved; limitation disclosed in README and verification.',
    new_simulations=0,new_training=0,optional_masks='Omitted: masks were not archived; simulation prohibited',numerical_discrepancies='None; previously unspecified1D R2 selected step verified500'))
  target=PROJECT.parent/'PAPER MG1/FIGURES/Figure_S24_Low_Dimensional_Media';target.mkdir(parents=True,exist_ok=True)
  package=[f for f in HERE.iterdir() if f.is_file() and f.name not in ['preview.png','manifest.sha256','delivery_verification.json'] and not f.name.startswith('qa_')]
  for f in package:copy(f,target/f.name)
  copy(HERE/'Fig_S24.pdf',LATEX/'Fig_S24.pdf')
  for stem in ['main','suplemental']:
    for extension in ['.tex','.pdf','.aux','.log','.out']:
      f=review/(stem+extension)
      if f.exists():copy(f,LATEX/f.name)
  for name,meta in inputs.items():assert sha(LATEX/name)==meta['updated_sha256']
  result=dict(passed=True,main_pages=21,supplement_pages=35,figure='S24',existing_text_captions_and_all_prior_figures_preserved=True,
    new_main_paragraph_todo=True,no_new_horizontal_overflow_or_float_warning=True,undefined_references=False,fully_vector_figure=True,
    figure_width_mm=180,PNG_dpi=360,visually_checked_pages=dict(main=[4],supplement=[7,8,35]),
    numerical_audit=v,output_sha256={name:sha(LATEX/name) for name in ['main.tex','suplemental.tex','main.pdf','suplemental.pdf','Fig_S24.pdf']})
  write('delivery_verification.json',result);copy(HERE/'delivery_verification.json',target/'delivery_verification.json')
  for folder in [HERE,target]:
    files=[f for f in folder.iterdir() if f.is_file() and f.name!='manifest.sha256' and f.name!='preview.png' and not f.name.startswith('qa_')]
    (folder/'manifest.sha256').write_text(''.join(f'{sha(f)}  {f.name}\n' for f in sorted(files)),encoding='utf-8')
  print(json.dumps(result,indent=2))

if __name__=='__main__':main()
