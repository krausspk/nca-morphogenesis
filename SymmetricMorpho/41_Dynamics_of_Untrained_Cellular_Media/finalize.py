"""Final data/export checks and additive installation into the Supplemental."""
from pathlib import Path
import ast
import hashlib
import json
import os
import re
import shutil
import numpy as np
import fitz
from PIL import Image

ROOT=Path(__file__).resolve().parent
PROJECT=ROOT.parent
LATEX=PROJECT.parent/'PAPER MG1/LATEX'
def sha(path):
  h=hashlib.sha256()
  with Path(path).open('rb') as f:
    for data in iter(lambda:f.read(2**20),b''):h.update(data)
  return h.hexdigest()
def read(name):return json.loads((ROOT/name).read_text())
def write(name,obj):(ROOT/name).write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')
def copy(source,target):
  temp=target.with_name(target.name+'.task41.tmp');shutil.copy2(source,temp);os.replace(temp,target);assert sha(source)==sha(target)

def main():
  assert read('verification.json')['passed'];plan=read('plan.json');inputs=read('document_inputs.json');review=ROOT/'latex_review'
  assert read('complete.json')['completed']
  for name,digest in plan['sources'].items():assert sha(PROJECT/name)==digest,name
  for name,digest in plan['scientific_code_sha256'].items():assert sha(ROOT/name)==digest,name
  assert read('STARTED.json')['plan_sha256']==sha(ROOT/'plan.json')
  assert sha(ROOT/'initial_fields.npz')==plan['initial_fields_sha256']
  for row in read('verification.json')['per_model']:assert sha(ROOT/f'raw/{row["id"]}.npz')==row['raw_sha256']
  for row in read('models.json'):assert sha(ROOT/row['file'])==row['file_sha256']
  archive=np.load(ROOT/'figure_data.npz');z={key:archive[key] for key in archive.files};means=z['all_metrics'].reshape(18,4097,4,4,10).mean(3)
  assert np.allclose(means,z['model_means'],rtol=1e-14,atol=1e-30,equal_nan=True)
  assert not z['stationary'][:16].any() and z['stationary'][16].sum()==15
  assert (z['first_exact_F'][16,1]>=0).all() and (z['first_exact_F'][:16]<0).all()
  for row in read('selection.json'):
    q=np.load(ROOT/f'raw/{row["id"]}.npz');fields=q['snapshots'][:,4+row['field']]
    assert np.array_equal(fields,z[row['id']+'_B_fields'])
    assert np.allclose(np.linalg.norm(fields-q['snapshots'][:,row['field']],axis=-1),z[row['id']+'_response'])
  tree=ast.parse((PROJECT/'20_Frozen_Robustness_From_Scratch/targets.py').read_text())
  glyph=next(ast.literal_eval(n.value) for n in tree.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='GLYPH' for t in n.targets))
  mask=np.zeros((24,24),bool)
  for r,line in enumerate(glyph):
    for c,value in enumerate(line):
      if value=='1':mask[(r-4)%24,(c-4)%24]=True
  assert np.array_equal(mask,z['target'])
  figure=fitz.open(ROOT/'Fig_S23.pdf');assert len(figure)==1 and abs(figure[0].rect.width*25.4/72-180)<.01
  for block in figure[0].get_text('dict')['blocks']:
    for line in block.get('lines',[]):
      for span in line.get('spans',[]):
        assert span['bbox'][0]>=-1 and span['bbox'][2]<=figure[0].rect.width+1,span['text']
        assert span['bbox'][1]>=-1 and span['bbox'][3]<=figure[0].rect.height+1,span['text']
  image=Image.open(ROOT/'Fig_S23.png');assert all(abs(d-360)<.1 for d in image.info['dpi'])
  assert '<svg' in (ROOT/'Fig_S23.svg').read_text(encoding='utf-8')
  before=(ROOT/'before_integration/suplemental.tex').read_bytes();after=(review/'suplemental.tex').read_bytes()
  for name in ['supplement_methods.tex','caption.tex']:
    addition=(ROOT/name).read_bytes().replace(b'\r\n',b'\n').rstrip()+b'\n\n';after=after.replace(addition,b'',1)
  assert after==before
  assert sha(LATEX/'suplemental.tex') in [inputs['original_supplement_sha256'],inputs['updated_supplement_sha256']]
  assert sha(review/'suplemental.tex')==inputs['updated_supplement_sha256']
  log=(review/'suplemental.log').read_text(errors='replace');oldlog=(ROOT/'before_integration/suplemental.log').read_text(errors='replace')
  assert not re.search('undefined references|undefined citations|^!',log,re.M|re.I)
  for pattern in [r'Overfull \\hbox \(([\d.]+)pt',r'Float too large for page by ([\d.]+)pt']:
    assert re.findall(pattern,log)==re.findall(pattern,oldlog)
  doc=fitz.open(review/'suplemental.pdf');assert len(doc)==33
  assert 'Figure S23.' in doc[-1].get_text() and 'Supplementary Methods 1.9' in doc[-1].get_text()
  main_before={name:sha(LATEX/name) for name in ['main.tex','main.pdf']}
  write('seeds.json',dict(weight_seeds=plan['weight_seeds'],field_seeds=plan['field_seeds'],archived_R1_seed=205700))
  write('provenance.json',dict(sources=plan['sources'],plan_sha256=sha(ROOT/'plan.json'),verification_sha256=sha(ROOT/'verification.json'),
    models=read('models.json'),figure_data_sha256=sha(ROOT/'figure_data.npz'),raw_archives=read('verification.json')['per_model'],
    integration_authorized_by='Explicit user request: Bitte setzte diesen Test in den Supplementals um',
    export='180mm PDF/SVG with vector labels/curves and720dpi numerical norm-map layers; binary readout maps are exact vector row runs; PNG360dpi'))
  target=PROJECT.parent/'PAPER MG1/FIGURES/Figure_S23_Untrained_Media';target.mkdir(parents=True,exist_ok=True)
  package_names=['Fig_S23.pdf','Fig_S23.svg','Fig_S23.png','plot_figure.py','figure_data.npz','summary.json','selection.json','caption.tex','supplement_methods.tex','README.md','ERGEBNISSE.md','per_model_condition.csv','plan.json','provenance.json','verification.json']
  for name in package_names:copy(ROOT/name,target/name)
  copy(ROOT/'Fig_S23.pdf',LATEX/'Fig_S23.pdf')
  for extension in ['.tex','.pdf','.aux','.log','.out']:
    p=review/('suplemental'+extension)
    if p.exists():copy(p,LATEX/p.name)
  assert main_before=={name:sha(LATEX/name) for name in main_before}
  result=dict(passed=True,supplement_pages=33,figure_number='S23',full_cohort_checked=True,local_raw_hashes_verified=18,
    existing_supplement_bytes_and_captions_preserved=True,main_unchanged=True,main_hashes=main_before,
    no_new_horizontal_overflow_or_float_warning=True,figure_width_mm=180,PNG_dpi=360,norm_maps_dpi=720,
    visually_checked_pages=[6,7,33],output_sha256={name:sha(LATEX/name) for name in ['suplemental.tex','suplemental.pdf','Fig_S23.pdf']},
    new_training_steps=0,task_compute_complete=read('complete.json'))
  write('delivery_verification.json',result);copy(ROOT/'delivery_verification.json',target/'delivery_verification.json')
  paths=[p for p in ROOT.iterdir() if p.is_file() and p.name!='manifest.sha256' and not p.name.startswith(('preview','qa_','final_'))]
  paths+=list((ROOT/'raw').glob('*.npz'))+list((ROOT/'weights').glob('*.pt'))
  manifest=''.join(f'{sha(p)}  {p.relative_to(ROOT).as_posix()}\n' for p in sorted(paths))
  (ROOT/'manifest.sha256').write_text(manifest,encoding='utf-8')
  target_manifest=''.join(f'{sha(p)}  {p.name}\n' for p in sorted(target.iterdir()) if p.is_file() and p.name!='manifest.sha256')
  (target/'manifest.sha256').write_text(target_manifest,encoding='utf-8')
  print(json.dumps(result,indent=2))

if __name__=='__main__':main()
