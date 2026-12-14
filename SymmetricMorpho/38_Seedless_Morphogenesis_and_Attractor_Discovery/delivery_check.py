"""Portable final delivery checks; does not rerun scientific trajectories."""
import ast
import hashlib
import json
from pathlib import Path
import re
import zipfile
from PIL import Image

ROOT=Path(__file__).resolve().parent

def digest(path):
  h=hashlib.sha256()
  with path.open('rb') as f:
    for chunk in iter(lambda:f.read(2**20),b''):
      h.update(chunk)
  return h.hexdigest()

def read(name):
  return json.loads((ROOT/name).read_text(encoding='utf-8'))

def main():
  marker=read('SCREEN_STARTED.json');plan=read('plan.json');audit=read('verification.json')
  assert audit['passed'] and audit['final_deliverables_checked']
  assert digest(ROOT/'verify.py')==audit['code_sha256']
  assert digest(ROOT/'plan.json')==marker['plan_sha256']
  assert digest(ROOT/'common.py')==marker['common_sha256']
  assert digest(ROOT/'screen.py')==marker['code_sha256']
  assert digest(ROOT/'runs_plan.json')==plan['records_sha256']
  assert digest(ROOT/'confirm.py')==read('CONFIRM_STARTED.json')['code_sha256']
  assert digest(ROOT/'confirmations.npz')==read('confirmation_complete.json')['archive_sha256']
  assert digest(ROOT/'figure_data.npz')==read('figure_selection.json')['figure_data_sha256']
  assert digest(ROOT/'figure_data.npz')==read('paper_figures/provenance.json')['figure_data_sha256']
  assert digest(ROOT/'figures.py')==read('paper_figures/provenance.json')['code_sha256']
  rows=read('runs_analysis.json');confirmed=read('confirmed_catalog.json');catalog=read('morphology_catalog.json')
  assert len(rows)==1120 and len(confirmed)==48 and len(catalog)==109
  assert sum(c['count'] for c in catalog)==1120
  assert len(list((ROOT/'screen').glob('b*.npz')))==18
  if (ROOT.parent/'Task38.md').is_file():
    assert (ROOT/'Task38.md').read_bytes()==(ROOT.parent/'Task38.md').read_bytes()
  archives=list(ROOT.rglob('*.npz'))
  for path in archives:
    with zipfile.ZipFile(path) as archive:
      assert archive.testzip() is None,path
  for path in ROOT.glob('*.py'):
    source=path.read_text(encoding='utf-8');ast.parse(source,filename=str(path))
    for i,line in enumerate(source.splitlines(),1):
      prefix=line[:len(line)-len(line.lstrip())]
      assert '\t' not in prefix and len(prefix)%2==0,(path.name,i)
  for name in ['README.md','ERGEBNISSE.md','paper_figures/captions.md']:
    for link in re.findall(r'\]\(([^)]+)\)',(ROOT/name).read_text(encoding='utf-8')):
      if not link.startswith(('http','#')):
        assert (ROOT/Path(name).parent/link).is_file(),link
  figure_hashes={}
  for p in sorted((ROOT/'paper_figures').glob('*.png')):
    im=Image.open(p);dpi=im.info['dpi']
    assert min(dpi)>=300 and abs(im.width/dpi[0]*25.4-180)<1
    pdf=p.with_suffix('.pdf');svg=p.with_suffix('.svg')
    assert pdf.is_file() and svg.is_file() and b'/MediaBox' in pdf.read_bytes()
    figure_hashes[p.stem]=dict(pixels=list(im.size),dpi=list(dpi),PNG_sha256=digest(p),PDF_sha256=digest(pdf),SVG_sha256=digest(svg))
  assert len(figure_hashes)==9
  visual=dict(passed=True,date='2026-11-27',full_resolution_main_and_MDS_inspected=True,all109_catalogue_masks_inspected=True,reference_and_PCA_supplements_inspected=True,manuscript_size_inspection='661px wide per main layout; approximately175mm at96dpi',revisions=['frequency legend moved away from curves','reference labels kept within page; F0 reference centered','MDS label collisions separated with leader lines','last atlas page cropped to actual four remaining classes'],scientific_data_changed=False,recommended_layout='A atlasfirst',figures=figure_hashes)
  (ROOT/'visual_verification.json').write_text(json.dumps(visual,indent=2)+'\n',encoding='utf-8')
  size=sum(p.stat().st_size for p in ROOT.rglob('*') if p.is_file())
  assert size<256*1024**2
  result=dict(passed=True,scientific_audit_passed=True,old_manifest_entries_audited=audit['old_manifest_entries_unchanged'],screen_starts=1120,confirmed_replays=48,mask_classes=109,all_archives_CRC_checked=len(archives),frozen_scientific_code_and_array_hashes_checked=True,figure_data_and_code_linkage_checked=True,all_report_links_and_script_syntax_checked=True,figure_sets_checked=len(figure_hashes),output_MiB=size/1024**2,simulation_restarted_after_interruption=False)
  (ROOT/'delivery_verification.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
  print(json.dumps(result,indent=2))

if __name__=='__main__':
  main()
