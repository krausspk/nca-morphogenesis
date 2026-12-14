"""Local artifact completeness, CRC, physical paper size and source syntax checks."""
import ast
import hashlib
import json
from pathlib import Path
import zipfile
import fitz
from PIL import Image

ROOT=Path(__file__).resolve().parent

def main():
  for f in ROOT.glob('*.py'):
    ast.parse(f.read_text(encoding='utf-8'))
  for name in ['ERGEBNISSE.md','summary.json','runs.tsv','runs.json','conditions.json','selection.json','pca_fit.npz','verification.json','resource_audit.json','pipeline_complete.json','paper_figures/captions.md']:
    assert (ROOT/name).is_file(),name
  assert json.loads((ROOT/'verification.json').read_text())['passed']
  archives=list(ROOT.rglob('*.npz'))
  for f in archives:
    with zipfile.ZipFile(f) as archive:
      assert archive.testzip() is None,f
  pages=[]
  for f in (ROOT/'paper_figures').glob('*.pdf'):
    doc=fitz.open(f);assert len(doc)==1;page=doc[0];width=page.rect.width*25.4/72;assert abs(width-180)<.1,(f,width);assert page.get_text().strip();png=Image.open(f.with_suffix('.png'));assert abs(png.info['dpi'][0]-360)<1
    assert f.with_suffix('.svg').is_file();pages.append(dict(name=f.name,width_mm=width,height_mm=page.rect.height*25.4/72,png_size=list(png.size)))
  assert len(pages)==3
  (ROOT/'delivery_check.json').write_text(json.dumps(dict(passed=True,NPZ_CRC_archives=len(archives),figure_pages=pages,all_Python_AST_valid=True),indent=2)+'\n',encoding='utf-8')
  print('Delivery artifact checks passed',len(archives),'NPZ archives and',len(pages),'figure sets')

if __name__=='__main__':
  main()
