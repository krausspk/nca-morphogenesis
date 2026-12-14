"""Verify deliverable formats and render representative final PDFs with Poppler."""
import json
import subprocess
from pathlib import Path
import fitz
from PIL import Image

def main():
  root=Path(__file__).resolve().parent
  rows=[]
  for pdf in sorted((root/'figures').glob('*.pdf')):
    doc=fitz.open(str(pdf));page=doc[0]
    assert len(doc)==1 and len(page.get_images())==0,pdf.name
    svg=pdf.with_suffix('.svg').read_text(encoding='utf-8')
    assert '<image' not in svg,pdf.name
    im=Image.open(pdf.with_suffix('.png'));dpi=im.info['dpi']
    assert all(abs(x-300)<.1 for x in dpi)
    assert abs(page.rect.width*25.4/72-180)<.01
    rows.append(dict(figure=pdf.stem,pdf_pages=1,embedded_raster_images=0,SVG_raster_images=0,PNG_dpi=list(dpi),PNG_size=list(im.size),width_mm=page.rect.width*25.4/72))
  qa=root/'figures'/'qa';qa.mkdir(exist_ok=True)
  for name in ['B_Nonlinear_Screen','C_All_Matched_Cases_01','S_Siteclasses_Directions']:
    subprocess.run(['pdftoppm','-singlefile','-scale-to','1600','-png',str(root/'figures'/(name+'.pdf')),str(qa/name)],check=True,capture_output=True)
  (root/'figure_audit.json').write_text(json.dumps(dict(status='passed',figures=rows,Poppler_rendered_PDFs=['B_Nonlinear_Screen','C_All_Matched_Cases_01','S_Siteclasses_Directions']),indent=2)+'\n',encoding='utf-8')
  print(f'{len(rows)} vector PDF/SVG figures and300dpi PNGs verified;3 final PDFs rendered.')

if __name__=='__main__':
  main()
