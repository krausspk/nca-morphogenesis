"""Prepare additive Supplemental integration; leave the main paper untouched."""
from pathlib import Path
import hashlib
import json
import shutil

ROOT=Path(__file__).resolve().parent
LATEX=ROOT.parent.parent/'PAPER MG1/LATEX'
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def main():
  review=ROOT/'latex_review';review.mkdir(exist_ok=True);backup=ROOT/'before_integration';backup.mkdir(exist_ok=True)
  for p in LATEX.iterdir():
    if p.is_file() and p.suffix in ['.pdf','.cls','.sty','.eps','.bbl','.bib','.bst','.tex']:
      shutil.copy2(p,review/p.name)
  for name in ['suplemental.tex','suplemental.pdf','suplemental.log']:
    p=LATEX/name
    if p.exists() and not (backup/name).exists():shutil.copy2(p,backup/name)
  old=(LATEX/'suplemental.tex').read_bytes();assert b'fig:untrained_cellular_media' not in old
  assert old.count(b'\\label{fig:S22}')==1 and b'Fig_S23' not in old
  method=(ROOT/'supplement_methods.tex').read_bytes().replace(b'\r\n',b'\n').rstrip()+b'\n\n'
  caption=(ROOT/'caption.tex').read_bytes().replace(b'\r\n',b'\n').rstrip()+b'\n\n'
  pos=old.index(b'% END ADDED SUPPLEMENTARY METHODS')
  pos=old.rfind(b'\\clearpage',0,pos)
  assert pos>=0
  updated=old[:pos]+method+old[pos:]
  updated=updated.replace(b'\\end{document}',caption+b'\\end{document}',1)
  assert updated.replace(method,b'',1).replace(caption,b'',1)==old
  (review/'suplemental.tex').write_bytes(updated);shutil.copy2(ROOT/'Fig_S23.pdf',review/'Fig_S23.pdf')
  data=dict(original_supplement_sha256=sha(LATEX/'suplemental.tex'),updated_supplement_sha256=sha(review/'suplemental.tex'),
    main_tex_sha256=sha(LATEX/'main.tex'),main_pdf_sha256=sha(LATEX/'main.pdf'),figure_sha256=sha(ROOT/'Fig_S23.pdf'))
  (ROOT/'document_inputs.json').write_text(json.dumps(data,indent=2)+'\n')
  print(json.dumps(data,indent=2))

if __name__=='__main__':main()
