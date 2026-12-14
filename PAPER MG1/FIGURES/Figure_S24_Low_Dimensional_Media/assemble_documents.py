"""Prepare additive manuscript changes with byte-exact existing-text preservation."""
from pathlib import Path
import hashlib
import json
import shutil

HERE=Path(__file__).resolve().parent
LATEX=HERE.parent.parent/'PAPER MG1/LATEX'
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def main():
  review=HERE/'latex_review';backup=HERE/'before_integration';review.mkdir(exist_ok=True);backup.mkdir(exist_ok=True)
  for path in LATEX.iterdir():
    if path.is_file() and path.suffix in ['.tex','.cls','.sty','.bib','.bbl','.bst','.eps','.pdf','.png','.jpg']:
      shutil.copy2(path,review/path.name)
  for name in ['main.tex','suplemental.tex','main.pdf','suplemental.pdf','main.log','suplemental.log']:
    if (LATEX/name).exists() and not (backup/name).exists():shutil.copy2(LATEX/name,backup/name)
  records={}
  for name in ['main.tex','suplemental.tex']:
    old=(LATEX/name).read_bytes();assert b'LOW-DIMENSIONAL' not in old,'Already integrated'
    assert (backup/name).read_bytes()==old,'Incoming text changed during review'
    if name=='main.tex':
      addition=(HERE/'main_paragraph.tex').read_bytes().replace(b'\r\n',b'\n').rstrip()+b'\n\n'
      anchor=b'\\subsection{Local Dynamics and Phenotypic Readout}';assert old.count(anchor)==1
      updated=old.replace(anchor,addition+anchor,1);assert updated.replace(addition,b'',1)==old
    else:
      assert b'Fig_S23.pdf' in old and b'Fig_S24' not in old
      section=(HERE/'supplement_section.tex').read_bytes().replace(b'\r\n',b'\n').rstrip()+b'\n\n'
      caption=(HERE/'caption.tex').read_bytes().replace(b'\r\n',b'\n').rstrip()+b'\n\n'
      marker=old.index(b'% END TASK41 SUPPLEMENTARY METHODS');pos=old.rfind(b'\\clearpage',0,marker);assert pos>=0
      updated=old[:pos]+section+old[pos:];updated=updated.replace(b'\\end{document}',caption+b'\\end{document}',1)
      assert updated.replace(section,b'',1).replace(caption,b'',1)==old
    (review/name).write_bytes(updated);records[name]=dict(original_sha256=sha(LATEX/name),updated_sha256=sha(review/name))
  shutil.copy2(HERE/'Fig_S24.pdf',review/'Fig_S24.pdf')
  (HERE/'document_inputs.json').write_text(json.dumps(records,indent=2)+'\n')
  print(json.dumps(records,indent=2))

if __name__=='__main__':main()
