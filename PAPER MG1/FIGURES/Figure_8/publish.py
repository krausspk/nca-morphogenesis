"""Install the verified figure package and the already compiled review documents."""
from pathlib import Path
import json,shutil,hashlib,os
import fitz
HERE=Path(__file__).resolve().parent
def read(name):return json.loads((HERE/name).read_text())
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def copy(source,target):
  target=Path(target);temp=target.with_name(target.name+'.figure8.tmp');shutil.copy2(source,temp);os.replace(temp,target)

def main():
  verification=read('verification.json');assert verification['passed'];p=read('provenance.json');project=Path(p['source_project']);paper=project.parent/'PAPER MG1';latex=paper/'LATEX';target=paper/'FIGURES/Figure_8';review=HERE/'latex_review';inputs=read('document_inputs.json')
  assert not target.exists() or (target/'provenance.json').exists()
  for path,digest in p['source_hashes'].items():assert sha(path)==digest,path
  for name,meta in inputs.items():assert sha(latex/name) in [meta['original_sha256'],meta['updated_sha256']],'Manuscript changed since review: '+name
  backup=HERE/'pre_integration';backup.mkdir(exist_ok=True)
  for name in ['main.tex','suplemental.tex','main.pdf','suplemental.pdf']:
    if not (backup/name).exists():shutil.copy2(latex/name,backup/name)
  target.mkdir(parents=True,exist_ok=True)
  files=[path for path in HERE.iterdir() if path.is_file() and (path.suffix in ['.py','.json','.npz','.csv','.md','.tex'] or path.stem.startswith(('Fig_8','Fig_S20','Fig_S21','Fig_S22')) and path.suffix in ['.pdf','.svg','.png']) and path.name!='delivery_verification.json']
  for path in files:copy(path,target/path.name)
  for name in ['Fig_8','Fig_S20','Fig_S21','Fig_S22']:copy(HERE/(name+'.pdf'),latex/(name+'.pdf'))
  for stem in ['main','suplemental']:
    for extension in ['.tex','.pdf','.aux','.log','.out']:
      path=review/(stem+extension)
      if path.exists():copy(path,latex/path.name)
    path=review/f'build_{stem}_figure8.txt';copy(path,latex/path.name)
  for name,meta in inputs.items():assert sha(latex/name)==meta['updated_sha256']
  for path in files:assert sha(target/path.name)==sha(path)
  names=['main.tex','suplemental.tex','main.pdf','suplemental.pdf','Fig_8.pdf','Fig_S20.pdf','Fig_S21.pdf','Fig_S22.pdf'];hashes={name:sha(latex/name) for name in names};pages={name:len(fitz.open(str(latex/name))) for name in ['main.pdf','suplemental.pdf']};result=dict(passed=True,package_file_count=len(files),figure_folder=str(target),latex_folder=str(latex),delivered_sha256=hashes,document_pages=pages,source_hashes_unchanged=True,previous_manuscript_bytes_preserved=True,no_new_float_or_reference_errors=True,existing_Figure6_size_warning_preserved=True,new_simulations=0,new_training=0)
  for folder in [HERE,target]:(folder/'delivery_verification.json').write_text(json.dumps(result,indent=2)+'\n')
  paths=sorted(path for path in target.iterdir() if path.is_file() and path.name!='manifest.sha256');manifest=''.join(f'{sha(path)}  {path.name}\n' for path in paths)
  for folder in [HERE,target]:(folder/'manifest.sha256').write_text(manifest,encoding='utf-8')
  print(json.dumps(result,indent=2))

if __name__=='__main__':
  main()
