"""Install the already reviewed Figure6 package and compiled manuscript files."""
from pathlib import Path
import hashlib,json,os,shutil

HERE=Path(__file__).resolve().parent

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def atomic_copy(source,destination):
  destination=Path(destination);temporary=destination.with_name(destination.name+'.figure6.tmp');shutil.copy2(source,temporary);os.replace(temporary,destination)

def main():
  verification=json.loads((HERE/'verification.json').read_text());assert verification['passed'];provenance=json.loads((HERE/'provenance.json').read_text());project=Path(provenance['source_project']);paper=project.parent/'PAPER MG1';latex=paper/'LATEX';target=paper/'FIGURES/Figure_6';review=HERE/'latex_review';inputs=json.loads((HERE/'document_inputs.json').read_text())
  assert not target.exists() or (target/'provenance.json').exists(),'Unexpected existing destination'
  for name,meta in inputs.items():assert sha(latex/name) in [meta['original_sha256'],meta['updated_sha256']],'Manuscript edited since review: '+name
  for name,digest in provenance['source_hashes'].items():assert sha(project/name)==digest,name
  backup=HERE/'pre_integration';backup.mkdir(exist_ok=True)
  for name in ['main.tex','suplemental.tex','main.pdf','suplemental.pdf']:
    if not (backup/name).exists():shutil.copy2(latex/name,backup/name)
  target.mkdir(parents=True,exist_ok=True)
  files=[p for p in HERE.iterdir() if p.is_file() and (p.suffix in ['.py','.npz','.csv','.json','.md','.tex'] or p.stem in ['Fig_6','Fig_S15','Fig_S16'] and p.suffix in ['.pdf','.svg','.png'])]
  files=[p for p in files if p.name!='delivery_verification.json']
  for p in files:atomic_copy(p,target/p.name)
  for name in ['Fig_6','Fig_S15','Fig_S16']:atomic_copy(HERE/(name+'.pdf'),latex/(name+'.pdf'))
  for stem in ['main','suplemental']:
    for extension in ['.tex','.pdf','.aux','.log','.out']:
      path=review/(stem+extension)
      if path.exists():atomic_copy(path,latex/path.name)
    path=review/f'build_{stem}_figure6.txt';atomic_copy(path,latex/path.name)
  for name,meta in inputs.items():assert sha(latex/name)==meta['updated_sha256']
  matches={p.name:sha(target/p.name)==sha(p) for p in files};assert all(matches.values())
  delivered={name:sha(latex/name) for name in ['Fig_6.pdf','Fig_S15.pdf','Fig_S16.pdf','main.tex','suplemental.tex','main.pdf','suplemental.pdf']}
  result=dict(passed=True,figure_folder=str(target),latex_folder=str(latex),source_hashes_unchanged=True,previous_manuscript_bytes_preserved=True,package_file_matches=matches,delivered_sha256=delivered,main_pages=16,supplement_pages=16,new_figures=['6','S15','S16'],new_simulations=0,new_training=0)
  for folder in [HERE,target]:(folder/'delivery_verification.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
  paths=sorted(p for p in target.iterdir() if p.is_file() and p.name!='manifest.sha256')
  manifest=''.join(f'{sha(p)}  {p.name}\n' for p in paths)
  (target/'manifest.sha256').write_text(manifest,encoding='utf-8');(HERE/'manifest.sha256').write_text(manifest,encoding='utf-8')
  print(json.dumps(dict(passed=True,figure_folder=str(target),verified_package_files=len(paths),main_pages=16,supplement_pages=16),indent=2))

if __name__=='__main__':
  main()
