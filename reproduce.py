#!/usr/bin/env python3
"""Read-only package checks and isolated regeneration of archived paper figures."""
from pathlib import Path
import argparse,hashlib,importlib.util,json,os,shutil,subprocess,sys,time
ROOT=Path(__file__).resolve().parent
def digest(path):
 h=hashlib.sha256()
 with path.open('rb') as f:
  for block in iter(lambda:f.read(2**20),b''):h.update(block)
 return h.hexdigest()
def project(n):return next((ROOT/'SymmetricMorpho').glob(str(n)+'_*'))
def verify():
 manifest=json.loads((ROOT/'MANIFEST.json').read_text());bad=[]
 for i,row in enumerate(manifest['files']):
  p=ROOT/row['path']
  if not p.is_file() or p.stat().st_size!=row['size'] or digest(p)!=row['sha256']:bad.append(row['path'])
 print(json.dumps({'checked':len(manifest['files']),'failed':bad},indent=2))
 if bad:raise SystemExit(1)
def smoke():
 import numpy as np
 import torch
 sys.path.insert(0,str(project(20)))
 from model import SteerableNCA
 torch.set_num_threads(2)
 path=project(20)/'runs/R1/best.pt'
 assert digest(path)=='09893dfd28749e473fd4219c84f1aa7e984b59f0b797156e8aebda32eb0b26bc'
 model=SteerableNCA('B').double().eval().requires_grad_(False)
 model.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
 assert sum(p.numel() for p in model.parameters())==5282
 roots=np.load(project(35)/'roots.npz');residuals={}
 for name,h in [('W',roots['W']),('F',roots['F'][0])]:
  h=torch.as_tensor(h).double().unsqueeze(0);theta=torch.zeros(h.shape[:-1],dtype=h.dtype)
  nxt,angle=model.step(h,theta)
  assert torch.equal(angle,theta)
  residual=float((nxt-h).square().mean().sqrt());assert residual<1e-10
  residuals[name]=residual
 gen=torch.Generator().manual_seed(20261214)
 h=torch.randn((1,24,24,16),generator=gen,dtype=torch.float64)*.05
 theta=torch.zeros((1,24,24),dtype=h.dtype);h[0,0,0,:4]+=2
 for _ in range(8):
  h,angle=model.step(h,theta);assert torch.equal(angle,theta) and torch.isfinite(h).all()
 print(json.dumps({'passed':True,'device':'cpu','parameters':5282,'checkpoint_sha256':digest(path),'root_RMS':residuals,'fresh_updates':8},indent=2))
def doctor():
 import platform
 report={'python':sys.version,'platform':platform.platform(),'packages':{}}
 for name in ['numpy','scipy','torch','matplotlib','fitz','pypdf','PIL','sklearn','svgwrite']:
  try:
   m=__import__(name);report['packages'][name]=getattr(m,'__version__','available')
  except Exception as e:report['packages'][name]=str(e)
 report['pdflatex']=shutil.which('pdflatex');report['bibtex']=shutil.which('bibtex')
 print(json.dumps(report,indent=2))
def figures(ids,prepare=False):
 stamp=time.strftime('%Y%m%d_%H%M%S')
 work=ROOT/'work'/('figures_'+stamp)
 source=ROOT/'PAPER MG1/FIGURES';target=work/'PAPER MG1/FIGURES'
 shutil.copytree(source,target)
 # Preserve the sibling layout expected by the legacy scripts without copying data.
 (work/'SymmetricMorpho').symlink_to(ROOT/'SymmetricMorpho',target_is_directory=True)
 jobs={str(n):(f'Figure_{n}','build_fig_1.py' if n==1 else 'plot_figures.py') for n in range(1,9)}
 jobs.update(S23=('Figure_S23_Untrained_Media','plot_figure.py'),S24=('Figure_S24_Low_Dimensional_Media','plot_figure.py'))
 env=dict(os.environ,MPLBACKEND='Agg',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',MKL_NUM_THREADS='2')
 records=[]
 for key in ids:
  folder,script=jobs[key];cwd=target/folder
  if prepare and key not in {'1','S23'}:
   p=cwd/'prepare_data.py';text=p.read_text(encoding='utf-8-sig')
   # Optional instruction PDFs contributed provenance hashes, not numerical inputs.
   import re
   text=re.sub(r",Path\('C:/Users/Claus/Desktop/[^']+\.pdf'\)",'',text)
   text=text.replace(",project/'MG1_Figure6_Alternative_Morphologies_Codex.pdf'",'')
   p.write_text(text,encoding='utf-8')
   args=[sys.executable,str(p)]
   if key=='6':args+=['--project',str(ROOT/'SymmetricMorpho')]
   run(args,ROOT/'SymmetricMorpho',work/f'{key}_prepare.log',env)
  run([sys.executable,script],cwd,work/f'{key}_plot.log',env)
  if key=='5':
   code="import runpy,numpy as np; m=runpy.run_path('plot_figures.py'); z=dict(np.load('figure_data.npz')); [m['supp'+str(i)](z) for i in range(11,15)]"
   run([sys.executable,'-c',code],cwd,work/'5_supplemental.log',env)
  records.append({'figure':key,'directory':str(cwd.relative_to(ROOT)),'pdfs':[str(p.relative_to(ROOT)) for p in cwd.rglob('Fig_*.pdf')]})
 report={'passed':True,'prepared_from_raw_archives':prepare,'work':str(work.relative_to(ROOT)),'figures':records}
 (work/'report.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
def run(args,cwd,log,env):
 with log.open('wb') as f:r=subprocess.run(args,cwd=cwd,stdout=f,stderr=subprocess.STDOUT,env=env)
 if r.returncode:
  print(log.read_text(errors='replace')[-2500:]);raise SystemExit(r.returncode)
 print('Passed:',cwd.name,args[-1],flush=True)
def main():
 p=argparse.ArgumentParser(description=__doc__);s=p.add_subparsers(dest='command',required=True)
 for name in ['verify','doctor','smoke']:s.add_parser(name)
 f=s.add_parser('figures');f.add_argument('--ids',default='1,2,3,4,5,6,7,8,S23,S24');f.add_argument('--prepare',action='store_true',help='Recompute figure inputs from existing experiment archives; no new training or long rollouts')
 a=p.parse_args()
 if a.command=='figures':figures(a.ids.split(','),a.prepare)
 else:globals()[a.command]()
if __name__=='__main__':main()
