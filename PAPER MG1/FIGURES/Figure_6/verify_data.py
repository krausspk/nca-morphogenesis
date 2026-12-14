"""Independent archive linkage, measured counts, stationarity and PDF audit."""
from pathlib import Path
import csv,hashlib,json,subprocess
import numpy as np
import fitz
from PIL import Image

HERE=Path(__file__).resolve().parent

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def tsv(path):
  with Path(path).open() as f:return list(csv.DictReader(f,delimiter='\t'))

def main():
  provenance=json.loads((HERE/'provenance.json').read_text());project=Path(provenance['source_project']);source=project/'37_Morphogenetic_Basin_Boundary';z=np.load(HERE/'figure_data.npz');atlas=json.loads((HERE/'atlas.json').read_text())
  for name,digest in provenance['source_hashes'].items():assert sha(project/name)==digest,name
  records=tsv(source/'alpha_scan.tsv')+tsv(source/'refinement.tsv');assert len(records)==115
  stationary={r['id']:r for r in tsv(source/'stationary_candidates.tsv')}
  rowchecks=[];max_tail_error=0
  for i,r in enumerate(records):
    raw=np.load(source/'trajectories'/(r['id']+'.npz'));mask=np.unpackbits(raw['packed_masks'][-1],count=576).reshape(24,24).astype(bool);assert np.array_equal(mask,z['masks'][i]);assert float(r['alpha'])==z['alpha'][i];assert r['outcome']==z['outcomes'][i];assert np.array_equal(raw['final'],z['final'][i])
    for j,key in enumerate(['final_rms_W','final_rms_F0']):assert np.isclose(float(r[key]),z['final_RMS'][i,j],rtol=1e-12,atol=1e-15)
    if r['id'] in stationary:
      assert int(mask.sum())==int(float(stationary[r['id']]['hamming_W']));assert int(r['horizon'])==10000;assert np.all(z['last32_step_max'][i]<=[1e-10,1e-8]);tail=raw['tail_states'];delta=np.diff(tail,axis=0);m=raw['metrics'];columns=list(raw['columns']);rms=np.sqrt(np.mean(delta**2,axis=(1,2,3)));error=float(np.max(abs(rms-m[-32:-1,columns.index('step_rms')])));max_tail_error=max(max_tail_error,error);assert error<1e-16
    rowchecks.append(r['id'])
  coarse=z['coarse'];coarse_masks={z['masks'][i].tobytes() for i in np.flatnonzero(coarse)};assert len(coarse_masks)==11 and len(atlas)==13
  assert sum(len(g['coarse_members']) for g in atlas)==101
  for g in atlas:
    for i in g['members']:assert np.array_equal(z['masks'][g['representative']],z['masks'][i])
  m7=next(g for g in atlas if g['label']=='M7');assert len(m7['micro_clusters'])==2;i,j=[cluster[0] for cluster in m7['micro_clusters']];dist=float(np.sqrt(np.mean((z['final'][i]-z['final'][j])**2)));assert np.isclose(dist,.013399047280897337,atol=1e-14)
  replay=np.load(source/'robustness_attempt_00.npz');diff=replay['checkpoints']-replay['numpy_checkpoints'];assert np.array_equal(replay['packed_masks'],replay['numpy_packed_masks']);assert np.allclose(z['replay_RMS'],np.sqrt(np.mean(diff**2,axis=(2,3,4))),rtol=1e-14,atol=1e-25)
  figures=[];qa=HERE/'qa';qa.mkdir(exist_ok=True)
  for name in ['Fig_6','Fig_S15','Fig_S16']:
    pdf=HERE/(name+'.pdf');doc=fitz.open(str(pdf));assert len(doc)==1;assert len(doc[0].get_images())==0;assert abs(doc[0].rect.width*25.4/72-180)<.01;assert '<image' not in (HERE/(name+'.svg')).read_text(encoding='utf-8');image=Image.open(HERE/(name+'.png'));assert all(abs(d-360)<.1 for d in image.info['dpi'])
    subprocess.run(['pdftoppm','-singlefile','-scale-to','1800','-png',str(pdf),str(qa/name)],check=True,capture_output=True)
    figures.append(dict(name=name,pages=1,width_mm=180,embedded_raster_images=0,PNG_dpi=list(image.info['dpi']),pdf_sha256=sha(pdf)))
  inputs=json.loads((HERE/'document_inputs.json').read_text());latex=project.parent/'PAPER MG1/LATEX';document_checks={}
  for name,meta in inputs.items():
    original=(latex/name).read_bytes();updated=(HERE/'latex_review'/name).read_bytes();assert sha(latex/name)==meta['original_sha256'];assert sha(HERE/'latex_review'/name)==meta['updated_sha256'];before,after=original.split(b'\\end{document}');assert updated.startswith(before) and updated.endswith(b'\\end{document}'+after)
    log=(HERE/'latex_review'/Path(name).with_suffix('.log')).read_text(errors='replace');assert 'Float too large' not in log and 'undefined references' not in log and 'Error:' not in log
    document_checks[name]=dict(original_bytes_preserved=True,no_new_float_or_reference_errors=True)
  result=dict(passed=True,source_files_unchanged=len(provenance['source_hashes']),all_endpoint_rows=115,coarse_points=101,coarse_counts=provenance['coarse_counts'],coarse_unique_masks=11,additional_coarse_masks=9,expanded_unique_masks=13,all_affine_readout_masks_checked=True,stationarity_tails_checked=len(stationary),max_independent_tail_RMS_error=max_tail_error,M7_same_mask_different_state_RMS=dist,independent_replay_max_RMS=float(z['replay_RMS'].max()),independent_replay_binary_masks_exact=True,figures=figures,documents=document_checks,new_simulations=0,new_training=0,existing_template_warning='Frontiers class already reports an8.53581pt title hbox and3.49998pt output vboxes in original supplement; new figures have no oversized floats or undefined references',script_sha256={p.name:sha(p) for p in HERE.glob('*.py')})
  (HERE/'verification.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8');print(json.dumps(result,indent=2))

if __name__=='__main__':
  main()
