"""Audit the rendered panel against the original training target and header geometry."""
import ast
import hashlib
import json
from pathlib import Path
import runpy
import xml.etree.ElementTree as ET
import fitz
import numpy as np

HERE=Path(__file__).resolve().parent
NS={'svg':'http://www.w3.org/2000/svg'}
TRAIN='20_Frozen_Robustness_From_Scratch/targets.py'
candidates=[HERE.parent/TRAIN,HERE.parents[2]/'SymmetricMorpho'/TRAIN]
source=next(p for p in candidates if p.is_file())
tree=ast.parse(source.read_text(encoding='utf-8'))
glyph=next(ast.literal_eval(n.value) for n in tree.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='GLYPH' for t in n.targets))
ink=np.array([(r-4,c-4) for r,line in enumerate(glyph) for c,v in enumerate(line) if v=='1'],dtype=int)
assert len(ink)==20
settings=runpy.run_path(str(HERE/'panel_C.py'))
assert set(map(tuple,ink))==set(settings['F_OFFSETS'])
rotation=np.array([[0,-1],[1,0]],dtype=int)
svg=ET.parse(HERE/'panel_C.svg').getroot();rects=svg.findall('.//svg:rect',NS)
report=[]
for i,row in enumerate(settings['rows']):
  n=settings['N'];cell=settings['CELL'];top=settings['TOP_Y']+i*settings['ROW_GAP'];sr=row['seed_row'];sc=row['seed_col']
  rotated=ink@np.linalg.matrix_power(rotation,row['f_turns']).T
  expected={((sr+int(r))%n,(sc+int(c))%n) for r,c in rotated}
  actual=set();organizers=[]
  for node in rects:
    x=float(node.attrib.get('x',0));y=float(node.attrib.get('y',0));fill=node.attrib.get('fill')
    if top<=y<top+settings['GRID_SIZE']:
      if fill==settings['BLACK']:
        rr=(y-top-1)/cell;cc=(x-settings['RIGHT_X']-1)/cell
        assert abs(rr-round(rr))<1e-12 and abs(cc-round(cc))<1e-12
        actual.add((round(rr),round(cc)))
      elif fill==settings['SEED']:
        organizers.append((round((y-top-1)/cell),round((x-settings['LEFT_X']-1)/cell)))
  assert organizers==[(sr,sc)]
  assert actual==expected and len(actual)==20
  assert (sr,sc) not in expected,'The organizer reference cell is white in this glyph.'
  unwrapped=rotated+np.array([sr,sc]);wrap=[]
  for axis,low,high in [(0,'top','bottom'),(1,'left','right')]:
    if unwrapped[:,axis].min()<0:
      wrap.append(low)
    if unwrapped[:,axis].max()>=n:
      wrap.append(high)
  report.append(dict(example=i+1,organizer_row_col=[sr,sc],orientation_degrees=90*row['f_turns'],black_cells=20,training_offsets_match=True,SVG_target_matches_training=True,periodic_wrap=wrap,organizer_reference_cell_is_white=True))

metadata=json.loads((HERE/'figure_layout.json').read_text())
meta=next(p for p in metadata['panels'] if p['panel']=='C')
raw=fitz.open(stream=(HERE/'panel_C.svg').read_bytes(),filetype='svg')
unit_x=raw[0].rect.width/settings['WIDTH'];unit_y=raw[0].rect.height/settings['HEIGHT']
pdf=fitz.open(HERE/'Fig_1.pdf');words=pdf[0].get_text('words');labels=[]
grid_top=meta['destination'][1]+(settings['TOP_Y']*unit_y-meta['clip'][1])*meta['scale']
for text,left in [('Initial',settings['LEFT_X']),('Target',settings['RIGHT_X'])]:
  matches=[w for w in words if w[4]==text];assert len(matches)==1
  w=matches[0];expected_x=meta['destination'][0]+((left+settings['GRID_SIZE']/2)*unit_x-meta['clip'][0])*meta['scale']
  error=abs((w[0]+w[2])/2-expected_x)
  assert error<.1 and grid_top-w[3]>3
  labels.append(dict(label=text,center_error_points=error,gap_above_grid_points=grid_top-w[3]))
result=dict(passed=True,training_source=str(source),training_source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),training_anchor='Subtract(4,4) from zero-based8x8glyph indices; this referencecell isnot theFstem andiswhite',schematic_grid_size=settings['N'],examples=report,labels=labels,vector_only=not pdf[0].get_images())
(HERE/'panel_C_verification.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
print(json.dumps(result,indent=2))
