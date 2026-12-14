"""Build six vector panels: three supplied schematics and measured snapshot rows."""
import json
from io import BytesIO
from pathlib import Path
import runpy
import shutil
import xml.etree.ElementTree as ET
import fitz
import numpy as np
from pypdf import PdfReader,PdfWriter

HERE=Path(__file__).resolve().parent
NS='http://www.w3.org/2000/svg'
ET.register_namespace('',NS)

def edit_sources():
  backup=HERE/'original_sources';backup.mkdir(exist_ok=True)
  for name in ['panel_A.py','panel_B.py','panel_C.py']:
    p=HERE/name
    if not (backup/name).exists():
      shutil.copy2(p,backup/name)
  a=(HERE/'panel_A.py').read_text(encoding='utf-8')
  a=a.replace("label('A',12,19,17,font_weight='bold')",'# Panel markers are supplied by build_fig_1.py.')
  (HERE/'panel_A.py').write_text(a,encoding='utf-8')
  b=(HERE/'panel_B.py').read_text(encoding='utf-8')
  b=b.replace("value, size=10,", "value, size=14,")
  b=b.replace("'Local neighborhood'", "'Neighbors'")
  b=b.replace("['Internal state', 'Laplacian',", "['State', 'Laplacian',")
  b=b.replace('Gradient ∥','Grad. along').replace('Gradient ⊥','Grad. across')
  b=b.replace("'16D', opacity=.65", "'16D', size=13, opacity=.65")
  b=b.replace('label(cx, 141, name)', 'label(cx, 141, name, 13)')
  b=b.replace("'Perception vector (64D)', 12", "'Perception vector (64D)', 14")
  b=b.replace("'Neural network (MLP)', 12", "'Neural network (MLP)', 15")
  b=b.replace("'Internal state update (16D)', 12", "'State update (16D)', 15")
  b=b.replace("'Phenotypic readout', 11", "'Phenotypic readout', 15")
  (HERE/'panel_B.py').write_text(b,encoding='utf-8')
  c=(HERE/'panel_C.py').read_text(encoding='utf-8')
  c=c.replace('HEIGHT = 1450','HEIGHT = 1190')
  c=c.replace('marker_end="url(#arrowhead)", ', '')
  needle='    stroke=ARROW, stroke_width=6, marker_end="url(#arrowhead)", stroke_linecap="round")'
  c=c.replace(needle,'    stroke=ARROW, stroke_width=6, stroke_linecap="round")')
  line='    stroke=ARROW, stroke_width=6, stroke_linecap="round")'
  if 'points=f"{x2},{y2}' not in c:
    c=c.replace(line,line+'\n  add(parent, "polygon", points=f"{x2},{y2} {x2-24},{y2-12} {x2-24},{y2+12}", fill=ARROW)')
  c='\n'.join(line for line in c.splitlines() if not ('add_text(root, 70, 1320' in line or 'add_text(root, 70, 1380' in line))+'\n'
  (HERE/'panel_C.py').write_text(c,encoding='utf-8')

def panel_pdf(path):
  # SVG is converted to vector PDF, never flattened into a bitmap.
  doc=fitz.open(stream=path.read_bytes(),filetype='svg')
  pdf=fitz.open(stream=doc.convert_to_pdf(),filetype='pdf')
  pix=pdf[0].get_pixmap(matrix=fitz.Matrix(3,3),alpha=False)
  pixels=np.frombuffer(pix.samples,np.uint8).reshape(pix.height,pix.width,pix.n)
  ys,xs=np.where((pixels[:,:,:3]<247).any(2))
  clip=fitz.Rect(max(0,xs.min()/3-1.5),max(0,ys.min()/3-1.5),min(pdf[0].rect.width,(xs.max()+1)/3+1.5),min(pdf[0].rect.height,(ys.max()+1)/3+1.5))
  return pdf,clip

def main():
  edit_sources()
  panel_settings={}
  for label in ['A','B','C']:
    panel_settings[label]=runpy.run_path(str(HERE/f'panel_{label}.py'),run_name='__main__')
    path=HERE/f'panel_{label}.svg';tree=ET.parse(path)
    for node in tree.getroot().iter(f'{{{NS}}}text'):
      node.set('font-family','Arial, sans-serif')
    tree.write(path,encoding='utf-8',xml_declaration=True)
  out=fitz.open();width=180/25.4*72;height=516
  page=out.new_page(width=width,height=height)
  specs=[('A',4,148,'Cellular medium',27),('B',160,184,'Local dynamics',25),('C',352,154,'Training',35)]
  metadata=[]
  for i,(label,x,w,title,top) in enumerate(specs):
    src,clip=panel_pdf(HERE/f'panel_{label}.svg')
    scale=min(w/clip.width,(224-top-5)/clip.height)
    rw,rh=clip.width*scale,clip.height*scale
    rect=fitz.Rect(x+(w-rw)/2,top,x+(w+rw)/2,top+rh)
    page.show_pdf_page(rect,src,0,clip=clip)
    page.insert_text((x,13),f'({chr(97+i)})',fontsize=10,fontname='hebo',color=(0,0,0))
    page.insert_text((x+21,13),title,fontsize=9,fontname='helv',color=(0,0,0))
    if label=='C':
      # Derive label positions from actual SVG/PDF units, not an assumed px-to-pt factor.
      settings=panel_settings[label]
      viewbox=[float(v) for v in ET.parse(HERE/'panel_C.svg').getroot().attrib['viewBox'].split()]
      unit_x=src[0].rect.width/viewbox[2]
      unit_y=src[0].rect.height/viewbox[3]
      baseline=rect.y0+((settings['TOP_Y']-viewbox[1])*unit_y-clip.y0)*scale-6
      for left,text in [(settings['LEFT_X'],'Initial'),(settings['RIGHT_X'],'Target')]:
        cx=left+settings['GRID_SIZE']/2
        px=rect.x0+((cx-viewbox[0])*unit_x-clip.x0)*scale
        tw=fitz.get_text_length(text,fontname='helv',fontsize=8)
        page.insert_text((px-tw/2,baseline),text,fontname='helv',fontsize=8)
    metadata.append(dict(panel=label,clip=list(clip),destination=list(rect),scale=scale))
  snapshots=np.load(HERE/'snapshots_DEF.npz');masks=snapshots['mask'];times=snapshots['times'];organizer=snapshots['organizer'];titles=['No organizer: standard Gaussian noise','Organizer-induced F morphogenesis','No organizer: strong Gaussian noise']
  weights=snapshots['readout_weight'].reshape(-1);bias=float(snapshots['readout_bias'][0]);assert np.array_equal(snapshots['h']@weights+bias>0,masks)
  grid=62;cell=grid/24
  for row in range(3):
    top=230+94*row
    page.insert_text((4,top+10),f'({chr(100+row)})',fontsize=10,fontname='hebo')
    page.insert_text((25,top+10),titles[row],fontsize=8.5,fontname='helv')
    for k,t in enumerate(times):
      x=41+94*k;y=top+25;label=f't = {t}';tw=fitz.get_text_length(label,fontname='helv',fontsize=7)
      page.insert_text((x+(grid-tw)/2,top+21),label,fontsize=7,fontname='helv')
      page.draw_rect(fitz.Rect(x,y,x+grid,y+grid),color=None,fill=(1,1,1))
      for j in range(25):
        page.draw_line((x+j*cell,y),(x+j*cell,y+grid),color=(.87,.89,.90),width=.13)
        page.draw_line((x,y+j*cell),(x+grid,y+j*cell),color=(.87,.89,.90),width=.13)
      for rr,cc in np.argwhere(masks[k,row]):
        page.draw_rect(fitz.Rect(x+cc*cell,y+rr*cell,x+(cc+1)*cell,y+(rr+1)*cell),color=None,fill=(0,0,0))
      page.draw_rect(fitz.Rect(x,y,x+grid,y+grid),color=(.45,.5,.54),width=.45)
      if row==1 and t==0:
        rr,cc=organizer;page.draw_rect(fitz.Rect(x+cc*cell-.25,y+rr*cell-.25,x+(cc+1)*cell+.25,y+(rr+1)*cell+.25),color=(.91,.48,.16),width=1)
    metadata.append(dict(panel=chr(68+row),times=times.tolist(),grid=[24,24],source='snapshots_DEF.npz',coordinates='original absolute rows/columns; no shifting',organizer_marker='orange outline only at t0' if row==1 else None))
  out.set_metadata(dict(title='Neural cellular automaton: architecture and illustrative dynamics',author='Paper MG1',subject='Figure 1; vector schematics and measured24x24 snapshots'))
  writer=PdfWriter(clone_from=PdfReader(BytesIO(out.tobytes(garbage=4,deflate=True))))
  writer.pdf_header='%PDF-1.5'
  writer.write(HERE/'Fig_1.pdf')
  check=fitz.open(HERE/'Fig_1.pdf')
  check[0].get_pixmap(matrix=fitz.Matrix(3,3),alpha=False).save(HERE/'Fig_1.png')
  text=check[0].get_text()
  assert all(s in text for s in ['(a)','(b)','(c)','(d)','(e)','(f)','Perception','Training'])
  assert len(check[0].get_images())==0,'Vector schematic must not become a raster image'
  (HERE/'figure_layout.json').write_text(json.dumps(dict(width_mm=180,height_mm=height/72*25.4,panels=metadata,vector_only=True),indent=2)+'\n',encoding='utf-8')
  print('Built',HERE/'Fig_1.pdf')

if __name__=='__main__':
  main()
