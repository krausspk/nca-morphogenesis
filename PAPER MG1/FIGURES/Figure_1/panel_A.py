from pathlib import Path
import math
import svgwrite

# Schematic lattice: the actual model has 24 x 24 cells.
N = 12
CELL = 22
M = 43
S = N * CELL
W, H = S + 2*M, S + 2*M + 36
OUT = Path(__file__).with_name('panel_A.svg')
d = svgwrite.Drawing(str(OUT), size=('60mm', f'{60*H/W:.3f}mm'), viewBox=f'0 0 {W} {H}')
d.add(d.rect((0,0),(W,H),fill='white'))

def arrow(x,y,dx,dy,color,width=1,head=3):
  qx,qy=x+dx,y+dy
  a=math.atan2(dy,dx)
  d.add(d.line((x,y),(qx,qy),stroke=color,stroke_width=width,stroke_linecap='round'))
  for sign in (-1,1):
    b=a+sign*0.55
    d.add(d.line((qx,qy),(qx-head*math.cos(b),qy-head*math.sin(b)),stroke=color,stroke_width=width,stroke_linecap='round'))

center=(N//2-1,N//2-1)
for j in range(N):
  for i in range(N):
    dist=abs(i-center[0])+abs(j-center[1])
    fill='#6898c0' if dist==0 else '#d2e3f0' if dist==1 else '#f8fafb'
    x,y=M+i*CELL,M+j*CELL
    d.add(d.rect((x,y),(CELL,CELL),fill=fill))
    arrow(x+6,y+CELL/2,10,0,'#ffffff' if dist==0 else '#a1b6c7',0.85,3)
for i in range(N+1):
  x=M+i*CELL
  d.add(d.line((x,M),(x,M+S),stroke='#a0afba',stroke_width=.65))
  d.add(d.line((M,x),(M+S,x),stroke='#a0afba',stroke_width=.65))
d.add(d.rect((M,M),(S,S),fill='none',stroke='#617788',stroke_width=1.1))

# Wraparound connections: the two ends of each path meet opposite edges.
# Horizontal periodicity illustrated above, vertical periodicity to the right.
color='#607f96'
mid=M+S/2
for path in [f'M {M} {M+CELL/2} H {M-12} V {M-18} H {M+S+12} V {M+CELL/2} H {M+S}',
             f'M {M+S-CELL/2} {M} V {M-8} H {M+S+24} V {M+S+12} H {M+S-CELL/2} V {M+S}']:
  d.add(d.path(d=path,fill='none',stroke=color,stroke_width=1.15,stroke_linejoin='round'))
# Arrowheads indicating the wrap destinations.
arrow(M+S+7,M+CELL/2,-7,0,color,1.15,4)
arrow(M+S-CELL/2,M+S+7,0,-7,color,1.15,4)

def label(text,x,y,size=12,**kwargs):
  d.add(d.text(text,insert=(x,y),font_family='Arial, sans-serif',font_size=size,fill='#24323c',**kwargs))
label('24 × 24 cells',mid,M+S+30,14,text_anchor='middle')
label('(schematic)',mid,M+S+45,10,text_anchor='middle')
# Panel markers are supplied by build_fig_1.py.
d.save()
