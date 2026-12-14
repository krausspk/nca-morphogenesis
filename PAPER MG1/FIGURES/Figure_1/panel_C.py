import math
from pathlib import Path
import xml.etree.ElementTree as ET

SVG_NS = "http://www.w3.org/2000/svg"
ET.register_namespace("", SVG_NS)

WIDTH = 1100
HEIGHT = 1190

# Colors
BG = "#ffffff"
GRID_LINE = "#c9d3db"
GRID_BORDER = "#6f8ea5"
NOISE = "#c7dff0"
SEED = "#e88a3d"
BLACK = "#111111"
TEXT_DARK = "#1b1b1b"
TEXT_LIGHT = "#707070"
ARROW = "#1b1b1b"

FONT = "Arial, Helvetica, sans-serif"

N = 12  # shown cells per side in schematic lattice
CELL = 25
GRID_SIZE = N * CELL

LEFT_X = 140
RIGHT_X = 700
TOP_Y = 80
ROW_GAP = 370


def el(tag, **attrs):
  return ET.Element(f"{{{SVG_NS}}}{tag}", {k.replace('_', '-'): str(v) for k, v in attrs.items()})


def add(parent, tag, **attrs):
  node = el(tag, **attrs)
  parent.append(node)
  return node


def add_text(parent, x, y, text, size=24, weight="normal", fill=TEXT_DARK, anchor="start"):
  t = add(parent, "text", x=x, y=y, fill=fill,
      style=f"font-family:{FONT}; font-size:{size}px; font-weight:{weight}; text-anchor:{anchor};")
  t.text = text
  return t


def draw_grid(parent, x, y, n=N, cell=CELL, border=GRID_BORDER, line=GRID_LINE, fill=BG):
  add(parent, "rect", x=x, y=y, width=n * cell, height=n * cell,
    fill=fill, stroke=border, stroke_width=2)
  for i in range(1, n):
    xi = x + i * cell
    yi = y + i * cell
    add(parent, "line", x1=xi, y1=y, x2=xi, y2=y + n * cell,
      stroke=line, stroke_width=1)
    add(parent, "line", x1=x, y1=yi, x2=x + n * cell, y2=yi,
      stroke=line, stroke_width=1)


def fill_cell(parent, x, y, row, col, color, opacity=1.0, n=N, cell=CELL):
  rr = row % n
  cc = col % n
  add(parent, "rect",
    x=x + cc * cell + 1,
    y=y + rr * cell + 1,
    width=cell - 2,
    height=cell - 2,
    fill=color,
    fill_opacity=opacity,
    stroke="none")


def draw_noise_pattern(parent, x, y, points, size=12):
  for r, c in points:
    add(parent, "rect",
      x=x + c * CELL + (CELL - size) / 2,
      y=y + r * CELL + (CELL - size) / 2,
      width=size,
      height=size,
      fill=NOISE,
      fill_opacity=0.95,
      stroke="none")


def arrow_marker(defs):
  marker = add(defs, "marker", id="arrowhead", markerWidth=10, markerHeight=10,
        refX=8, refY=5, orient="auto", markerUnits="strokeWidth")
  add(marker, "path", d="M 0 0 L 10 5 L 0 10 z", fill=ARROW)


def draw_arrow(parent, x1, y1, x2, y2):
  add(parent, "line", x1=x1, y1=y1, x2=x2, y2=y2,
    stroke=ARROW, stroke_width=6, stroke_linecap="round")
  add(parent, "polygon", points=f"{x2},{y2} {x2-24},{y2-12} {x2-24},{y2+12}", fill=ARROW)


def f_shape_offsets():
  # 8x8 F used in the training code, centered relative offsets around the seed.
  glyph = [
    "11111111",
    "10000000",
    "10000000",
    "11111100",
    "10000000",
    "10000000",
    "10000000",
    "10000000",
  ]
  coords = []
  for r, row in enumerate(glyph):
    for c, ch in enumerate(row):
      if ch == "1":
        # mirror training convention: subtract 4 from both indices
        coords.append((r - 4, c - 4))
  return coords


F_OFFSETS = f_shape_offsets()


def rotate_offsets(offsets, turns):
  res = offsets
  for _ in range(turns % 4):
    res = [(-c, r) for r, c in res]
  return res


def draw_toroidal_f(parent, x, y, seed_row, seed_col, turns=0, color=BLACK, n=N):
  offs = rotate_offsets(F_OFFSETS, turns)
  for dr, dc in offs:
    fill_cell(parent, x, y, seed_row + dr, seed_col + dc, color, opacity=1.0, n=n, cell=CELL)


def draw_orientations(parent, x, y, turns, seed_row, seed_col, target=False):
  # Uniform reference polarity; SVG y increases downwards.
  phi = turns * math.pi / 2
  dx, dy = math.cos(phi), -math.sin(phi)
  black = {((seed_row + r) % N, (seed_col + c) % N)
      for r, c in rotate_offsets(F_OFFSETS, turns)} if target else set()
  for r in range(N):
    for c in range(N):
      cx, cy = x + (c + .5)*CELL, y + (r + .5)*CELL
      a, b = CELL*.25, CELL*.12
      sx, sy = cx-a*dx, cy-a*dy
      ex, ey = cx+a*dx, cy+a*dy
      color = '#ffffff' if (r,c) in black or (not target and (r,c)==(seed_row,seed_col)) else '#7795ac'
      opacity = .42 if (r,c) in black else .55
      d = f'M {sx} {sy} L {ex} {ey} M {ex-b*dx-b*.65*dy} {ey-b*dy+b*.65*dx} L {ex} {ey} L {ex-b*dx+b*.65*dy} {ey-b*dy-b*.65*dx}'
      add(parent, 'path', d=d, fill='none', stroke=color,
        stroke_width=1.35, stroke_opacity=opacity, stroke_linecap='round', stroke_linejoin='round')


def draw_training_row(parent, row_idx, seed_row, seed_col, f_turns, noise_points):
  y = TOP_Y + row_idx * ROW_GAP

  # Left: noisy initial lattice with organizer
  draw_grid(parent, LEFT_X, y)
  draw_noise_pattern(parent, LEFT_X, y, noise_points)
  fill_cell(parent, LEFT_X, y, seed_row, seed_col, SEED, opacity=1.0)

  draw_orientations(parent, LEFT_X, y, f_turns, seed_row, seed_col)

  # Arrow
  draw_arrow(parent, LEFT_X + GRID_SIZE + 55, y + GRID_SIZE / 2, RIGHT_X - 40, y + GRID_SIZE / 2)

  # Right: target lattice containing shifted / wrapped F
  draw_grid(parent, RIGHT_X, y)
  draw_toroidal_f(parent, RIGHT_X, y, seed_row, seed_col, turns=f_turns)
  draw_orientations(parent, RIGHT_X, y, f_turns, seed_row, seed_col, target=True)


noise_rows = [
  [(1, 1), (1, 4), (2, 8), (3, 2), (3, 7), (4, 5), (5, 1), (5, 9), (6, 3), (7, 10), (8, 5), (9, 1), (9, 8), (10, 4), (10, 9)],
  [(1, 2), (1, 7), (2, 4), (2, 9), (3, 1), (4, 6), (4, 10), (5, 3), (5, 8), (6, 1), (6, 5), (7, 9), (8, 2), (8, 7), (9, 10), (10, 4)],
  [(1, 3), (1, 8), (2, 1), (2, 6), (3, 4), (3, 9), (4, 2), (5, 7), (6, 4), (6, 10), (7, 1), (7, 8), (8, 5), (9, 3), (9, 9), (10, 6)],
]

# Choose seeds so the resulting F wraps across boundaries in different ways.
rows = [
  dict(seed_row=4, seed_col=10, f_turns=0, noise=noise_rows[0]),   # wraps across right edge
  dict(seed_row=1, seed_col=6, f_turns=1, noise=noise_rows[1]),    # wraps across top edge after rotation
  dict(seed_row=10, seed_col=1, f_turns=3, noise=noise_rows[2]),   # wraps across left / bottom edges
]


def main():
  root = el("svg", width=WIDTH, height=HEIGHT, viewBox=f"0 0 {WIDTH} {HEIGHT}")
  add(root, "rect", x=0, y=0, width=WIDTH, height=HEIGHT, fill=BG)

  defs = add(root, "defs")
  arrow_marker(defs)

  for idx, row in enumerate(rows):
    draw_training_row(root, idx, row["seed_row"], row["seed_col"], row["f_turns"], row["noise"])


  tree = ET.ElementTree(root)
  out = Path(__file__).with_suffix(".svg")
  tree.write(out, encoding="utf-8", xml_declaration=True)
  print(out)


if __name__ == "__main__":
  main()
