from pathlib import Path
from xml.etree.ElementTree import Element, SubElement, indent, tostring

# Geometry and style (SVG user units).
WIDTH, HEIGHT = 340, 345
INK = '#0d0d0d'
BLUE = '#739fc6'
PALE = '#dce6ef'
GRAY = '#8295a6'


def draw(output):
  svg = Element('svg', {'xmlns': 'http://www.w3.org/2000/svg',
    'viewBox': f'0 0 {WIDTH} {HEIGHT}', 'width': str(WIDTH),
    'height': str(HEIGHT), 'font-family': 'Arial, Helvetica, sans-serif'})

  def add(tag, **attrs):
    return SubElement(svg, tag, {k.replace('_', '-'): str(v)
      for k, v in attrs.items()})

  def box(x, y, w, h, fill, stroke, radius=0, opacity=1):
    add('rect', x=x, y=y, width=w, height=h, rx=radius,
      fill=fill, stroke=stroke, fill_opacity=opacity)

  def path(d, color=INK, opacity=1, width=1):
    add('path', d=d, fill='none', stroke=color,
      stroke_opacity=opacity, stroke_width=width)

  def label(x, y, value, size=14, anchor='middle', opacity=1):
    add('text', x=x, y=y, fill=INK, font_size=size,
      text_anchor=anchor, opacity=opacity).text = value

  # Five cells of the von Neumann neighborhood.
  for x, y in [(170, 24), (138, 56), (170, 56),
               (202, 56), (170, 88)]:
    box(x-14, y-14, 28, 28,
      BLUE if (x, y) == (170, 56) else PALE, BLUE, 2)
  path('M170 56 L182 44 M182 44 L175 45 M182 44 L181 51',
    '#173f65', width=2)
  label(217, 59, 'Neighbors', anchor='start')
  path('M170 104 V122', opacity=.6)
  path('M166 117 L170 122 L174 117')

  # Four 16-dimensional perception blocks.
  features = ['State', 'Laplacian', 'Grad. along', 'Grad. across']
  for i, name in enumerate(features):
    x = 8 + 82*i
    cx = x + 39
    box(x, 126, 78, 37, GRAY, GRAY, 3, .1)
    label(cx, 141, name, 13)
    label(cx, 155, '16D', size=13, opacity=.65)
    path(f'M{cx} 163 V174 H170', opacity=.4)

  # Perception, neural network and updated state.
  path('M170 174 V187', opacity=.6)
  box(88, 187, 164, 28, GRAY, GRAY, 4, .13)
  label(170, 205, 'Perception vector (64D)', 14)
  path('M170 215 V231', opacity=.6)
  box(88, 231, 164, 29, BLUE, BLUE, 4, .21)
  label(170, 249, 'Neural network (MLP)', 15)
  path('M170 260 V275', opacity=.6)
  box(88, 275, 164, 29, BLUE, BLUE, 4, .21)
  label(170, 293, 'State update (16D)', 15)
  path('M170 304 V319', opacity=.6)

  # Phenotypic readout.
  box(103, 320, 134, 24, GRAY, GRAY, 3, .1)
  label(170, 336, 'Phenotypic readout', 15)
  box(245, 324, 16, 16, '#111111', '#888888')
  box(264, 324, 16, 16, '#ffffff', '#888888')

  indent(svg, space='  ')
  Path(output).write_text(tostring(svg, encoding='unicode'), encoding='utf-8')


if __name__ == '__main__':
  draw(Path(__file__).with_suffix('.svg'))
