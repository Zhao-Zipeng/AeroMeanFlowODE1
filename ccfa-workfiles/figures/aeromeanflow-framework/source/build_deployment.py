"""Author the standalone Real-World Deployment SVG requested by the author.

Native SVG labels, network, modules and connectors. The scene and controller
photographs are viewport crops of the supplied reference, with unchanged pixels.
This standalone revision does not modify the full framework or Feishu document.
"""
from pathlib import Path
import base64
import html
import io
import math
import shutil
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
REF = ROOT / 'assets/deployment-reference.png'
if not REF.exists():
    shutil.copyfile('/tmp/codex-clipboard-vS7KpJ.png', REF)

W, H = 820, 1120
INK, BLUE, LIGHT, EDGE = '#1e2d38', '#216e8c', '#e9f3f8', '#7eadd0'
out = [f'''<svg xmlns="http://www.w3.org/2000/svg"
 xmlns:xlink="http://www.w3.org/1999/xlink" width="{W}" height="{H}"
 viewBox="0 0 {W} {H}" role="img" aria-labelledby="title description">
 <title id="title">Real-World Deployment</title>
 <desc id="description">Depth, state and goal observations enter a frozen
 AeroMeanFlow policy. The terminal with the lowest predicted total cost is
 selected, reconstructed into a quintic trajectory, and sent to the PX4
 controller as trajectory references. Execution closes the observation loop.
 Photographs are taken from the author-supplied reference; this diagram is not
 evidence of an independently verified hardware experiment.</desc>
 <defs>
  <marker id="arrow" markerWidth="9" markerHeight="9" refX="8" refY="4.5"
   orient="auto" markerUnits="userSpaceOnUse">
   <path d="M0,0 L9,4.5 L0,9 Z" fill="{INK}"/>
  </marker>
  <image id="reference" width="760" height="922"
   xlink:href="data:image/png;base64,{base64.b64encode(REF.read_bytes()).decode()}"/>
 </defs>
 <style>
  text {{ font-family:'Times New Roman','Liberation Serif',serif; fill:{INK};
          text-anchor:middle; dominant-baseline:middle; }}
  .flow {{ fill:none; stroke:{INK}; stroke-width:2.3; stroke-linejoin:round;
           stroke-linecap:round; marker-end:url(#arrow); }}
 </style>
 <rect width="{W}" height="{H}" fill="white"/>
 <rect x="18" y="18" width="784" height="{H-36}" rx="40"
  fill="white" stroke="#263640" stroke-width="1.8"/>
''']

def text(x, y, s, size=26, weight='normal', fill=None, extra=''):
    out.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" '
               f'{extra}' + (f' style="fill:{fill}"' if fill else '') +
               f'>{html.escape(s)}</text>')

def arrow(points, name):
    d = ' '.join(('M' if i == 0 else 'L') + f'{x},{y}'
                 for i, (x, y) in enumerate(points))
    out.append(f'<path id="{name}" class="flow" d="{d}"/>')

def line(x1, y1, x2, y2, color, width=1.2, opacity=1):
    out.append(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" '
               f'stroke="{color}" stroke-width="{width}" opacity="{opacity}"/>')

def formula(x, y, latex, width, name):
    """Embed a typeset formula as native SVG paths, independent of installed fonts."""
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import mathtext, rcParams
    rcParams.update({'svg.fonttype': 'path', 'mathtext.fontset': 'stix'})
    buf = io.BytesIO()
    mathtext.math_to_image('$' + latex + '$', buf, format='svg', dpi=72)
    root = ET.fromstring(buf.getvalue())
    ns = {'s': 'http://www.w3.org/2000/svg'}
    _, _, vw, vh = map(float, root.attrib['viewBox'].split())
    group = root.find('.//s:g[@id="text_1"]', ns)
    id_map = {e.attrib['id']: name+'-'+e.attrib['id'] for e in group.iter() if 'id' in e.attrib}
    for element in group.iter():
        if 'id' in element.attrib:
            element.set('id', id_map[element.attrib['id']])
        for attr, value in list(element.attrib.items()):
            if attr.endswith('href') and value.startswith('#'):
                element.set(attr, '#'+id_map.get(value[1:],value[1:]))
    scale = width / vw
    out.append(f'<g id="{name}" fill="{INK}" transform="translate({x-width/2},{y-vh*scale/2}) scale({scale})">'
               + ET.tostring(group, encoding='unicode') + '</g>')

text(410, 54, 'Real-World Deployment', 37)

# Latest author layout: full-width scene, perception down the left, execution up
# the right. Photos remain unchanged source viewports, not synthetic evidence.
out.append('''<g id="real-world-scene">
 <svg x="100" y="90" width="620" height="348.6"
  viewBox="120 82 514 289" preserveAspectRatio="xMidYMid meet" overflow="hidden">
  <use xlink:href="#reference"/>
 </svg>
</g>''')
arrow([(220,439),(220,470)], 'scene-to-observations')
text(220, 499, 'Perception data', 29)
text(220, 532, 'Depth, state & goal', 22, fill='#647380')
arrow([(220,554),(220,589)], 'observations-to-policy')

# Frozen network: a single visual group with aligned nodes and a discrete frame.
out.append(f'''<g id="trained-policy">
 <rect x="95" y="601" width="250" height="200" rx="25"
  fill="{LIGHT}" stroke="{EDGE}" stroke-width="1.8" stroke-dasharray="7 5"/>
''')
layers=[((133,652),(133,701),(133,750)),
        ((220,625),(220,675),(220,725),(220,775)),
        ((307,652),(307,701),(307,750))]
for left,right in zip(layers,layers[1:]):
    for a in left:
        for b in right:
            line(*a,*b,'#738d9c',1.05,.74)
for layer in layers:
    for x,y in layer:
        out.append(f'<circle cx="{x}" cy="{y}" r="12" fill="{BLUE}"/>')
out.append('</g>')
out.append('<g id="frozen-weights" stroke-linecap="round">')
sx,sy=340,599
out.append(f'<circle cx="{sx}" cy="{sy}" r="19" fill="white"/>')
for k in range(6):
    a=math.pi*k/3
    dx,dy=math.cos(a),math.sin(a)
    line(sx,sy,sx+14*dx,sy+14*dy,'#63b5d9',1.6)
    px,py=sx+8*dx,sy+8*dy
    for sign in [-1,1]:
        b=a+sign*math.pi/3
        line(px,py,px+5*math.cos(b),py+5*math.sin(b),'#63b5d9',1.3)
out.append('</g>')
text(220,834,'Trained policy',29)
text(220,868,'AeroMeanFlow · one step',22,fill='#647380')
arrow([(220,893),(220,974),(441,974)],'policy-to-candidate-pool')
formula(333,950,r'(\hat{\mathbf{y}}_{j,k},\hat J_{j,k})',130,'terminal-cost-outputs')

# The candidate motions are a schematic rendering of terminal-state alternatives,
# not a claim that the network predicts intermediate waypoint coordinates or that
# every candidate is reconstructed in the deployed code before cost selection.
import numpy as np
M=np.array([[1.,1.,1.],[3.,4.,5.],[6.,12.,20.]])

def quintic(y0,y1,d0,d1,span=250.,x0=470.):
    high=np.linalg.solve(M,np.array([y1-y0-d0,d1-d0,0.]))
    coeff=np.r_[y0,d0,0.,high]
    return lambda t:(x0+span*t,float(sum(c*t**i for i,c in enumerate(coeff))))

def star(cx,cy,r,color):
    vertices=[]
    for k in range(10):
        a=-math.pi/2+k*math.pi/5
        rr=r if k%2==0 else .43*r
        vertices.append(f'{cx+rr*math.cos(a):.3f},{cy+rr*math.sin(a):.3f}')
    out.append(f'<polygon points="{" ".join(vertices)}" fill="{color}"/>')

def motion(q,color,name,dashed=False,width=2.5):
    samples=[q(float(t)) for t in np.linspace(0,1,101)]
    d=' '.join(('M' if i==0 else 'L')+f'{x:.3f},{y:.3f}' for i,(x,y) in enumerate(samples))
    dash=' stroke-dasharray="7 5"' if dashed else ''
    out.append(f'<g id="{name}"><path d="{d}" fill="none" stroke="{color}" '
               f'stroke-width="{width}" stroke-linecap="round"{dash}/>')
    x0,y0=q(0.)
    out.append(f'<rect x="{x0-4.3}" y="{y0-4.3}" width="8.6" height="8.6" fill="{color}"/>')
    for t in [.2,.4,.6,.8]:
        x,y=q(t)
        fill='white' if dashed else color
        out.append(f'<circle cx="{x:.3f}" cy="{y:.3f}" r="3.4" '
                   f'fill="{fill}" stroke="{color}" stroke-width="1.7"/>')
    star(*q(1.),8,color)
    out.append('</g>')

# A subtle orange tint binds the selected alternative to the executed trajectory.
out.append('<rect id="selected-candidate-highlight" x="457" y="950" width="278" height="43" '
           'rx="10" fill="#fff5e9" stroke="none"/>')
motion(quintic(922.,918.,-54.,-43.),'#3c83c7','candidate-blue',True)
motion(quintic(970.,970.,112.,106.),'#e88b33','candidate-selected',True,2.8)
motion(quintic(1018.,1012.,-119.,-99.),'#61a65a','candidate-green',True)
formula(600,1060,r'\mathrm{argmin}_{j,k}\,\hat J_{j,k}',175,'selection-rule')
arrow([(600,897),(600,853)],'selected-candidate-to-reconstruction')

# The selected terminal is reconstructed once, with matching orange color.
text(600,680,'Quintic reconstruction',25)
motion(quintic(728.,728.,112.,106.),'#e88b33','selected-quintic',False,3.0)
formula(493,772,r'(\mathbf{p}_0,\mathbf{v}_0,\mathbf{a}_0)',120,'initial-pva')
formula(694,772,r'(\mathbf{p}_T^\star,\mathbf{v}_T^\star,\mathbf{a}_T^\star)',125,'terminal-pva')
formula(600,814,r'\mathcal{T}^\star=\Gamma_{o,j^\star}(\hat{\mathbf{y}}_{j^\star,k^\star})',236,'reconstruction-rule')

# Send continuous PVA/yaw references to the user-labelled PX4 controller.
arrow([(600,658),(600,630)],'trajectory-reference-to-controller')
text(682,644,'PVA + yaw',20,fill='#647380')
out.append('''<g id="flight-controller">
 <svg x="525" y="475" width="150" height="106"
  viewBox="509 757 126 87" preserveAspectRatio="xMidYMid meet" overflow="hidden">
  <use xlink:href="#reference"/>
 </svg>
</g>''')
text(600,607,'PX4 Controller',29)
arrow([(600,465),(600,441)],'controller-to-scene')
out.append('</svg>')

svg = '\n'.join(out)
ET.fromstring(svg)
target = ROOT / 'deployment.svg'
temp = target.with_suffix('.svg.tmp')
temp.write_text(svg, encoding='utf-8')
temp.replace(target)

# Native SVG renderer for visual QA, kept only as a working preview.
import gi
gi.require_version('Rsvg', '2.0')
from gi.repository import Rsvg
import cairo
handle = Rsvg.Handle.new_from_file(str(target))
surface = cairo.ImageSurface(cairo.FORMAT_ARGB32, W, H)
ctx = cairo.Context(surface)
viewport = Rsvg.Rectangle()
viewport.x = viewport.y = 0
viewport.width, viewport.height = W, H
handle.render_document(ctx, viewport)
surface.write_to_png(str(ROOT / 'build/deployment-preview.png'))
print(target)
