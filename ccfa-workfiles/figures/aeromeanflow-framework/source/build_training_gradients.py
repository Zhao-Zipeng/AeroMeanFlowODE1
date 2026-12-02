"""Native vector styling of the author's accepted training/gradient layout.
The supplied depth, drone, primitive and forest illustrations remain raster
viewports. Text, mathematics, networks, features, borders and arrows are vector.
"""
from pathlib import Path
import base64, io, math, subprocess
import xml.etree.ElementTree as ET
from html import escape
import matplotlib
matplotlib.use('Agg')
from matplotlib import mathtext, rcParams
ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'assets'/'training-gradient-reference.png'
W,H=1786,702
INK='#253746'; MUTED='#637582'; BLUE='#376D94'; GREEN='#317B57'; FRAME='#8495A3'
rcParams.update({'svg.fonttype':'path','mathtext.fontset':'stix'})
out=[f'''<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" width="{W}" height="{H}" viewBox="0 0 {W} {H}">
<title>AeroMeanFlow — Training with gradient backpropagation</title>
<desc>Native reconstruction of the accepted layout. Blue encodes networks, green encodes gradient paths, and three pale fills distinguish the losses. The source illustrations are raster viewports; their source file is unchanged.</desc>
<defs>
<image id="supplied-illustrations" width="{W}" height="{H}" xlink:href="data:image/png;base64,{base64.b64encode(BASE.read_bytes()).decode()}"/>
<marker id="forward-arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="4.1" markerHeight="4.1" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 Z" fill="{INK}"/></marker>
<marker id="gradient-arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="3.7" markerHeight="3.7" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 Z" fill="{GREEN}"/></marker>
<marker id="blue-arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="4" markerHeight="4" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 Z" fill="{BLUE}"/></marker>
<filter id="muted-illustration" x="0" y="0" width="100%" height="100%"><feColorMatrix type="saturate" values="0.62"/></filter>
<filter id="monochrome-illustration" x="0" y="0" width="100%" height="100%"><feColorMatrix type="saturate" values="0"/></filter>
</defs><rect width="1786" height="702" fill="white"/>
<g font-family="Liberation Serif,Times New Roman,serif" fill="{INK}">''']
def rect(x,y,w,h,fill='white',stroke=FRAME,sw=1.4,rx=8,name=None,dash=None):
 out.append('<rect '+(f'id="{name}" ' if name else '')+f'x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"'+(f' stroke-dasharray="{dash}"' if dash else '')+'/>')
def text(x,y,label,size=26,color=INK,anchor='middle',weight='normal'):
 out.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" text-anchor="{anchor}" font-weight="{weight}">{escape(label)}</text>')
def line(d,color=INK,width=2.1,marker=None,dash=None,name=None,halo=False):
 out.append('<g'+(f' id="{name}"' if name else '')+'>')
 if halo: out.append(f'<path d="{d}" fill="none" stroke="white" stroke-width="{width+3}" stroke-linejoin="round"/>')
 out.append(f'<path d="{d}" fill="none" stroke="{color}" stroke-width="{width}" stroke-linecap="round" stroke-linejoin="round"'+(f' marker-end="url(#{marker})"' if marker else '')+(f' stroke-dasharray="{dash}"' if dash else '')+'/></g>')
def flow(d,name=None): line(d,marker='forward-arrow',name=name)
def gradient(d,name,width=3.4): line(d,GREEN,width,'gradient-arrow',name=name,halo=True)
def formula(cx,cy,latex,width,name,color=INK,background=None):
 rcParams['text.color']=color
 buf=io.BytesIO();mathtext.math_to_image('$'+latex+'$',buf,format='svg',dpi=72)
 root=ET.fromstring(buf.getvalue());_,_,vw,vh=map(float,root.attrib['viewBox'].split())
 group=root.find('.//{http://www.w3.org/2000/svg}g[@id="text_1"]')
 ids={e.attrib['id']:name+'-'+e.attrib['id'] for e in group.iter() if 'id' in e.attrib}
 for e in group.iter():
  if 'id' in e.attrib:e.set('id',ids[e.attrib['id']])
  for k,v in list(e.attrib.items()):
   if k.endswith('href') and v.startswith('#'):e.set(k,'#'+ids.get(v[1:],v[1:]))
 s=width/vw;out.append(f'<g id="{name}">')
 if background:rect(cx-width/2-5,cy-vh*s/2-3,width+10,vh*s+6,background,'none',0,3)
 out.append(f'<g transform="translate({cx-width/2},{cy-vh*s/2}) scale({s})">'+ET.tostring(group,encoding='unicode')+'</g></g>')
def illustration(x,y,w,h,viewbox,name,filter_name=None):
 out.append(f'<svg id="{name}" x="{x}" y="{y}" width="{w}" height="{h}" viewBox="{viewbox}" preserveAspectRatio="none" overflow="hidden"><use xlink:href="#supplied-illustrations"'+(f' filter="url(#{filter_name})"' if filter_name else '')+'/></svg>')
def slab(x,y,w,h,fill=BLUE,top='#86ABC5',side='#B6CCDC',depth=6):
 out.append(f'<path d="M{x},{y} l{depth},-{depth} h{w} l-{depth},{depth} Z" fill="{top}" stroke="{BLUE}" stroke-width="0.8"/>')
 out.append(f'<path d="M{x+w},{y} l{depth},-{depth} v{h} l-{depth},{depth} Z" fill="{side}" stroke="{BLUE}" stroke-width="0.8"/>')
 rect(x,y,w,h,fill,BLUE,.8,0)
def network(x,y,w,h,counts,name,r=7.5,edge='#8DA8BC',node=BLUE):
 out.append(f'<g id="{name}">');layers=[]
 for i,n in enumerate(counts):
  xx=x+w*i/(len(counts)-1);ys=[y+h*.5] if n==1 else [y+h*j/(n-1) for j in range(n)]
  layers.append([(xx,yy) for yy in ys])
 for a,b in zip(layers,layers[1:]):
  for p in a:
   for q in b:line(f'M{p[0]} {p[1]} L{q[0]} {q[1]}',edge,.85)
 for layer in layers:
  for xx,yy in layer:out.append(f'<circle cx="{xx}" cy="{yy}" r="{r}" fill="{node}" stroke="white" stroke-width="0.65"/>')
 out.append('</g>')
def concat(x,y):
 out.append(f'<circle cx="{x}" cy="{y}" r="10.5" fill="white" stroke="{INK}" stroke-width="2"/>')
 line(f'M{x-8} {y} H{x+8} M{x} {y-8} V{y+8}',INK,1.5)
# Panel geometry and typography.
rect(20,24,1755,671,'white',FRAME,1.4,29,'training-panel')
line('M677 82 V682','#C3CCD4',1.3,dash='7 7');line('M1277 82 V682','#C3CCD4',1.3,dash='7 7')
text(897,61,'(a) Training',34)
text(351,105,'Observation Conditioning',31,weight='bold')
text(978,105,'One-Step Terminal Generation',31,weight='bold')
text(1524,105,'Trajectory Optimization',31,weight='bold')
gradient('M125 51 H83','gradient-key',3.7);text(142,58,'Gradient backpropagation',22,GREEN,'start')
# Observation conditioning.
illustration(59,156,181,124,'59 156 181 124','depth-image');text(150,307,'Depth image')
flow('M251 220 H317')
for i in range(6):slab(333+i*17,166+i*11,10,119-i*11,['#7DA4C3','#709BBC','#638FB3','#5584AA','#47799F','#376D94'][i],depth=17)
text(367,318,'Visual Encoder');flow('M445 219 H475');slab(478,189,13,71,'#6D98B8',depth=5)
text(485,278,'visual',21,MUTED);text(485,299,'feature',21,MUTED)
illustration(67,328,171,137,'67 328 171 137','state-and-goal');text(151,484,'State & Goal')
line('M140 354 V316',BLUE,2,'blue-arrow');flow('M255 417 H312')
rect(321,360,20,109,'#F1F5F9','#9CB3C4',1.1,0);rect(418,380,19,90,'#F1F5F9','#9CB3C4',1.1,0)
network(331,376,96,76,[5,6,4],'state-encoder',r=5.9,node='#7D9EB8');text(379,504,'State Encoder')
flow('M443 410 H476');slab(478,390,13,44,'#8AA6BE',depth=5)
text(490,456,'state',21,MUTED);text(490,477,'feature',21,MUTED)
flow('M497 219 H534 V304');flow('M497 410 H534 V331');concat(534,317);flow('M546 317 H577')
slab(583,282,14,54,'#6D98B8',depth=5);slab(583,336,14,42,'#9CB3C8',depth=5)
formula(590,396,r'\mathbf{h}_j',23,'h-condition');flow('M603 317 H640');concat(655,317);flow('M667 317 H698')
illustration(47,539,78,61,'47 539 78 61','directional-drone')
line('M111 566 L151 507 M111 566 L266 562 M111 566 L151 585 M111 566 L266 640','#D2DAE0',.9)
out.append('<g id="directional-depth-grid" transform="matrix(1 .47826 0 1 151 507)">')
illustration(0,0,115,78,'59 156 181 124','directional-depth-plane')
rect(0,0,115,78,'none','#628D9C',1.4,0)
for x in (23,46,69,92):line(f'M{x} 0 V78','#96B2BE',.9)
for y in (26,52):line(f'M0 {y} H115','#96B2BE',.9)
out.append('</g>')
text(155,665,'Directional primitives');flow('M284 583 H473');text(379,610,'Directional encoding',21,MUTED)
slab(478,563,13,42,'#9FBCC6',top='#CDDFE3',side='#B3CDD5',depth=5)
formula(484,628,r'\mathbf{d}_j',25,'direction-encoding');flow('M496 583 H655 V331')
# One-step generation.
slab(702,261,13,56,'#6D98B8',depth=5);slab(702,317,13,40,'#9CB3C8',depth=5);slab(702,357,13,31,'#A7C2CC',depth=5)
formula(734,413,r'c_j=(\mathbf{h}_j,\mathbf{d}_j)',112,'joint-condition');flow('M724 317 H759')
points=[(x,182-56*math.exp(-((x-834)/26)**2/2)) for x in range(753,917,3)]
out.append('<path d="M753 182 '+' '.join(f'L{x} {y:.2f}' for x,y in points)+' L916 182 Z" fill="#C8DFEE" stroke="#7CAACB" stroke-width="1.3"/>')
text(834,205,'Gaussian noise',24);flow('M834 217 V240')
rect(767,245,166,152,'#E9F2F8','#8EB1CC',1.3,18,'shared-network')
network(795,282,111,76,[3,4,3],'shared-backbone',r=10,edge='#88A2B8');flow('M939 317 H981')
flow('M834 448 V405');text(847,424,'Time',21,MUTED,'start');text(847,445,'embedding',21,MUTED,'start')
rect(767,450,135,31,'#F0F5F9','#B6CCD9',1,5,'time-input');formula(834,467,r't=1',43,'endpoint-time')
# User's interval inset, preserved in this styling-only step.
rect(714,490,256,146,'#F0F5F9','#B6CCD9',1.1,13,'meanflow-interval')
line('M764 569 C778 530 810 503 841 509 C876 515 888 551 930 571',BLUE,2)
line('M764 569 H930','#8FB1C8',1.5,'blue-arrow');line('M781 537 L866 522',BLUE,2,'blue-arrow')
for x,y,c in [(764,569,'#BB7654'),(930,571,'#BB7654'),(781,537,INK),(866,522,INK)]:out.append(f'<circle cx="{x}" cy="{y}" r="4.4" fill="{c}"/>')
formula(762,534,r'b',12,'interval-b');formula(882,519,r't',10,'interval-t')
formula(753,590,r'b=0',39,'interval-start');formula(933,592,r't=1',39,'interval-end')
formula(842,617,r't\mathbf{u}(\mathbf{z}_t,0,t\mid c_j)',139,'interval-average')
# Output heads.
rect(988,152,274,413,'#FAFCFD','#8FA7B9',1.3,17,'output-heads')
for cy,title,latex,key in [(204,'Terminal Head',r'\hat{\mathbf{y}}_{j,k}','terminal'),(332,'Total-Cost Head',r'\hat J_{j,k}','total'),(460,'Safety-Cost Head',r'\hat J^{\mathrm{safe}}_{j,k}','safe')]:
 network(1078,cy-32,46,64,[3,2],'head-'+key,r=8,edge='#94ABBA')
 flow(f'M1143 {cy+5} H1185');formula(1217,cy+5,latex,43 if key!='safe' else 50,'output-'+key)
 text(1125,cy+64,title,25)
rect(988,532,274,33,'#E1EAF1','none',0,0,'output-head-label');text(1125,556,'Output heads',23)
flow('M1125 567 V606');formula(1125,634,r'(\hat{\mathbf{y}}_{j,k},\hat J_{j,k},\hat J^{\mathrm{safe}}_{j,k})',197,'terminal-cost-tuple')
text(1125,676,'Terminal-cost candidates',24);flow('M1269 640 H1297')
# Losses and the existing forest schematic.
formula(1527,170,r'\min\ \mathcal{L}_{\mathrm{total}}=\lambda_{\mathrm{MF}}\mathcal{L}_{\mathrm{MF}}+\lambda_{\mathrm{traj}}\mathcal{L}_{\mathrm{harm}}+\lambda_{\mathrm{score}}\mathcal{L}_{\mathrm{score}}',429,'total-loss')
for x,fill,stroke,latex,key in [(1329,'#EAF2F9','#90B4CF',r'\mathcal{L}_{\mathrm{MF}}\ (\mathrm{B})','mf'),(1476,'#FAEEE4','#D5AF8D',r'\mathcal{L}_{\mathrm{harm}}\ (\mathrm{C})','harm'),(1627,'#E9F2EC','#8FB39C',r'\mathcal{L}_{\mathrm{score}}\ (\mathrm{D})','score')]:
 rect(x,222,98,59,fill,stroke,1.4,8,'loss-'+key);formula(x+49,253,latex,79,'label-'+key)
illustration(1310,286,443,333,'1310 286 443 333','forest-trajectory-schematic')
text(1534,646,'Quintic reconstruction & cost evaluation',25);text(1534,677,'Trajectory-cost feedback',24,MUTED)
# Accepted gradient paths.
gradient('M1525 222 V200 H1264','harmonic-to-terminal')
formula(1395,203,r'\nabla_{\hat{\mathbf{y}}}\mathcal{L}_{\mathrm{harm}}',108,'terminal-gradient',GREEN,'white')
gradient('M1626 251 H1606 V286 H1294 V332 H1264','score-to-total-cost')
gradient('M1294 332 V460 H1264','score-to-safety-cost')
formula(1390,308,r'\nabla_{\hat J,\,\hat J^{\mathrm{safe}}}\mathcal{L}_{\mathrm{score}}',152,'score-gradient',GREEN,'white')
gradient('M984 350 H937','heads-to-shared-backbone',4.5);gradient('M763 283 H724','backbone-to-condition',4.3)
gradient('M710 256 V235 H592 V277','condition-to-observation-features')
formula(648,211,r'\partial\mathcal{L}_{\mathrm{total}}/\partial\mathbf{h}_j',131,'feature-gradient',GREEN,'white')
out.append('</g></svg>')
svg='\n'.join(out);ET.fromstring(svg)
target=ROOT/'training-gradients.svg';target.write_text(svg,encoding='utf-8')
subprocess.run(['/usr/bin/python3','-c','''
import gi,cairo,sys
gi.require_version('Rsvg','2.0')
from gi.repository import Rsvg
handle=Rsvg.Handle.new_from_file(sys.argv[1])
def draw(surface,w,h):
 c=cairo.Context(surface)
 v=Rsvg.Rectangle();v.x=0;v.y=0;v.width=w;v.height=h
 handle.render_document(c,v)
w=round(180/25.4*600);h=round(w*702/1786)
s=cairo.ImageSurface(cairo.FORMAT_ARGB32,w,h);draw(s,w,h);s.write_to_png(sys.argv[2])
pw=180/25.4*72;ph=pw*702/1786
s=cairo.PDFSurface(sys.argv[3],pw,ph)
s.set_fallback_resolution(600,600)
s.set_metadata(cairo.PDF_METADATA_TITLE,'AeroMeanFlow — Training')
draw(s,pw,ph);s.finish()
''',str(target),str(ROOT/'training-gradients.png'),str(ROOT/'training-gradients.pdf')],check=True)
subprocess.run(['pdftoppm','-scale-to-x','1786','-scale-to-y','-1','-singlefile','-png',str(ROOT/'training-gradients.pdf'),str(ROOT/'build'/'training-gradient-preview')],check=True)
for ext in ('svg','png','pdf'):print(ROOT/f'training-gradients.{ext}')
