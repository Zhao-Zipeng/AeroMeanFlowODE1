"""Publication styling of the author's accepted five-panel AeroMeanFlow layout.
Native SVG composition; uses the approved standalone training SVG as its source.
Raster illustrations are limited to the author's depth/drone/forest/flight images.
"""
from pathlib import Path
import base64,io,math,re,subprocess
import xml.etree.ElementTree as ET
from html import escape
import matplotlib
matplotlib.use('Agg')
from matplotlib import mathtext,rcParams
ROOT=Path(__file__).resolve().parents[1]
W,H=2180,1184
INK='#253746';MUTED='#637582';BLUE='#376D94';GREEN='#317B57';TEAL='#669C9D';ORANGE='#BE8253';FRAME='#8495A3'
COLS=[BLUE,ORANGE,TEAL]
S='{http://www.w3.org/2000/svg}';XL='{http://www.w3.org/1999/xlink}'
rcParams.update({'svg.fonttype':'path','mathtext.fontset':'stix'})
out=[f'''<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" width="{W}" height="{H}" viewBox="0 0 {W} {H}">
<title>AeroMeanFlow — Framework overview</title>
<desc>Five aligned panels showing training, three training objectives and execution. Native vector labels, mathematics, network icons, gradients and connectors. Images are supplied illustrative and experimental photographs. ESDF colors and candidate curves are schematic.</desc>
<defs>
<image id="deployment-image" width="760" height="922" xlink:href="data:image/png;base64,{base64.b64encode((ROOT/'assets/deployment-reference.png').read_bytes()).decode()}"/>
<marker id="forward" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="4" markerHeight="4" orient="auto-start-reverse"><path d="M0 0 L10 5 L0 10 Z" fill="{INK}"/></marker>
<marker id="backward" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="3.8" markerHeight="3.8" orient="auto-start-reverse"><path d="M0 0 L10 5 L0 10 Z" fill="{GREEN}"/></marker>
</defs><rect width="{W}" height="{H}" fill="white"/>
<g font-family="Liberation Serif,Times New Roman,serif" fill="{INK}">''']
def rect(x,y,w,h,fill='white',stroke=FRAME,sw=1.5,rx=10,name=None,dash=None):
 out.append('<rect '+(f'id="{name}" ' if name else '')+f'x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"'+(f' stroke-dasharray="{dash}"' if dash else '')+'/>')
def text(x,y,label,size=29,color=INK,anchor='middle',bold=False):
 out.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" text-anchor="{anchor}" font-weight="'+('bold' if bold else 'normal')+'">'+escape(label)+'</text>')
def path(d,color=INK,width=2,arrow=False,dash=None,name=None):
 out.append('<path '+(f'id="{name}" ' if name else '')+f'd="{d}" fill="none" stroke="{color}" stroke-width="{width}" stroke-linecap="round" stroke-linejoin="round"'+(' marker-end="url(#forward)"' if arrow else '')+(f' stroke-dasharray="{dash}"' if dash else '')+'/>')
def flow(d):path(d,arrow=True)
def circle(x,y,r,color=BLUE,stroke='none',sw=1):
 out.append(f'<circle cx="{x}" cy="{y}" r="{r}" fill="{color}" stroke="{stroke}" stroke-width="{sw}"/>')
def poly(points,fill,stroke='none',sw=1):
 out.append('<polygon points="'+' '.join(f'{x},{y}' for x,y in points)+f'" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"/>')
def math_element(cx,cy,latex,width,name,color=INK,bg=None):
 rcParams['text.color']=color
 b=io.BytesIO();mathtext.math_to_image('$'+latex+'$',b,format='svg',dpi=72)
 r=ET.fromstring(b.getvalue());_,_,vw,vh=map(float,r.attrib['viewBox'].split())
 g=r.find('.//'+S+'g[@id="text_1"]')
 ids={e.attrib['id']:name+'-'+e.attrib['id'] for e in g.iter() if 'id' in e.attrib}
 for e in g.iter():
  if 'id' in e.attrib:e.set('id',ids[e.attrib['id']])
  for k,v in list(e.attrib.items()):
   if k.endswith('href') and v.startswith('#'):e.set(k,'#'+ids.get(v[1:],v[1:]))
 scale=width/vw
 outer=ET.Element(S+'g',{'id':name})
 if bg:ET.SubElement(outer,S+'rect',{'x':str(cx-width/2-4),'y':str(cy-vh*scale/2-3),'width':str(width+8),'height':str(vh*scale+6),'rx':'3','fill':bg})
 sub=ET.SubElement(outer,S+'g',{'transform':f'translate({cx-width/2},{cy-vh*scale/2}) scale({scale})'});sub.append(g)
 return outer

def formula(*args,**kw):out.append(ET.tostring(math_element(*args,**kw),encoding='unicode'))
def network(x,y,w,h,name,r=8):
 out.append(f'<g id="{name}">');layers=[]
 for i,n in enumerate((3,4,3)):
  layers.append([(x+w*i/2,y+h*k/(n-1)) for k in range(n)])
 for aa,bb in zip(layers,layers[1:]):
  for a in aa:
   for b in bb:path(f'M{a[0]} {a[1]} L{b[0]} {b[1]}','#8DA8BC',1)
 for layer in layers:
  for x1,y1 in layer:circle(x1,y1,r,BLUE,'white',.6)
 out.append('</g>')
def gauss(x,y,w,h):
 pts=[(x,y)]+[(x+w*i/60,y-h*math.exp(-((i-30)/10)**2/2)) for i in range(61)]+[(x+w,y)]
 poly(pts,'#C8DFEE','#7CAACB',1.4)
def sg(x,y):
 circle(x,y,18,'white',MUTED,1.4);text(x,y+7,'sg',24,MUTED)
def bars(x,y,w=87):
 for i,c in enumerate(('#7DA4BF','#D9A77F','#85ABA5')):rect(x,y+i*16,w,11,c,'none',0,0)
def panel(x,y,w,h,line1,line2,fill,edge):
 rect(x,y,w,h,fill,edge,1.6,19)
 text(x+w/2,y+39,line1,31);text(x+w/2,y+75,line2,31)
def viewport(x,y,w,h,vb,name):
 out.append(f'<svg id="{name}" x="{x}" y="{y}" width="{w}" height="{h}" viewBox="{vb}" overflow="hidden" preserveAspectRatio="none"><use xlink:href="#deployment-image"/></svg>')
def star(x,y,r,c):
 pts=[]
 for i in range(10):
  a=-math.pi/2+i*math.pi/5;rr=r if i%2==0 else r*.42
  pts.append((x+rr*math.cos(a),y+rr*math.sin(a)))
 poly(pts,c)
def freeze(x,y):
 for i in range(6):
  a=i*math.pi/3;dx,dy=math.cos(a),math.sin(a)
  path(f'M{x} {y} L{x+13*dx} {y+13*dy}',BLUE,1.6)
  for sign in (-1,1):
   xx,yy=x+8*dx,y+8*dy;b=a+sign*math.pi/3
   path(f'M{xx} {yy} L{xx+5*math.cos(b)} {yy+5*math.sin(b)}',BLUE,1.2)
def motion(x,y,w,c,dashed=False):
 d=f'M{x} {y} C{x+w*.12} {y+12} {x+w*.20} {y-10} {x+w*.33} {y-3} S{x+w*.59} {y+9} {x+w*.70} {y-2} S{x+w*.9} {y+5} {x+w} {y}'
 path(d,c,2.5,dash='6 5' if dashed else None)
 rect(x-3.5,y-3.5,7,7,c,'none',0,0)
 for f,dy in ((.18,2),(.43,2),(.69,-1),(.88,1)):circle(x+w*f,y+dy,3.3,'white' if dashed else c,c,1.2)
 star(x+w+7,y,7,c)
# (a) Reuse the accepted vector training layout, with print-size typography.
a=ET.fromstring((ROOT/'training-gradients.svg').read_text(encoding='utf-8'))
def revise_training(a):
 """Stage-level gradients, explicit concatenation and the implemented state transform."""
 def remove_id(name):
  for p in list(a.iter()):
   for c in list(p):
    if c.attrib.get('id')==name:p.remove(c)
 def append_text(parent,x,y,label,size=28,color=INK,anchor='middle'):
  e=ET.SubElement(parent,S+'text',{'x':str(x),'y':str(y),'font-size':str(size),
       'fill':color,'text-anchor':anchor});e.text=label
 def arrow(parent,x,y,width,direction,color,name,height=15):
  x0=x-width/2;x1=x+width/2;head=height*.85
  pts=[(x0,y-height/2),(x1-head,y-height/2),(x1-head,y-height),
       (x1,y),(x1-head,y+height),(x1-head,y+height/2),(x0,y+height/2)]
  if direction=='left':pts=[(2*x-xx,yy) for xx,yy in pts]
  ET.SubElement(parent,S+'polygon',{'id':name,'points':' '.join(f'{xx},{yy}' for xx,yy in pts),'fill':color})
 # Gradients deliberately summarize the update of trainable modules.
 for name in ('gradient-key','harmonic-to-terminal','terminal-gradient',
   'score-to-total-cost','score-to-safety-cost','score-gradient',
   'heads-to-shared-backbone','backbone-to-condition',
   'condition-to-observation-features','feature-gradient'):
  remove_id(name)
 for p in list(a.iter()):
  for c in list(p):
   if c.tag==S+'text' and c.text=='Gradient backpropagation':p.remove(c)
 host=next(c for c in a if c.tag==S+'g')
 # Parallel strokes denote concatenation, not elementwise addition.
 for e in a.iter(S+'path'):
  if e.attrib.get('d') in ('M526 317 H542 M534 309 V325','M647 317 H663 M655 309 V325'):
   x=534 if '526' in e.attrib['d'] else 655
   e.set('d',f'M{x-3} 310 V324 M{x+3} 310 V324')
 # The code normalizes and rotates state; its state_backbone is identity.
 remove_id('state-encoder')
 for p in list(a.iter()):
  for c in list(p):
   if c.tag==S+'rect' and c.attrib.get('x') in ('321','418') and c.attrib.get('y') in ('360','380'):p.remove(c)
 ET.SubElement(host,S+'rect',{'id':'state-transform','x':'315','y':'362','width':'125','height':'108','rx':'9','fill':'#EDF3F8','stroke':'#B9CDDD','stroke-width':'1.3'})
 append_text(host,377.5,401,'Normalize',27)
 append_text(host,377.5,438,'& rotate',27)
 # MoE is a fusion operation; h_j is its output, not the name of a feature slab.
 remove_id('h-condition')
 for p in list(a.iter()):
  for c in list(p):
   if c.tag==S+'rect' and c.attrib.get('x')=='583' and c.attrib.get('y') in ('282','336'):
    p.remove(c)
   elif c.tag==S+'path' and c.attrib.get('d','').startswith(('M583,282','M597,282','M583,336','M597,336')):
    p.remove(c)
 for e in a.iter(S+'path'):
  if e.attrib.get('d')=='M546 317 H577':e.set('d','M546 317 H554')
  elif e.attrib.get('d')=='M603 317 H640':e.set('d','M632 317 H642')
 ET.SubElement(host,S+'rect',{'id':'moe-fusion','x':'557','y':'280','width':'72','height':'77','rx':'8','fill':'#EDF3F8','stroke':'#B9CDDD','stroke-width':'1.3'})
 append_text(host,593,310,'MoE',24)
 append_text(host,593,340,'fusion',22)
 host.append(math_element(640,287,r'\mathbf{h}_j',24,'h-condition'))
 for e in a.iter(S+'text'):
  if e.text=='State Encoder':e.text='State encoding'
  elif e.text=='Trajectory Optimization':e.text='Joint Training Objectives'
 # Replace the ambiguous general-interval sketch with the exact endpoint map.
 for name in ('interval-b','interval-t','interval-start','interval-end','interval-average'):remove_id(name)
 for p in list(a.iter()):
  for c in list(p):
   if c.tag==S+'circle' and c.attrib.get('cx') in ('764','930','781','866'):p.remove(c)
   elif c.tag==S+'g':
    ps=list(c.iter(S+'path'))
    if len(ps)==1 and ps[0].attrib.get('d') in ('M764 569 C778 530 810 503 841 509 C876 515 888 551 930 571','M764 569 H930','M781 537 L866 522'):p.remove(c)
 append_text(host,842,524,'One-step sampling',28)
 host.append(math_element(842,566,r'\hat{\mathbf{y}}=\Pi[\mathbf{g}_{\theta}(\epsilon,1\mid c_j)]',224,'one-step-map'))
 append_text(host,842,609,'9-D terminal state',24,MUTED)
revise_training(a)
a.attrib.update({'x':'20','y':'20','width':'1610','height':'660','viewBox':'20 24 1755 719','preserveAspectRatio':'none','overflow':'hidden'})
for e in a.iter():
 if e.attrib.get('id')=='training-panel':e.set('stroke-width','1.63');e.set('height','719');e.set('rx','22')
for e in a.iter(S+'text'):
 old=float(e.attrib.get('font-size','26'))
 e.set('font-size',str({34:39,31:35,26:31,25:29.5,24:28.5,23:27,22:25,21:25}.get(old,old)))
 label=e.text or ''
 if label in ('Observation Conditioning','One-Step Terminal Generation','Joint Training Objectives'):
  e.set('font-size','32');e.set('font-weight','normal')
 if label=='Visual Encoder':e.set('y','329')
 if label=='State encoding':e.set('y','510')
 if label=='Directional primitives':e.set('y','671')
 if label=='Time':e.set('y','423')
 if label=='embedding':e.set('y','447')
 if label=='Directional encoding':e.text='Fixed encoding';e.set('font-size','27')
 if label=='Quintic reconstruction & cost evaluation':
  e.text='Quintic reconstruction';e.set('y','644');e.set('font-size','29.5')
 if label=='Trajectory-cost feedback':
  e.text='& cost evaluation';e.set('y','676');e.set('font-size','28.5')
 if label=='Terminal-cost candidates':e.set('font-size','27.5')
# A two-line total objective avoids shrinking a long equation.
replacements={
 'total-loss':[math_element(1527,155,r'\mathcal{L}_{\mathrm{total}}=\lambda_{\mathrm{MF}}\mathcal{L}_{\mathrm{MF}}',252,'total-loss-line1'),math_element(1527,192,r'+\lambda_{\mathrm{traj}}\mathcal{L}_{\mathrm{harm}}+\lambda_{\mathrm{score}}\mathcal{L}_{\mathrm{score}}',330,'total-loss-line2')],
 'joint-condition':[math_element(760,415,r'c_j=(\mathbf{h}_j,\mathbf{d}_j)',120,'joint-condition')],
 'label-mf':[math_element(1378,253,r'\mathcal{L}_{\mathrm{MF}}\ (\mathrm{b})',82,'label-mf')],
 'label-harm':[math_element(1525,253,r'\mathcal{L}_{\mathrm{harm}}\ (\mathrm{c})',82,'label-harm')],
 'label-score':[math_element(1676,253,r'\mathcal{L}_{\mathrm{score}}\ (\mathrm{d})',82,'label-score')]
}
for parent in list(a.iter()):
 for child in list(parent):
  key=child.attrib.get('id')
  if key in replacements:
   i=list(parent).index(child);parent.remove(child)
   for j,rep in enumerate(replacements[key]):parent.insert(i+j,rep)
# Reserve one aligned return lane inside the main training diagram.
host=next(c for c in a if c.tag==S+'g')
body=ET.Element(S+'g',{'id':'training-computation','transform':'translate(0,36)'})
headings={'(a) Training','Observation Conditioning','One-Step Terminal Generation','Joint Training Objectives'}
for child in list(host):
 if child.attrib.get('id')=='training-panel' or (child.tag==S+'text' and child.text in headings):continue
 pp=list(child.iter(S+'path')) if child.tag==S+'g' else []
 if len(pp)==1 and pp[0].attrib.get('d') in ('M677 82 V682','M1277 82 V682'):
  xx=677 if '677' in pp[0].attrib['d'] else 1277
  pp[0].set('d',f'M{xx} 176 V718');continue
 host.remove(child);body.append(child)
host.append(body)
for d,name in (('M933 321 H960 V154 H737','shared-to-encoder-return'),
               ('M1527 174 V154 H1337','objective-to-network-return')):
 ET.SubElement(host,S+'path',{'id':name,'d':d,'fill':'none','stroke':'#89A775','stroke-width':'1.9','stroke-linejoin':'round'})
for cx,name,latex,width in ((677,'encoder',r'\nabla_{\eta}\mathcal{L}_{\mathrm{total}}',128),
                          (1277,'generator',r'\nabla_{\theta,\psi}\mathcal{L}_{\mathrm{total}}',145)):
 ET.SubElement(host,S+'path',{'id':'stage-return-'+name,'d':f'M{cx+60} 154 H{cx-60}',
   'fill':'none','stroke':'#57815E','stroke-width':'4.2','marker-end':'url(#gradient-arrow)'})
 host.append(math_element(cx,130,latex,width,'stage-return-label-'+name,'#426C49'))
ids={e.attrib['id']:'a-'+e.attrib['id'] for e in a.iter() if 'id' in e.attrib}
for e in a.iter():
 if 'id' in e.attrib:e.set('id',ids[e.attrib['id']])
 for k,v in list(e.attrib.items()):
  if k.endswith('href') and v.startswith('#'):e.set(k,'#'+ids.get(v[1:],v[1:]))
  elif 'url(#' in v:e.set(k,re.sub(r'url\(#([^)]*)\)',lambda m:'url(#'+ids.get(m.group(1),m.group(1))+')',v))
out.append(ET.tostring(a,encoding='unicode'))
# (e) Aligned execution loop.
rect(1650,20,510,660,'white',FRAME,1.5,20,'execution-panel')
text(1905,54,'(e) Execution',36)
viewport(1720,81,370,208,'120 82 514 289','real-flight-scene')
flow('M1785 291 V303');text(1785,333,'Perception data',29);text(1785,361,'Depth, state & goal',25,MUTED)
flow('M1785 373 V401')
rect(1710,407,154,96,'#E9F2F8','#8EB1CC',1.5,12)
network(1738,427,99,58,'frozen-policy',8)
freeze(1855,407)
formula(1905,385,r'\epsilon,\ t=1',78,'deployment-noise-time')
flow('M1905 402 V455 H1870')
text(1787,532,'Frozen policy',29)
flow('M1785 545 V610 H1882')
viewport(1977,315,104,72,'509 757 126 87','px4-controller')
flow('M2030 313 V291');text(2030,431,'PX4 Controller',29)
text(2024,471,'Quintic trajectory',26,MUTED)
motion(1915,503,188,ORANGE)
formula(2024,541,r'\mathcal{T}^{\star}=\Gamma_{o,j^{\star}}(\hat{\mathbf{y}}^{\star})',184,'deployment-reconstruction')
flow('M2117 503 H2140 V355 H2087')
for yy,c in zip((585,610,635),COLS):
 if c==ORANGE:rect(1890,yy-11,230,23,'#FAF0E6','none',0,5)
 motion(1897,yy,198,c,True)
flow('M2115 610 H2140 V541 H2124')
formula(2006,660,r'(j^{\star},k^{\star})=\mathrm{argmin}_{j,k}\ \hat J_{j,k}',244,'deployment-selection')
# Matching objective-color panels and aligned two-line titles.
out.append('<g id="objective-details" transform="translate(0,44)">')
panel(20,656,760,464,'(b) One-Step Conditional','Terminal Distribution Learning','#F7FAFD','#9BBAD2')
panel(800,656,830,464,'(c) Budget-Aware Harmonic','Candidate-Set Optimization','#FDF9F5','#D6B79B')
panel(1650,656,510,464,'(d) Decision-Aligned','Candidate Cost Learning','#F7FBF8','#9EBEAA')
# (b) Conditional MeanFlow supervision.
for i in range(7):
 for j in range(4):
  xx=65+i*15+(j%2)*5;yy=793+j*12+3*math.sin(i*1.6)
  if not (i in (0,6) and j in (0,3)):circle(xx,yy,3.6,BLUE)
text(110,859,'Quality-aware',27);text(110,891,'references',27)
formula(110,921,r'\mathbf{y}_{\mathrm{ref}}',41,'reference-terminals')
gauss(47,991,133,45);text(112,1024,'Gaussian noise',26)
formula(112,1058,r'\epsilon\sim\mathcal{N}(\mathbf{0},I_9)',132,'mf-noise')
path('M178 814 H193 V925');path('M180 991 H193 V925');flow('M193 925 H204')
rect(210,893,222,64,'#EDF3F8','#B9CDDD',1.2,8)
formula(321,925,r'\mathbf{z}_t=(1-t)\mathbf{y}_{\mathrm{ref}}+t\epsilon',204,'interpolation')
text(321,839,'Random t',28);flow('M321 851 V885');flow('M435 925 H453')
rect(459,869,124,112,'#E9F2F8','#8EB1CC',1.4,12)
network(480,890,81,62,'mf-shared-generator',8)
text(521,972,'Shared',24,MUTED)
formula(521,819,r'(t,c_j)',79,'mf-condition');flow('M521 838 V863')
formula(651,900,r'\mathbf{g}_{\theta}(\mathbf{z}_t,t\mid c_j)',110,'mf-prediction')
flow('M585 925 H672');formula(717,925,r'\mathcal{L}_{\mathrm{MF}}',65,'mf-loss')
path('M521 984 V1020',MUTED,1.9,arrow=True,dash='5 4')
rect(422,1026,177,67,'#EDF3F8','#B9CDDD',1.2,8)
text(510,1054,'JVP regression',25);text(510,1082,'target',25)
formula(285,1060,r'(\mathbf{y}_{\mathrm{ref}},\epsilon,t)',144,'jvp-inputs');flow('M367 1060 H416')
flow('M602 1060 H632');sg(653,1060);flow('M674 1060 H715 V952')
# (c) Schematic ESDF, terminal reconstruction and within-primitive sorting.
def esdf():
 anchors=((.25,.30),(.68,.25),(.57,.76))
 low=(44,86,119);high=(221,237,231)
 def xy(u,v):return (829+97*u+97*v,850-64*u+56*v)
 for i in range(14):
  for j in range(12):
   u=(i+.5)/14;v=(j+.5)/12;dist=min(math.hypot(u-a,v-b) for a,b in anchors)
   z=min(1,max(0,dist/.47));rgb=tuple(round(a+(b-a)*z) for a,b in zip(low,high));c='#%02x%02x%02x'%rgb
   poly((xy(i/14,j/12),xy((i+1)/14,j/12),xy((i+1)/14,(j+1)/12),xy(i/14,(j+1)/12)),c,'#E4ECEE',.35)
 for u,v in anchors:
  x,y=xy(u,v);poly(((x-6,y),(x+5,y-5),(x+5,y-33),(x-6,y-28)),'#B5C2C8','#8498A2',.7)
  poly(((x+5,y-5),(x+12,y-1),(x+12,y-29),(x+5,y-33)),'#93A5AF','#8498A2',.7)
  poly(((x-6,y-28),(x+5,y-33),(x+12,y-29),(x+1,y-24)),'#D8E1E4','#8498A2',.7)
esdf();text(924,933,'Training ESDF',27)
flow('M1027 850 H1095 V942 H1123')
for yy,c in zip((959,981,1003),COLS):circle(855,yy,6.7,c)
text(855,1040,'Generated',24);text(855,1068,'terminals',24)
formula(855,1093,r'\hat{\mathbf{y}}_{j,k}',42,'generated-terminals')
flow('M878 989 H922')
poly(((931,1037),(971,993),(1092,989),(1053,1033)),'#E4E9EC','none')
for d,c in zip(('M943 1027 C980 1024 1014 975 1081 970','M943 1027 C980 1028 1024 991 1084 995','M943 1027 C982 1018 1034 1008 1079 1022'),COLS):path(d,c,2.3)
circle(943,1027,4,MUTED)
for x,y,c in ((1081,970,BLUE),(1084,995,ORANGE),(1079,1022,TEAL)):circle(x,y,4,c)
text(1008,1064,'Reconstruct',25);text(1008,1093,'candidates',25)
flow('M1090 1012 H1108 V916 H1117')
text(1198,827,'Planning costs',28)
rect(1117,847,162,181,'#FFFCF8','#DFC4AB',1.3,11)
for yy,title in ((862,'Smoothness'),(922,'Safety'),(981,'Goal')):
 rect(1128,yy,140,41,'white','#DFC4AB',1,5);text(1198,yy+29,title,26)
flow('M1281 941 H1312')
rect(1315,791,281,258,'#FFFCF8','#DFC4AB',1.3,11)
text(1455,824,'Sort within primitive',26)
for i in range(5):
 hh=24+i*14;rect(1369+i*34,912-hh,26,hh,('#9BBAD0','#7BA2C0','#5F8FAF','#497C9F',BLUE)[i],'none',0,0)
formula(1455,940,r'J_{j,(1)}\leq\cdots\leq J_{j,(K)}',183,'sorted-costs')
flow('M1455 955 V966')
formula(1455,1005,r'\widehat{\mathcal{B}}_K^j=\frac{1}{H_K}\sum_{i=1}^{K}\frac{J_{j,(i)}}{i}',190,'harmonic-estimator')
flow('M1455 1051 V1090 H1484')
text(1440,1099,'Mean over primitives',25,MUTED,'end')
formula(1540,1093,r'\mathcal{L}_{\mathrm{harm}}',84,'harmonic-loss')
# (d) Prediction supervision across the same observation's whole pool.
text(1905,777,'All P × K candidates',26,MUTED)
bars(1702,816);text(1754,884,'Predicted costs',27)
formula(1754,920,r'(\hat J_{j,k},\hat J_{j,k}^{\mathrm{safe}})',120,'predicted-costs')
bars(1702,1002);text(1754,1067,'True costs',27)
formula(1754,1099,r'(J_{j,k},J_{j,k}^{\mathrm{safe}})',118,'true-costs')
flow('M1794 838 H1838 V926 H1859')
flow('M1794 1024 H1802');sg(1824,1024);flow('M1844 1024 H1852 V970 H1859')
rect(1865,886,202,119,'white','#A7C3B2',1.4,11)
text(1966,932,'Cost regression',28);text(1966,972,'+ ranking',28)
flow('M2069 946 H2121 V1086 H2081')
formula(2020,1087,r'\mathcal{L}_{\mathrm{score}}',80,'score-loss')
out.append('</g></g></svg>')
svg='\n'.join(out);root=ET.fromstring(svg)

def apply_editorial_palette(root):
 """Color-only pass: preserve all existing geometry, labels and connections."""
 palette={
  '#253746':'#263744', '#637582':'#60717E', '#376D94':'#376F96',
  '#317B57':'#57815E', '#669C9D':'#578E7F', '#BE8253':'#BE8257',
  '#8495A3':'#93A1AD', '#C3CCD4':'#C6D2DB',
  '#F7FAFD':'#EEF4FA', '#9BBAD2':'#94B5D0',
  '#FDF9F5':'#FCF1E7', '#D6B79B':'#D2A885',
  '#F7FBF8':'#EDF5F0', '#9EBEAA':'#91B7A5',
  '#EAF2F9':'#DCEAF5', '#90B4CF':'#8DAEC8',
  '#FAEEE4':'#F3DFC9', '#D5AF8D':'#C79870',
  '#E9F2EC':'#DDEDE3', '#8FB39C':'#8EAE9C',
  '#C8DFEE':'#CEDFED', '#7CAACB':'#8DACC4',
  '#EDF3F8':'#E1ECF5', '#B9CDDD':'#A7BFD1',
  '#FFFCF8':'#FFFAF5', '#DFC4AB':'#D6B79B',
  '#7DA4BF':'#7FA4BE', '#D9A77F':'#D3A47E', '#85ABA5':'#86AD9C',
  '#A7C3B2':'#9DBFAC', '#FAF0E6':'#F3DFC7',
 }
 for e in root.iter():
  for k,v in list(e.attrib.items()):
   if k in ('fill','stroke','style'):
    e.set(k,re.sub(r'#[0-9a-fA-F]{6}',lambda m:palette.get(m.group().upper(),m.group()),v))
 def byid(name):
  return next(e for e in root.iter() if e.attrib.get('id')==name)
 def color_box(name,fill,stroke):
  e=byid(name);e.set('fill',fill);e.set('stroke',stroke)
 def network_color(name,color,edge='#B7ABC9'):
  for e in byid(name).iter():
   if e.tag==S+'circle':e.set('fill',color)
   elif e.tag==S+'path' and e.attrib.get('fill')=='none':e.set('stroke',edge)
 # Deeper blue, apricot and sage fills follow the user's preferred reference.
 color_box('a-shared-network','#DFEAF4','#97B5CC')
 color_box('a-output-heads','#F4F8FB','#A5BACA')
 color_box('a-output-head-label','#DFE8F0','none')
 color_box('a-time-input','#E7EFF6','#AFBFCE')
 color_box('a-meanflow-interval','#E9F1F7','#AFBFCE')
 color_box('execution-panel','#F9FBFC','#93A1AD')
 for name in ('a-shared-backbone','a-head-terminal','mf-shared-generator','frozen-policy'):
  network_color(name,'#376F96','#9EB6C8')
 for name in ('a-head-total','a-head-safe'):
  network_color(name,'#578E7F','#A4BFB3')
 # Shared network containers in the detail and execution views.
 for e in root.iter(S+'rect'):
  if e.attrib.get('fill')=='#E9F2F8':e.set('fill','#DFEAF4');e.set('stroke','#97B5CC')
 # Cost sorting uses the same terracotta family as the harmonic objective.
 ramp={'#9BBAD0':'#E6C7A6','#7BA2C0':'#D7B08A','#5F8FAF':'#C69B72','#497C9F':'#B5855B','#376F96':'#9F6E47'}
 for e in root.iter(S+'rect'):
  if e.attrib.get('x') in ('1369','1403','1437','1471','1505'):
   e.set('fill',ramp.get(e.attrib.get('fill'),e.attrib.get('fill')))
 # Section headings echo their semantic region while body text stays neutral.
 for e in root.iter(S+'text'):
  s=e.text or ''
  if s in ('Observation Conditioning','One-Step Terminal Generation','Joint Training Objectives','(e) Execution') or s.startswith(('(b)','(c)','(d)')) or s in ('Terminal Distribution Learning','Candidate-Set Optimization','Candidate Cost Learning'):
   e.set('fill','#28333D')
geometry_keys=('x','y','x1','y1','x2','y2','width','height','rx','ry','cx','cy','r','d','points','viewBox','transform','font-size')
protected={e.attrib['id']:({k:e.attrib[k] for k in geometry_keys if k in e.attrib},e.text) for e in root.iter() if 'id' in e.attrib}
apply_editorial_palette(root)
for e in root.iter():
 if e.attrib.get('id') in protected:
  assert ({k:e.attrib[k] for k in geometry_keys if k in e.attrib},e.text)==protected[e.attrib['id']],e.attrib['id']
svg=ET.tostring(root,encoding='unicode')
ids=[e.attrib['id'] for e in root.iter() if 'id' in e.attrib];assert len(ids)==len(set(ids))
(ROOT/'framework.svg').write_text(svg,encoding='utf-8')
subprocess.run(['/usr/bin/python3','-c','''
import gi,cairo,sys
gi.require_version('Rsvg','2.0')
from gi.repository import Rsvg
handle=Rsvg.Handle.new_from_file(sys.argv[1])
def draw(s,w,h):
 c=cairo.Context(s);v=Rsvg.Rectangle();v.x=0;v.y=0;v.width=w;v.height=h;handle.render_document(c,v)
w=round(180/25.4*600);h=round(w*1184/2180)
s=cairo.ImageSurface(cairo.FORMAT_ARGB32,w,h);draw(s,w,h);s.write_to_png(sys.argv[2])
pw=180/25.4*72;ph=pw*1184/2180
s=cairo.PDFSurface(sys.argv[3],pw,ph);s.set_metadata(cairo.PDF_METADATA_TITLE,'AeroMeanFlow — Framework overview');draw(s,pw,ph);s.finish()
''',str(ROOT/'framework.svg'),str(ROOT/'framework.png'),str(ROOT/'framework.pdf')],check=True)
subprocess.run(['pdftoppm','-scale-to-x','2180','-scale-to-y','-1','-singlefile','-png',str(ROOT/'framework.pdf'),str(ROOT/'build'/'pdf-preview')],check=True)
print(ROOT/'framework.svg');print(ROOT/'framework.pdf');print(ROOT/'framework.png')
