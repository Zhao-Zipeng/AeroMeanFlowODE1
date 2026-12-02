"""Preserve the author's latest raster layout; correct only the MeanFlow inset.

The SVG contains the supplied raster plus native vector correction geometry.
It is intentionally not described as an all-vector reconstruction.
"""
from pathlib import Path
import base64
import hashlib
import html
import json
import re
import shutil
import subprocess

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'assets' / 'author-latest-framework.png'
if not SOURCE.exists():
    shutil.copyfile('/tmp/codex-clipboard-JY9xMa.png', SOURCE)
encoded = base64.b64encode(SOURCE.read_bytes()).decode('ascii')
svg = f'''<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" width="1952" height="992" viewBox="0 0 1952 992">
<title>AeroMeanFlow framework: corrected MeanFlow displacement</title>
<desc>Author-supplied raster layout, with a vector correction to the MeanFlow inset. The displacement arrow runs from the reference endpoint at zero to the interior point at t, consistent with t u(z_t,0,t|c_j). Other layout elements retain the supplied source pixels.</desc>
<image id="author-layout" x="0" y="0" width="1952" height="992" xlink:href="data:image/png;base64,{encoded}"/>
<g id="meanflow-displacement-correction">
  <rect id="local-background" x="627" y="422" width="159" height="62" fill="#d7e9f6"/>
  <path id="flow-curve" d="M638.5 477.5 C650 453 665 430 685 427 C700 424.7 712 432 722.5 440.5 C738 452 738 465 776.5 479.5" fill="none" stroke="#153b4a" stroke-width="1.85" stroke-linecap="round"/>
  <path id="full-interval" d="M638.5 477.5 L765.6 479.35" fill="none" stroke="#74acd2" stroke-width="2"/>
  <path id="full-interval-tip" d="M773 479.5 L764 475.3 L764 483 Z" fill="#74acd2"/>
  <circle id="interior-t" cx="722.5" cy="440.5" r="4.7" fill="#000000"/>
  <path id="zero-to-t-displacement" d="M638.5 477.5 L715.1 443.8" fill="none" stroke="#156082" stroke-width="2.2" stroke-linecap="round"/>
  <path id="zero-to-t-tip" d="M722.5 440.5 L713.3 440.2 L716.6 447.7 Z" fill="#156082"/>
  <circle id="reference-zero" cx="638.5" cy="477.5" r="4.6" fill="#c00000"/>
  <circle id="noise-one" cx="776.5" cy="479.5" r="4.6" fill="#c00000"/>
  <text id="interior-time-label" x="733.5" y="444" font-family="Times New Roman, Liberation Serif, serif" font-size="23" font-style="italic" fill="#000000">t</text>
</g>
</svg>'''
(ROOT / 'framework.svg').write_text(svg, encoding='utf-8')

# Render the exact author canvas at its supplied resolution; PDF is 180 mm wide.
subprocess.run(['/usr/bin/python3', '-c', '''
import gi, cairo, sys
gi.require_version('Rsvg', '2.0')
from gi.repository import Rsvg
handle = Rsvg.Handle.new_from_file(sys.argv[1])
def draw(surface, w, h):
    ctx = cairo.Context(surface)
    rect = Rsvg.Rectangle(); rect.x=0; rect.y=0; rect.width=w; rect.height=h
    handle.render_document(ctx, rect)
surface = cairo.ImageSurface(cairo.FORMAT_ARGB32, 1952, 992)
draw(surface, 1952, 992); surface.write_to_png(sys.argv[2])
w = 180/25.4*72; h = w*992/1952
surface = cairo.PDFSurface(sys.argv[3], w, h)
surface.set_metadata(cairo.PDF_METADATA_TITLE, 'AeroMeanFlow framework — local correction')
draw(surface, w, h); surface.finish()
''', str(ROOT/'framework.svg'), str(ROOT/'framework.png'), str(ROOT/'framework.pdf')], check=True)
subprocess.run(['pdftoppm','-scale-to-x','1952','-scale-to-y','-1','-singlefile','-png',str(ROOT/'framework.pdf'),str(ROOT/'build'/'pdf-preview')], check=True)

old = r'The parallel-line symbol denotes concatenation, MoE denotes mixture-of-experts fusion, $\Pi$ clips terminal components to $[-1,1]$, and $\mathrm{sg}$ denotes stop-gradient.'
new = r'The circled plus symbol $\oplus$ denotes feature concatenation, and $\mathrm{sg}$ denotes stop-gradient. The MeanFlow inset illustrates the displacement over $[0,t]$.'
caption_path = ROOT/'source'/'caption.tex'
caption = caption_path.read_text(encoding='utf-8').strip()
assert old in caption or new in caption
caption = caption.replace(old, new)
caption_path.write_text(caption+'\n', encoding='utf-8')
overview_path = ROOT/'source'/'overview.tex'
overview = overview_path.read_text(encoding='utf-8').replace(old,new)
overview_path.write_text(overview, encoding='utf-8')

parts = re.split(r'\$(.*?)\$', caption)
rich = ''.join('<latex>'+html.escape(t)+'</latex>' if i%2 else html.escape(t) for i,t in enumerate(parts))
(ROOT/'build'/'framework-caption-insertion.xml').write_text('<p><b>Figure. </b>'+rich+'</p>', encoding='utf-8')
(ROOT/'build'/'overview-insertion.xml').write_text('<pre caption="Overview and figure caption" lang="latex" wrap="true"><code>'+html.escape(overview).replace('\n','<br/>')+'</code></pre>', encoding='utf-8')
note = '保留作者最新版的布局和配色。MeanFlow 插图中的位移箭头已改为从 0 指向 t，与 t u(z_t,0,t | c_j) 一致；图注中明确圆圈加号表示特征拼接。此次 SVG/PDF 保留原图作为底图，仅局部修正为矢量元素。'
(ROOT/'build'/'framework-style-note.xml').write_text('<p>'+html.escape(note)+'</p>',encoding='utf-8')
(ROOT/'build'/'framework-image-insertion.xml').write_text('<img path="@./ccfa-workfiles/figures/aeromeanflow-framework/framework.png" name="aeromeanflow_framework.png"/>',encoding='utf-8')

spec_path=ROOT/'spec.json'
spec=json.loads(spec_path.read_text(encoding='utf-8'))
spec.update({
 'source_revision':657,
 'authoring_route':'Exact author-supplied raster base with a local SVG correction; source/patch_latest_framework.py',
 'layout':'Author-provided 1952 x 992 canvas; only the MeanFlow inset geometry is corrected.',
 'editability':'Embedded author-supplied raster plus native vector corrected inset. This is not an all-vector reconstruction.',
 'font':'Original raster lettering preserved; local t label uses Liberation Serif/Times-compatible italic.',
 'png_dimensions':[1952,992],
 'png_dpi':None,
 'effective_source_ppi_at_180mm':round(1952/(180/25.4),1),
 'caption':caption,
 'source_image':'assets/author-latest-framework.png',
 'scientific_checks':['MeanFlow displacement is 0 to t, matching t u(z_t,0,t|c_j).','Caption explicitly defines circled plus as feature concatenation.','Remaining author-provided diagram unchanged.'],
 'local_revision':{'changes':['Remove interior b point and label; direct displacement arrow from reference zero to interior t.','Replace stale parallel-line/MoE/Pi caption definitions with circled-plus concatenation and inset interval definitions.'],'previous_native_authoring_source':'source/build_framework.py'},
 'visual_qa':{'paper_width_mm':180,'no_full_page_raster':False,'source_illustrations_preserved':True,'final_render_inspected':False},
 'remote_update_status':'Pending latest-layout image and caption replacement.',
 'remote_verified':False,
 'remote_attachments':{},
 'remote_attachment_wrappers':{},
})
spec.pop('svg_object_counts',None)
spec['hashes']={ext:hashlib.sha256((ROOT/f'framework.{ext}').read_bytes()).hexdigest() for ext in ['svg','pdf','png']}
spec_path.write_text(json.dumps(spec,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
print('Wrote corrected SVG, PNG, PDF and synchronized caption fragments.')
