#!/usr/bin/env python3
"""Semantic SVG reconstruction of real_env_mocap_floor.png.

The reference is a raster illustration, so hidden geometry is reconstructed.
All exported visual elements are SVG paths, polygons, ellipses and gradients.
Both layers retain the 1492 x 1054 reference canvas for direct overlay.
"""
from pathlib import Path
from html import escape
import math
import numpy as np
import cv2
import gi
gi.require_version('Rsvg', '2.0')
from gi.repository import Rsvg
import cairo

ROOT = Path(__file__).resolve().parents[4]
BUILD = Path(__file__).resolve().parents[1] / 'build'
W, H = 1492, 1054
INK = 'http://www.inkscape.org/namespaces/inkscape'


def points(v):
    return ' '.join(f'{x:.3f},{y:.3f}' for x, y in v)


def polygon(v, fill, **attrs):
    at = ' '.join(f'{k.replace("_", "-")}="{v}"' for k, v in attrs.items())
    return f'<polygon points="{points(v)}" fill="{fill}" {at}/>'


def svg_doc(title, desc, defs, body):
    return (f'<?xml version="1.0" encoding="UTF-8"?>\n'
            f'<svg xmlns="http://www.w3.org/2000/svg" xmlns:inkscape="{INK}" '
            f'width="{W}" height="{H}" viewBox="0 0 {W} {H}">\n'
            f'<title>{escape(title)}</title><desc>{escape(desc)}</desc>\n'
            f'<defs>{defs}</defs>\n{body}\n</svg>\n')


def homography(corners):
    return cv2.getPerspectiveTransform(
        np.float32([[0, 0], [9, 0], [9, 6], [0, 6]]),
        np.float32(corners))


FLOOR_H = homography([(136, 578), (996, 281), (1407, 541), (464, 969)])
FOOT_H = homography([(151, 578), (995, 285), (1380, 535), (469, 925)])
TOP_H = homography([(124, 330), (1000, 81), (1409, 283), (455, 642)])


def xy(h, x, y):
    p = h @ np.array([x, y, 1.])
    return p[:2] / p[2]


def project(p):
    x, y, z = p
    b, t = xy(FOOT_H, x, y), xy(TOP_H, x, y)
    return b + (t - b) * (z / 3.2)


def floor_svg():
    # Five checkerboard rows, including the taller middle row in the reference.
    rows = [0, 1.02, 2.18, 3.91, 5.08, 6]
    defs = '''
<linearGradient id="tile-dark" gradientUnits="userSpaceOnUse" x1="450" y1="1000" x2="1100" y2="260">
<stop offset="0" stop-color="#454c56"/><stop offset=".56" stop-color="#4e555e"/><stop offset="1" stop-color="#4a515a"/>
</linearGradient>
<linearGradient id="tile-light" gradientUnits="userSpaceOnUse" x1="300" y1="950" x2="1050" y2="260">
<stop offset="0" stop-color="#b3b9c6"/><stop offset=".5" stop-color="#b9beca"/><stop offset="1" stop-color="#afb6c3"/>
</linearGradient>'''
    tiles = []
    for j in range(5):
        tiles.append(f'<g id="floor-row-{j+1}" inkscape:label="Tile row {j+1}">')
        for i in range(9):
            verts = [xy(FLOOR_H, i, rows[j]), xy(FLOOR_H, i+1, rows[j]),
                     xy(FLOOR_H, i+1, rows[j+1]), xy(FLOOR_H, i, rows[j+1])]
            fill = 'url(#tile-dark)' if (i+j) % 2 == 0 else 'url(#tile-light)'
            tiles.append(polygon(verts, fill, id=f'tile-{j+1}-{i+1}',
                                 stroke=fill, stroke_width='.32', stroke_linejoin='round'))
        tiles.append('</g>')
    return svg_doc('独立棋盘地板 / Checkerboard floor',
                   'Vector reconstruction of the supplied reference. 45 editable tiles; '
                   'transparent background; original perspective and common canvas.', defs,
                   '<g id="checkerboard-floor" inkscape:groupmode="layer" '
                   'inkscape:label="Checkerboard floor">' + ''.join(tiles) + '</g>')


class Rig:
    def __init__(self):
        self.defs = []
        self.items = []
        self.n = 0

    def add(self, depth, body):
        self.items.append((depth, len(self.items), body))

    @staticmethod
    def depth(p):
        return -p[0] * .72 + p[1] * 1.15 - p[2] * .1

    def tube(self, a, b, radius=.016, name='brace', tone=0):
        a, b = np.array(a, float), np.array(b, float)
        pa, pb = project(a), project(b)
        delta = pb - pa
        length = np.linalg.norm(delta)
        if length < .1:
            return
        perp = np.array([-delta[1], delta[0]]) / length
        mid = (a + b) / 2
        # Local perspective scale is taken from the vertical direction.
        scale = np.linalg.norm(project(mid + [0, 0, .1]) - project(mid)) / .1
        width = max(.9, radius * 2 * scale)
        if tone == 1:
            colors = ['#7f8889', '#b9c0be', '#e5e9e5', '#8c9696']
        else:
            colors = ['#7b8383', '#d0d6d2', '#f8f9f3', '#929c99']
        s = (pa+pb)/2 - perp * width/2
        e = (pa+pb)/2 + perp * width/2
        self.n += 1
        gid = f'metal-{self.n}'
        self.defs.append(f'<linearGradient id="{gid}" gradientUnits="userSpaceOnUse" '
                         f'x1="{s[0]:.3f}" y1="{s[1]:.3f}" x2="{e[0]:.3f}" y2="{e[1]:.3f}">'
                         + ''.join(f'<stop offset="{pos}" stop-color="{col}"/>'
                                   for pos, col in zip(['0', '.3', '.55', '1'], colors))
                         + '</linearGradient>')
        line = (f'<path id="{name}-{self.n}" d="M {pa[0]:.3f},{pa[1]:.3f} '
                f'L {pb[0]:.3f},{pb[1]:.3f}" fill="none" stroke="url(#{gid})" '
                f'stroke-width="{width:.3f}" stroke-linecap="round"/>')
        self.add(self.depth(mid), line)

    def beam(self, start, end, axis, name, bays):
        start, end = np.array(start, float), np.array(end, float)
        width = .21 if axis == 2 else .28
        if axis == 0:
            v, w = np.array([0, width/2, 0]), np.array([0, 0, width/2])
        elif axis == 1:
            v, w = np.array([width/2, 0, 0]), np.array([0, 0, width/2])
        else:
            v, w = np.array([width/2, 0, 0]), np.array([0, width/2, 0])
        offsets = [-v-w, v-w, v+w, -v+w]
        for j, off in enumerate(offsets):
            for k in range(bays):
                a = start + (end-start)*(k/bays) + off
                b = start + (end-start)*((k+1)/bays) + off
                self.tube(a, b, .028, name+'-chord', tone=(j == 2))
        for k in range(bays):
            p, q = start+(end-start)*k/bays, start+(end-start)*(k+1)/bays
            for j in range(4):
                # Alternating lattice diagonal creates triangular structural bays.
                a, b = offsets[j], offsets[(j+1) % 4]
                if k % 2:
                    a, b = b, a
                self.tube(p+a, q+b, .013, name+'-lattice', tone=(j == 1))
            if k % 4 == 0 or axis == 2 and k % 3 == 0:
                for j in range(4):
                    self.tube(p+offsets[j], p+offsets[(j+1) % 4], .013, name+'-ring')
        for j in range(4):
            self.tube(end+offsets[j], end+offsets[(j+1) % 4], .017, name+'-end')

    def baseplate(self, x, y, name):
        plate = [[x-.16,y-.16,0], [x+.16,y-.16,0],
                 [x+.16,y+.16,0], [x-.16,y+.16,0]]
        screen = [project(p) for p in plate]
        lower = [q + [0, 2] for q in screen]
        body = polygon([*screen[2:], *reversed(lower[2:])], '#555e64')
        body += polygon(screen, '#868e91', stroke='#747d80', stroke_width='.6')
        for a, b in [(-.13,-.13),(.13,-.13),(.13,.13),(-.13,.13)]:
            c = project([x+a,y+b,.012])
            body += f'<ellipse cx="{c[0]:.3f}" cy="{c[1]:.3f}" rx="1.8" ry=".9" fill="#c6cdcc"/>'
        self.add(self.depth([x,y,0])-.3, f'<g id="{name}-footplate">{body}</g>')


CAMERA_DEFS = '''
<linearGradient id="camera-shell" x1="0" y1="0" x2="1" y2="1"><stop stop-color="#515653"/><stop offset=".45" stop-color="#2b302e"/><stop offset="1" stop-color="#171d1b"/></linearGradient>
<linearGradient id="lens-barrel"><stop stop-color="#0e1413"/><stop offset=".35" stop-color="#353b37"/><stop offset=".63" stop-color="#242b27"/><stop offset="1" stop-color="#0d1311"/></linearGradient>
<radialGradient id="lens-glass" cx=".36" cy=".33" r=".75"><stop stop-color="#466482"/><stop offset=".35" stop-color="#18314a"/><stop offset=".7" stop-color="#112235"/><stop offset="1" stop-color="#070d11"/></radialGradient>
<linearGradient id="mount-metal"><stop stop-color="#737b7b"/><stop offset=".4" stop-color="#d5dad6"/><stop offset=".7" stop-color="#e8e9e2"/><stop offset="1" stop-color="#8b9490"/></linearGradient>
<g id="camera-facing-viewer">
 <path d="M -3,-4 L -3,9 Q -3,13 1,14 L 4,14" fill="none" stroke="url(#mount-metal)" stroke-width="5" stroke-linecap="round"/>
 <ellipse cx="0" cy="0" rx="4.4" ry="5.4" fill="#535c58" transform="rotate(-17)"/>
 <ellipse cx="-1" cy="-1.3" rx="2" ry="2.6" fill="#909993"/>
 <path d="M -9,12 L 3,9 L 12,21 L 2,27 L -11,21 Z" fill="url(#camera-shell)" stroke="#18201c" stroke-width=".7"/>
 <path d="M -9,12 L 3,9 L 10,13 L -2,17 Z" fill="#58605a"/>
 <path d="M -11,21 L -5,30 L 5,29 L 2,23 Z" fill="#161d19"/>
 <path d="M 0,23 C -5,29 2,36 9,39 L 19,33 L 12,21 Z" fill="url(#lens-barrel)" stroke="#141c18" stroke-width=".7"/>
 <path d="M 3,24 Q 1,31 10,37 M 6,23 Q 3,29 14,36" fill="none" stroke="#596057" stroke-width=".8"/>
 <ellipse cx="14" cy="33" rx="8" ry="6.5" transform="rotate(-38 14 33)" fill="#111713" stroke="#3f4943" stroke-width="1.2"/>
 <ellipse cx="14" cy="33" rx="5.7" ry="4.7" transform="rotate(-38 14 33)" fill="url(#lens-glass)"/>
 <path d="M 10,30 Q 13,27 16,29" fill="none" stroke="#6686a3" stroke-width=".7" opacity=".65"/>
 <circle cx="-6" cy="17" r="1.1" fill="#838c80"/>
</g>
<g id="camera-facing-inward">
 <path d="M -2,-5 L -2,7 Q -2,11 2,14" fill="none" stroke="url(#mount-metal)" stroke-width="5.5" stroke-linecap="round"/>
 <ellipse cx="0" cy="0" rx="4" ry="5" fill="#46504a" transform="rotate(-15)"/>
 <ellipse cx="-1" cy="-1.3" rx="1.8" ry="2.7" fill="#8b958a"/>
 <path d="M -4,9 L 5,8 L 9,18 L 2,22 L -5,17 Z" fill="#6b746c"/>
 <path d="M -9,17 L 7,12 Q 14,13 15,18 L 17,34 L 4,39 L -9,34 Z" fill="url(#camera-shell)" stroke="#202821" stroke-width=".8"/>
 <path d="M -10,18 L -20,21 C -27,23 -27,34 -20,38 L -8,37 L -3,32 L -3,23 Z" fill="url(#lens-barrel)" stroke="#1f2720" stroke-width=".8"/>
 <ellipse cx="-21" cy="29.5" rx="5.2" ry="8.4" transform="rotate(-15 -21 29.5)" fill="#242d25" stroke="#6b7465" stroke-width="1"/>
 <path d="M -17,21 Q -22,28 -17,37 M -13,20 Q -18,28 -13,37 M -9,19 Q -14,27 -9,36" stroke="#5b6558" stroke-width="1.1" fill="none"/>
 <path d="M 3,20 L 12,17 L 15,33 L 6,36 Z" fill="#233b47" stroke="#697f83" stroke-width=".8"/>
 <path d="M 5,22 L 10,20 L 12,29 L 7,31 Z" fill="#306b8d"/>
 <path d="M 7,23 L 10,22 L 11,27 L 8,28 Z" fill="#123b55"/>
 <circle cx="7.8" cy="24.7" r=".8" fill="#6992aa"/>
 <path d="M -8,17 L 7,12 L 13,15 L -2,20 Z" fill="#596153"/>
 <path d="M -1,13 L 0,21" stroke="#9aa18e" stroke-width="2.6"/>
</g>
'''


def rig_svg():
    rig = Rig()
    for x, y, label in [(0,0,'left'),(9,0,'back'),(9,6,'right'),(0,6,'front')]:
        rig.baseplate(x, y, label)
        rig.beam([x,y,.045], [x,y,3.2], 2, f'{label}-post', 12)
    rig.beam([0,0,3.2], [9,0,3.2], 0, 'back-long-truss', 36)
    rig.beam([9,0,3.2], [9,6,3.2], 1, 'back-short-truss', 24)
    rig.beam([0,0,3.2], [0,6,3.2], 1, 'front-short-truss', 24)
    rig.beam([0,6,3.2], [9,6,3.2], 0, 'front-long-truss', 36)
    # Original camera positions, including cameras close to the corners.
    cameras = [
        (394,270,0,1.0,'camera-facing-viewer',1),
        (647,198,0,.95,'camera-facing-viewer',1),
        (851,140,0,.91,'camera-facing-viewer',1),
        (1000,105,22,.87,'camera-facing-viewer',1),
        (1145,171,48,.94,'camera-facing-viewer',1),
        (1391,307,18,1.0,'camera-facing-inward',9),
        (1226,375,-2,1.0,'camera-facing-inward',9),
        (959,474,-5,1.1,'camera-facing-inward',9),
        (734,550,-5,1.08,'camera-facing-inward',9),
        (288,499,-24,1.03,'camera-facing-viewer',3),
        (142,367,-28,1.03,'camera-facing-viewer',1),
    ]
    # Cameras on the near short side sit behind that truss in the reference.
    for n, (x,y,angle,scale,kind,depth) in enumerate(cameras, 1):
        rig.add(depth, f'<g id="mocap-camera-{n:02d}" inkscape:label="Motion capture camera {n}" '
                f'transform="translate({x} {y}) rotate({angle}) scale({scale})">'
                f'<use href="#{kind}" xmlns:xlink="http://www.w3.org/1999/xlink" xlink:href="#{kind}"/></g>')
    body = ''.join(e[2] for e in sorted(rig.items))
    return svg_doc('独立动捕架与相机 / Motion capture rig',
                   'Editable vector reconstruction of the reference: four lattice columns, '
                   'four overhead box trusses and eleven mounted cameras. Transparent background; '
                   'no floor or raster images. Geometry approximates the raster reference.',
                   CAMERA_DEFS + ''.join(rig.defs),
                   '<g id="mocap-rig" inkscape:groupmode="layer" inkscape:label="Motion capture rig">'
                   + body + '</g>')


def render(svg_path, png_path, white=True):
    surface = cairo.ImageSurface(cairo.FORMAT_ARGB32, W, H)
    ctx = cairo.Context(surface)
    if white:
        ctx.set_source_rgb(1,1,1)
        ctx.paint()
    handle = Rsvg.Handle.new_from_file(str(svg_path))
    viewport = Rsvg.Rectangle()
    viewport.x, viewport.y, viewport.width, viewport.height = 0, 0, W, H
    handle.render_document(ctx, viewport)
    surface.write_to_png(str(png_path))


def main():
    BUILD.mkdir(parents=True, exist_ok=True)
    for name, data in [('real_env_floor.svg', floor_svg()), ('real_env_mocap_rig.svg', rig_svg())]:
        out = ROOT / name
        out.write_text(data, encoding='utf-8')
        render(out, BUILD / (out.stem + '.png'))
        print(out.name, len(data.encode('utf-8')), 'bytes')


if __name__ == '__main__':
    main()
