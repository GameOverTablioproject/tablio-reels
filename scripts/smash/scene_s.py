"""Smash reels scene (Blender 5.3 pip bpy, Cycles CPU). One rig for any falling impactor + breakable target.
python3 scene_s.py reels.json REEL_ID OUTDIR [FRAMES=all] [PCT=50] [SPP=8]   (existing frames are skipped)"""
import bpy, bmesh, math, sys, os, json, random, time
import numpy as np
from mathutils import Vector, Matrix, Euler
from scipy.spatial import Voronoi
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import timeline_s as T

cfgs = json.load(open(sys.argv[1])); C = next(c for c in cfgs if c['id'] == sys.argv[2]); T.configure(C)
OUT = sys.argv[3]; SPEC = sys.argv[4] if len(sys.argv) > 4 else 'all'
PCT = int(sys.argv[5]) if len(sys.argv) > 5 else 50; SPP = int(sys.argv[6]) if len(sys.argv) > 6 else 8
KS = T.render_list() if SPEC == 'all' else [int(x) for x in SPEC.split(',')]
os.makedirs(OUT, exist_ok=True)
KS = [k for k in KS if not os.path.exists(os.path.join(OUT, f'k{k:04d}.png'))]
if not KS: print('nothing to render'); sys.exit()

bpy.ops.wm.read_factory_settings(use_empty=True)
sc = bpy.context.scene; sc.render.fps = T.FPS
R = random.Random(C.get('seed', 1))

# ------------------------------------------------------------------ materials
def P(name, **kw):
    m = bpy.data.materials.new(name); m.use_nodes = True
    nt = m.node_tree; b = nt.nodes['Principled BSDF']
    for k, v in kw.items(): b.inputs[k].default_value = v
    return m, nt, b
def N_(nt, t, **kw):
    n = nt.nodes.new(t)
    for k, v in kw.items():
        if k in n.inputs: n.inputs[k].default_value = v
        else: setattr(n, k, v)
    return n
def L(nt, a, b): nt.links.new(a, b)
def coords(nt):
    return N_(nt, 'ShaderNodeTexCoord').outputs['Object']
def bump(nt, b, height, dist, coat=False):
    bu = N_(nt, 'ShaderNodeBump', Strength=1.0, Distance=dist); L(nt, height, bu.inputs['Height']); L(nt, bu.outputs['Normal'], b.inputs['Normal'])
    if coat: L(nt, bu.outputs['Normal'], b.inputs['Coat Normal'])
    return bu
def noise(nt, scale, detail=2.0, vec=None):
    n = N_(nt, 'ShaderNodeTexNoise', Scale=scale, Detail=detail); L(nt, vec or coords(nt), n.inputs['Vector']); return n
def ramp(nt, fac, c0, c1, p0=0.0, p1=1.0):
    r = N_(nt, 'ShaderNodeValToRGB'); e = r.color_ramp.elements
    e[0].position, e[0].color = p0, c0 + (1,); e[1].position, e[1].color = p1, c1 + (1,)
    L(nt, fac, r.inputs['Fac']); return r

MATS = {}
def mat(kind, col=None):
    key = (kind, tuple(col) if col else None)
    if key in MATS: return MATS[key]
    col = tuple(col) if col else None
    if kind == 'steel':
        m, nt, b = P('steel', **{'Base Color': (0.82, 0.82, 0.84, 1), 'Metallic': 1.0, 'Roughness': 0.16, 'Anisotropic': 0.3})
        bump(nt, b, noise(nt, 1800, 4).outputs['Fac'], 0.000004)
    elif kind == 'chrome':
        m, nt, b = P('chrome', **{'Base Color': (0.9, 0.9, 0.92, 1), 'Metallic': 1.0, 'Roughness': 0.06})
    elif kind == 'paint':
        m, nt, b = P('paint', **{'Base Color': col + (1,), 'Metallic': 0.6, 'Roughness': 0.28, 'Coat Weight': 0.6, 'Coat Roughness': 0.08})
    elif kind == 'wood':
        m, nt, b = P('wood', **{'Roughness': 0.62})
        w = N_(nt, 'ShaderNodeTexWave', wave_type='RINGS', rings_direction='Z', Scale=14.0, Distortion=3.5, Detail=3.0)
        L(nt, coords(nt), w.inputs['Vector'])
        r = ramp(nt, w.outputs['Fac'], tuple(c * 0.55 for c in (col or (0.62, 0.40, 0.20))), col or (0.62, 0.40, 0.20))
        L(nt, r.outputs['Color'], b.inputs['Base Color']); bump(nt, b, w.outputs['Fac'], 0.0003)
    elif kind == 'log':
        m, nt, b = P('log', **{'Roughness': 0.7})
        co = coords(nt)
        w = N_(nt, 'ShaderNodeTexWave', wave_type='RINGS', rings_direction='Z', Scale=55.0, Distortion=2.0, Detail=2.0); L(nt, co, w.inputs['Vector'])
        wood = ramp(nt, w.outputs['Fac'], (0.36, 0.20, 0.09), (0.62, 0.42, 0.22))
        mp = N_(nt, 'ShaderNodeMapping'); mp.inputs['Scale'].default_value = (1, 1, 0.08); L(nt, co, mp.inputs['Vector'])
        bk = noise(nt, 220, 8, vec=mp.outputs['Vector'])
        bark = ramp(nt, bk.outputs['Fac'], (0.025, 0.017, 0.012), (0.13, 0.09, 0.06), 0.35, 0.7)
        sep = N_(nt, 'ShaderNodeSeparateXYZ'); L(nt, co, sep.inputs['Vector'])
        cmb = N_(nt, 'ShaderNodeCombineXYZ'); L(nt, sep.outputs['X'], cmb.inputs['X']); L(nt, sep.outputs['Y'], cmb.inputs['Y'])
        ln = N_(nt, 'ShaderNodeVectorMath', operation='LENGTH'); L(nt, cmb.outputs['Vector'], ln.inputs[0])
        rad = N_(nt, 'ShaderNodeMapRange'); rad.inputs['From Min'].default_value = TG['r'] * 0.9; rad.inputs['From Max'].default_value = TG['r'] * 0.97
        L(nt, ln.outputs['Value'], rad.inputs['Value'])
        mix = N_(nt, 'ShaderNodeMix', data_type='RGBA'); L(nt, rad.outputs['Result'], mix.inputs['Factor'])
        L(nt, wood.outputs['Color'], mix.inputs['A']); L(nt, bark.outputs['Color'], mix.inputs['B']); L(nt, mix.outputs['Result'], b.inputs['Base Color'])
        hh = N_(nt, 'ShaderNodeMath', operation='MULTIPLY'); L(nt, bk.outputs['Fac'], hh.inputs[0]); L(nt, rad.outputs['Result'], hh.inputs[1])
        bump(nt, b, hh.outputs[0], 0.004)
    elif kind == 'rubber':
        m, nt, b = P('rubber', **{'Base Color': (col or (0.02, 0.02, 0.02)) + (1,), 'Roughness': 0.55})
        bump(nt, b, noise(nt, 600).outputs['Fac'], 0.00004)
    elif kind in ('glass', 'ice', 'sugar', 'marble'):
        ior = {'glass': 1.52, 'ice': 1.31, 'sugar': 1.5, 'marble': 1.52}[kind]
        m, nt, b = P(kind, **{'Base Color': (col or (0.92, 0.98, 0.96)) + (1,), 'Transmission Weight': 1.0, 'IOR': ior,
                              'Roughness': 0.06 if kind == 'ice' else 0.0})
        if kind == 'ice': bump(nt, b, noise(nt, 300, 3).outputs['Fac'], 0.0002)
        if kind == 'marble':
            w = N_(nt, 'ShaderNodeTexWave', wave_type='BANDS', Scale=40.0, Distortion=14.0, Detail=2.0); L(nt, coords(nt), w.inputs['Vector'])
            r = ramp(nt, w.outputs['Fac'], (0.95, 0.97, 0.98), col, 0.55, 0.62); L(nt, r.outputs['Color'], b.inputs['Base Color'])
    elif kind == 'mirror':
        m, nt, b = P('mirror', **{'Base Color': (0.92, 0.93, 0.94, 1), 'Metallic': 1.0, 'Roughness': 0.015})
    elif kind == 'ceramic':
        m, nt, b = P('ceramic', **{'Roughness': 0.25, 'Coat Weight': 1.0, 'Coat Roughness': 0.03})
        sep = N_(nt, 'ShaderNodeSeparateXYZ'); L(nt, coords(nt), sep.inputs['Vector'])
        cmb = N_(nt, 'ShaderNodeCombineXYZ'); L(nt, sep.outputs['X'], cmb.inputs['X']); L(nt, sep.outputs['Y'], cmb.inputs['Y'])
        ln = N_(nt, 'ShaderNodeVectorMath', operation='LENGTH'); L(nt, cmb.outputs['Vector'], ln.inputs[0])
        mr = N_(nt, 'ShaderNodeMapRange'); mr.inputs['From Min'].default_value = 0.100; mr.inputs['From Max'].default_value = 0.103
        L(nt, ln.outputs['Value'], mr.inputs['Value'])
        r = ramp(nt, mr.outputs['Result'], tuple(C['target'].get('col2', (0.93, 0.92, 0.89))), col); L(nt, r.outputs['Color'], b.inputs['Base Color'])
    elif kind == 'cookie':
        m, nt, b = P('cookie', **{'Roughness': 0.9})
        v = N_(nt, 'ShaderNodeTexVoronoi', Scale=30.0, Randomness=1.0); L(nt, coords(nt), v.inputs['Vector'])
        lump = noise(nt, 35, 6); fine = noise(nt, 260, 3)
        dough = ramp(nt, lump.outputs['Fac'], (0.20, 0.09, 0.028), (0.42, 0.22, 0.07), 0.3, 0.75)
        chip = N_(nt, 'ShaderNodeMapRange'); chip.inputs['From Min'].default_value = 0.30; chip.inputs['From Max'].default_value = 0.24
        L(nt, v.outputs['Distance'], chip.inputs['Value'])
        mix = N_(nt, 'ShaderNodeMix', data_type='RGBA'); L(nt, chip.outputs['Result'], mix.inputs['Factor'])
        L(nt, dough.outputs['Color'], mix.inputs['A']); mix.inputs['B'].default_value = (0.028, 0.011, 0.006, 1)
        L(nt, mix.outputs['Result'], b.inputs['Base Color'])
        h = N_(nt, 'ShaderNodeMath', operation='ADD'); L(nt, lump.outputs['Fac'], h.inputs[0]); L(nt, chip.outputs['Result'], h.inputs[1])
        h2 = N_(nt, 'ShaderNodeMath', operation='MULTIPLY_ADD'); L(nt, fine.outputs['Fac'], h2.inputs[0]); h2.inputs[1].default_value = 0.35; L(nt, h.outputs[0], h2.inputs[2])
        bump(nt, b, h2.outputs[0], 0.004)
        rr = N_(nt, 'ShaderNodeMapRange'); L(nt, chip.outputs['Result'], rr.inputs['Value']); rr.inputs['To Min'].default_value = 0.9; rr.inputs['To Max'].default_value = 0.35
        L(nt, rr.outputs['Result'], b.inputs['Roughness'])
    elif kind == 'chocolate':
        m, nt, b = P('chocolate', **{'Base Color': (0.035, 0.013, 0.007, 1), 'Roughness': 0.3, 'Coat Weight': 0.35, 'Coat Roughness': 0.12})
        sep = N_(nt, 'ShaderNodeSeparateXYZ'); L(nt, coords(nt), sep.inputs['Vector'])
        gx = N_(nt, 'ShaderNodeMath', operation='PINGPONG'); gx.inputs[1].default_value = 0.0105; L(nt, sep.outputs['X'], gx.inputs[0])
        gy = N_(nt, 'ShaderNodeMath', operation='PINGPONG'); gy.inputs[1].default_value = 0.0105; L(nt, sep.outputs['Y'], gy.inputs[0])
        mn = N_(nt, 'ShaderNodeMath', operation='MINIMUM'); L(nt, gx.outputs[0], mn.inputs[0]); L(nt, gy.outputs[0], mn.inputs[1])
        sm = N_(nt, 'ShaderNodeMapRange'); sm.inputs['From Min'].default_value = 0.0; sm.inputs['From Max'].default_value = 0.0025
        L(nt, mn.outputs[0], sm.inputs['Value']); bump(nt, b, sm.outputs['Result'], 0.0012, coat=True)
    elif kind in ('clay', 'terracotta', 'brick'):
        base = col or {'clay': (0.45, 0.15, 0.07), 'terracotta': (0.50, 0.18, 0.08), 'brick': (0.17, 0.035, 0.016)}[kind]
        m, nt, b = P(kind, **{'Roughness': 0.85})
        nz = noise(nt, 160, 5); r = ramp(nt, nz.outputs['Fac'], tuple(c * 0.7 for c in base), base)
        L(nt, r.outputs['Color'], b.inputs['Base Color']); bump(nt, b, nz.outputs['Fac'], 0.0006)
    elif kind == 'bowling':
        m, nt, b = P('bowling', **{'Roughness': 0.15, 'Coat Weight': 1.0, 'Coat Roughness': 0.02})
        nz = N_(nt, 'ShaderNodeTexNoise', Scale=6.0, Detail=6.0, Distortion=4.0); L(nt, coords(nt), nz.inputs['Vector'])
        r = ramp(nt, nz.outputs['Fac'], (0.02, 0.0, 0.05), col, 0.35, 0.65); L(nt, r.outputs['Color'], b.inputs['Base Color'])
    elif kind == 'golf':
        m, nt, b = P('golf', **{'Base Color': (0.92, 0.92, 0.9, 1), 'Roughness': 0.35, 'Coat Weight': 0.5})
        v = N_(nt, 'ShaderNodeTexVoronoi', Scale=260.0); L(nt, coords(nt), v.inputs['Vector']); bump(nt, b, v.outputs['Distance'], 0.0006)
    elif kind == 'alu':
        m, nt, b = P('alu', **{'Base Color': (0.75, 0.76, 0.78, 1), 'Metallic': 1.0, 'Roughness': 0.32})
        bump(nt, b, noise(nt, 900, 3).outputs['Fac'], 0.00003)
    elif kind == 'screen':
        m, nt, b = P('screen', **{'Base Color': (0.01, 0.01, 0.01, 1), 'Emission Color': col + (1,), 'Emission Strength': 2.2, 'Roughness': 0.3})
    elif kind == 'dust':
        m, nt, b = P('dust', **{'Base Color': (0.55, 0.53, 0.5, 1), 'Roughness': 0.9})
    MATS[key] = m
    return m

def obj_from_bm(bm, name, m, smooth=False):
    me = bpy.data.meshes.new(name); bm.to_mesh(me); bm.free()
    o = bpy.data.objects.new(name, me); sc.collection.objects.link(o); o.data.materials.append(m)
    for p in o.data.polygons: p.use_smooth = smooth
    return o
def prim(kind, m, smooth=True, bevel=0.0, **kw):
    getattr(bpy.ops.mesh, 'primitive_' + kind + '_add')(**kw); o = bpy.context.object; o.data.materials.append(m)
    for p in o.data.polygons: p.use_smooth = smooth
    if bevel:
        bv = o.modifiers.new('bv', 'BEVEL'); bv.width = bevel; bv.segments = 3; bv.limit_method = 'ANGLE'
        o.modifiers.new('wn', 'WEIGHTED_NORMAL')
    return o

# ------------------------------------------------------------------ studio
def sweep(tone):
    prof = [(-4.0, 0.0)] + [(1.0 + 0.8 * math.sin(a), 0.8 - 0.8 * math.cos(a)) for a in np.linspace(0, math.pi / 2, 25)] + [(1.8, 4.0)]
    bm = bmesh.new(); rows = [[bm.verts.new((x, y, z)) for y, z in prof] for x in (-4.0, 4.0)]
    for i in range(len(prof) - 1): bm.faces.new((rows[0][i], rows[1][i], rows[1][i + 1], rows[0][i + 1]))
    m, nt, b = P('sweep', **{'Roughness': 0.88, 'Specular IOR Level': 0.25})
    geo = N_(nt, 'ShaderNodeNewGeometry'); sep = N_(nt, 'ShaderNodeSeparateXYZ'); L(nt, geo.outputs['Position'], sep.inputs['Vector'])
    mr = N_(nt, 'ShaderNodeMapRange'); mr.inputs['From Max'].default_value = 0.7
    mr.inputs['To Min'].default_value = 0.085 * tone; mr.inputs['To Max'].default_value = 0.16 * tone
    L(nt, sep.outputs['Z'], mr.inputs['Value']); L(nt, mr.outputs['Result'], b.inputs['Base Color'])
    obj_from_bm(bm, 'sweep', m, smooth=True)
sweep(C.get('tone', 1.0))
world = bpy.data.worlds.new('w'); sc.world = world; world.use_nodes = True
world.node_tree.nodes['Background'].inputs['Color'].default_value = (0.012, 0.012, 0.012, 1)

# ------------------------------------------------------------------ target (extruded outline, Voronoi fracture)
TG = C['target']
ZB = TG.get('z0', 0.0); TH = TG['t']; ZT = ZB + TH            # impact point (0, 0, ZT)
def outline():
    if TG['shape'] == 'disk':
        r = TG['r']; return [(r * math.cos(a), r * math.sin(a)) for a in np.linspace(0, 2 * math.pi, 72, endpoint=False)]
    w, d = TG['w'] / 2, TG['d'] / 2; return [(-w, -d), (w, -d), (w, d), (-w, d)]
OUTL = outline()
def clip(poly, clipper):
    def inside(p, a, b): return (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0]) >= 0
    def inter(p, q, a, b):
        x1, y1, x2, y2, x3, y3, x4, y4 = *p, *q, *a, *b
        den = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)
        t = ((x1 - x3) * (y3 - y4) - (y1 - y3) * (x3 - x4)) / den
        return (x1 + t * (x2 - x1), y1 + t * (y2 - y1))
    out = poly
    for i in range(len(clipper)):
        a, b = clipper[i], clipper[(i + 1) % len(clipper)]; inp = out; out = []
        if not inp: break
        s = inp[-1]
        for e in inp:
            if inside(e, a, b):
                if not inside(s, a, b): out.append(inter(s, e, a, b))
                out.append(e)
            elif inside(s, a, b): out.append(inter(s, e, a, b))
            s = e
    return out
def seeds():
    f = TG['frac']; rng = np.random.default_rng(C.get('seed', 1)); S = []
    ext = TG.get('r', max(TG.get('w', 0), TG.get('d', 0)) / 2) * 1.05
    if f['type'] == 'radial':
        r = f['r1']
        while r < ext * 1.4:
            n = f['rays']; off = rng.uniform(0, 2 * math.pi)
            for i in range(n):
                a = off + 2 * math.pi * i / n + rng.normal(0, 0.12)
                S.append((r * (1 + rng.normal(0, 0.12)) * math.cos(a), r * (1 + rng.normal(0, 0.12)) * math.sin(a)))
            r *= f['q']
        S += [tuple(rng.uniform(-ext, ext, 2)) for _ in range(f.get('extra', 10))]
    elif f['type'] == 'uniform':
        for _ in range(f['n']):
            rr = ext * rng.random() ** f.get('bias', 1.0); a = rng.uniform(0, 2 * math.pi); S.append((rr * math.cos(a), rr * math.sin(a)))
    elif f['type'] == 'grid':
        nx, ny = f['nx'], f['ny']; w, d = TG['w'], TG['d']
        for i in range(nx):
            for j in range(ny):
                S.append((-w / 2 + w * (i + 0.5) / nx + rng.normal(0, w / nx * 0.03), -d / 2 + d * (j + 0.5) / ny + rng.normal(0, d / ny * 0.03)))
    elif f['type'] == 'split':
        S = [(-0.03, 0.0), (0.03, 0.0)] + [(rng.normal(0, 0.004), rng.uniform(-TG['r'], TG['r']) * 0.8) for _ in range(f.get('splinters', 4))]
    return np.array(S)
def fracture():
    S = seeds(); far = 10 * max(abs(v) for p in OUTL for v in p)
    pts = np.vstack([S, [(-far, -far), (far, -far), (far, far), (-far, far), (0, far), (0, -far), (far, 0), (-far, 0)]])
    vor = Voronoi(pts); cells = []
    for i in range(len(S)):
        reg = vor.regions[vor.point_region[i]]
        if -1 in reg or len(reg) < 3: continue
        poly = [tuple(vor.vertices[v]) for v in reg]
        if sum(poly[i][0] * poly[(i + 1) % len(poly)][1] - poly[(i + 1) % len(poly)][0] * poly[i][1] for i in range(len(poly))) < 0: poly = poly[::-1]
        poly = clip(poly, OUTL)
        if len(poly) < 3: continue
        c = np.mean(poly, axis=0); g = TG.get('gap', 0.00012)
        size = max(np.linalg.norm(np.array(p) - c) for p in poly)
        if size < 0.0012: continue
        poly = [tuple(c + (np.array(p) - c) * (1 - g / size)) for p in poly]
        cells.append((poly, c))
    return cells
def slab(poly, name, m, z0=ZB, t=TH):
    bm = bmesh.new()
    bot = [bm.verts.new((x, y, z0)) for x, y in poly]; top = [bm.verts.new((x, y, z0 + t)) for x, y in poly]
    bm.faces.new(top); bm.faces.new(list(reversed(bot)))
    for i in range(len(poly)):
        j = (i + 1) % len(poly); bm.faces.new((bot[i], bot[j], top[j], top[i]))
    return obj_from_bm(bm, name, m)
TM = mat(TG['mat'], TG.get('col'))
BUL = T.MODE == 'bullet'
ZC = TG.get('zc', 0.19)
WTM = (Matrix.Translation((0, 0, ZC)) @ Matrix.Rotation(math.radians(-90), 4, 'Y')) if BUL else Matrix.Identity(4)
CP = WTM @ Vector((0, 0, ZT))                                   # contact point in world space
BPC = bpy.data.collections.new('bp'); sc.collection.children.link(BPC)
intact = slab(OUTL, 'intact', TM); intact.matrix_world = WTM; BPC.objects.link(intact)
if TG['shape'] == 'disk':
    for p in intact.data.polygons: p.use_smooth = False
cells = fracture()
SH = []
for i, (poly, c) in enumerate(cells):
    o = slab(poly, f'sh{i}', TM); o.hide_render = True; o.matrix_world = WTM
    d = float(np.linalg.norm(c)); SH.append(dict(o=o, c=np.array([c[0], c[1], ZB + TH / 2]), d=d,
                                              v=np.array([[x, y, z] for x, y in poly for z in (ZB, ZB + TH)])))
print('shards', len(SH))
# extras: supports, phone body + screen, mirror frame
SUP_X = None
if TG.get('supports'):
    s = TG['supports']; SUP_X = s['x']
    for sx in (-s['x'], s['x']):
        prim('cube', mat('wood', (0.55, 0.36, 0.2)), smooth=False, bevel=0.002, size=1, location=(sx, 0, ZB / 2)).scale = (s['w'], s['d'], ZB)
if TG.get('stand'):
    st_ = TG['stand']; b_ = prim('cube', mat('wood', (0.55, 0.36, 0.2)), smooth=False, bevel=0.002, size=1, location=(CP.x + TH / 2, 0, st_['h'] / 2))
    b_.scale = (st_['x'], TG['d'] + 0.06, st_['h']); BPC.objects.link(b_)
if TG.get('body'):
    bd = TG['body']; slab(OUTL, 'body', mat('alu'), z0=0, t=ZB - 0.0003)
    slab([(x * 0.94, y * 0.96) for x, y in OUTL], 'screen', mat('screen', bd['screen']), z0=ZB - 0.0003, t=0.00025)
if TG.get('frame'):
    fr = TG['frame']; w, d, fw = TG['w'] / 2, TG['d'] / 2, fr['w']
    for (x, y, sx, sy) in ((0, d + fw / 2, TG['w'] + 2 * fw, fw), (0, -d - fw / 2, TG['w'] + 2 * fw, fw), (w + fw / 2, 0, fw, TG['d']), (-w - fw / 2, 0, fw, TG['d'])):
        prim('cube', mat('paint', fr['col']), smooth=False, bevel=0.002, size=1, location=(x, y, (ZB + TH + 0.003) / 2)).scale = (sx, sy, ZB + TH + 0.003)

# dust specks around the impact point (macro realism), hidden at impact
DUST = []
for i in range(40):
    a = R.uniform(0, 2 * math.pi); rr = 0.0075 * math.sqrt(R.random()) + 0.0006
    bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=1, radius=R.uniform(0.000012, 0.00004) * (2.2 if i % 9 == 0 else 1),
                                          location=tuple(WTM @ Vector((math.cos(a) * rr, math.sin(a) * rr, ZT))))
    dd = bpy.context.object; dd.scale = (1, R.uniform(0.4, 1), R.uniform(0.3, 0.7)); dd.data.materials.append(mat('dust')); DUST.append(dd)

# ------------------------------------------------------------------ impactor (lowest point at its origin)
IM = C['impactor']
def impactor():
    bpy.ops.object.empty_add(); root = bpy.context.object; parts = []
    k = IM['kind']
    def add(o): o.parent = root; parts.append(o); return o
    if k in ('steel_ball', 'bowling', 'golf', 'marble'):
        r = IM['r']; m = {'steel_ball': lambda: mat('chrome'), 'bowling': lambda: mat('bowling', IM.get('col')), 'golf': lambda: mat('golf'), 'marble': lambda: mat('marble', IM.get('col'))}[k]()
        add(prim('uv_sphere', m, segments=96, ring_count=48, radius=r, location=(0, 0, r)))
        if k == 'bowling':
            for dv in ((0.26, -0.42, 0.87), (-0.26, -0.42, 0.87), (0.0, -0.74, 0.67)):
                dv = Vector(dv).normalized()
                h = prim('cylinder', mat('rubber', (0.004, 0.004, 0.005)), vertices=32, radius=0.0115, depth=0.04,
                         location=tuple(Vector((0, 0, r)) + dv * (r - 0.0205)), rotation=tuple(dv.to_track_quat('Z', 'Y').to_euler())); add(h)
    elif k in ('hammer', 'mallet'):
        hm = mat('steel') if k == 'hammer' else mat('alu')
        if k == 'hammer':
            add(prim('cylinder', hm, bevel=0.0015, vertices=48, radius=0.0145, depth=0.012, location=(0, 0, 0.006)))
            add(prim('cylinder', hm, bevel=0.001, vertices=48, radius=0.0112, depth=0.034, location=(0, 0, 0.029)))
            add(prim('cube', hm, smooth=False, bevel=0.003, size=1, location=(0, 0, 0.0625))).scale = (0.027, 0.025, 0.036)
            add(prim('cube', hm, smooth=False, bevel=0.004, size=1, location=(0.004, 0, 0.098), rotation=(0, math.radians(-14), 0))).scale = (0.018, 0.022, 0.042)
        else:
            add(prim('cube', hm, smooth=False, bevel=0.002, size=1, location=(0, 0, 0.022))).scale = (0.07, 0.042, 0.04)
            for ix in range(6):
                for iy in range(4):
                    add(prim('cone', hm, smooth=False, vertices=4, radius1=0.0075, radius2=0, depth=0.006,
                             location=(-0.026 + ix * 0.0104, -0.0156 + iy * 0.0104, 0.0018), rotation=(math.pi, 0, math.pi / 4)))
            for o in parts[:1]: o.location.z = 0.0236
        hz = 0.0625 if k == 'hammer' else 0.04
        add(prim('cylinder', mat('wood', (0.75, 0.52, 0.30)), vertices=32, radius=0.0125, depth=0.30, location=(0.16, 0, hz), rotation=(0, math.pi / 2, 0)))
        if IM.get('grip'): add(prim('cylinder', mat('rubber', IM['grip']), vertices=32, radius=0.0145, depth=0.12, location=(0.25, 0, hz), rotation=(0, math.pi / 2, 0)))
    elif k == 'brick':
        add(prim('cube', mat('brick'), smooth=False, bevel=0.003, size=1, location=(0, 0, 0))).scale = (0.215, 0.1025, 0.065)
    elif k == 'axe':
        bm = bmesh.new(); W, Hh, Tt = 0.11, 0.12, 0.034
        vs = [bm.verts.new(v) for v in ((-W / 2, 0, 0), (W / 2, 0, 0), (-W * 0.36, -Tt / 2, Hh), (W * 0.36, -Tt / 2, Hh), (-W * 0.36, Tt / 2, Hh), (W * 0.36, Tt / 2, Hh))]
        for f in ((0, 1, 3, 2), (1, 0, 4, 5), (2, 3, 5, 4), (0, 2, 4), (1, 5, 3)): bm.faces.new([vs[i] for i in f])
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
        o = obj_from_bm(bm, 'axehead', mat('paint', IM['col'])); bv = o.modifiers.new('bv', 'BEVEL'); bv.width = 0.0015; bv.segments = 2; add(o)
        add(prim('cylinder', mat('wood', (0.72, 0.5, 0.28)), vertices=32, radius=0.016, depth=0.48, location=(0, 0, Hh + 0.2)))
    elif k == 'dumbbell':
        for sx in (-0.085, 0.085):
            add(prim('cylinder', mat('rubber', (0.025, 0.025, 0.028)), smooth=False, bevel=0.003, vertices=6, radius=0.062, depth=0.055,
                     location=(sx, 0, 0.0537), rotation=(0, math.pi / 2, math.pi / 6)))
        add(prim('cylinder', mat('chrome'), vertices=32, radius=0.016, depth=0.13, location=(0, 0, 0.0537), rotation=(0, math.pi / 2, 0)))
    for o in parts:
        if o.parent != root: o.parent = root
    root.rotation_euler = tuple(math.radians(a) for a in IM.get('tilt', (0, 0, 0)))
    bpy.context.view_layer.update()
    pts = [o.matrix_world @ v.co for o in parts if o.type == 'MESH' for v in o.data.vertices]
    lo = min(pts, key=lambda p: p.z)
    for o in parts: o.location -= root.matrix_world.inverted().to_3x3() @ Vector((lo.x, lo.y, lo.z))
    return root
def bullet():
    L_, R_, LN = 0.058, 0.00635, 0.026
    prof = [(0.0, -0.00001), (0.00012, 0.0)] + [(R_ * (1 - (1 - z / LN) ** 1.7) + 0.00012 * (1 - z / LN), z) for z in np.linspace(LN / 40, LN, 40)]
    prof += [(R_, 0.048), (R_ * 0.985, 0.0495), (R_ * 0.8, L_), (0.0, L_)]
    bm = bmesh.new(); vs = [bm.verts.new((r, 0, z)) for r, z in prof]
    es = [bm.edges.new((vs[i], vs[i + 1])) for i in range(len(vs) - 1)]
    bmesh.ops.spin(bm, geom=vs + es, cent=(0, 0, 0), axis=(0, 0, 1), angle=2 * math.pi, steps=64)
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-7)
    m, nt, b = P('copper', **{'Base Color': (0.95, 0.56, 0.36, 1), 'Metallic': 1.0, 'Roughness': 0.17})
    bump(nt, b, noise(nt, 1500, 4).outputs['Fac'], 0.000003)
    o = obj_from_bm(bm, 'bullet', m, smooth=True); BPC.objects.link(o)
    bpy.ops.object.empty_add(); spin = bpy.context.object; bpy.ops.object.empty_add(); root = bpy.context.object
    o.parent = spin; spin.parent = root; root.rotation_euler = (0, math.radians(-90), 0)
    return root, spin
if BUL:
    iroot, ispin = bullet()
else:
    iroot = impactor()
    for o in iroot.children: BPC.objects.link(o)

# ------------------------------------------------------------------ lights
def area(loc, size, power, target, size_y=None, color=(1.0, 0.975, 0.95)):
    bpy.ops.object.light_add(type='AREA', location=loc); Lo = bpy.context.object
    Lo.data.size = size; Lo.data.energy = power; Lo.data.color = color
    if size_y: Lo.data.shape = 'RECTANGLE'; Lo.data.size_y = size_y
    Lo.rotation_euler = (Vector(target) - Vector(loc)).to_track_quat('-Z', 'Y').to_euler()
ZTL = CP.z
area((-0.85, -0.55, 1.35), 1.1, 26 * C.get('key', 1.0), tuple(CP))
area((1.1, -1.0, 0.45), 1.3, 4, tuple(CP), color=(1, 1, 1))
area((0.55, 0.95, 0.75), 0.6, 30, (CP.x, CP.y, CP.z + 0.05), color=(1, 1, 1))
area((-0.30, -0.36, ZTL + 0.45), 0.03, 26, (CP.x, CP.y, CP.z + 0.04), size_y=0.9)
area((0.34, -0.30, ZTL + 0.43), 0.025, 12, (CP.x, CP.y, CP.z + 0.04), size_y=0.8, color=(1, 1, 1))

# ------------------------------------------------------------------ motion
rng = np.random.default_rng(C.get('seed', 1) + 7)
FR = TG['frac']; VS, UP, SPIN, R0 = FR.get('speed', 1.0), FR.get('up', 0.6), FR.get('spin', 25), FR.get('r0', 0.05)
FOOT = IM.get('foot', 0.02)
for s in SH:
    c, d = s['c'], s['d']
    rad = np.array([c[0], c[1], 0.0]) / (d + 1e-6)
    near = math.exp(-d / R0)
    split = FR['type'] == 'split'
    s['vh'] = rad * VS * (0.35 + 0.65 * near) * rng.uniform(0.7, 1.3) if not split else np.array([math.copysign(VS, c[0]), 0, 0])
    s['vz'] = UP * near * rng.uniform(0.3, 1.0) - (2.0 * near if d < FOOT else 0.0) - FR.get('eject', 0.0) * near * rng.uniform(0.5, 1.2)
    s['w'] = (rng.uniform(-1, 1, 3) * SPIN * (0.4 + near)) if not split else np.array([0, math.copysign(SPIN, c[0]), 0])
    s['ta'] = d / FR.get('crack', 0.25)                    # crack front (m per frame)
    s['sup'] = SUP_X is not None and abs(c[0]) > SUP_X - TG['supports']['w'] / 2
def shard_tf(s, k):
    j = k - T.KP
    if j < s['ta']: return WTM.copy()
    tau = T.phys_t(j) - T.phys_t(s['ta'])
    th, tr = 0.18, 0.14
    hd = s['vh'] * th * (1 - math.exp(-tau / th))
    zd = s['vz'] * tau - (0.0 if BUL else 0.5 * 9.81 * tau * tau)
    ang = s['w'] * tr * (1 - math.exp(-tau / tr))
    Rm = Euler(tuple(ang)).to_matrix().to_4x4()
    c = Vector(tuple(s['c']))
    M = Matrix.Translation(c + Vector((hd[0], hd[1], zd))) @ Rm @ Matrix.Translation(-c)
    if BUL: M = Matrix.Translation((0, 0, -0.5 * 9.81 * tau * tau)) @ WTM @ M
    floor = (ZB if s['sup'] else 0.0)
    low = min((M @ Vector(tuple(v))).z for v in s['v'])
    if low < floor: M = Matrix.Translation((0, 0, floor - low)) @ M
    return M

def imp_pos(k):
    if BUL:
        if k < T.KP: return CP - Vector((T.gap(k), 0, 0))
        return CP + Vector((T.V * 0.85 * T.phys_t(k - T.KP), 0, 0))
    return Vector((0, 0, imp_z(k)))
def imp_z(k):
    if k < T.KP: return ZT + T.gap(k)
    tau = T.phys_t(k - T.KP)
    return max(IM.get('stop', 0.0), ZT - T.VC * 0.55 * tau - 0.5 * 9.81 * tau * tau)

# ------------------------------------------------------------------ camera
bpy.ops.object.camera_add(); cam = bpy.context.object; sc.camera = cam
cam.data.sensor_fit = 'VERTICAL'; cam.data.sensor_height = 36; cam.data.clip_start = 0.0015
cam.data.dof.use_dof = True; cam.rotation_mode = 'QUATERNION'
sm = T.smooth; CAM = C.get('cam', {})
ELW, ELM, ELP = CAM.get('el_wide', 18), CAM.get('el_macro', 9), CAM.get('el_pop', 28)
AZW, AZM, AZP = CAM.get('az_wide', -16), CAM.get('az_macro', -4), CAM.get('az_pop', -14)
WIDE_T = Vector(tuple(CAM.get('wide_target', (0, 0, ZT * 0.5 + 0.03))))
def state(k):
    g = max(T.gap(k), 0.0); p = T.pull(k)
    top = CP.copy()
    mid = (top - Vector((g / 2, 0, 0))) if BUL else top + Vector((0, 0, g / 2 - T.aim_drop(k)))
    aim = mid.lerp(WIDE_T, p ** 2.5)
    if k <= T.KF:
        u = sm(k / T.KF); lens = 50 + 50 * u; az = AZW + (AZM - 2 - AZW) * u; el = ELW + (ELM - ELW) * u
    elif k <= T.KP:
        c = (k - T.KF) / (T.KP - T.KF); lens = 100; az = AZM - 2 + 2 * c; el = ELM + 1.2 * c
    else:
        lens = 100 - 45 * p; az = AZM + (AZP - AZM) * p; el = ELM + 1.2 + (ELP - ELM - 1.2) * p ** 0.7
    H = T.frame_h(k); d = H * lens / 36
    a, e = math.radians(az), math.radians(el)
    loc = aim + Vector((math.sin(a) * math.cos(e), -math.cos(a) * math.cos(e), math.sin(e))) * d
    lh = (math.log(H) - math.log(0.60)) / (math.log(0.011) - math.log(0.60))
    return dict(loc=loc, q=(aim - loc).to_track_quat('-Z', 'Y'), lens=lens, focus=(aim - loc).length,
                fstop=5.6 + (32 - 5.6) * max(0.0, min(1.0, lh)) ** 1.2)

prevq = None
for k in range(0, T.NF):
    s = state(k); q = s['q']
    if prevq is not None and q.dot(prevq) < 0: q.negate()
    prevq = q.copy()
    cam.location = s['loc']; cam.keyframe_insert('location', frame=k)
    cam.rotation_quaternion = q; cam.keyframe_insert('rotation_quaternion', frame=k)
    cam.data.lens = s['lens']; cam.data.keyframe_insert('lens', frame=k)
    iroot.location = imp_pos(k); iroot.keyframe_insert('location', frame=k)
    if BUL:
        sp = T.N(0) / T.HS_FPS - (T.N(k) / T.HS_FPS if k < T.KP else -T.phys_t(k - T.KP))
        ispin.rotation_euler = (0, 0, 2 * math.pi * 3000 * sp); ispin.keyframe_insert('rotation_euler', frame=k)
    if IM.get('topple'):
        tq = T.smooth((T.phys_t(k - T.KP) - 0.02) / 0.22) if k >= T.KP else 0.0
        iroot.rotation_euler = tuple(math.radians(a + b * tq) for a, b in zip(IM.get('tilt', (0, 0, 0)), IM['topple']))
        iroot.keyframe_insert('rotation_euler', frame=k)
    if k >= T.KP - 1:
        for sh in SH:
            sh['o'].matrix_world = shard_tf(sh, max(k, T.KP)); sh['o'].keyframe_insert('location', frame=k); sh['o'].keyframe_insert('rotation_euler', frame=k)
def linear(o):
    ad = o.animation_data
    if not (ad and ad.action): return
    try: fcs = ad.action.fcurves
    except AttributeError: fcs = [fc for ly in ad.action.layers for st in ly.strips for cb in st.channelbags for fc in cb.fcurves]
    for fc in fcs:
        for kp in fc.keyframe_points: kp.interpolation = 'LINEAR'
for o in [cam, cam.data, iroot] + ([ispin] if BUL else []) + [s['o'] for s in SH]: linear(o)

# ------------------------------------------------------------------ render
r = sc.render; r.engine = 'CYCLES'; sc.cycles.device = 'CPU'
sc.cycles.samples = SPP; sc.cycles.use_adaptive_sampling = True; sc.cycles.adaptive_threshold = 0.03
sc.cycles.use_denoising = True; sc.cycles.denoiser = 'OPENIMAGEDENOISE'; sc.cycles.denoising_prefilter = 'FAST'
sc.cycles.max_bounces = 5; sc.cycles.glossy_bounces = 3; sc.cycles.transmission_bounces = 4
sc.cycles.diffuse_bounces = 1; sc.cycles.transparent_max_bounces = 2
sc.cycles.caustics_reflective = False; sc.cycles.caustics_refractive = False; sc.cycles.blur_glossy = 0.5
r.use_motion_blur = True; r.motion_blur_shutter = 0.5; r.use_persistent_data = True
r.resolution_x, r.resolution_y, r.resolution_percentage = 1080, 1920, PCT
r.image_settings.file_format = 'PNG'; r.image_settings.color_mode = 'RGB'; r.image_settings.color_depth = '16'
sc.view_settings.view_transform = 'Khronos PBR Neutral'; sc.view_settings.exposure = C.get('exposure', -0.8)
if os.environ.get('DRYRUN'):
    print('impactor', [round(v, 3) for v in iroot.matrix_world.translation], 'ZT', ZT); sys.exit()
BP = bool(os.environ.get('BLUEPRINT'))
if BP:
    sc.render.use_freestyle = True; sc.render.film_transparent = True
    sc.render.line_thickness_mode = 'ABSOLUTE'; sc.render.line_thickness = 1.0
    vl = sc.view_layers[0]; vl.use_freestyle = True; fs = vl.freestyle_settings; fs.crease_angle = math.radians(140)
    ls = fs.linesets[0] if len(fs.linesets) else fs.linesets.new('bp')
    ls.select_by_visibility = True; ls.select_by_edge_types = True; ls.select_silhouette = True; ls.select_border = True
    ls.select_crease = True; ls.select_by_collection = True; ls.collection = BPC
    if ls.linestyle is None: ls.linestyle = bpy.data.linestyles.new('bp_ls')
    st = ls.linestyle; st.color = (1, 1, 1); st.thickness = 1.7; st.use_dashed_line = True; st.dash1 = 6; st.gap1 = 4
    hold_m = bpy.data.materials.new('holdout'); hold_m.use_nodes = True; hn = hold_m.node_tree
    hn.nodes.remove(hn.nodes['Principled BSDF']); ho = hn.nodes.new('ShaderNodeHoldout'); hn.links.new(ho.outputs[0], hn.nodes['Material Output'].inputs['Surface'])
    for o in bpy.data.objects:
        if o.type == 'MESH':
            o.data.materials.clear(); o.data.materials.append(hold_m)
    r.image_settings.color_mode = 'RGBA'; sc.cycles.samples = 2; sc.cycles.use_denoising = False
for k in KS:
    t0 = time.time(); sc.frame_set(k)
    s = state(k); cam.data.dof.focus_distance = s['focus']; cam.data.dof.aperture_fstop = s['fstop']
    broken = k >= T.KP
    intact.hide_render = broken
    for sh in SH: sh['o'].hide_render = not broken
    for dd in DUST: dd.hide_render = broken
    r.filepath = os.path.join(OUT, f'k{k:04d}.png'); bpy.ops.render.render(write_still=True)
    print('frame', k, f'{time.time() - t0:.1f}s', flush=True)
