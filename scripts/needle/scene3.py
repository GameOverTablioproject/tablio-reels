"""Needle reel v3 scene: Blender 5.3 (pip bpy), Cycles CPU.
A steel darning needle drops onto a red balloon lying on a neutral grey studio sweep. Timeline, counter
and camera framing come from timeline3.py (shared with compose3.py).
python3 scene3.py OUTDIR FRAMES [RES_PCT] [SPP]
FRAMES: all | a-b | a-b:step | k1,k2,...      ->  OUTDIR/k0000.png (k = frame index)"""
import bpy, bmesh, math, sys, os, random
from mathutils import Vector, Quaternion
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import timeline3 as T

out, spec = sys.argv[1], sys.argv[2]
pct = int(sys.argv[3]) if len(sys.argv) > 3 else 50
spp = int(sys.argv[4]) if len(sys.argv) > 4 else 24

def parse(s):
    if s == 'all': return T.render_list()
    if ',' in s: return [int(x) for x in s.split(',')]
    if '-' in s:
        a, b = s.split('-'); st = 1
        if ':' in b: b, st = b.split(':'); st = int(st)
        return list(range(int(a), int(b) + 1, st))
    return [int(s)]
KS = parse(spec)

bpy.ops.wm.read_factory_settings(use_empty=True)
sc = bpy.context.scene; sc.render.fps = T.FPS
sc.frame_start, sc.frame_end = 0, T.NF

# ---------------------------------------------------------------- materials
def principled(name, **kw):
    m = bpy.data.materials.new(name); m.use_nodes = True
    nt = m.node_tree; b = nt.nodes['Principled BSDF']
    for k, v in kw.items(): b.inputs[k].default_value = v
    return m, nt, b

def noise_bump(nt, scale, distance, stretch=(1, 1, 1), detail=2.0, prev=None):
    tc = nt.nodes.new('ShaderNodeTexCoord'); mp = nt.nodes.new('ShaderNodeMapping')
    mp.inputs['Scale'].default_value = stretch
    nz = nt.nodes.new('ShaderNodeTexNoise'); nz.inputs['Scale'].default_value = scale; nz.inputs['Detail'].default_value = detail
    bu = nt.nodes.new('ShaderNodeBump'); bu.inputs['Strength'].default_value = 1.0; bu.inputs['Distance'].default_value = distance
    nt.links.new(tc.outputs['Object'], mp.inputs['Vector']); nt.links.new(mp.outputs['Vector'], nz.inputs['Vector'])
    nt.links.new(nz.outputs['Fac'], bu.inputs['Height'])
    if prev is not None: nt.links.new(prev.outputs['Normal'], bu.inputs['Normal'])
    return bu

latex, nt, b = principled('latex', **{'Base Color': (0.30, 0.004, 0.008, 1), 'Roughness': 0.40, 'Coat Weight': 0.70,
                                      'Coat Roughness': 0.045, 'Coat IOR': 1.45, 'Specular IOR Level': 0.45,
                                      'Subsurface Weight': float(os.environ.get('NEEDLE_SSS', '0')), 'Subsurface Radius': (1.0, 0.12, 0.08), 'Subsurface Scale': 0.004})
bu = noise_bump(nt, 40, 0.0006)                  # gentle unevenness of stretched rubber
bu = noise_bump(nt, 1400, 0.00005, prev=bu)       # fine orange-peel micro texture (visible in macro)
nt.links.new(bu.outputs['Normal'], b.inputs['Normal']); nt.links.new(bu.outputs['Normal'], b.inputs['Coat Normal'])

steel, nt, b = principled('steel', **{'Base Color': (0.86, 0.86, 0.87, 1), 'Metallic': 1.0, 'Roughness': 0.13, 'Anisotropic': 0.35})
bu = noise_bump(nt, 2500, 0.0000025, stretch=(1, 1, 0.012), detail=4)   # fine axial polishing lines
nt.links.new(bu.outputs['Normal'], b.inputs['Normal'])

sweep_m, nt, b = principled('sweep', **{'Base Color': (0.16, 0.16, 0.16, 1), 'Roughness': 0.88, 'Specular IOR Level': 0.25})
geo = nt.nodes.new('ShaderNodeNewGeometry'); sep = nt.nodes.new('ShaderNodeSeparateXYZ'); mr = nt.nodes.new('ShaderNodeMapRange')
mr.inputs['From Min'].default_value = 0.0; mr.inputs['From Max'].default_value = 0.7
mr.inputs['To Min'].default_value = 0.085; mr.inputs['To Max'].default_value = 0.16      # floor darker: keeps the backdrop even
nt.links.new(geo.outputs['Position'], sep.inputs['Vector']); nt.links.new(sep.outputs['Z'], mr.inputs['Value'])
nt.links.new(mr.outputs['Result'], b.inputs['Base Color'])

# ---------------------------------------------------------------- balloon (lying on its side)
R = 0.12
bpy.ops.mesh.primitive_uv_sphere_add(segments=256, ring_count=128, radius=R)
bal = bpy.context.object
for v in bal.data.vertices:
    z = v.co.z / R
    if z < 0:
        kk = 1 - 0.38 * (-z) ** 2.2; v.co.x *= kk; v.co.y *= kk; v.co.z *= 1.18
    else:
        v.co.z *= 1.03
for p in bal.data.polygons: p.use_smooth = True
bal.data.materials.append(latex)
sub = bal.modifiers.new('sub', 'SUBSURF'); sub.levels = 0; sub.render_levels = 1
rimvg = bal.vertex_groups.new(name='rim')
sol = bal.modifiers.new('skin', 'SOLIDIFY'); sol.thickness = 0.0012; sol.offset = -1
sol.vertex_group = 'rim'; sol.thickness_vertex_group = 0.2
zmin = min(v.co.z for v in bal.data.vertices)
bpy.ops.mesh.primitive_cone_add(vertices=64, radius1=0.006, radius2=0.016, depth=0.020, location=(0, 0, zmin - 0.006))
knot = bpy.context.object; knot.data.materials.append(latex)
bpy.ops.mesh.primitive_torus_add(major_radius=0.0075, minor_radius=0.0042, location=(0, 0, zmin - 0.018))
ring = bpy.context.object; ring.data.materials.append(latex)
for o in (knot, ring):
    for p in o.data.polygons: p.use_smooth = True
    o.modifiers.new('sub', 'SUBSURF').render_levels = 1
bpy.ops.object.empty_add(); piv = bpy.context.object
for o in (bal, knot, ring): o.parent = piv
piv.rotation_euler = (math.radians(80), 0, math.radians(-112))
bpy.context.view_layer.update()
low = min(min((o.matrix_world @ v.co).z for v in o.data.vertices) for o in (bal, knot, ring))
piv.location.z = -low - 0.0004                     # resting on the sweep, a hair of squash
bpy.context.view_layer.update()
MW = bal.matrix_world.copy(); MWI = MW.inverted()
top_pt = max((MW @ v.co for v in bal.data.vertices), key=lambda c: c.z)
centre_w = MW @ Vector((0, 0, 0))
orig = bal.data.copy()
pdir = (MWI @ top_pt).normalized()
e1 = pdir.orthogonal().normalized(); e2 = pdir.cross(e1)
lc = [v.co.copy() for v in orig.vertices]
theta = [math.acos(max(-1.0, min(1.0, c.normalized().dot(pdir)))) for c in lc]
phi = [math.atan2(c.dot(e2), c.dot(e1)) for c in lc]
nrm = [c.normalized() for c in lc]
phk = [math.atan2(c.y, c.x) for c in lc]
knot_local = Vector((0, 0, zmin))
knot_w = MW @ knot_local
rnd = random.Random(7)
CRUMPLE = []
for _ in range(6):
    v_ = Vector((rnd.gauss(0, 1), rnd.gauss(0, 1), rnd.gauss(0, 1))).normalized()
    CRUMPLE.append((v_.x, v_.y, v_.z, rnd.uniform(60, 160), rnd.uniform(0, 6.3)))
CRACKS = [(rnd.uniform(-math.pi, math.pi), rnd.uniform(0.12, 0.32), rnd.uniform(0.04, 0.09)) for _ in range(11)]

import numpy as np
LC = np.array([tuple(c) for c in lc]); UN = LC / np.linalg.norm(LC, axis=1)[:, None]
PD = np.array(tuple(pdir)); E1 = np.array(tuple(e1)); E2 = np.array(tuple(e2))
TH = np.arccos(np.clip(UN @ PD, -1, 1))
KD = np.array((0.0, 0.0, -1.0)); THK = np.arccos(np.clip(UN @ KD, -1, 1))
KNOT = np.array(tuple(knot_local))
def sinus_field(P, n, fmin, fmax, seed):
    r = np.random.default_rng(seed); out = np.zeros(len(P))
    for _ in range(n):
        d = r.normal(size=3); d /= np.linalg.norm(d)
        out += np.sin(P @ d * r.uniform(fmin, fmax) + r.uniform(0, 6.3))
    return out / np.sqrt(n)
JAG = sinus_field(LC, 7, 150, 420, 11)      # ragged tear edge
CRU = sinus_field(LC, 9, 250, 700, 12)      # crumple folds in the relaxed latex
FINE = sinus_field(LC, 7, 900, 1700, 13)    # fine ripples
_r = np.random.default_rng(5)
CRK = []
for base in np.array([0.35, 1.95, 3.30, 4.75]) + _r.normal(0, 0.15, 4):
    th = np.linspace(0, 2.75, 90)
    ph = base + 0.16 * np.sin(3.1 * th + _r.uniform(0, 6)) + 0.07 * np.sin(8.7 * th + _r.uniform(0, 6)) + np.cumsum(_r.normal(0, 0.03, len(th)))
    pts = np.cos(th)[:, None] * PD + np.sin(th)[:, None] * (np.cos(ph)[:, None] * E1 + np.sin(ph)[:, None] * E2)
    bad = np.arccos(np.clip(pts @ KD, -1, 1)) < 0.62          # cracks stop short of the knot
    last = int(np.argmax(bad)) if bad.any() else len(th)
    CRK.append((th[:last], pts[:last]))
V_C, V_R, V_H, RB = 0.30, 0.034, 0.04, 0.09   # crack speed, peel speed (rad/frame), hole growth, rim band

def tear(jr):
    t = jr + 0.6
    dopen = TH - V_H * t
    for th, pts in CRK:
        n = int(np.searchsorted(th, V_C * t))
        if n < 1: continue
        dots = UN @ pts[:n].T
        m = np.argmax(dots, axis=1)
        delta = np.arccos(np.clip(dots[np.arange(len(UN)), m], -1, 1))
        w = V_R * np.maximum(0.0, t - th[m] / V_C)
        dopen = np.minimum(dopen, delta - w + 0.014 * JAG * np.minimum(1.0, w / 0.05))
    margin = (0.50 + 0.06 * JAG) - THK                     # skirt around the knot never opens
    dopen = np.where(margin > 0, np.maximum(dopen, margin), dopen)
    dead = dopen < 0
    f = np.clip(1 - dopen / RB, 0, 1) ** 2 * (~dead)
    late = T.smooth((jr - 14) / 24)
    sk = (margin > 0) * late
    amp = 0.0026 * f + 0.0022 * f * CRU + 0.0006 * f * FINE + sk * (0.0045 * CRU + 0.0010 * FINE)
    P = LC + UN * amp[:, None]
    gather = 1 - 0.42 * sk
    P = KNOT + (P - KNOT) * gather[:, None]
    wgt = np.maximum(f, 0.7 * sk)
    return P, wgt, dead

def dphi(a, b):
    d = (a - b + math.pi) % (2 * math.pi) - math.pi; return d

def skin(k):
    j = k - T.KP
    if j < 0:
        if getattr(skin, 'state', None) != 'whole':
            bm = bmesh.new(); bm.from_mesh(orig); bm.to_mesh(bal.data); bm.free(); skin.state = 'whole'
            for p in bal.data.polygons: p.use_smooth = True
        return
    sub.render_levels = 1
    bm = bmesh.new(); bm.from_mesh(orig); bm.verts.ensure_lookup_table()
    if j < T.DENT:                                       # the tip tents the latex before it gives way
        dep = -T.gap(k) + 0.00005; td = 0.040
        for i, v in enumerate(bm.verts):
            if theta[i] < td:
                f = (1 - theta[i] / td) ** 1.7
                v.co = lc[i] - nrm[i] * dep * f
    else:
        jr = j - T.DENT
        P, wgt, dead = tear(jr)
        dl = bm.verts.layers.deform.verify()
        for i, v in enumerate(bm.verts):
            v.co = P[i]
            v[dl][0] = float(wgt[i])
        bmesh.ops.delete(bm, geom=[f for f in bm.faces if any(dead[v.index] for v in f.verts)], context='FACES')
        bmesh.ops.delete(bm, geom=[v for v in bm.verts if not v.link_faces], context='VERTS')
        sub.render_levels = 1 if jr < 9 else 0
    bm.to_mesh(bal.data); bm.free(); skin.state = 'edited'
    for p in bal.data.polygons: p.use_smooth = True


# dust specks on the latex around the impact point (macro realism); hidden once the skin tears
dust_m, _, _ = principled('dust', **{'Base Color': (0.55, 0.53, 0.5, 1), 'Roughness': 0.9})
DUST = []
drng = random.Random(3)
for i in range(46):
    a = drng.uniform(0, 2 * math.pi); rr = 0.0075 * math.sqrt(drng.random()) + 0.0006
    if i < 6: rr = drng.uniform(0.0016, 0.004)
    p = top_pt + Vector((math.cos(a) * rr, math.sin(a) * rr, 0))
    nz = (p - centre_w).normalized()
    p = centre_w + nz * ((top_pt - centre_w).length)
    bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=1, radius=drng.uniform(0.000012, 0.000045) * (2.2 if i % 9 == 0 else 1), location=p)
    dd = bpy.context.object; dd.scale = (1, drng.uniform(0.4, 1), drng.uniform(0.3, 0.7))
    dd.rotation_euler = (drng.uniform(0, 3), drng.uniform(0, 3), drng.uniform(0, 3)); dd.data.materials.append(dust_m); DUST.append(dd)

# ---------------------------------------------------------------- needle (lathe profile + eye), tip at origin
RAD, L, TIPL = 0.0012, 0.120, 0.0145
def needle():
    prof = [(0.0, -0.000012), (0.000016, 0.0)]
    for i in range(1, 41):
        z = TIPL * i / 40
        w = max(0.0, 1 - z / TIPL)
        prof.append((RAD * (1 - w ** 1.8) + 0.000016 * w, z))
    for i in range(1, 9):
        prof.append((RAD, TIPL + (L - RAD - TIPL) * i / 8))
    for i in range(1, 13):
        a = math.pi / 2 * i / 12
        prof.append((RAD * math.cos(a), L - RAD + RAD * math.sin(a)))
    me = bpy.data.meshes.new('needle'); bm = bmesh.new()
    vs = [bm.verts.new((r, 0, z)) for r, z in prof]
    es = [bm.edges.new((vs[i], vs[i + 1])) for i in range(len(vs) - 1)]
    bmesh.ops.spin(bm, geom=vs + es, cent=(0, 0, 0), axis=(0, 0, 1), angle=2 * math.pi, steps=72)
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-7)
    bm.to_mesh(me); bm.free()
    o = bpy.data.objects.new('needle', me); sc.collection.objects.link(o)
    for p in o.data.polygons: p.use_smooth = True
    o.data.materials.append(steel)
    bpy.ops.mesh.primitive_cylinder_add(vertices=48, radius=1, depth=0.01, location=(0, 0, L - 0.0085), rotation=(math.pi / 2, 0, 0))
    eye = bpy.context.object; eye.scale = (0.00034, 0.0034, 1)
    bo = o.modifiers.new('eye', 'BOOLEAN'); bo.object = eye; bo.operation = 'DIFFERENCE'; bo.solver = 'EXACT'
    eye.hide_render = True; eye.hide_viewport = True
    bpy.ops.object.empty_add(); spin = bpy.context.object
    bpy.ops.object.empty_add(); root = bpy.context.object
    o.parent = spin; eye.parent = spin; spin.parent = root
    root.rotation_euler = (math.radians(3.0), math.radians(-2.2), 0)
    return root, spin
nroot, nspin = needle()

# ---------------------------------------------------------------- studio: seamless grey sweep, neutral lights
def sweep():
    prof = [(-4.0, 0.0)]
    for i in range(0, 25):
        a = math.pi / 2 * i / 24
        prof.append((1.0 + 0.8 * math.sin(a), 0.8 - 0.8 * math.cos(a)))
    prof.append((1.8, 4.0))
    bm = bmesh.new(); rows = []
    for x in (-4.0, 4.0):
        rows.append([bm.verts.new((x, y, z)) for y, z in prof])
    for i in range(len(prof) - 1):
        bm.faces.new((rows[0][i], rows[1][i], rows[1][i + 1], rows[0][i + 1]))
    me = bpy.data.meshes.new('sweep'); bm.to_mesh(me); bm.free()
    o = bpy.data.objects.new('sweep', me); sc.collection.objects.link(o)
    for p in o.data.polygons: p.use_smooth = True
    o.data.materials.append(sweep_m)
sweep()
world = bpy.data.worlds.new('w'); sc.world = world; world.use_nodes = True
world.node_tree.nodes['Background'].inputs['Color'].default_value = (0.012, 0.012, 0.012, 1)

def area(name, loc, size, power, target, shape='SQUARE', size_y=None, color=(1.0, 0.975, 0.95)):
    bpy.ops.object.light_add(type='AREA', location=loc)
    Lo = bpy.context.object; Lo.data.size = size; Lo.data.energy = power; Lo.data.color = color
    if size_y: Lo.data.shape = 'RECTANGLE'; Lo.data.size_y = size_y
    Lo.rotation_euler = (Vector(target) - Vector(loc)).to_track_quat('-Z', 'Y').to_euler()
    return Lo
TOP = (top_pt.x, top_pt.y, top_pt.z)
area('key', (-0.85, -0.55, 1.35), 1.1, 26, (0, 0, 0.25))
area('fill', (1.1, -1.0, 0.45), 1.3, 4, (0, 0, 0.25), color=(1, 1, 1))
area('rim', (0.55, 0.95, 0.75), 0.6, 30, (0, 0, 0.30), color=(1, 1, 1))
area('strip', (-0.30, -0.36, 0.52), 0.03, 26, (TOP[0], TOP[1], TOP[2] + 0.04), size_y=0.9)
area('strip2', (0.34, -0.30, 0.50), 0.025, 12, (TOP[0], TOP[1], TOP[2] + 0.04), size_y=0.8, color=(1, 1, 1))

# ---------------------------------------------------------------- camera + animation (keyframed for motion blur)
bpy.ops.object.camera_add(); cam = bpy.context.object; sc.camera = cam
cam.data.sensor_fit = 'VERTICAL'; cam.data.sensor_height = 36; cam.data.clip_start = 0.0015
cam.data.dof.use_dof = True; cam.rotation_mode = 'QUATERNION'
sm = T.smooth

def state(k):
    g = T.gap(k); p = T.pull(k)
    top = Vector(TOP)
    tip = top + Vector((0, 0, g))
    mid = top + Vector((0, 0, max(g, 0.0) / 2 - T.aim_drop(k)))
    jr_ = k - T.KP - T.DENT
    qk = T.smooth((jr_ - 10) / 24) if jr_ > 10 else 0.0
    target = (centre_w + Vector((0.01, 0, 0.03))).lerp(knot_w + Vector((0, 0, 0.02)), 0.6 * qk)
    aim = mid.lerp(target, p ** 2.5)
    if k <= T.KF:
        u = k / T.KF
        lens = 50 + 50 * sm(u); az = -16 + 10 * sm(u); el = 5.5 + 3.5 * sm(u)
    elif k < T.KP + T.DENT:
        c = min(1.0, (k - T.KF) / (T.KP - T.KF))
        lens = 100; az = -6 + 4 * c; el = 9 + 1.2 * c
    else:
        lens = 100 - 45 * p; az = -2 - 10 * p; el = 10.2 + 18 * p ** 0.7
    H = T.frame_h(k)
    d = H * lens / 36
    a, e = math.radians(az), math.radians(el)
    loc = aim + Vector((math.sin(a) * math.cos(e), -math.cos(a) * math.cos(e), math.sin(e))) * d
    q = (aim - loc).to_track_quat('-Z', 'Y')
    lh = (math.log(H) - math.log(0.60)) / (math.log(0.011) - math.log(0.60))
    fstop = 5.6 + (32 - 5.6) * max(0.0, min(1.0, lh)) ** 1.2
    s_phys = T.N(k) / T.HS_FPS if k < T.KP else -T.POP_DT * (k - T.KP)
    spin = 2 * math.pi * 1.4 * (T.S0 - s_phys)
    return dict(tip=tip, loc=loc, q=q, lens=lens, focus=(aim - loc).length, fstop=fstop, spin=spin)

prevq = None
for k in range(0, T.NF):
    s = state(k)
    nroot.location = s['tip']; nroot.keyframe_insert('location', frame=k)
    nspin.rotation_euler = (0, 0, s['spin']); nspin.keyframe_insert('rotation_euler', frame=k)
    q = s['q']
    if prevq is not None and q.dot(prevq) < 0: q.negate()
    prevq = q.copy()
    cam.location = s['loc']; cam.keyframe_insert('location', frame=k)
    cam.rotation_quaternion = q; cam.keyframe_insert('rotation_quaternion', frame=k)
    cam.data.lens = s['lens']; cam.data.keyframe_insert('lens', frame=k)
for o in (nroot, nspin, cam, cam.data):
    ad = o.animation_data
    if ad and ad.action:
        try:
            fcs = ad.action.fcurves
        except AttributeError:                       # Blender 5 layered actions
            fcs = [fc for layer in ad.action.layers for strip in layer.strips for cb in strip.channelbags for fc in cb.fcurves]
        for fc in fcs:
            for kp in fc.keyframe_points: kp.interpolation = 'LINEAR'

# ---------------------------------------------------------------- render settings
r = sc.render; r.engine = 'CYCLES'; sc.cycles.device = 'CPU'
sc.cycles.samples = spp; sc.cycles.use_adaptive_sampling = True; sc.cycles.adaptive_threshold = 0.03
sc.cycles.use_denoising = True; sc.cycles.denoiser = 'OPENIMAGEDENOISE'
sc.cycles.max_bounces = 4; sc.cycles.glossy_bounces = 3; sc.cycles.transmission_bounces = 0
sc.cycles.diffuse_bounces = 1; sc.cycles.transparent_max_bounces = 2
sc.cycles.denoising_prefilter = 'FAST'
sc.cycles.caustics_reflective = False; sc.cycles.caustics_refractive = False
sc.cycles.blur_glossy = 0.5
r.use_motion_blur = os.environ.get('NEEDLE_MB', '1') == '1'; r.motion_blur_shutter = 0.5
r.use_persistent_data = True
r.resolution_x, r.resolution_y, r.resolution_percentage = 1080, 1920, pct
r.image_settings.file_format = 'PNG'; r.image_settings.color_mode = 'RGB'; r.image_settings.color_depth = '16'
sc.view_settings.view_transform = os.environ.get('NEEDLE_VT', 'Khronos PBR Neutral')
try: sc.view_settings.look = os.environ.get('NEEDLE_LOOK', 'None')
except Exception: pass
sc.view_settings.exposure = float(os.environ.get('NEEDLE_EXPOSURE', '-0.8'))
os.makedirs(out, exist_ok=True)
import time
print('setup done', time.time(), flush=True)
if os.environ.get('NEEDLE_PROBE'):
    sc.frame_set(KS[0]); st = state(KS[0]); cam.data.dof.focus_distance = st['focus']; cam.data.dof.aperture_fstop = st['fstop']
    exec(open(os.environ['NEEDLE_PROBE']).read()); sys.exit()
for k in KS:
    t0 = time.time()
    sc.frame_set(k)
    s = state(k)
    cam.data.dof.focus_distance = s['focus']; cam.data.dof.aperture_fstop = s['fstop']
    skin(k)
    for dd in DUST: dd.hide_render = k >= T.KP + T.DENT
    r.filepath = os.path.join(out, f'k{k:04d}.png')
    bpy.ops.render.render(write_still=True)
    print('frame', k, f'{time.time() - t0:.1f}s', flush=True)
