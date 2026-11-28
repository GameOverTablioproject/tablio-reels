"""Needle reel v2: a steel darning needle falls in ever-slower motion onto a red balloon; contact at
frame index C (=450, 15.0 s at 30 fps), then the balloon pops while the camera whips back.
The camera always aims at the middle of the tip-to-latex gap (screen centre, where the counter sits)
and zooms in continuously so the on-screen gap shrinks slowly.
python3 scene2.py OUTDIR K_START K_END [RES_PCT] [SAMPLES]      (k = 0-based frame index, file = k+1)"""
import bpy, bmesh, math, sys, os
from mathutils import Vector

out, k0, k1 = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
pct = int(sys.argv[4]) if len(sys.argv) > 4 else 50
spp = int(sys.argv[5]) if len(sys.argv) > 5 else 16

FPS = 30
C = 450                      # contact frame index; counter on frame k shows C - k
POP = 36                     # pop frames after contact
G0 = 0.18                    # tip-to-latex gap at k = 0 (m)
R = 0.12
NEEDLE_L = 0.15
RAD = 0.003

bpy.ops.wm.read_factory_settings(use_empty=True)
sc = bpy.context.scene; sc.render.fps = FPS

def mat(name, **kw):
    m = bpy.data.materials.new(name); m.use_nodes = True
    b = m.node_tree.nodes['Principled BSDF']
    for k, v in kw.items(): b.inputs[k].default_value = v
    return m
latex = mat('latex', **{'Base Color': (0.30, 0.004, 0.007, 1), 'Roughness': 0.22, 'Coat Weight': 0.7,
                        'Coat Roughness': 0.03, 'Specular IOR Level': 0.5})
steel = mat('steel', **{'Base Color': (0.78, 0.78, 0.8, 1), 'Metallic': 1.0, 'Roughness': 0.2, 'Anisotropic': 0.5})
table = mat('table', **{'Base Color': (0.006, 0.006, 0.007, 1), 'Roughness': 0.7, 'Specular IOR Level': 0.12})

# ---------------------------------------------------------------- balloon
bpy.ops.mesh.primitive_uv_sphere_add(segments=160, ring_count=80, radius=R)
bal = bpy.context.object
for v in bal.data.vertices:
    z = v.co.z / R
    if z < 0:
        kk = 1 - 0.38 * (-z) ** 2.2; v.co.x *= kk; v.co.y *= kk; v.co.z *= 1.18
    else:
        v.co.z *= 1.03
for p in bal.data.polygons: p.use_smooth = True
bal.data.materials.append(latex)
sol = bal.modifiers.new('skin', 'SOLIDIFY'); sol.thickness = 0.0008; sol.offset = -1
zmin = min(v.co.z for v in bal.data.vertices)
bpy.ops.mesh.primitive_cone_add(vertices=48, radius1=0.006, radius2=0.017, depth=0.022, location=(0, 0, zmin - 0.006))
knot = bpy.context.object; knot.data.materials.append(latex)
bpy.ops.mesh.primitive_torus_add(major_radius=0.008, minor_radius=0.0045, location=(0, 0, zmin - 0.019))
ring = bpy.context.object; ring.data.materials.append(latex)
for o in (knot, ring):
    for p in o.data.polygons: p.use_smooth = True
lift = -(zmin - 0.0235)
for o in (bal, knot, ring): o.location.z += lift
bpy.ops.object.empty_add(); piv = bpy.context.object
for o in (bal, knot, ring): o.parent = piv
piv.rotation_euler = (math.radians(9), math.radians(-4), 0)
bpy.context.view_layer.update()
MW = bal.matrix_world.copy(); MWI = MW.inverted()
top_pt = max((MW @ v.co for v in bal.data.vertices), key=lambda c: c.z)
centre_w = MW @ Vector((0, 0, 0))
orig = bal.data.copy()                         # untouched skin for the pop
pdir = (MWI @ top_pt).normalized()             # puncture direction in local space
e1 = pdir.orthogonal().normalized(); e2 = pdir.cross(e1)
lc = [v.co.copy() for v in orig.vertices]
theta = [math.acos(max(-1, min(1, c.normalized().dot(pdir)))) for c in lc]
phi = [math.atan2(c.dot(e2), c.dot(e1)) for c in lc]
nrm = [c.normalized() for c in lc]
knot_local = Vector((0, 0, zmin))

def skin(k):
    """balloon mesh for frame k: dimple just before contact, ragged growing hole after."""
    bm = bmesh.new(); bm.from_mesh(orig); bm.verts.ensure_lookup_table()
    j = k - C
    if j < 0 and j > -6:                        # tiny dimple as the tip arrives (last frames)
        pass
    if j >= 0:
        th = math.pi * 0.82 * min(1, (j + 0.6) / 30) ** 1.15
        prog = min(1, j / 30)
        shrink = 1 - 0.18 * (min(1, max(0, (j - 14) / 22)) ** 1.5)
        dead = set()
        for i, v in enumerate(bm.verts):
            ragged = th * (1 + 0.12 * math.sin(3 * phi[i] + 1.3) + 0.06 * math.sin(7 * phi[i] + 0.4) + 0.025 * math.sin(13 * phi[i]))
            d = theta[i] - ragged
            if d < 0: dead.add(i); continue
            c = lc[i].copy()
            w = max(0, 1 - d / 0.45) ** 2 * min(1, th / 0.25)
            c += nrm[i] * (0.009 * w) - pdir * (0.008 * w)          # rim rolls outward and back
            c += nrm[i] * (0.003 * prog * math.sin(theta[i] * 26 - j * 0.9) * min(1, d / 0.3))   # slack-rubber wrinkles
            c = knot_local + (c - knot_local) * shrink               # skin contracts toward the knot
            v.co = c
        bmesh.ops.delete(bm, geom=[f for f in bm.faces if any(v.index in dead for v in f.verts)], context='FACES')
        loose = [v for v in bm.verts if not v.link_faces]
        bmesh.ops.delete(bm, geom=loose, context='VERTS')
    else:
        # dimple: latex under the tip gives a little in the last 4 frames
        if j > -5:
            dep = 0.0008 * (5 + j) / 5
            for i, v in enumerate(bm.verts):
                if theta[i] < 0.08: v.co = lc[i] - nrm[i] * dep * (1 - theta[i] / 0.08) ** 2
    bm.to_mesh(bal.data); bm.free()
    for p in bal.data.polygons: p.use_smooth = True

# ---------------------------------------------------------------- needle: rigid darning needle with an eye
def needle():
    tipL = 0.038
    bpy.ops.mesh.primitive_cylinder_add(vertices=64, radius=RAD, depth=NEEDLE_L - tipL - 0.004, location=(0, 0, tipL + (NEEDLE_L - tipL - 0.004) / 2))
    shaft = bpy.context.object
    bpy.ops.mesh.primitive_cone_add(vertices=64, radius1=RAD, radius2=0.00003, depth=tipL, location=(0, 0, tipL / 2))
    tip = bpy.context.object; tip.rotation_euler = (math.pi, 0, 0)
    bpy.ops.mesh.primitive_uv_sphere_add(segments=48, ring_count=24, radius=RAD * 1.05, location=(0, 0, NEEDLE_L - 0.004))
    head = bpy.context.object; head.scale = (1.0, 0.8, 3.6)
    bpy.ops.mesh.primitive_cube_add(size=1, location=(0, 0, NEEDLE_L - 0.011))
    eye = bpy.context.object; eye.scale = (0.0017, 0.03, 0.011)
    parts = (shaft, tip, head)
    for o in parts:
        o.data.materials.append(steel)
        for p in o.data.polygons: p.use_smooth = True
    for o in (shaft, head):
        b = o.modifiers.new('eye', 'BOOLEAN'); b.object = eye; b.operation = 'DIFFERENCE'
    eye.hide_render = True
    bpy.ops.object.empty_add(); root = bpy.context.object
    for o in parts + (eye,): o.parent = root
    return root
nd = needle()

def gap(k):
    u = min(k, C) / C
    g = G0 * (0.85 * (1 - u) ** 1.6 + 0.15 * (1 - u))      # ever slower, never quite stopping
    if k > C: g = -G0 * 0.15 / C * (k - C) * (1 + 0.12 * (k - C))   # keeps going through the hole
    return g

# ---------------------------------------------------------------- set
bpy.ops.mesh.primitive_plane_add(size=6); bpy.context.object.data.materials.append(table)
bpy.ops.mesh.primitive_plane_add(size=8, location=(0, 2.4, 2), rotation=(math.radians(90), 0, 0))
bpy.context.object.data.materials.append(mat('wall', **{'Base Color': (0.004, 0.004, 0.005, 1), 'Roughness': 0.9}))
world = bpy.data.worlds.new('w'); sc.world = world; world.use_nodes = True
world.node_tree.nodes['Background'].inputs['Color'].default_value = (0.004, 0.004, 0.005, 1)
def area(name, loc, size, power, color, target=(0, 0, 0.2)):
    bpy.ops.object.light_add(type='AREA', location=loc)
    L = bpy.context.object; L.data.size = size; L.data.energy = power * 0.12; L.data.color = color
    L.rotation_euler = (Vector(target) - Vector(loc)).to_track_quat('-Z', 'Y').to_euler()
    return L
area('key', (-0.8, -0.6, 1.0), 0.7, 75, (1.0, 0.84, 0.68)).data.spread = math.radians(55)
area('rim', (0.5, 0.8, 0.95), 0.4, 160, (0.6, 0.76, 1.0), target=(0, 0, 0.3))
for nm, loc, sz, pw, col in (('strip', (-0.32, -0.36, 0.45), 0.022, 110, (1.0, 0.97, 0.93)),
                             ('strip2', (0.36, -0.30, 0.48), 0.018, 55, (0.75, 0.85, 1.0))):
    L = area(nm, loc, sz, pw, col, target=(0, 0, 0.42)); L.data.shape = 'RECTANGLE'; L.data.size_y = 0.9
area('wallglow', (0.0, 1.5, 0.2), 0.8, 90, (1.0, 0.75, 0.55), target=(0.1, 2.4, 0.8))

# ---------------------------------------------------------------- camera
bpy.ops.object.camera_add(); cam = bpy.context.object; sc.camera = cam
cam.data.sensor_fit = 'VERTICAL'; cam.data.sensor_height = 36; cam.data.clip_start = 0.002
cam.data.dof.use_dof = True
def smooth(x): x = max(0, min(1, x)); return x * x * (3 - 2 * x)

def frame_height(k):
    """world height of the frame; keeps the on-screen gap S(k) px wide (out of 1920)."""
    def hw(kk):
        S = 600 - 350 * smooth(kk / 420)
        return gap(kk) * 1920 / S
    if k <= 420: return hw(k)
    h420 = hw(420)
    if k <= C: return h420 * (1 - 0.25 * (k - 420) / 30)
    hc = h420 * 0.75; j = k - C
    return hc + (0.40 - hc) * smooth((j - 1) / 9) ** 1.2       # whip back during the pop

def place(k):
    g = gap(k); j = k - C
    nd.location = (top_pt.x, top_pt.y, top_pt.z + g)
    nd.rotation_euler = (0, 0, 0.012 * k)
    mid = Vector((top_pt.x, top_pt.y, top_pt.z + max(g, 0) / 2))
    wide_aim = centre_w + Vector((0, 0, -0.01))
    aim = mid.lerp(wide_aim, smooth((j - 1) / 9) if j > 0 else 0)
    H = frame_height(k)
    u = min(k, C) / C
    lens = 70 + 35 * smooth(u) - (20 * smooth((j - 1) / 9) if j > 0 else 0)
    d = H * lens / 36
    az = math.radians(-14 + 10 * smooth(u)); el = math.radians(6 + 4 * smooth(u))
    cam.data.lens = lens
    cam.location = aim + Vector((math.sin(az) * math.cos(el), -math.cos(az) * math.cos(el), math.sin(el))) * d
    cam.rotation_euler = (aim - cam.location).to_track_quat('-Z', 'Y').to_euler()
    cam.data.dof.focus_distance = (aim - cam.location).length
    cam.data.dof.aperture_fstop = 4 + 18 * smooth(u) ** 1.5 if j <= 0 else 22 - 16 * smooth(j / 8)
    skin(k)

r = sc.render; r.engine = 'CYCLES'; sc.cycles.device = 'CPU'
sc.cycles.samples = spp; sc.cycles.use_adaptive_sampling = True; sc.cycles.adaptive_threshold = 0.04
sc.cycles.use_denoising = True; sc.cycles.denoiser = 'OPENIMAGEDENOISE'
sc.cycles.max_bounces = 6; sc.cycles.glossy_bounces = 4; sc.cycles.transmission_bounces = 2; sc.cycles.diffuse_bounces = 2
sc.cycles.caustics_reflective = False; sc.cycles.caustics_refractive = False
r.resolution_x, r.resolution_y, r.resolution_percentage = 1080, 1920, pct
r.image_settings.file_format = 'PNG'; r.image_settings.color_mode = 'RGB'
sc.view_settings.view_transform = 'Khronos PBR Neutral'
os.makedirs(out, exist_ok=True)
for k in range(k0, k1 + 1):
    place(k)
    r.filepath = os.path.join(out, f'{k + 1:04d}.png')
    bpy.ops.render.render(write_still=True)
    print('frame', k, flush=True)
