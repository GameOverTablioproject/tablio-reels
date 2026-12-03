"""Smash reels compositor: frames + counter + voice-synced captions (accent colour per reel) + universal voiceover
+ per-material impact sound + end card -> final MP4 (-14.5 LUFS-ish, -2 dBTP).
python3 compose_s.py reels.json REEL_ID FRAMES_DIR OUT.mp4 [--stills DIR]"""
import sys, os, json, math, subprocess, tempfile, glob
import numpy as np, soundfile as sf, pyloudnorm as pyln
from PIL import Image, ImageDraw, ImageFilter
from scipy.ndimage import gaussian_filter, maximum_filter1d, minimum_filter1d, uniform_filter1d
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(HERE))
import timeline_s as T
import tablio_meme as tm
import tablio_meme_audio as au

a = sys.argv[1:]; C = next(c for c in json.load(open(a[0])) if c['id'] == a[1]); T.configure(C)
fdir, out = a[2], a[3]; stills = a[a.index('--stills') + 1] if '--stills' in a else None
if stills: os.makedirs(stills, exist_ok=True)
W, H, FPS = 1080, 1920, T.FPS
ACC = tuple(int(C['accent'][i:i + 2], 16) for i in (1, 3, 5))

# ---------------------------------------------------------------- universal voiceover timing
VOC = C.get('vo')
END_START = T.NF / FPS
VO_B = END_START + 0.33
if VOC:
    VW = VOC['words']; NA = VOC['n_a']
    WT = [T.VO_A + w[1] for w in VW[:NA]]
    LINES = [tuple(l[:1]) + (l[1].split(), set(l[2]), l[3]) for l in VOC['lines']]
else:
    VJ = json.load(open(os.path.join(HERE, 'vo_universal.json'))); OFFS = VJ['offs']
    SCRIBE = [0.0, 0.24, 0.4, 0.8, 1.28, 3.28, 3.44, 3.6, 3.68, 3.92, 4.52, 4.64, 4.88, 5.08, 5.4, 5.68,
              6.48, 7.16, 7.44, 7.88, 8.08, 8.88, 9.56, 9.76, 10.4, 10.72, 11.12, 11.36, 12.23]
    SEGOF = [0] * 5 + [1] * 11 + [2] * 12 + [3]
    WT = [T.VO_A + s + OFFS[g] for s, g in zip(SCRIBE, SEGOF)]
    LINES = [(0, "You just spent 7 seconds.".split(), {3, 4}, 78),
             (5, "Give us a few more, and we'll give you hours back.".split(), {9, 10}, 74),
             (16, "Tablio turns tables from PDFs, screenshots and photos into clean Excel sheets.".split(), {0, 9, 10, 11}, 70),
             (28, ["Now..."], {0}, 120)]
LWIN = []
for li, (w0, words, acc, fs) in enumerate(LINES):
    s = WT[w0] - 0.06
    e = WT[LINES[li + 1][0]] - 0.12 if li + 1 < len(LINES) else T.KP / FPS
    LWIN.append((s, e))

# ---------------------------------------------------------------- picture
RF = sorted(int(os.path.basename(p)[1:5]) for p in glob.glob(os.path.join(fdir, 'k*.png'))); RFS = set(RF)
_cache = {}
def load(k):
    if k not in _cache:
        if len(_cache) > 6: _cache.pop(next(iter(_cache)))
        _cache[k] = Image.open(os.path.join(fdir, f'k{k:04d}.png')).convert('RGB')
    return _cache[k]
def zoomed(im, s):
    w, h = im.size; cx, cy = w / 2, h / 2; data = (1 / s, 0, cx - cx / s, 0, 1 / s, cy - cy / s)
    return im.transform((w, h), Image.AFFINE, data, resample=Image.BICUBIC), Image.new('L', (w, h), 255).transform((w, h), Image.AFFINE, data)
def base(k):
    if k in RFS: im = load(k)
    else:
        lo = max(x for x in RF if x < k); hi = min(x for x in RF if x > k); w = (k - lo) / (hi - lo); hk = T.frame_h(k)
        A, _ = zoomed(load(lo), T.frame_h(lo) / hk); B, mb = zoomed(load(hi), T.frame_h(hi) / hk)
        im = Image.blend(A, Image.composite(B, A, mb), w)
    return im.resize((W, H), Image.LANCZOS).filter(ImageFilter.UnsharpMask(radius=2.2, percent=55, threshold=2))
yy, xx = np.mgrid[0:H, 0:W]
dd = np.sqrt(((xx - W / 2) / (W * 0.62)) ** 2 + ((yy - H / 2) / (H * 0.62)) ** 2)
VIG = np.clip(1 - 0.28 * np.clip(dd - 0.45, 0, 1) ** 1.7, 0, 1)[..., None].astype(np.float32)
def _grain(seed):
    g = gaussian_filter(np.random.default_rng(seed).normal(0, 1, (H, W)), 0.75); return (g / g.std() * 2.6).astype(np.float32)[..., None]
GRAIN = [_grain(s) for s in range(10)]
def finish(im, k):
    return Image.fromarray(np.clip(np.asarray(im).astype(np.float32) * VIG + GRAIN[k % 10], 0, 255).astype(np.uint8))


BPC_ = C.get('blueprint')
if BPC_:
    BPD = BPC_['dir']; BRF = sorted(int(os.path.basename(p)[1:5]) for p in glob.glob(os.path.join(BPD, 'k*.png')))
    TI0, TI1, TO0, TO1 = BPC_['t']
    NZ = gaussian_filter(np.random.default_rng(4).random((H // 4, W // 4)), 2.2); NZ = (NZ - NZ.min()) / (NZ.max() - NZ.min())
    NZ = np.asarray(Image.fromarray((NZ * 255).astype(np.uint8)).resize((W, H), Image.BICUBIC), dtype=np.float32) / 255
    SWEEP = 0.86 * (np.arange(W, dtype=np.float32)[None, :] / W) + 0.14 * NZ          # scan sweep, ragged edge
    GRID = Image.new('RGBA', (W, H), (0, 0, 0, 0)); gd = ImageDraw.Draw(GRID)
    for x in range(0, W, 54):
        for y in range(0, H, 6): gd.point((x, y), fill=(255, 255, 255, 34 if x % 270 else 70))
    for y in range(0, H, 54):
        for x in range(0, W, 6): gd.point((x, y), fill=(255, 255, 255, 34 if y % 270 else 70))
    LF = tm.inter(28, 'Bold'); LFS = tm.inter(24, 'Medium')
def bp_weight(t):
    if not BPC_: return 0.0
    if t < TI0 or t > TO1: return 0.0
    if t < TI1: return (t - TI0) / (TI1 - TI0)
    if t > TO0: return 1 - (t - TO0) / (TO1 - TO0)
    return 1.0
def bp_lines(k):
    kk = min(max(k, BRF[0]), BRF[-1])
    lo = max([x for x in BRF if x <= kk]); hi = min([x for x in BRF if x >= kk])
    A = Image.open(os.path.join(BPD, f'k{lo:04d}.png')).convert('RGBA')
    if hi != lo:
        hk = T.frame_h(kk); A, _ = zoomed(A, T.frame_h(lo) / hk)
    return A.resize((W, H), Image.LANCZOS)
def blueprint(k):
    ln = bp_lines(k); al = np.asarray(ln.getchannel('A'))
    img = Image.new('RGBA', (W, H), (22, 23, 25, 255)); img.alpha_composite(GRID)
    band = al[700:1220]; cols = np.where(band.max(axis=0) > 60)[0]
    tip_x = int(cols.max()) if len(cols) else W // 2 - 80
    rows = np.where(band[:, max(0, tip_x - 3):tip_x + 1].max(axis=1) > 60)[0]
    tip_y = 700 + int(rows.mean()) if len(rows) else H // 2
    cx_, cy_ = 2 * (W // 2) - tip_x, 2 * (H // 2) - tip_y           # contact point mirrors the tip about the frame centre
    refl = ln.transpose(Image.FLIP_LEFT_RIGHT); sh = 2 * cx_ - (W - 1)
    R2 = Image.new('RGBA', (W, H), (0, 0, 0, 0)); R2.paste(refl, (sh, 0)); R2.putalpha(R2.getchannel('A').point(lambda v: int(v * 0.42)))
    img.alpha_composite(R2); img.alpha_composite(ln)
    d = ImageDraw.Draw(img)
    for y in range(0, H, 14): d.line([(cx_, y), (cx_, y + 7)], fill=(255, 255, 255, 200), width=2)       # glass surface
    for x in range(0, W, 40): d.line([(x, tip_y), (x + 18, tip_y)], fill=ACC + (150,), width=1); d.point((x + 28, tip_y), fill=ACC + (150,))
    ya = tip_y + 120
    d.line([(tip_x, ya), (cx_, ya)], fill=ACC + (255,), width=2)
    for xx in (tip_x, cx_): d.line([(xx, ya - 16), (xx, ya + 16)], fill=ACC + (255,), width=2)
    d.text(((tip_x + cx_) / 2, ya + 34), f"{T.gap(k) * 1000:.2f} mm", font=LF, fill=ACC + (255,), anchor='mm')
    for i, txt in enumerate(BPC_['labels']):
        d.text((70, 1500 + i * 40), txt, font=LFS if i else LF, fill=(ACC if i == 0 else (205, 208, 212)) + (255,), anchor='lm')
    d.rectangle([54, 1468, W - 54, 1500 + 40 * len(BPC_['labels'])], outline=(255, 255, 255, 90), width=1)
    return img
def dissolve(fr, k):
    w = bp_weight(k / FPS)
    if w <= 0: return fr
    bp = blueprint(k)
    if w >= 1: return bp
    t_ = k / FPS; F = SWEEP if t_ < (TI1 + TO0) / 2 else 1 - SWEEP + 0.14 * NZ * 0     # in: left->right, out: right->left
    thr = w * 1.12 - 0.06
    m = np.clip((thr - F) / 0.025, 0, 1); edge = np.clip(1 - np.abs(thr - F) / 0.012, 0, 1) ** 2
    a = np.asarray(fr).astype(np.float32); b = np.asarray(bp).astype(np.float32)
    out = a * (1 - m[..., None]) + b * m[..., None]
    out[..., :3] += edge[..., None] * np.array(ACC, dtype=np.float32) * 0.9
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8))

# ---------------------------------------------------------------- counter (fixed, above the contact zone)
DIG = tm.mont(150, 800); DW = max(DIG.getlength(str(d)) for d in range(10)); LAB = tm.inter(27, 'Bold'); CY = C.get('counter_y', 600)
LABC = tuple(int(255 * 0.55 + c * 0.45) for c in ACC)
change, prev = {}, None
for k in range(T.NF):
    n = T.counter(k)
    if n != prev: change[k] = n
    prev = n
BRIGHT = {}
def counter_layer(k):
    n = T.counter(k); alpha = 1.0 if k <= T.KP + 2 else max(0.0, 1 - (k - T.KP - 2) / 8)
    if alpha <= 0: return None
    s = str(n); x0 = W / 2 - DW * len(s) / 2
    lab = 'FRAME TO IMPACT' if n == 1 else 'FRAMES TO IMPACT'; sp = 7
    tot = sum(LAB.getlength(c) for c in lab) + sp * (len(lab) - 1)
    def draw(dr, fd, fl, off=(0, 0)):
        for i, ch in enumerate(s): dr.text((x0 + DW * i + DW / 2 + off[0], CY + off[1]), ch, font=DIG, fill=fd, anchor='mm')
        lx = W / 2 - tot / 2 + off[0]
        for c in lab: dr.text((lx, CY + 100 + off[1]), c, font=LAB, fill=fl, anchor='lm'); lx += LAB.getlength(c) + sp
    L = Image.new('RGBA', (W, H), (0, 0, 0, 0)); sh = Image.new('RGBA', (W, H), (0, 0, 0, 0))
    draw(ImageDraw.Draw(sh), (0, 0, 0, 170), (0, 0, 0, 170), (0, 4)); L.alpha_composite(sh.filter(ImageFilter.GaussianBlur(9)))
    if BRIGHT.get('c'):
        o = Image.new('RGBA', (W, H), (0, 0, 0, 0)); dr = ImageDraw.Draw(o)
        for ox_, oy_ in ((-3, 0), (3, 0), (0, -3), (0, 3), (-2, -2), (2, 2), (-2, 2), (2, -2)): draw(dr, (0, 0, 0, 150), (0, 0, 0, 150), (ox_, oy_))
        L.alpha_composite(o.filter(ImageFilter.GaussianBlur(1.5)))
    draw(ImageDraw.Draw(L), (255, 255, 255, 255), LABC + (240,))
    last = max([kk for kk in change if kk <= k] or [0]); age = k - last; sc = 1.0
    if n <= 30 and age < 6 and last > 0: sc = 1 + 0.07 * math.exp(-age / 1.6)
    if k >= T.KP: sc = 1 + 0.22 * math.exp(-(k - T.KP) / 3)
    if sc != 1:
        L2 = L.resize((int(W * sc), int(H * sc)), Image.BICUBIC); ox, oy = int((L2.width - W) / 2), int(CY * sc - CY)
        L = L2.crop((ox, oy, ox + W, oy + H))
    if alpha < 1: L.putalpha(L.getchannel('A').point(lambda v: int(v * alpha)))
    return L

# ---------------------------------------------------------------- captions (word pops with a soft overshoot, accent colour)
def wrap(words, f, maxw=930):
    rows, cur = [], []
    for w in words:
        if f.getlength(' '.join(cur + [w])) <= maxw: cur.append(w)
        else: rows.append(cur); cur = [w]
    return rows + [cur]
def ease_back(p): s = 1.6; p -= 1; return 1 + p * p * ((s + 1) * p + s)
def caption(t):
    for li, (w0, words, acc, fs) in enumerate(LINES):
        s, e = LWIN[li]
        if not (s <= t < e + 0.18): continue
        ex = max(0.0, (t - e) / 0.18); TF = tm.mont(fs, 800); rows = wrap(words, TF); lh = int(fs * 1.2)
        L = Image.new('RGBA', (W, H), (0, 0, 0, 0)); sh = Image.new('RGBA', (W, H), (0, 0, 0, 0))
        y0 = 360 - lh * len(rows) / 2 - 40 * ex ** 2; wi = 0
        for r, row in enumerate(rows):
            x = W / 2 - TF.getlength(' '.join(row)) / 2; y = y0 + r * lh
            for w in row:
                tw = t - (WT[min(w0 + wi, len(WT) - 1)] - 0.05)
                if tw >= 0:
                    p = min(1.0, tw / 0.16); scl = 0.82 + 0.18 * ease_back(p); al = min(1.0, tw / 0.08) * (1 - ex)
                    f = tm.mont(max(8, int(fs * scl)), 800); cx, cy = x + TF.getlength(w) / 2, y + lh / 2 + 10 * (1 - p)
                    ImageDraw.Draw(sh).text((cx, cy + 4), w, font=f, fill=(0, 0, 0, int(190 * al)), anchor='mm')
                    if BRIGHT.get('t'): ImageDraw.Draw(sh).text((cx, cy), w, font=f, fill=(0, 0, 0, int(200 * al)), anchor='mm', stroke_width=5, stroke_fill=(0, 0, 0, int(200 * al)))
                    ImageDraw.Draw(L).text((cx, cy), w, font=f, fill=(ACC if wi in acc else (255, 255, 255)) + (int(255 * al),), anchor='mm')
                x += TF.getlength(w + ' '); wi += 1
        sh = sh.filter(ImageFilter.GaussianBlur(7)); sh.alpha_composite(L); return sh
    return None

# ---------------------------------------------------------------- video
if '--only' in a:
    for k in map(int, a[a.index('--only') + 1].split(',')):
        fr = dissolve(finish(base(k), k).convert('RGBA'), k)
        g_ = np.asarray(fr.convert('L').resize((108, 192)), dtype=np.float32) / 255
        BRIGHT['t'] = g_[24:48, 10:98].mean() > 0.62 or C.get('outline', False); BRIGHT['c'] = g_[52:72, 30:78].mean() > 0.62 or C.get('outline', False)
        for lay in (counter_layer(k), caption(k / FPS)):
            if lay: fr.alpha_composite(lay)
        fr.convert('RGB').save(f'{stills}/only_{k:04d}.png')
    sys.exit()
tmp = tempfile.mkdtemp(prefix='smash_'); vid = f'{tmp}/v.mp4'
ff = subprocess.Popen(['ffmpeg', '-y', '-v', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{W}x{H}', '-r', str(FPS), '-i', '-',
                       '-c:v', 'libx264', '-preset', 'slow', '-crf', '19', '-maxrate', '16M', '-bufsize', '32M', '-pix_fmt', 'yuv420p', vid], stdin=subprocess.PIPE)
SNAP = {0: 'a000', 100: 'a100', 205: 'a205', 260: 'b260', 380: 'b380', 520: 'b520', 566: 'b566', 571: 'c571', 575: 'c575', 584: 'c584', 600: 'c600', 620: 'c620'}
nf = 0
for k in range(T.NF):
    fr = finish(base(k), k).convert('RGBA')
    g_ = np.asarray(fr.convert('L').resize((108, 192)), dtype=np.float32) / 255
    BRIGHT['t'] = g_[24:48, 10:98].mean() > 0.62 or C.get('outline', False); BRIGHT['c'] = g_[52:72, 30:78].mean() > 0.62 or C.get('outline', False)
    fr = dissolve(fr, k)
    if T.KP <= k < T.KP + 2: fr = Image.blend(fr, Image.new('RGBA', (W, H), (255, 255, 255, 255)), 0.13 if k == T.KP else 0.05)
    for lay in (counter_layer(k), caption(k / FPS)):
        if lay: fr.alpha_composite(lay)
    if stills and k in SNAP: fr.convert('RGB').save(f'{stills}/{SNAP[k]}.png')
    ff.stdin.write(fr.convert('RGB').tobytes()); nf += 1
ne = int(round(T.END_DUR * FPS))
for j in range(ne):
    im = tm.end_card('PDF', j / FPS)
    if stills and j == 20: im.save(f'{stills}/e_end.png')
    ff.stdin.write(im.tobytes()); nf += 1
ff.stdin.close(); ff.wait(); dur = nf / FPS

# ---------------------------------------------------------------- sound design
SR = 48000; n = int(dur * SR); rng = np.random.default_rng(11); tt = np.arange(n) / SR
def at(t): return int(t * SR)
def add(buf, t0, x, g=1.0):
    s0 = at(t0)
    if 0 <= s0 < len(buf): m = min(len(x), len(buf) - s0); buf[s0:s0 + m] += x[:m] * g
def env(m, tau, att=0.002):
    x = np.arange(m) / SR; return np.exp(-x / tau) * np.minimum(1, x / att), x
bed = np.zeros(n); hits = np.zeros(n); tf = T.KF / FPS; tc = T.KP / FPS
rate = np.array([T.N(k) - T.N(k + 1) for k in range(T.KF + 1)]); rate /= rate[0]
r_t = np.interp(tt, np.arange(T.KF + 1) / FPS, rate, right=0.0)
ph = 2 * np.pi * np.cumsum(48 + 260 * r_t ** 0.55) / SR
saw = sum(np.sin(ph * h) / h for h in range(1, 7))
bed += au.norm(au.lp(saw, 1400) * (0.6 + 0.4 * np.clip(tt / tf, 0, 1)) * (tt < tf) * np.clip(tt / 0.05, 0, 1), 0.45)
bed += au.norm(au.bp(rng.uniform(-1, 1, n), 500, 4000) * np.exp(-tt / 0.6) * (tt < 2.5), 0.6)
e0, x0 = env(int(0.9 * SR), 0.3, 0.004); add(hits, 0.0, np.sin(2 * np.pi * (60 * np.exp(-x0 / 0.25) + 32) * x0) * e0, 0.55)
bed += (np.sin(2 * np.pi * 41 * tt) + 0.5 * np.sin(2 * np.pi * 82.3 * tt)) * np.clip((tt - 1.5) / 5.5, 0, 1) ** 1.5 * (tt < tf) * 0.35
def tick(fhz, dec=0.010, ln=0.035):
    e, x = env(int(ln * SR), dec, 0.0005); return (np.sin(2 * np.pi * fhz * x) * 0.8 + au.bp(rng.uniform(-1, 1, len(x)), 1800, 7000) * 0.6) * e
for k, nn in change.items():
    if 0 < k <= T.KF:
        if nn > 30: add(hits, k / FPS, tick(2400, 0.004, 0.012), 0.26)
        else: add(hits, k / FPS, tick(1900 + 40 * (30 - nn)), 0.30 + 0.35 * (30 - nn) / 29)
def beat(t0, g):
    for off, gg in ((0.0, 1.0), (0.17, 0.65)):
        e, x = env(int(0.2 * SR), 0.06); add(hits, t0 + off, np.sin(2 * np.pi * (58 - 22 * x / 0.2) * x) * e, g * gg)
hb = 3.0
while hb < tf - 0.25: beat(hb, 0.55); hb += 0.55 + 0.45 * ((hb - 3.0) / (tf - 3.0)) ** 1.5
hb = tf + 0.83                                            # the heart keeps a slow pulse through the freeze (72 bpm)
while hb < tc - 1.0: beat(hb, 0.22); hb += 0.833
m = int(0.45 * SR); x = np.arange(m) / SR
add(hits, tf - 0.02, np.sin(2 * np.pi * np.cumsum(110 * (1 - x / 0.45) ** 2) / SR) * (1 - x / 0.45), 0.35)
e, x = env(int(1.6 * SR), 0.45); add(hits, tf, np.sin(2 * np.pi * (52 * np.exp(-x / 0.5) + 30) * x) * e, 0.7)
add(hits, tf, (np.sin(2 * np.pi * 2900 * x) + np.sin(2 * np.pi * 3047 * x)) * np.exp(-x / 0.9), 0.05)
hold = (tt >= tf) & (tt < tc - 0.12); hfade = np.clip((tt - tf) / 0.8, 0, 1)
air = au.bp(rng.uniform(-1, 1, n), 250, 900) * (0.6 + 0.4 * np.sin(2 * np.pi * 0.23 * tt))
bed += (np.sin(2 * np.pi * 36 * tt) * 0.16 + au.norm(air, 0.10)) * hold * hfade
t_now = (T.VO_A + VOC['riser_from']) if VOC else WT[28]; t_cut = tc - 0.07; rp = np.clip((tt - t_now) / (t_cut - t_now), 0, 1); rw = (tt >= t_now) & (tt < t_cut)
bed += (au.bp(rng.uniform(-1, 1, n), 500, 6000) * rp ** 2.2 * 0.5 + np.sin(2 * np.pi * np.cumsum(90 + 330 * rp ** 1.6) / SR) * rp ** 1.5 * 0.35) * rw * 0.75
# impact: thud + crack + material debris (tinkles / crunch / snap / wood)
SND = {'glass': dict(thud=60, crack=1.0, tink=(70, 2500, 9000, 0.05), crunch=0.0), 'glass_small': dict(thud=70, crack=0.9, tink=(26, 3000, 9500, 0.03), crunch=0.0),
       'ice': dict(thud=55, crack=1.1, tink=(45, 1500, 6000, 0.06), crunch=0.3), 'ceramic': dict(thud=65, crack=0.9, tink=(24, 1200, 4200, 0.08), crunch=0.2),
       'snap': dict(thud=75, crack=1.0, tink=(10, 800, 2200, 0.03), crunch=0.4), 'crunch': dict(thud=70, crack=0.5, tink=(0, 1, 2, 0.01), crunch=1.0),
       'wood': dict(thud=48, crack=1.2, tink=(6, 400, 1200, 0.05), crunch=0.5), 'tile': dict(thud=55, crack=0.9, tink=(16, 900, 3000, 0.07), crunch=0.5)}[C['sound']]
m = int(2.4 * SR); x = np.arange(m) / SR
imp = au.norm(np.sin(2 * np.pi * (SND['thud'] * 1.4 * np.exp(-x / 0.3) + SND['thud'] * 0.45) * x) * np.exp(-x / 0.45)) * 1.0
imp += au.norm(au.hp(rng.uniform(-1, 1, m), 1500) * np.exp(-x / 0.03)) * SND['crack']
imp += au.norm(au.lp(rng.uniform(-1, 1, m), 900) * np.exp(-x / 0.25)) * 0.45
if SND['crunch']:
    gr = np.zeros(m)
    for _ in range(60):
        t0 = rng.exponential(0.12); s0 = int(t0 * SR)
        if s0 < m - 2000: e2, _x = env(1500, 0.006, 0.0003); gr[s0:s0 + 1500] += au.bp(rng.uniform(-1, 1, 1500), 900, 5000) * e2 * rng.uniform(0.3, 1)
    imp += au.norm(gr) * SND['crunch']
nt_, f1, f2, dec = SND['tink']
for _ in range(nt_):
    t0 = rng.exponential(0.22) if rng.random() < 0.7 else rng.uniform(0.25, 1.4)
    s0 = int(t0 * SR); ln = int(0.25 * SR)
    if s0 + ln < m:
        e2, xx2 = env(ln, dec * rng.uniform(0.5, 1.5), 0.0004); fq = rng.uniform(f1, f2)
        imp[s0:s0 + ln] += (np.sin(2 * np.pi * fq * xx2) + 0.4 * np.sin(2 * np.pi * fq * 2.76 * xx2)) * e2 * rng.uniform(0.15, 0.5) * math.exp(-t0 / 0.8)
imp = np.tanh(2.2 * au.norm(imp)) / np.tanh(2.2)
add(hits, tc, imp, 2.0)
e, x = env(int(1.2 * SR), 0.5, 0.03); add(hits, tc + 0.02, au.norm(au.bp(rng.uniform(-1, 1, len(x)), 200, 3000)) * e, 0.28)
rp2 = np.clip((tt - tc - 0.2) / 1.4, 0, 1) * np.clip((dur - 0.3 - tt) / 1.2, 0, 1)
bed += au.lp(sum(np.sin(2 * np.pi * f * tt + i) for i, f in enumerate((130.81, 164.81, 196.0, 261.63, 329.63))), 1800) * rp2 * (tt >= tc + 0.2) * 0.05
add(hits, END_START + 0.12, au.sfx_ding(), 0.38)
if BPC_:
    for t0, t1 in ((TI0, TI1), (TO0, TO1)):
        mm = int((t1 - t0 + 0.4) * SR); xx3 = np.arange(mm) / SR; sw = np.zeros(mm)
        for _ in range(60):
            s0 = rng.integers(0, int((t1 - t0) * SR)); e3, x3 = env(int(0.06 * SR), 0.015, 0.001)
            sw[s0:s0 + len(x3)] += np.sin(2 * np.pi * rng.uniform(2500, 7000) * x3) * e3 * rng.uniform(0.2, 0.6)
        sw += au.bp(rng.uniform(-1, 1, mm), 1500, 9000) * np.sin(np.pi * np.clip(xx3 / (t1 - t0 + 0.4), 0, 1)) * 0.25
        add(hits, t0, au.norm(sw), 0.30)
    bpw = np.array([bp_weight(t) for t in np.arange(0, dur, 0.01)]); bed *= 1 - 0.85 * np.interp(tt, np.arange(0, dur, 0.01), bpw)
gate = np.ones(n); gate[at(t_cut):at(tc)] = 0; gate[at(t_cut) - 240:at(t_cut)] = np.linspace(1, 0, 240); bed *= gate
act = np.zeros(n)
for t0 in WT: act[at(t0 - 0.08):at(t0 + 0.45)] = 1
act[at(VO_B - 0.08):at(VO_B + 3.2)] = 1
act = np.clip(np.convolve(act, np.ones(int(0.25 * SR)) / int(0.25 * SR), 'same') * 1.6, 0, 1)
fx = bed * (1 - 0.55 * act) + hits * (1 - 0.35 * act)
# voice + levels
if VOC:
    raw = f'{tmp}/vo.wav'; subprocess.run(['ffmpeg', '-v', 'error', '-y', '-i', VOC['file'], '-ac', '1', '-ar', str(SR), raw], check=True)
    v_all, _ = sf.read(raw); a_end, b_beg = VW[NA - 1][2], VW[NA][1]
    seg = v_all[int(a_end * SR):int(b_beg * SR)]
    if len(seg) > 10:
        e_ = uniform_filter1d(np.abs(seg), int(0.01 * SR)); split = a_end + int(np.argmin(e_)) / SR
    else: split = (a_end + b_beg) / 2
    va = v_all[:int(split * SR)].copy(); vb = v_all[int(split * SR):].copy()
    f_ = int(0.01 * SR); va[-f_:] *= np.linspace(1, 0, f_); vb[:f_] *= np.linspace(0, 1, f_)
    VO_B_AUDIO = VO_B - (b_beg - split)
    print('vo split', round(split, 3))
else:
    va, _ = sf.read(os.path.join(HERE, 'vo_universal_A.wav')); vb, _ = sf.read(os.path.join(HERE, 'vo_universal_B.wav')); VO_B_AUDIO = VO_B
meter = pyln.Meter(SR); lv_ = meter.integrated_loudness(np.concatenate([va, vb])); gv = 10 ** ((-16.0 - lv_) / 20) if np.isfinite(lv_) else 0.0
vo = np.zeros(n); add(vo, T.VO_A, va * gv); add(vo, VO_B_AUDIO, vb * gv)
hold_s = slice(at(T.VO_A), at(tc - 0.3))
g_fx = min(10 ** ((-29.0 - meter.integrated_loudness(fx[hold_s])) / 20), 10 ** ((-17.0 - meter.integrated_loudness(fx[:at(tf)])) / 20))
mix = vo + fx * g_fx
envl = maximum_filter1d(np.abs(mix), int(0.004 * SR)); thr = np.abs(mix).max() * 0.55
gg = uniform_filter1d(minimum_filter1d(np.minimum(1.0, thr / (envl + 1e-9)), int(0.03 * SR)), int(0.012 * SR)); mix *= gg
mix *= 10 ** ((-13.0 - meter.integrated_loudness(mix)) / 20)
sf.write(f'{tmp}/mix.wav', mix, SR, subtype='FLOAT')
subprocess.run(['ffmpeg', '-y', '-v', 'error', '-i', vid, '-i', f'{tmp}/mix.wav', '-map', '0:v', '-map', '1:a', '-c:v', 'copy',
                '-af', 'alimiter=limit=0.70:attack=2:release=60:level=false', '-c:a', 'aac', '-b:a', '192k', '-ar', '48000',
                '-t', f'{dur:.3f}', '-movflags', '+faststart', out], check=True)
subprocess.run(['rm', '-rf', tmp]); print('duration', dur)
