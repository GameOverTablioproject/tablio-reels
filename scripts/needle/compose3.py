"""Needle reel v3 compositor: frames + counter + VO-synced captions + end card + synthesized sound design.
python3 compose3.py FRAMES_DIR OUT.mp4 [--stills DIR] [--only k0,k1] [--noaudio]
Frames: FRAMES_DIR/k0000.png (540x960 renders; hold frames that were skipped are rebuilt from the
neighbouring renders with a matched 2D zoom + crossfade). Writes OUT.mp4 (video + sound design, no voice)
and OUT.timing.json (where the voiceover parts go; the voice is mixed in afterwards)."""
import sys, os, json, math, subprocess, tempfile, glob
import numpy as np
from PIL import Image, ImageDraw, ImageFilter
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(HERE))
import timeline3 as T
import tablio_meme as tm
import tablio_meme_audio as au

W, H, FPS = 1080, 1920, T.FPS
EMERALD = (16, 185, 129)
a = sys.argv[1:]; fdir, out = a[0], a[1]
stills = a[a.index('--stills') + 1] if '--stills' in a else None
only = tuple(map(int, a[a.index('--only') + 1].split(','))) if '--only' in a else None
if stills: os.makedirs(stills, exist_ok=True)

# ---------------------------------------------------------------- voiceover timing (ElevenLabs Brian take, scribe words)
VO_WORDS = [("You", 0.0, 0.16), ("just", 0.24, 0.32), ("spent", 0.4, 0.72), ("seven", 0.8, 1.12), ("seconds", 1.28, 1.68),
            ("watching", 1.76, 2.0), ("a", 2.08, 2.12), ("needle", 2.16, 2.4), ("fall.", 2.48, 3.2),
            ("Give", 3.28, 3.36), ("us", 3.44, 3.52), ("a", 3.6, 3.64), ("few", 3.68, 3.84), ("more,", 3.92, 4.48),
            ("and", 4.52, 4.56), ("we'll", 4.64, 4.8), ("give", 4.88, 4.96), ("you", 5.08, 5.2), ("hours", 5.4, 5.6), ("back.", 5.68, 6.0),
            ("Tablio", 6.48, 7.04), ("turns", 7.16, 7.36), ("tables", 7.44, 7.76), ("from", 7.88, 8.0), ("PDFs,", 8.08, 8.8),
            ("screenshots", 8.88, 9.52), ("and", 9.56, 9.6), ("photos", 9.76, 10.24), ("into", 10.4, 10.64), ("clean", 10.72, 10.96),
            ("Excel", 11.12, 11.28), ("sheets.", 11.36, 12.24),
            ("Now...", 12.4, 13.12), ("back", 13.2, 13.28), ("to", 13.32, 13.36), ("the", 13.44, 13.48), ("needle.", 13.52, 14.32),
            ("Comment", 14.52, 14.72), ("PDF,", 14.8, 15.52), ("and", 15.6, 15.68), ("we'll", 15.72, 15.92), ("DM", 16.0, 16.24),
            ("you", 16.32, 16.4), ("the", 16.48, 16.56), ("free", 16.64, 16.72), ("guide.", 16.8, 17.44)]
VO_A = 7.15                       # part A (lines 1-4) starts here: the counter froze at 7.0 s
VO_SPLIT = 14.42                  # between "needle." and "Comment" (refined by silencedetect at mix time)
END_START = T.NF / FPS            # 23.467 s
VO_B = END_START + 0.35           # part B ("Comment PDF...") on the end card
END_DUR = 4.13
TOTAL = END_START + END_DUR
def gt(i):                        # global start/end of word i
    w, s, e = VO_WORDS[i]
    off = VO_A if i < 37 else VO_B - VO_WORDS[37][1]
    return s + off, e + off

# on-screen lines: (first word, last word, display words, accent display-word indices)
LINES = [(0, 8, "You just spent 7 seconds watching a needle fall.".split(), {3, 4}),
         (9, 19, "Give us a few more, and we'll give you hours back.".split(), {9, 10}),
         (20, 31, "Tablio turns tables from PDFs, screenshots and photos into clean Excel sheets.".split(), {0, 9, 10, 11}),
         (32, 36, "Now... back to the needle.".split(), set())]
LWIN = []
for li, (w0, w1, words, acc) in enumerate(LINES):
    s = gt(w0)[0] - 0.06
    e = gt(LINES[li + 1][0])[0] - 0.10 if li + 1 < len(LINES) else T.KP / FPS
    LWIN.append((s, e))

# ---------------------------------------------------------------- picture
RF = sorted(int(os.path.basename(p)[1:5]) for p in glob.glob(os.path.join(fdir, 'k*.png')))
RFS = set(RF)
_cache = {}
def load(k):
    if k not in _cache:
        if len(_cache) > 6: _cache.pop(next(iter(_cache)))
        _cache[k] = Image.open(os.path.join(fdir, f'k{k:04d}.png')).convert('RGB')
    return _cache[k]

def zoomed(im, s):
    """zoom about the centre by s (s>1 crops in). Returns image + validity mask."""
    w, h = im.size; cx, cy = w / 2, h / 2
    data = (1 / s, 0, cx - cx / s, 0, 1 / s, cy - cy / s)
    z = im.transform((w, h), Image.AFFINE, data, resample=Image.BICUBIC)
    m = Image.new('L', (w, h), 255).transform((w, h), Image.AFFINE, data, resample=Image.BILINEAR)
    return z, m

def base(k):
    if k in RFS: im = load(k)
    else:
        lo = max(x for x in RF if x < k); hi = min(x for x in RF if x > k)
        w = (k - lo) / (hi - lo); hk = T.frame_h(k)
        A, _ = zoomed(load(lo), T.frame_h(lo) / hk)
        B, mb = zoomed(load(hi), T.frame_h(hi) / hk)
        Bf = Image.composite(B, A, mb)
        im = Image.blend(A, Bf, w)
    im = im.resize((W, H), Image.LANCZOS)
    return im.filter(ImageFilter.UnsharpMask(radius=2.2, percent=55, threshold=2))

yy, xx = np.mgrid[0:H, 0:W]
dd = np.sqrt(((xx - W / 2) / (W * 0.62)) ** 2 + ((yy - H / 2) / (H * 0.62)) ** 2)
VIG = np.clip(1 - 0.30 * np.clip(dd - 0.45, 0, 1) ** 1.7, 0, 1)[..., None].astype(np.float32)
from scipy.ndimage import gaussian_filter
def _grain(seed):
    g = gaussian_filter(np.random.default_rng(seed).normal(0, 1, (H, W)), 0.75)
    return (g / g.std() * 2.6).astype(np.float32)[..., None]
GRAIN = [_grain(s) for s in range(10)]   # fine, slightly soft film grain (compresses far better than per-pixel noise)
def finish(im, k):
    arr = np.asarray(im).astype(np.float32) * VIG + GRAIN[k % 10]
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))

# ---------------------------------------------------------------- counter (fixed at screen centre)
DIG = tm.mont(150, 800); DW = max(DIG.getlength(str(d)) for d in range(10)); LAB = tm.inter(27, 'Bold')
CY = 940
change = {}
prev = None
for k in range(T.NF):
    n = T.counter(k)
    if n != prev: change[k] = n
    prev = n
def counter_layer(k):
    n = T.counter(k)
    if k >= T.KP: alpha = max(0.0, 1 - (k - T.KP - 2) / 8) if k > T.KP + 2 else 1.0
    else: alpha = 1.0
    if alpha <= 0: return None
    L = Image.new('RGBA', (W, H), (0, 0, 0, 0)); d = ImageDraw.Draw(L)
    s = str(n); x0 = W / 2 - DW * len(s) / 2
    lab = 'FRAME TO CONTACT' if n == 1 else 'FRAMES TO CONTACT'
    sp = 7; tot = sum(LAB.getlength(c) for c in lab) + sp * (len(lab) - 1)
    def draw(dr, fill_d, fill_l, off=(0, 0)):
        for i, ch in enumerate(s):
            dr.text((x0 + DW * i + DW / 2 + off[0], CY + off[1]), ch, font=DIG, fill=fill_d, anchor='mm')
        lx = W / 2 - tot / 2 + off[0]
        for c in lab:
            dr.text((lx, CY + 100 + off[1]), c, font=LAB, fill=fill_l, anchor='lm'); lx += LAB.getlength(c) + sp
    sh = Image.new('RGBA', (W, H), (0, 0, 0, 0)); draw(ImageDraw.Draw(sh), (0, 0, 0, 170), (0, 0, 0, 170), (0, 4))
    sh = sh.filter(ImageFilter.GaussianBlur(9)); L.alpha_composite(sh)
    draw(d, (255, 255, 255, 255), (238, 238, 238, 235))
    # punch on each tick once the counter is slow enough to read, and on contact
    last = max([kk for kk in change if kk <= k] or [0]); age = k - last
    sc = 1.0
    if n <= 30 and age < 6 and last > 0: sc = 1 + 0.07 * math.exp(-age / 1.6)
    if k >= T.KP: sc = 1 + 0.22 * math.exp(-(k - T.KP) / 3)
    if sc != 1:
        L2 = L.resize((int(W * sc), int(H * sc)), Image.BICUBIC)
        ox, oy = int((L2.width - W) / 2), int(CY * sc - CY)
        L = L2.crop((ox, oy, ox + W, oy + H))
    if alpha < 1: L.putalpha(L.getchannel('A').point(lambda v: int(v * alpha)))
    return L

# ---------------------------------------------------------------- captions: word-by-word, synced to the voice
CF = 74
TF = tm.mont(CF, 800)
def wrap(words, maxw=930):
    rows, cur = [], []
    for w in words:
        if TF.getlength(' '.join(cur + [w])) <= maxw: cur.append(w)
        else: rows.append(cur); cur = [w]
    return rows + [cur]
def caption(t):
    for li, (w0, w1, words, acc) in enumerate(LINES):
        s, e = LWIN[li]
        if not (s <= t < e + 0.2): continue
        ex = max(0.0, (t - e) / 0.2)
        rows = wrap(words); lh = 90
        L = Image.new('RGBA', (W, H), (0, 0, 0, 0)); sh = Image.new('RGBA', (W, H), (0, 0, 0, 0))
        y0 = 372 - lh * len(rows) / 2 - 50 * ex ** 2
        wi = 0
        for r, row in enumerate(rows):
            x = W / 2 - TF.getlength(' '.join(row)) / 2; y = y0 + r * lh
            for w in row:
                ws = gt(w0 + min(wi, w1 - w0))[0] - 0.05
                tw = t - ws
                if tw >= 0:
                    p = min(1.0, tw / 0.13)
                    scl = 1 + 0.40 * (1 - p) ** 3
                    al = p * (1 - ex)
                    f = tm.mont(int(CF * scl), 800)
                    cx, cy = x + TF.getlength(w) / 2, y + 45
                    ImageDraw.Draw(sh).text((cx, cy + 4), w, font=f, fill=(0, 0, 0, int(190 * al)), anchor='mm')
                    ImageDraw.Draw(L).text((cx, cy), w, font=f, fill=(EMERALD if wi in acc else (255, 255, 255)) + (int(255 * al),), anchor='mm')
                x += TF.getlength(w + ' '); wi += 1
        sh = sh.filter(ImageFilter.GaussianBlur(7)); sh.alpha_composite(L)
        return sh
    return None

# ---------------------------------------------------------------- render video
tmp = tempfile.mkdtemp(prefix='needle3_'); vid = f'{tmp}/v.mp4'
REUSE = a[a.index('--reuse') + 1] if '--reuse' in a else None
ff = None if REUSE else subprocess.Popen(['ffmpeg', '-y', '-v', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{W}x{H}', '-r', str(FPS), '-i', '-',
                       '-c:v', 'libx264', '-preset', 'slow', '-crf', '19', '-maxrate', '16M', '-bufsize', '32M', '-pix_fmt', 'yuv420p', '-profile:v', 'high', vid], stdin=subprocess.PIPE)
SNAP = {0: 'a000', 30: 'a030', 90: 'a090', 133: 'a133_n5', 171: 'a171_n2', 209: 'a209', 230: 'b230_l1', 330: 'b330_l2', 470: 'b470_l3',
        600: 'b600_now', 640: 'b640', 650: 'c650_contact', 653: 'c653_dent', 657: 'c657', 662: 'c662', 672: 'c672', 690: 'c690', 703: 'c703'}
nf = 0
ks = range(T.NF) if not only else range(only[0], only[1] + 1)
if REUSE: ks = []
for k in ks:
    t = k / FPS
    fr = finish(base(k), k).convert('RGBA')
    if T.KP + T.DENT <= k < T.KP + T.DENT + 2:
        fr = Image.blend(fr, Image.new('RGBA', (W, H), (255, 255, 255, 255)), 0.14 if k == T.KP + T.DENT else 0.06)
    cl = counter_layer(k)
    if cl: fr.alpha_composite(cl)
    cp = caption(t)
    if cp: fr.alpha_composite(cp)
    if stills and k in SNAP: fr.convert('RGB').save(f'{stills}/{SNAP[k]}.png')
    ff.stdin.write(fr.convert('RGB').tobytes()); nf += 1
if not only and not REUSE:
    ne = int(round(END_DUR * FPS))
    for j in range(ne):
        im = tm.end_card('PDF', j / FPS)
        if stills and j in (12, ne - 1): im.save(f'{stills}/e_end_{j}.png')
        ff.stdin.write(im.tobytes()); nf += 1
if ff: ff.stdin.close(); ff.wait()
dur = nf / FPS
if REUSE:
    subprocess.run(['ffmpeg', '-y', '-v', 'error', '-i', REUSE, '-map', '0:v', '-c', 'copy', vid], check=True); dur = T.NF / FPS + int(round(END_DUR * FPS)) / FPS
if only or '--noaudio' in a:
    os.replace(vid, out); print('frames', nf); sys.exit()

# ---------------------------------------------------------------- sound design (all synthesized)
SR = au.SR; n = int(dur * SR); rng = np.random.default_rng(11)
def at(t): return int(t * SR)
def add(buf, t0, x, g=1.0):
    s0 = at(t0)
    if s0 >= len(buf): return
    m = min(len(x), len(buf) - s0); buf[s0:s0 + m] += x[:m] * g
bed = np.zeros(n); hits = np.zeros(n)
tt = np.arange(n) / SR
tf = T.KF / FPS; tc = T.KP / FPS; trup = (T.KP + T.DENT) / FPS

# 1) fall: whoosh, slow-motion downshift tied to the counter speed, mechanical counter ticks, heartbeat
rate = np.array([T.N(k) - T.N(k + 1) for k in range(T.KF + 1)]); rate = rate / rate[0]
r_t = np.interp(tt, np.arange(T.KF + 1) / FPS, rate, right=0.0)
f_dn = 48 + 260 * r_t ** 0.55
ph = 2 * np.pi * np.cumsum(f_dn) / SR
fall_win = (tt < tf).astype(float) * np.clip(tt / 0.05, 0, 1)
saw = sum(np.sin(ph * h) / h for h in range(1, 7))
down = au.lp(saw, 1400) * (0.6 + 0.4 * np.clip(tt / tf, 0, 1)) * fall_win
bed += au.norm(down, 0.45)
wh = au.bp(rng.uniform(-1, 1, n), 500, 4000) * np.exp(-tt / 0.6) * (tt < 2.5)
bed += au.norm(wh, 0.6)
m0 = int(0.9 * SR); x0 = np.arange(m0) / SR
add(hits, 0.0, np.sin(2 * np.pi * (60 * np.exp(-x0 / 0.25) + 32) * x0) * np.exp(-x0 / 0.3) * np.minimum(1, x0 / 0.004), 0.55)
drone = (np.sin(2 * np.pi * 41 * tt) + 0.5 * np.sin(2 * np.pi * 82.3 * tt)) * np.clip((tt - 1.5) / 5.5, 0, 1) ** 1.5 * (tt < tf)
bed += drone * 0.35
def tick(fhz, dec=0.010, ln=0.035):
    m = int(ln * SR); x = np.arange(m) / SR
    return (np.sin(2 * np.pi * fhz * x) * 0.8 + au.bp(rng.uniform(-1, 1, m), 1800, 7000) * 0.6) * np.exp(-x / dec)
for k, nn in change.items():
    if k == 0 or k > T.KF: continue
    if nn > 30: add(hits, k / FPS, tick(2400, 0.004, 0.012), 0.26)
    else: add(hits, k / FPS, tick(1900 + 40 * (30 - nn)), 0.30 + 0.35 * (30 - nn) / 29)
hb = 3.0
while hb < tf - 0.25:
    for off, g in ((0.0, 1.0), (0.17, 0.65)):
        m = int(0.2 * SR); x = np.arange(m) / SR
        add(hits, hb + off, np.sin(2 * np.pi * (58 - 22 * x / 0.2) * x) * np.exp(-x / 0.06), 0.55 * g)
    hb += 0.55 + 0.45 * ((hb - 3.0) / (tf - 3.0)) ** 1.5

# 2) the freeze at 7.0 s: tape-stop + soft sub hit + a held shimmer; quiet suspended bed under the voice
m = int(0.45 * SR); x = np.arange(m) / SR
stop = np.sin(2 * np.pi * np.cumsum(110 * (1 - x / 0.45) ** 2) / SR) * (1 - x / 0.45)
add(hits, tf - 0.02, stop, 0.35)
m = int(1.6 * SR); x = np.arange(m) / SR
add(hits, tf, np.sin(2 * np.pi * (52 * np.exp(-x / 0.5) + 30) * x) * np.exp(-x / 0.45), 0.7)
shim = (np.sin(2 * np.pi * 2900 * x) + np.sin(2 * np.pi * 3047 * x)) * np.exp(-x / 0.9)
add(hits, tf, shim, 0.05)
hold = (tt >= tf) & (tt < tc - 0.12)
hfade = np.clip((tt - tf) / 0.8, 0, 1)
sub = np.sin(2 * np.pi * 36 * tt) * 0.5 + np.sin(2 * np.pi * 72.4 * tt) * 0.12
air = au.bp(rng.uniform(-1, 1, n), 250, 900) * (0.6 + 0.4 * np.sin(2 * np.pi * 0.23 * tt))
tone = np.sin(2 * np.pi * 1560 * tt) * (0.5 + 0.5 * np.sin(2 * np.pi * 0.7 * tt)) * 0.02
bed += (sub * 0.32 + au.norm(air, 0.10) + tone) * hold * hfade

# 3) "Now..." -> riser, hard cut to silence, a rubbery creak as the latex dents, then the slow-motion pop
t_now = gt(32)[0]; t_cut = tc - 0.07
rw = (tt >= t_now) & (tt < t_cut); rp = np.clip((tt - t_now) / (t_cut - t_now), 0, 1)
noise = rng.uniform(-1, 1, n)
riser = (au.bp(noise, 500, 6000) * rp ** 2.2 * 0.5 + np.sin(2 * np.pi * np.cumsum(90 + 330 * rp ** 1.6) / SR) * rp ** 1.5 * 0.35) * rw
bed += riser * 0.75
m = int((trup - tc + 0.02) * SR); x = np.arange(m) / SR
creak = np.sin(2 * np.pi * np.cumsum(520 + 380 * x / x[-1]) / SR) * (0.6 + 0.4 * np.sign(np.sin(2 * np.pi * 70 * x))) * np.minimum(1, x / 0.01)
add(hits, tc, au.lp(creak, 3000), 0.18)
m = int(2.6 * SR); x = np.arange(m) / SR
crack = au.hp(rng.uniform(-1, 1, m), 1200) * np.exp(-x / 0.035)
body = au.lp(rng.uniform(-1, 1, m), 1100) * np.exp(-x / 0.30)
thump = np.sin(2 * np.pi * (75 * np.exp(-x / 0.35) + 27) * x) * np.exp(-x / 0.55)
rumble = au.lp(rng.uniform(-1, 1, m), 150) * np.exp(-x / 1.0)
flutter = au.bp(rng.uniform(-1, 1, m), 300, 2500) * (0.5 + 0.5 * np.sin(2 * np.pi * 28 * x)) * np.exp(-((x - 0.25) / 0.25) ** 2)
body2 = au.bp(rng.uniform(-1, 1, m), 160, 2600) * np.exp(-x / 0.45) * np.minimum(1, x / 0.002)
pop = au.norm(crack) * 0.9 + au.norm(body) * 0.5 + au.norm(body2) * 0.8 + au.norm(thump) * 1.0 + au.norm(rumble) * 0.45 + au.norm(flutter) * 0.12
pop = np.tanh(2.6 * au.norm(pop)) / np.tanh(2.6)          # dense, saturated: loud without a lone spike
add(hits, trup, pop, 2.2)
whoosh = au.bp(rng.uniform(-1, 1, m), 200, 3000) * np.exp(-x / 0.5) * np.minimum(1, x / 0.03)
add(hits, trup + 0.02, au.norm(whoosh), 0.28)
# 4) release: a warm, quiet major chord swells as the tension lets go, then the end-card ding
rel = (tt >= trup + 0.2)
rp2 = np.clip((tt - trup - 0.2) / 1.4, 0, 1) * np.clip((TOTAL - 0.3 - tt) / 1.2, 0, 1)
chord = sum(np.sin(2 * np.pi * f * tt + i) for i, f in enumerate((130.81, 164.81, 196.0, 261.63, 329.63)))
bed += au.lp(chord, 1800) * rp2 * rel * 0.05
ding = au.sfx_ding(); add(hits, END_START + 0.12, ding, 0.38)

# hard silence right before contact (the beat before the pop)
gate = np.ones(n); g0, g1 = at(t_cut), at(tc)
gate[g0:g1] = 0.0; gate[g0 - 240:g0] = np.linspace(1, 0, 240)
bed *= gate
# duck the beds under the voice (the voice is mixed in later at these times)
act = np.zeros(n)
for i in range(len(VO_WORDS)):
    s, e = gt(i); act[at(s - 0.08):at(e + 0.12)] = 1
k_ = int(0.25 * SR); kern = np.ones(k_) / k_
act = np.clip(np.convolve(act, kern, 'same') * 1.6, 0, 1)
duck = 1 - 0.55 * act
mix = bed * duck + hits * (1 - 0.35 * act)
# gentle look-ahead peak limiting so the clicks and the pop crack don't dictate the level (PLR ~15 dB)
from scipy.ndimage import maximum_filter1d, minimum_filter1d, uniform_filter1d
import pyloudnorm as pyln
lf = pyln.Meter(SR).integrated_loudness(mix[:at(tf)])
thr = 10 ** ((lf + 15.0) / 20)
env = maximum_filter1d(np.abs(mix), int(0.004 * SR))
thr_t = np.full(n, thr); thr_t[at(trup - 0.01):at(trup + 1.2)] *= 10 ** (12 / 20)   # let the pop stand ~12 dB proud
g = np.minimum(1.0, thr_t / (env + 1e-9))
g = uniform_filter1d(minimum_filter1d(g, int(0.03 * SR)), int(0.012 * SR))
mix = mix * g
print('fx limiter: fall', round(lf, 1), 'LUFS, max reduction', round(-20 * np.log10(g.min()), 1), 'dB')
fx = f'{tmp}/fx.wav'; au.wavfile.write(fx, SR, (au.norm(mix, 0.89) * 32767).astype(np.int16))
subprocess.run(['ffmpeg', '-y', '-v', 'error', '-i', vid, '-i', fx, '-map', '0:v', '-map', '1:a', '-c:v', 'copy',
                '-c:a', 'aac', '-b:a', '256k', '-ar', '48000', '-t', f'{dur:.3f}', '-movflags', '+faststart', out], check=True)
json.dump({'vo_a_start': VO_A, 'vo_split': VO_SPLIT, 'vo_b_start': VO_B, 'vo_b_word_start': VO_WORDS[37][1],
           'contact': tc, 'rupture': trup, 'end_card': END_START, 'total': dur}, open(out + '.timing.json', 'w'), indent=1)
subprocess.run(['rm', '-rf', tmp]); print('duration', dur)
