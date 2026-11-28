"""Needle reel v2 compositor. Frames: FRAMES_DIR/0001..0486.png (k = file-1; contact at k = 450).
python3 compose2.py FRAMES_DIR OUT.mp4 [--vo vo.mp3] [--timing timing.json] [--stills DIR] [--only k0,k1]
timing.json may set: vo_start, lines [[s,e] x3], end_card, end."""
import sys, os, json, math, subprocess, tempfile
import numpy as np
from PIL import Image, ImageDraw, ImageFilter
sys.path.insert(0, '/home/claude/tablio-reels/scripts')
import tablio_meme as tm
import tablio_meme_audio as au

W, H, FPS = 1080, 1920, 30
C, NF = 450, 486
EMERALD = (16, 185, 129); CORAL = (255, 77, 77)
LINES = [("You just watched a needle fall for 7 seconds.", "7 seconds."),
         ("Give us a few more, and stop wasting yours on tables.", "yours"),
         ("Tablio turns tables in PDFs, screenshots and photos into clean Excel sheets.", "clean Excel sheets.")]
T = {"vo_start": 7.0, "lines": [[7.0, 9.6], [9.6, 12.2], [12.2, 14.95]], "end_card": NF / FPS, "end": NF / FPS + 2.2}
a = sys.argv[1:]; fdir, out = a[0], a[1]
vo = a[a.index('--vo') + 1] if '--vo' in a else None
if '--timing' in a: T.update(json.load(open(a[a.index('--timing') + 1])))
stills = a[a.index('--stills') + 1] if '--stills' in a else None
only = tuple(map(int, a[a.index('--only') + 1].split(','))) if '--only' in a else None
if stills: os.makedirs(stills, exist_ok=True)
mont, inter = tm.mont, tm.inter

# ---------------------------------------------------------------- helpers
VIG = None
def finish(im, seed):
    global VIG
    if VIG is None:
        y, x = np.mgrid[0:H, 0:W]
        d = np.sqrt(((x - W / 2) / (W * 0.62)) ** 2 + ((y - H / 2) / (H * 0.62)) ** 2)
        VIG = np.clip(1 - 0.42 * np.clip(d - 0.35, 0, 1) ** 1.6, 0, 1)[..., None]
    arr = np.asarray(im).astype(np.float32) * VIG
    arr += np.random.default_rng(seed).normal(0, 5, arr.shape[:2])[..., None]
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))

def base(k):
    im = Image.open(os.path.join(fdir, f'{k + 1:04d}.png')).convert('RGB').resize((W, H), Image.LANCZOS)
    return im.filter(ImageFilter.UnsharpMask(radius=2, percent=60, threshold=2))

DIG = mont(150, 800); DW = max(DIG.getlength(str(d)) for d in range(10)); LAB = inter(26, 'Bold')
CY = 940
def counter(k):
    n = max(0, C - k)
    if k <= 420: alpha = 1.0
    elif k < C: alpha = 1 - 0.3 * (k - 420) / 30
    elif k == C: alpha = 1.0
    else: alpha = max(0, 1 - (k - C) / 8)
    if alpha <= 0: return None
    tension = max(0, (40 - n) / 40) if n > 0 else 1
    col = tuple(int(255 + (c - 255) * min(1, tension * 1.4)) for c in CORAL)
    L = Image.new('RGBA', (W, H), (0, 0, 0, 0)); d = ImageDraw.Draw(L)
    s = str(n); x0 = W / 2 - DW * len(s) / 2
    for i, ch in enumerate(s):
        cx = x0 + DW * i + DW / 2
        d.text((cx + 3, CY + 5), ch, font=DIG, fill=(0, 0, 0, 150), anchor='mm')
        d.text((cx, CY), ch, font=DIG, fill=col + (255,), anchor='mm')
    lab, sp = 'FRAMES UNTIL CONTACT', 6
    tot = sum(LAB.getlength(c) for c in lab) + sp * (len(lab) - 1); lx = W / 2 - tot / 2
    for c in lab:
        d.text((lx + 2, CY + 98), c, font=LAB, fill=(0, 0, 0, 140), anchor='lm')
        d.text((lx, CY + 96), c, font=LAB, fill=(240, 240, 240, 225), anchor='lm'); lx += LAB.getlength(c) + sp
    sc = 1.0
    if 0 < n <= 40 and k % 2: sc = 1 + 0.03 * tension
    if k >= C: sc = 1 + 0.25 * math.exp(-(k - C) / 3)
    if sc != 1:
        L2 = L.resize((int(W * sc), int(H * sc)), Image.BICUBIC)
        ox, oy = int((L2.width - W) / 2), int(CY * sc - CY)
        L = L2.crop((ox, oy, ox + W, oy + H))
    if alpha < 1: L.putalpha(L.getchannel('A').point(lambda v: int(v * alpha)))
    return L

TF = mont(76, 800)
def wrap(words, maxw=930):
    lines, cur = [], []
    for w in words:
        if TF.getlength(' '.join(cur + [w])) <= maxw: cur.append(w)
        else: lines.append(cur); cur = [w]
    return lines + [cur]

def kinetic(li, t):
    """word-by-word punch-in; exit: slide up + fade."""
    s, e = T['lines'][li]
    if not (s <= t < e + 0.18): return None
    text, accent = LINES[li]; words = text.split()
    a0 = text.find(accent); acc_idx = set()
    pos = 0
    for i, w in enumerate(words):
        idx = text.find(w, pos); pos = idx + len(w)
        if a0 <= idx < a0 + len(accent): acc_idx.add(i)
    rows = wrap(words)
    step = min(0.16, (e - s) * 0.55 / len(words))
    exit_p = max(0, (t - e) / 0.18)
    L = Image.new('RGBA', (W, H), (0, 0, 0, 0))
    lh = 92; y0 = 400 - lh * len(rows) / 2 - 60 * exit_p ** 2
    wi = 0
    for r, row in enumerate(rows):
        x = W / 2 - TF.getlength(' '.join(row)) / 2; y = y0 + r * lh
        for w in row:
            tw = t - (s + wi * step)
            if tw >= 0:
                p = min(1, tw / 0.14)
                sc = 1 + 0.45 * (1 - p) ** 3 - 0.06 * math.sin(min(1, tw / 0.22) * math.pi) * (p >= 1)
                al = p * (1 - exit_p)
                col = EMERALD if wi in acc_idx else (255, 255, 255)
                ww = TF.getlength(w)
                f = mont(int(76 * sc), 800)
                cx, cy = x + ww / 2, y + 46
                ImageDraw.Draw(L).text((cx + 3, cy + 5), w, font=f, fill=(0, 0, 0, int(170 * al)), anchor='mm')
                ImageDraw.Draw(L).text((cx, cy), w, font=f, fill=col + (int(255 * al),), anchor='mm')
            x += TF.getlength(w + ' '); wi += 1
    return L

# ---------------------------------------------------------------- video
tmp = tempfile.mkdtemp(prefix='needle2_'); vid = f'{tmp}/v.mp4'
ff = subprocess.Popen(['ffmpeg', '-y', '-v', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{W}x{H}', '-r', str(FPS), '-i', '-',
                       '-c:v', 'libx264', '-preset', 'slow', '-crf', '18', '-pix_fmt', 'yuv420p', '-profile:v', 'high', vid], stdin=subprocess.PIPE)
nf = 0
SNAP = {0: 'a000', 150: 'a150', 230: 'b230_line1', 330: 'b330_line2', 420: 'b420_line3', 440: 'c440', 449: 'c449', 450: 'c450_contact', 454: 'd454', 462: 'd462', 475: 'd475', 485: 'd485'}
rng_k = range(NF) if not only else range(only[0], only[1] + 1)
for k in rng_k:
    t = k / FPS
    fr = finish(base(k), k).convert('RGBA')
    if k == C:                                    # contact flash
        fr = Image.blend(fr, Image.new('RGBA', (W, H), (255, 255, 255, 255)), 0.18)
    cl = counter(k)
    if cl: fr.alpha_composite(cl)
    for li in range(3):
        kl = kinetic(li, t)
        if kl: fr.alpha_composite(kl)
    if stills and k in SNAP: fr.save(f'{stills}/{SNAP[k]}.png')
    ff.stdin.write(fr.convert('RGB').tobytes()); nf += 1
if not only:
    ne = int(round((T['end'] - T['end_card']) * FPS))
    for j in range(ne):
        im = tm.end_card('PDF', j / FPS)
        if stills and j == ne - 1: im.save(f'{stills}/e_end.png')
        ff.stdin.write(im.tobytes()); nf += 1
ff.stdin.close(); ff.wait()
dur = nf / FPS
if only:
    os.replace(vid, out); print('preview frames', nf); sys.exit()

# ---------------------------------------------------------------- sound
SR = au.SR; n = int(dur * SR); mix = np.zeros(n); rng = np.random.default_rng(5)
tc = C / FPS; nT = int(tc * SR); t = np.arange(nT) / SR
f0 = 40 + 18 * (t / tc) ** 2
ph = 2 * np.pi * np.cumsum(f0) / SR
drone = (np.sin(ph) + 0.5 * np.sin(2 * ph) + 0.25 * np.sin(3.01 * ph)) * (0.3 + 0.7 * (t / tc) ** 1.4)
air = au.bp(rng.uniform(-1, 1, nT), 300, 2500) * (t / tc) ** 3
whine = np.sin(2 * np.pi * np.cumsum(2400 + 1200 * (t / tc) ** 2) / SR) * 0.05 * (t / tc) ** 4
mix[:nT] += au.norm(drone, 0.5) + au.norm(air, 0.15) + whine
def tick(fhz, d=0.012):
    m = int(0.03 * SR); tt = np.arange(m) / SR
    return (np.sin(2 * np.pi * fhz * tt) + 0.5 * au.bp(rng.uniform(-1, 1, m), 2000, 8000)) * np.exp(-tt / d)
k = 0
while k < C:
    left = C - k
    step = 15 if left > 240 else 10 if left > 120 else 6 if left > 60 else 4 if left > 25 else 2
    s0 = int(k / FPS * SR); tk = tick(2800 + 900 * (1 - left / C)) * (0.3 + 0.45 * (1 - left / C))
    mix[s0:s0 + len(tk)] += tk
    k += step
hb = 8.5
while hb < tc - 0.1:
    for off, g in ((0, 1.0), (0.16, 0.7)):
        s0 = int((hb + off) * SR); m = int(0.18 * SR); tt = np.arange(m) / SR
        mix[s0:s0 + m] += (np.sin(2 * np.pi * (55 - 20 * tt / 0.18) * tt) * np.exp(-tt / 0.06) * g * 0.9)[:max(0, n - s0)]
    hb += max(0.42, 0.75 - 0.05 * (hb - 8.5))
# 120 ms of silence before contact, then a slow-motion pop
pre = int((tc - 0.12) * SR); mix[pre:nT] *= np.linspace(1, 0, nT - pre) ** 3
m = int(1.4 * SR); tt = np.arange(m) / SR
crack = au.hp(rng.uniform(-1, 1, m), 900) * np.exp(-tt / 0.05)
body = au.lp(rng.uniform(-1, 1, m), 900) * np.exp(-tt / 0.35)
thump = np.sin(2 * np.pi * (70 * np.exp(-tt / 0.4) + 28) * tt) * np.exp(-tt / 0.5)
rumble = au.lp(rng.uniform(-1, 1, m), 160) * np.exp(-tt / 0.9)
pop = au.norm(crack, 1.0) * 0.9 + au.norm(body, 1.0) * 0.6 + au.norm(thump, 1.0) * 1.0 + au.norm(rumble, 1.0) * 0.5
mix[nT:nT + m] += pop[:max(0, n - nT)] * 1.6
ding = au.sfx_ding(); s0 = int((T['end_card'] + 0.15) * SR); mix[s0:s0 + len(ding)] += 0.45 * ding[:max(0, n - s0)]
fx = f'{tmp}/fx.wav'; au.wavfile.write(fx, SR, (au.norm(mix, 0.9) * 32767).astype(np.int16))
mixf = fx
if vo:
    mixf = f'{tmp}/mix.wav'
    vs = int(T['vo_start'] * 1000)
    subprocess.run(['ffmpeg', '-y', '-v', 'error', '-i', fx, '-i', vo, '-filter_complex',
                    f"[1:a]aresample=48000,pan=mono|c0=c0,adelay={vs},apad[v];[0:a]volume=0.5[f];[f][v]amix=inputs=2:duration=first:normalize=0[m]",
                    '-map', '[m]', '-ar', '48000', mixf], check=True)
meas = subprocess.run(['ffmpeg', '-hide_banner', '-i', mixf, '-af', 'loudnorm=I=-14:TP=-2:LRA=11:print_format=json', '-f', 'null', '-'],
                      capture_output=True, text=True).stderr
js = json.loads(meas[meas.rindex('{'):meas.rindex('}') + 1])
ln = (f"loudnorm=I=-14:TP=-2:LRA=11:measured_I={js['input_i']}:measured_TP={js['input_tp']}:"
      f"measured_LRA={js['input_lra']}:measured_thresh={js['input_thresh']}:offset={js['target_offset']}:linear=true")
subprocess.run(['ffmpeg', '-y', '-v', 'error', '-i', vid, '-i', mixf, '-af', ln, '-map', '0:v', '-map', '1:a', '-c:v', 'copy',
                '-c:a', 'aac', '-b:a', '192k', '-ar', '48000', '-t', f'{dur:.3f}', '-movflags', '+faststart', out], check=True)
subprocess.run(['rm', '-rf', tmp]); print('duration', dur)
