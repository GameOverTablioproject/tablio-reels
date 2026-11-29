#!/usr/bin/env python3
"""Tablio "UGC meme" renderer: copies the account's own hand-made meme reels
("What bro sends the night before the presentation", "Help", "Send to the bro").

Their recipe: shaky, badly focused phone footage of the pain object, a persistent
TikTok-style top text, hard cuts to real reaction clips, the text switching to
"Send this to bro", chaotic meme audio, then a black "Just use TABLIO." card. ~9 s.

What this script makes (all local, nothing copyrighted):
  * the pain shots as fake-real phone footage (a laptop screen filmed with moire,
    glare and focus hunting; a crooked printout with a thumb in frame; a pinch-zoom
    into a crushed screenshot), 1080x1920, 30 fps, no audio
  * the end card, the top-text and "???" overlays (transparent PNG, TikTok Sans)
  * the audio track (synth phonk bed + meme SFX from tablio_meme_audio.py)
  * a vidIQ compose request that cuts real stock cat reactions (Pexels) between them

Usage: python3 tablio_ugc.py spec.json OUTDIR [--base-url URL]
Spec: {"id","kw","bed","data": "survey"|"budget"|{file,title,cols,rows},
       "seq": [{"kind": screen|paper|crushed|clip|localclip|emoji|end, "dur", "sfx", "top", "label", "label_y", ...}]}
  clip      = stock clip cut in by vidIQ compose: "src" (Pexels mp4 URL), "from", "layout" fill|fit (costs vidIQ credits)
  localclip = clip file in this repo: "path" (e.g. broll/cat_stare.mp4), "from", "layout" fill|fit, "lofi" (free, fully local)
  emoji     = fallback reaction: "char" slammed in on black (free, fully local)
  crushed   = "sender" name under the screenshot (default "bro")
With no "clip" shots the reel is finished locally as OUTDIR/final.mp4; otherwise OUTDIR/compose.json is the vidIQ request.
"""
import json, math, os, subprocess, sys, tempfile
import numpy as np, cv2
from PIL import Image, ImageDraw, ImageFont, ImageFilter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import tablio_meme as tm            # wordmark, emoji helpers, fonts
import tablio_meme_audio as audio

W, H, FPS = 1080, 1920, 30
TT = os.path.join(HERE, 'fonts', 'TikTokSans-%d.ttf')
SANS = '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'
SANSB = '/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf'
_f = {}
def font(path, size):
    k = (path, size)
    if k not in _f: _f[k] = ImageFont.truetype(path, size)
    return _f[k]
def tt(size, w=600): return font(TT % w, size)

# ------------------------------------------------------------------ text overlays
def top_text_png(text, y=300, size=60):
    """TikTok 'Classic' look: TikTok Sans semibold, white, thin black outline, top third."""
    lay = Image.new('RGBA', (W, H), (0, 0, 0, 0)); d = ImageDraw.Draw(lay)
    f = tt(size, 600); es = int(size * 1.02)
    lines = tm.wrap(text, f, es, 900)
    asc, desc = f.getmetrics(); lh = int((asc + desc) * 1.06)
    for ln in lines:
        lw = tm.rich_width(ln, f, es); x = W / 2 - lw / 2
        for kind, s in tm.runs(ln):
            if kind == 't':
                d.text((x, y), s, font=f, fill=(255, 255, 255, 255), stroke_width=4, stroke_fill=(0, 0, 0, 255))
                x += f.getlength(s)
            else:
                em = tm.emoji_img(s, es)
                lay.alpha_composite(em, (int(x + es * 0.04), int(y + (asc + desc) / 2 - em.height / 2 + 3)))
                x += es * 1.08
        y += lh
    return lay

def label_png(text, y, size=110):
    lay = Image.new('RGBA', (W, H), (0, 0, 0, 0)); d = ImageDraw.Draw(lay)
    d.text((W / 2, y), text, font=tt(size, 700), fill=(255, 255, 255, 255), stroke_width=6,
           stroke_fill=(0, 0, 0, 255), anchor='mm')
    return lay

# ------------------------------------------------------------------ content
SURVEY = {
    'file': 'survey_results_FINAL (2).xlsx',
    'cols': ['Name', 'Age', 'Phone h/day', 'Sleep h', 'Coffee/day', 'Grade', 'Notes'],
    'rows': [['Anna K.', '21', '5.5', '6.0', '2', 'B', ''], ['Marek', '22', '7.0', '5.5', '3', 'C', 'late'],
             ['Sofia', '20', '4.0', '7.5', '1', 'A', ''], ['Jonas', '23', '6.5', '6.0', '4', 'B', ''],
             ['Lea', '21', '3.5', '8.0', '0', 'A', 'no coffee'], ['Tomas', '22', '8.0', '5.0', '5', 'D', '??'],
             ['Mia', '20', '5.0', '6.5', '2', 'B', ''], ['David', '24', '6.0', '6.0', '3', 'C', ''],
             ['Ella', '21', '4.5', '7.0', '1', 'A', ''], ['Noah', '22', '9.0', '4.5', '6', 'D', 'send help'],
             ['Klara', '20', '5.5', '6.5', '2', 'B', ''], ['Filip', '23', '7.5', '5.5', '4', 'C', ''],
             ['Eva', '21', '3.0', '8.5', '1', 'A', ''], ['Adam', '22', '6.5', '6.0', '3', 'B', ''],
             ['Nina', '20', '4.0', '7.0', '2', 'A', ''], ['Lukas', '24', '8.5', '5.0', '5', 'C', ''],
             ['Sara', '21', '5.0', '6.5', '2', 'B', ''], ['Petr', '22', '7.0', '5.5', '4', 'C', ''],
             ['Julia', '20', '4.5', '7.5', '1', 'A', ''], ['Ondra', '23', '6.0', '6.0', '3', 'B', ''],
             ['Tereza', '21', '5.5', '6.0', '2', 'B', ''], ['Max', '22', '8.0', '5.0', '5', 'D', ''],
             ['Karin', '20', '3.5', '8.0', '1', 'A', ''], ['Viktor', '24', '7.5', '5.5', '4', 'C', '']],
}

BUDGET = {
    'file': 'Q4_budget_FINAL_v7.xlsx', 'title': 'Q4 budget - team costs',
    'cols': ['Item', 'Oct', 'Nov', 'Dec', 'Total', 'Owner', 'Notes'],
    'rows': [['Software', '1,240', '1,240', '1,310', '3,790', 'IT', ''], ['Travel', '2,880', '3,410', '1,950', '8,240', 'Sales', 'check'],
             ['Office', '640', '615', '702', '1,957', 'Ops', ''], ['Freelancers', '4,500', '5,200', '6,100', '15,800', 'Mkt', '??'],
             ['Ads', '3,300', '3,900', '4,750', '11,950', 'Mkt', ''], ['Training', '900', '0', '1,200', '2,100', 'HR', ''],
             ['Hardware', '2,150', '480', '0', '2,630', 'IT', ''], ['Events', '0', '1,800', '2,400', '4,200', 'Mkt', 'xmas'],
             ['Catering', '310', '295', '840', '1,445', 'Ops', ''], ['Licences', '760', '760', '760', '2,280', 'IT', ''],
             ['Consulting', '1,500', '1,500', '0', '3,000', 'Fin', ''], ['Phones', '420', '420', '435', '1,275', 'Ops', ''],
             ['Cloud', '1,890', '2,040', '2,260', '6,190', 'IT', 'up again'], ['Shipping', '530', '610', '1,120', '2,260', 'Ops', ''],
             ['Insurance', '980', '980', '980', '2,940', 'Fin', ''], ['Misc', '210', '345', '190', '745', '-', ''],
             ['Recruiting', '0', '2,500', '0', '2,500', 'HR', ''], ['Subscriptions', '330', '330', '345', '1,005', 'IT', ''],
             ['Coffee', '120', '135', '160', '415', 'Ops', 'essential'], ['Rent', '6,000', '6,000', '6,000', '18,000', 'Fin', ''],
             ['Energy', '840', '910', '1,060', '2,810', 'Ops', ''], ['Legal', '0', '1,200', '0', '1,200', 'Fin', ''],
             ['Gifts', '0', '0', '650', '650', 'HR', ''], ['TOTAL', '29,500', '35,070', '33,212', '97,782', '', '']],
}
DATA = {'survey': SURVEY, 'budget': BUDGET}
def get_data(d):
    if isinstance(d, dict): return d
    return DATA.get(d or 'survey', SURVEY)

def sheet_window(w=1600, h=1000, data=SURVEY, sel=(3, 2)):
    """A generic spreadsheet app window (not any vendor's logo)."""
    im = Image.new('RGB', (w, h), (255, 255, 255)); d = ImageDraw.Draw(im)
    green = (33, 115, 70)
    d.rectangle([0, 0, w, 46], fill=green)
    d.text((w / 2, 23), data['file'], font=font(SANS, 19), fill=(255, 255, 255), anchor='mm')
    for i, c in enumerate([(255, 95, 86), (255, 189, 46), (39, 201, 63)]):
        d.ellipse([16 + i * 26, 15, 32 + i * 26, 31], fill=c)
    d.rectangle([0, 46, w, 150], fill=(243, 243, 243))
    x = 18
    for t in ['File', 'Home', 'Insert', 'Draw', 'Page Layout', 'Formulas', 'Data', 'Review', 'View']:
        f = font(SANSB if t == 'Home' else SANS, 16)
        d.text((x, 58), t, font=f, fill=green if t == 'Home' else (60, 60, 60));
        if t == 'Home': d.line([x, 80, x + f.getlength(t), 80], fill=green, width=3)
        x += f.getlength(t) + 26
    rng = np.random.default_rng(3); x = 18
    while x < w - 80:
        bw = int(rng.integers(26, 70))
        d.rounded_rectangle([x, 96, x + bw, 136], radius=4, fill=(222, 222, 222)); x += bw + int(rng.integers(8, 22))
    d.rectangle([0, 150, w, 186], fill=(255, 255, 255)); d.line([0, 186, w, 186], fill=(212, 212, 212))
    d.rectangle([8, 156, 98, 180], outline=(200, 200, 200)); d.text((18, 159), 'C4', font=font(SANS, 15), fill=(30, 30, 30))
    d.text((116, 158), 'fx', font=font(SANS, 16), fill=(120, 120, 120)); d.text((150, 159), '7', font=font(SANS, 15), fill=(30, 30, 30))
    rh, rnw, top = 30, 48, 186
    widths = [190, 90, 150, 120, 140, 100, 210, 130, 130, 130]
    xs = [rnw]
    for cw in widths: xs.append(xs[-1] + cw)
    d.rectangle([0, top, w, top + 28], fill=(236, 236, 236))
    for i in range(len(widths)):
        d.text(((xs[i] + xs[i + 1]) / 2, top + 14), chr(65 + i), font=font(SANS, 15), fill=(80, 80, 80), anchor='mm')
        d.line([xs[i], top, xs[i], h - 40], fill=(214, 214, 214))
    y0 = top + 28; allrows = [data['cols']] + data['rows']
    for r in range(0, (h - 40 - y0) // rh + 1):
        y = y0 + r * rh
        d.rectangle([0, y, rnw, y + rh], fill=(236, 236, 236))
        d.text((rnw / 2, y + rh / 2), str(r + 1), font=font(SANS, 14), fill=(90, 90, 90), anchor='mm')
        d.line([0, y + rh, w, y + rh], fill=(220, 220, 220))
        if r < len(allrows):
            row = allrows[r]
            if r == 0: d.rectangle([rnw + 1, y + 1, xs[len(row)], y + rh - 1], fill=(226, 239, 218))
            if r in (6, 10): d.rectangle([rnw + 1, y + 1, xs[len(row)], y + rh - 1], fill=(255, 242, 157))
            for c, v in enumerate(row):
                f = font(SANSB if r == 0 else SANS, 16)
                if c == 0 or r == 0 or not v.replace('.', '').isdigit():
                    d.text((xs[c] + 8, y + rh / 2), v, font=f, fill=(25, 25, 25), anchor='lm')
                else:
                    d.text((xs[c + 1] - 8, y + rh / 2), v, font=f, fill=(25, 25, 25), anchor='rm')
    sr, sc = sel
    d.rectangle([xs[sc], y0 + sr * rh, xs[sc + 1], y0 + (sr + 1) * rh], outline=green, width=3)
    d.rectangle([0, h - 40, w, h], fill=(240, 240, 240))
    d.rectangle([60, h - 40, 170, h], fill=(255, 255, 255)); d.text((115, h - 20), 'Sheet1', font=font(SANSB, 15), fill=green, anchor='mm')
    d.text((200, h - 20), 'Sheet2', font=font(SANS, 15), fill=(90, 90, 90), anchor='lm')
    return im

# ------------------------------------------------------------------ camera helpers
def smooth_noise(n, seed, amp, freqs=(0.55, 1.3, 2.7), jitter=0.0):
    rng = np.random.default_rng(seed); t = np.arange(n) / FPS; v = np.zeros(n)
    for f in freqs:
        v += np.sin(2 * np.pi * f * rng.uniform(0.8, 1.25) * t + rng.uniform(0, 6.3)) / len(freqs)
    return amp * v + rng.normal(0, jitter, n)

def shake_mats(n, seed, amp_xy=22, amp_rot=1.1, amp_s=0.02, jitter=1.6):
    tx = smooth_noise(n, seed, amp_xy, jitter=jitter); ty = smooth_noise(n, seed + 1, amp_xy, jitter=jitter)
    rot = smooth_noise(n, seed + 2, amp_rot); sc = 1 + smooth_noise(n, seed + 3, amp_s)
    mats = []
    for i in range(n):
        M = cv2.getRotationMatrix2D((W / 2, H / 2), float(rot[i]), float(sc[i]))
        M[0, 2] += tx[i]; M[1, 2] += ty[i]
        mats.append(np.vstack([M, [0, 0, 1]]))
    return mats, np.hypot(np.diff(tx, prepend=tx[0]), np.diff(ty, prepend=ty[0])), np.arctan2(np.diff(ty, prepend=ty[0]), np.diff(tx, prepend=tx[0]))

def motion_blur(img, length, ang):
    L = int(min(31, max(1, length)))
    if L < 3: return img
    k = np.zeros((L, L), np.float32); c = L // 2
    dx, dy = math.cos(ang), math.sin(ang)
    for i in range(L):
        x = int(round(c + (i - c) * dx)); y = int(round(c + (i - c) * dy))
        k[min(L - 1, max(0, y)), min(L - 1, max(0, x))] = 1
    return cv2.filter2D(img, -1, k / k.sum())

def phone_look(fr, i, seed, blur=2.0, sharpen=0.7, grain=5.0, vig=0.35, warm=0.0):
    """Defocus + phone over-sharpening + tone + grain + vignette. fr: float32 RGB 0..255."""
    if blur > 0.3: fr = cv2.GaussianBlur(fr, (0, 0), blur)
    if sharpen > 0:
        b = cv2.GaussianBlur(fr, (0, 0), 2.2); fr = fr + sharpen * (fr - b)
    fr[..., 0] *= 1 + warm * 0.06; fr[..., 2] *= 1 - warm * 0.06
    rng = np.random.default_rng(seed * 1000 + i)
    g = rng.normal(0, grain, (H // 2, W // 2, 1)).astype(np.float32)
    g = cv2.resize(g, (W, H), interpolation=cv2.INTER_LINEAR)[..., None]
    c = rng.normal(0, grain * 0.5, (H // 4, W // 4, 3)).astype(np.float32)
    fr = fr + g + cv2.resize(c, (W, H), interpolation=cv2.INTER_LINEAR)
    yy, xx = np.ogrid[-1:1:complex(0, H), -1:1:complex(0, W)]
    fr = fr * (1 - vig * np.clip((xx ** 2 * 1.2 + yy ** 2) / 1.8, 0, 1) ** 1.4)[..., None]
    return np.clip(fr, 0, 255)

def keyed(n, pts):
    t = np.arange(n) / FPS; xs, ys = zip(*pts)
    return np.interp(t, xs, ys)

# ------------------------------------------------------------------ shot: laptop screen filmed badly
def shot_screen(dur, seed=1, data=None):
    n = int(round(dur * FPS))
    scr = np.asarray(sheet_window(data=get_data(data)), np.uint8)
    up = 3
    big = np.repeat(np.repeat(scr, up, 0), up, 1).astype(np.float32)
    mask = np.full((up, up, 3), 0.22, np.float32)
    for c in range(3): mask[:, c, c] = 1.0
    mask[up - 1, :, :] *= 0.55
    big *= np.tile(mask, (scr.shape[0], scr.shape[1], 1)) * 1.75
    bz = 60 * up                                    # laptop bezel
    hh, ww = big.shape[:2]
    tex = np.zeros((hh + 2 * bz, ww + 2 * bz, 3), np.float32) + 14
    tex[bz:bz + hh, bz:bz + ww] = big
    th, tw = tex.shape[:2]
    # base camera: phone held upright, close to the screen, angled from lower left
    quad = np.float32([[-120, 260], [2240, 420], [2330, 1840], [-60, 1660]])
    Hb = cv2.getPerspectiveTransform(np.float32([[0, 0], [tw, 0], [tw, th], [0, th]]), quad)
    room = np.zeros((H, W, 3), np.float32)
    room[:] = np.array([38, 33, 30], np.float32)
    yy = np.linspace(0, 1, H)[:, None, None]
    room = room * (0.6 + 0.6 * yy)                  # desk lamp from below-left
    mats, vel, ang = shake_mats(n, seed, amp_xy=26, amp_rot=1.3)
    focus = keyed(n, [(0, 8.5), (0.35, 6.0), (0.6, 1.6), (0.9, 2.2), (1.15, 4.8), (1.4, 2.4), (dur, 2.0)])
    X, Y = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
    out = []
    for i in range(n):
        Hm = mats[i] @ Hb
        fr = cv2.warpPerspective(tex, Hm, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
        m = cv2.warpPerspective(np.ones((th, tw), np.float32), Hm, (W, H), flags=cv2.INTER_LINEAR)
        fr = fr * m[..., None] + room * (1 - m[..., None])
        # reflection of a ceiling light, drifts against the hand
        gx = 520 - (mats[i][0, 2] - W / 2 * (1 - mats[i][0, 0])) * 0.8
        dist = (X - gx) * 0.8 + (Y - 700) * 0.6
        fr += (np.exp(-(dist / 170) ** 2) * 70 * m)[..., None] * np.array([1.0, 1.0, 0.97], np.float32)
        fr[..., 2] *= 1.06; fr[..., 0] *= 0.95       # screens read blue on phones
        fr = np.clip(fr * 1.05 + 6, 0, 255)
        fr = motion_blur(fr, vel[i] * 1.6, ang[i])
        fr = phone_look(fr, i, seed, blur=float(focus[i]), sharpen=0.8, grain=5.5, vig=0.4)
        out.append(fr.astype(np.uint8))
    return out

# ------------------------------------------------------------------ shot: crooked printout + thumb
def printout(w=1240, h=1754, data=SURVEY):
    im = Image.new('RGB', (w, h), (244, 241, 232)); d = ImageDraw.Draw(im)
    d.text((90, 110), data.get('title', 'Group 4 - survey results'), font=font(SANSB, 46), fill=(30, 30, 30))
    d.text((90, 175), 'printed from ' + data['file'], font=font(SANS, 24), fill=(110, 110, 110))
    rows = [data['cols'][:6]] + [r[:6] for r in data['rows']]
    x0, y0, rh = 90, 260, 54
    cw = [max(font(SANSB if r == 0 else SANS, 27).getlength(row[c]) for r, row in enumerate(rows)) + 30 for c in range(len(rows[0]))]
    k = min(1.6, (w - 2 * x0) / sum(cw)); cw = [c * k for c in cw]
    xs = [x0]
    for c in cw: xs.append(xs[-1] + c)
    for r, row in enumerate(rows[:26]):
        y = y0 + r * rh
        if r == 0: d.rectangle([x0, y, xs[-1], y + rh], fill=(215, 215, 210))
        for c, v in enumerate(row):
            d.text((xs[c] + 12, y + rh / 2), v, font=font(SANSB if r == 0 else SANS, 27), fill=(35, 35, 35), anchor='lm')
        d.line([x0, y + rh, xs[-1], y + rh], fill=(150, 150, 150), width=2)
    for x in xs: d.line([x, y0, x, y0 + rh * 26], fill=(150, 150, 150), width=2)
    # coffee ring + fold shading
    ring = Image.new('L', (w, h), 0); ImageDraw.Draw(ring).ellipse([760, 1120, 1080, 1440], outline=120, width=16)
    ring = ring.filter(ImageFilter.GaussianBlur(5))
    im = Image.composite(Image.new('RGB', (w, h), (176, 140, 96)), im, ring.point(lambda v: v // 2))
    a = np.asarray(im, np.float32)
    rng = np.random.default_rng(11)
    dz = cv2.resize(rng.normal(0, 1, (7, 5)).astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
    dz += 0.5 * cv2.resize(rng.normal(0, 1, (18, 13)).astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
    dz += 0.9 * np.exp(-((np.arange(h)[:, None] - h * 0.48) / 10) ** 2).astype(np.float32)   # fold line
    gy, gx = np.gradient(dz)
    mx, my = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    a = cv2.remap(a, mx + dz * 7, my + dz * 9, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    light = 1 + 9.0 * (gx * 0.6 - gy * 0.8)                                            # light from top right
    shade = np.clip(light, 0.8, 1.15) * (1 - 0.16 * np.linspace(0, 1, w)[None, :])
    return (a * shade[..., None]).clip(0, 255)

def shot_paper(dur, seed=2, data=None):
    n = int(round(dur * FPS))
    pap = printout(data=get_data(data)); ph, pw = pap.shape[:2]
    quad = np.float32([[60, 470], [1130, 380], [1250, 1960], [-60, 1900]])
    Hb = cv2.getPerspectiveTransform(np.float32([[0, 0], [pw, 0], [pw, ph], [0, ph]]), quad)
    rng = np.random.default_rng(seed)
    desk = np.zeros((H, W, 3), np.float32) + np.array([118, 82, 52], np.float32)
    grain = cv2.GaussianBlur(rng.normal(0, 1, (H, W)).astype(np.float32), (0, 0), 1.5)
    streak = cv2.resize(rng.normal(0, 1, (H // 40, 3)).astype(np.float32), (W, H))
    desk += (grain * 6 + streak * 14)[..., None]
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    lamp = np.exp(-(((xx - 900) / 900) ** 2 + ((yy - 300) / 1100) ** 2))[..., None]
    shadow = 1 - 0.38 * np.exp(-(((xx - 380) / 520) ** 2 + ((yy - 1650) / 520) ** 2))[..., None]   # the phone's shadow
    mats, vel, ang = shake_mats(n, seed, amp_xy=18, amp_rot=0.9)
    focus = keyed(n, [(0, 4.5), (0.35, 2.4), (dur, 2.8)])
    out = []
    for i in range(n):
        Hm = mats[i] @ Hb
        fr = cv2.warpPerspective(pap, Hm, (W, H), flags=cv2.INTER_LINEAR)
        m = cv2.warpPerspective(np.ones((ph, pw), np.float32), Hm, (W, H))[..., None]
        fr = fr * m + desk * (1 - m)
        fr = fr * (0.72 + 0.5 * lamp) * shadow
        fr[..., 0] *= 1.06; fr[..., 2] *= 0.9                               # warm indoor light
        fr = motion_blur(fr, vel[i] * 1.4, ang[i])
        fr = phone_look(fr, i, seed, blur=float(focus[i]), sharpen=0.9, grain=7, vig=0.5)
        out.append(np.clip(fr, 0, 255).astype(np.uint8))
    return out

# ------------------------------------------------------------------ shot: pinch-zoom into a crushed screenshot
def shot_crushed(dur, seed=3, data=None, sender='bro'):
    n = int(round(dur * FPS))
    sm = sheet_window(1600, 1000, data=get_data(data)).resize((400, 250), Image.BILINEAR)
    import io
    for q in (12, 9):                                  # forwarded twice through a chat app
        b = io.BytesIO(); sm.save(b, 'JPEG', quality=q); sm = Image.open(io.BytesIO(b.getvalue())).convert('RGB')
    src = np.asarray(sm, np.float32)
    zoom = keyed(n, [(0, 1.0), (0.25, 1.0), (0.55, 2.6), (dur, 3.1)])
    cx = keyed(n, [(0, 0.5), (0.55, 0.30), (dur, 0.27)]); cy = keyed(n, [(0, 0.5), (0.55, 0.42), (dur, 0.40)])
    base_w = W; base_h = base_w * 250 / 400
    out = []
    for i in range(n):
        fr = np.zeros((H, W, 3), np.float32)
        z = zoom[i]; sw, sh = base_w * z, base_h * z
        x0 = W / 2 - cx[i] * sw; y0 = H / 2 - cy[i] * sh + 40
        M = np.float32([[sw / 400, 0, x0], [0, sh / 250, y0]])
        fr = cv2.warpAffine(src, M, (W, H), flags=cv2.INTER_LINEAR, borderValue=(0, 0, 0))
        im = Image.fromarray(fr.astype(np.uint8)); d = ImageDraw.Draw(im)
        d.rectangle([0, 0, W, 96], fill=(0, 0, 0))
        d.text((70, 52), '23:47', font=tt(40, 600), fill=(255, 255, 255), anchor='lm')
        d.rounded_rectangle([930, 36, 1000, 68], radius=8, outline=(255, 255, 255), width=3)
        d.rectangle([936, 42, 952, 62], fill=(255, 69, 58))                   # 8% battery, of course
        d.rectangle([0, H - 150, W, H], fill=(0, 0, 0))
        d.text((W / 2, H - 90), f'{sender}  ·  23:46', font=tt(32, 500), fill=(170, 170, 170), anchor='mm')
        out.append(np.asarray(im))
    return out

# ------------------------------------------------------------------ end card (their own end card, cleaned up)
def end_card_frames(dur, kw):
    n = int(round(dur * FPS))
    L = Image.new('RGBA', (W * 2, 560), (0, 0, 0, 0)); tm.wordmark(L, W, 280, 250)
    wm = L.resize((W, 280), Image.LANCZOS)
    out = []
    for i in range(n):
        t = i / FPS; s = 1 + 0.06 * math.exp(-t * 16)
        im = Image.new('RGB', (W, H), (0, 0, 0)); d = ImageDraw.Draw(im)
        d.text((W / 2, 800), 'Just use', font=tt(84, 600), fill=(245, 245, 245), anchor='mm')
        w2 = wm.resize((int(W * s), int(280 * s)), Image.LANCZOS)
        im.paste(w2, (int(W / 2 - w2.width / 2), int(950 - w2.height / 2)), w2)
        d.text((W / 2, 1100), 'tablioproject.com', font=tt(54, 500), fill=(200, 200, 200), anchor='mm')
        if t > 0.35:
            txt = f'comment "{kw}" for the free guide'; f = tt(44, 600); tw = f.getlength(txt)
            d.rounded_rectangle([W / 2 - tw / 2 - 34, 1205, W / 2 + tw / 2 + 34, 1293], radius=44, fill=(16, 185, 129))
            d.text((W / 2, 1249), txt, font=f, fill=(255, 255, 255), anchor='mm')
        out.append(np.asarray(im))
    return out

def shot_emoji(dur, seed=4, data=None, char='\U0001F480'):
    """Fallback reaction: a huge emoji slammed in on black with shake (no stock clip needed)."""
    n = int(round(dur * FPS)); em = tm.emoji_img(char, 520); rng = np.random.default_rng(seed); out = []
    for i in range(n):
        t = i / FPS; s = 1.0 + 0.35 * math.exp(-t * 18) + 0.04 * t
        im = Image.new('RGB', (W, H), (0, 0, 0)); e2 = em.resize((int(em.width * s), int(em.height * s)), Image.LANCZOS)
        amp = 30 * math.exp(-t * 6); jx, jy = rng.uniform(-amp, amp), rng.uniform(-amp, amp)
        im.paste(e2, (int(W / 2 - e2.width / 2 + jx), int(H / 2 - e2.height / 2 + jy)), e2)
        out.append(np.asarray(im))
    return out

def shot_localclip(dur, path, start=0.0, layout='fill', lofi=True):
    """A reaction clip from the repo's broll/ library (no vidIQ credits). fit = letterboxed on black, the meme look."""
    if layout == 'fit':
        vf = 'scale=1080:-2' + (',scale=480:-2,scale=1080:-2' if lofi else '') + ',pad=1080:1920:(ow-iw)/2:(oh-ih)/2:black'
    else:
        vf = 'scale=1080:1920:force_original_aspect_ratio=increase,crop=1080:1920' + (',scale=540:960,scale=1080:1920' if lofi else '')
    n = int(round(dur * FPS))
    raw = subprocess.run(['ffmpeg', '-v', 'error', '-ss', str(start), '-i', path, '-t', str(dur + 0.2), '-vf', vf + ',fps=30',
                          '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-'], capture_output=True, check=True).stdout
    fr = np.frombuffer(raw, np.uint8).reshape(-1, H, W, 3)
    if len(fr) == 0: raise SystemExit('clip decode failed: ' + path)
    return [fr[min(i, len(fr) - 1)] for i in range(n)]

SHOTS = {'screen': shot_screen, 'paper': shot_paper, 'crushed': shot_crushed, 'emoji': shot_emoji}

# ------------------------------------------------------------------ io
def write_mp4(frames, path, crf=27):
    ff = subprocess.Popen(['ffmpeg', '-y', '-v', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{W}x{H}', '-r', str(FPS),
                           '-i', '-', '-c:v', 'libx264', '-preset', 'medium', '-crf', str(crf), '-pix_fmt', 'yuv420p',
                           '-movflags', '+faststart', path], stdin=subprocess.PIPE)
    for fr in frames: ff.stdin.write(np.ascontiguousarray(fr).tobytes())
    ff.stdin.close(); ff.wait()
    if ff.returncode: raise SystemExit('ffmpeg failed: ' + path)

def build_audio(spec, out_mp3):
    """Reuse the meme mixer: pain shots map to 'monitor', cat clips to 'reaction'."""
    aspec = {'shots': [{'type': 'reaction' if s['kind'] in ('clip', 'emoji', 'localclip') else 'monitor', 'dur': s['dur'], 'sfx': s.get('sfx')}
                       for s in spec['seq'] if s['kind'] != 'end'],
             'end_dur': spec['seq'][-1]['dur'], 'bed': spec.get('bed', 'beat')}
    tmp = tempfile.mkdtemp(); wav = f'{tmp}/mix.wav'; audio.build_mix(aspec, wav)
    meas = subprocess.run(['ffmpeg', '-hide_banner', '-i', wav, '-af', 'loudnorm=I=-14:TP=-2:LRA=11:print_format=json', '-f', 'null', '-'],
                          capture_output=True, text=True).stderr
    js = json.loads(meas[meas.rindex('{'):meas.rindex('}') + 1])
    ln = (f"loudnorm=I=-14:TP=-2:LRA=11:measured_I={js['input_i']}:measured_TP={js['input_tp']}:"
          f"measured_LRA={js['input_lra']}:measured_thresh={js['input_thresh']}:offset={js['target_offset']}:linear=true")
    subprocess.run(['ffmpeg', '-y', '-v', 'error', '-i', wav, '-af', ln, '-ar', '44100', '-c:a', 'libmp3lame', '-b:a', '192k', out_mp3], check=True)

def main(spec_path, outdir, base_url=None):
    spec = json.load(open(spec_path)); os.makedirs(outdir, exist_ok=True)
    seq = spec['seq']; t = 0.0; scenes, overlays, placeholder = [], [], []
    for k, s in enumerate(seq):
        s['start'] = round(t, 3); t += s['dur']
    total = round(t, 3)
    for k, s in enumerate(seq):
        if s['kind'] == 'clip':
            scenes.append({'type': 'video', 'source': s['src'], 'startFromSeconds': s.get('from', 0), 'duration': s['dur'],
                           'layout': s.get('layout', 'fill')})
            placeholder.append((s, None)); continue
        if s['kind'] == 'end': frames = end_card_frames(s['dur'], spec['kw'])
        elif s['kind'] == 'localclip':
            frames = shot_localclip(s['dur'], os.path.join(HERE, '..', s['path']), s.get('from', 0), s.get('layout', 'fill'), s.get('lofi', True))
        elif s['kind'] == 'emoji': frames = shot_emoji(s['dur'], seed=k + 1, char=s.get('char', '\U0001F480'))
        elif s['kind'] == 'crushed': frames = shot_crushed(s['dur'], seed=k + 1, data=s.get('data', spec.get('data')), sender=s.get('sender', 'bro'))
        else: frames = SHOTS[s['kind']](s['dur'], seed=k + 1, data=s.get('data', spec.get('data')))
        name = f'{k}_{s["kind"]}.mp4'; write_mp4(frames, f'{outdir}/{name}')
        Image.fromarray(frames[len(frames) // 2]).save(f'{outdir}/{k}_{s["kind"]}_mid.png')
        scenes.append({'type': 'video', 'source': f'{base_url}/{name}' if base_url else name, 'duration': s['dur']})
        placeholder.append((s, frames))
    # overlays: top texts (switch at the given shot), labels
    tops = []
    for s in seq:
        if s.get('top'): tops.append([s['start'], s['top']])
    for j, (st, txt) in enumerate(tops):
        end = tops[j + 1][0] if j + 1 < len(tops) else total
        name = f'top{j}.png'; top_text_png(txt).save(f'{outdir}/{name}')
        overlays.append({'kind': 'image', 'src': f'{base_url}/{name}' if base_url else name, 'start': st, 'duration': round(end - st, 3),
                         'position': {'x': 0, 'y': 0, 'width': 1, 'height': 1}})
    for k, s in enumerate(seq):
        if s.get('label'):
            name = f'label{k}.png'; label_png(s['label'], s.get('label_y', 1330)).save(f'{outdir}/{name}')
            overlays.append({'kind': 'image', 'src': f'{base_url}/{name}' if base_url else name, 'start': s['start'], 'duration': s['dur'],
                             'position': {'x': 0, 'y': 0, 'width': 1, 'height': 1}})
    build_audio(spec, f'{outdir}/mix.mp3')
    req = {'format': 'vertical', 'scenes': scenes, 'overlays': overlays,
           'music': {'audioUrl': f'{base_url}/mix.mp3' if base_url else 'mix.mp3', 'volume': 1}}
    json.dump(req, open(f'{outdir}/compose.json', 'w'), indent=1)
    # local preview with grey placeholders where the stock clips go (timing + text check)
    prev = []
    tops_img = [(st, np.asarray(top_text_png(tx))) for st, tx in tops]
    for k, (s, frames) in enumerate(placeholder):
        n = int(round(s['dur'] * FPS))
        for i in range(n):
            tt_ = s['start'] + i / FPS
            fr = frames[i] if frames is not None else np.full((H, W, 3), 70, np.uint8)
            if frames is None:
                fr = fr.copy(); cv2.putText(fr, 'CAT CLIP', (330, 980), cv2.FONT_HERSHEY_SIMPLEX, 3, (200, 200, 200), 6)
            im = Image.fromarray(fr).convert('RGBA')
            cur = [o for o in tops_img if o[0] <= tt_ + 1e-6][-1][1]
            im.alpha_composite(Image.fromarray(cur))
            if s.get('label'): im.alpha_composite(label_png(s['label'], s.get('label_y', 1330)))
            prev.append(np.asarray(im.convert('RGB')))
    write_mp4(prev, f'{outdir}/preview_noaudio.mp4', crf=24)
    subprocess.run(['ffmpeg', '-y', '-v', 'error', '-i', f'{outdir}/preview_noaudio.mp4', '-i', f'{outdir}/mix.mp3', '-c:v', 'copy',
                    '-c:a', 'aac', '-shortest', f'{outdir}/preview.mp4'], check=True)
    os.remove(f'{outdir}/preview_noaudio.mp4')
    if not any(s['kind'] == 'clip' for s in seq):
        os.replace(f'{outdir}/preview.mp4', f'{outdir}/final.mp4'); print('final', f'{outdir}/final.mp4')
    print('total', total)

if __name__ == '__main__':
    bu = sys.argv[sys.argv.index('--base-url') + 1] if '--base-url' in sys.argv else None
    main(sys.argv[1], sys.argv[2], bu)
