"""Needle reel v3 timeline, shared by scene3.py (Blender) and compose3.py (PIL/ffmpeg). No bpy here.

Story: a darning needle drops 25 cm onto a balloon, filmed (in the fiction) at 1,000 fps.
The counter shows high-speed frames left until contact. The footage ramps into slow motion, so the
counter races (226 -> 90 in the first second) and then crawls (... 3, 2 ... 1) and freezes on 1
at 7.0 s while the needle keeps inching closer during the promo. "Now... back to the needle." -> it
closes the last 1.5 mm, dents the latex and the balloon pops while the camera whips back.
"""
import math

FPS = 30
HS_FPS = 1000.0            # fictional high-speed camera: counter unit
G = 9.81
H0 = 0.25                  # drop height (tip to latex) at k = 0, metres
VC = math.sqrt(2 * G * H0)  # contact speed 2.62 m/s
S0 = VC / G                # fall time 0.267 s
N0 = S0 * HS_FPS           # 267.1 frames
Q = 1.25                   # >1: the counter's log decays to 0 with zero slope (smooth freeze)

KF = 210                   # 7.0 s: counter reaches 1
KP = 650                   # 21.667 s: contact (counter 0), right after "...back to the needle."
DROP = 6                   # frames for the last 1.5 mm
N_HOLD_END = 0.58          # needle creeps from 1.0 to 0.58 frames during the promo
DENT = 4                   # frames of latex dent before rupture
NP = 54                    # frames from contact to the end card
NF = KP + NP               # 704 rendered frames (k = 0..703)
POP_DT = 0.16e-3           # physical seconds per display frame after contact

def smooth(x):
    x = max(0.0, min(1.0, x)); return x * x * (3 - 2 * x)

def N(k):
    """continuous high-speed frames left until contact."""
    if k <= KF:
        u = k / KF
        return math.exp(math.log(N0) * (1 - u) ** Q)
    if k <= KP - DROP:
        c = (k - KF) / (KP - DROP - KF)
        return 1 - (1 - N_HOLD_END) * c
    if k < KP:
        c = (k - (KP - DROP)) / DROP
        return N_HOLD_END * (1 - c ** 1.6)
    return 0.0

def counter(k):
    if k >= KP: return 0
    if k > KF: return 1
    return max(1, math.ceil(N(k) - 1e-9))

def gap(k):
    """tip height above the untouched latex (m); negative = tip below the original surface."""
    if k < KP:
        s = N(k) / HS_FPS
        return VC * s - 0.5 * G * s * s
    return -VC * POP_DT * (k - KP)

def S_px(u):
    return 300 + 750 * (1 - smooth(u))

H_KF = gap(KF) * 1920 / S_px(1.0)
H_HOLD_END = 0.0092
H_WIDE = 0.34

H_START = 0.62              # establishing frame: whole balloon + needle
K_EST = 66                  # frames to settle from the establishing frame into gap-centred framing

def aim_drop(k):
    """how far below the gap middle the camera aims (m): shows the whole balloon at the start."""
    return 0.07 * (1 - smooth(k / K_EST)) if k < K_EST else 0.0

def frame_h(k):
    """world height of the frame at the focus distance."""
    if k <= KF:
        hs = gap(k) * 1920 / S_px(k / KF)
        if k < K_EST:
            w = smooth(k / K_EST)
            return math.exp(math.log(H_START) * (1 - w) + math.log(hs) * w)
        return hs
    if k <= KP - DROP:
        c = (k - KF) / (KP - DROP - KF)
        lnh = math.log(H_KF) + (math.log(H_HOLD_END) - math.log(H_KF)) * (c ** 1.15)
        return math.exp(lnh)
    if k < KP + DENT:
        return H_HOLD_END
    p = pull(k)
    h = math.exp(math.log(H_HOLD_END) + (math.log(H_WIDE) - math.log(H_HOLD_END)) * p)
    jr = k - KP - DENT
    if jr > 12: h *= 1 - 0.20 * smooth((jr - 12) / 30)
    return h

def pull(k):
    """0 -> 1 camera whip-out after rupture: 2 frames of macro on the tear, then a fast ease-out pull."""
    if k < KP + DENT: return 0.0
    jr = k - KP - DENT
    if jr < 1: return 0.0
    x = min(1.0, (jr - 1) / 11)
    return 1 - (1 - x) ** 2.2

def is_hold(k):
    return KF < k < KP - DROP - 2

def render_list(step=6):
    ks = list(range(0, KF + 1))
    ks += list(range(KF + step, KP - DROP - 2, step))
    ks += list(range(KP - DROP - 2, NF))
    return sorted(set(ks))
