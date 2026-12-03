"""Smash reels: shared timeline (counter, gap, camera framing) for every object pair.
Fall 0-7.0 s (counter 226 -> 1, freezes), promo hold under the universal voiceover, impact right after "Now...",
a slow-motion break that ramps back toward real time, then the end card."""
import math

FPS = 30
HS_FPS = 1000.0
G = 9.81
H0 = 0.25
VC = math.sqrt(2 * G * H0)
S0 = VC / G
N0 = S0 * HS_FPS
Q = 1.25
KF = 210                    # 7.0 s: counter reaches 1
VO_A = 7.15                 # universal voiceover part A starts
KP = 571                    # contact at 19.03 s (0.4 s after "Now...")
DROP = 6
N_HOLD_END = 0.58
NP = 50
NF = KP + NP                # 621 rendered frames -> end card at 20.7 s
END_DUR = 3.9

def smooth(x):
    x = max(0.0, min(1.0, x)); return x * x * (3 - 2 * x)

def N(k):
    if k <= KF:
        return math.exp(math.log(N0) * (1 - k / KF) ** Q)
    if k <= KP - DROP:
        return 1 - (1 - N_HOLD_END) * (k - KF) / (KP - DROP - KF)
    if k < KP:
        return N_HOLD_END * (1 - ((k - (KP - DROP)) / DROP) ** 1.6)
    return 0.0

def counter(k):
    if k >= KP: return 0
    if k > KF: return 1
    return max(1, math.ceil(N(k) - 1e-9))

def phys_t(j):
    """physical seconds after contact for display frame j: 0.16 ms/frame, then the slow motion ramps out."""
    return 0.00016 * j + 0.26 * smooth((j - 8) / 42) ** 2

def gap(k):
    if k < KP:
        s = N(k) / HS_FPS
        return VC * s - 0.5 * G * s * s
    return 0.0

def S_px(u):
    return 300 + 750 * (1 - smooth(u))

H_KF = 0.05          # per reel: frame height when the counter freezes (whole contact zone readable)
H_HOLD_END = 0.04    # per reel: slow push-in during the promo
def configure(c):
    global H_KF, H_HOLD_END
    H_KF, H_HOLD_END = c['hold']['h_kf'], c['hold']['h_end']
H_START = 0.62
K_EST = 66
H_WIDE = 0.36

def aim_drop(k):
    return 0.07 * (1 - smooth(k / K_EST)) if k < K_EST else 0.0

def pull(k):
    if k < KP + 1: return 0.0
    x = min(1.0, (k - KP - 1) / 11)
    return 1 - (1 - x) ** 2.2

def frame_h(k):
    if k <= KF:
        hs = ((gap(k) * 1920 / S_px(k / KF)) ** 4 + H_KF ** 4) ** 0.25
        if k < K_EST:
            w = smooth(k / K_EST)
            return math.exp(math.log(H_START) * (1 - w) + math.log(hs) * w)
        return hs
    if k <= KP - DROP:
        c = (k - KF) / (KP - DROP - KF)
        h0 = frame_h(KF)
        return math.exp(math.log(h0) + (math.log(H_HOLD_END) - math.log(h0)) * c ** 1.15)
    if k <= KP:
        return H_HOLD_END
    p = pull(k)
    h = math.exp(math.log(H_HOLD_END) + (math.log(H_WIDE) - math.log(H_HOLD_END)) * p)
    j = k - KP
    return h * (1 + 0.12 * smooth((j - 12) / 38))

def render_list():
    ks = list(range(0, 81)) + list(range(82, KF + 1, 2)) + [KF]
    ks += list(range(KF + 10, KP - DROP - 2, 10))
    ks += list(range(KP - DROP - 2, NF))
    return sorted(set(ks))
