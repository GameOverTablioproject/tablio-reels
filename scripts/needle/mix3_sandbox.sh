# Needle reel v3: final voice mix, run in the ElevenLabs sandbox (no network).
# inputs: /workspace/in/video.mp4 (picture + sound design from compose3.py), /workspace/in/vo.mp3 (Brian take)
set -e
cd /workspace && mkdir -p m && cd m
ffmpeg -v error -y -i /workspace/in/vo.mp3 -ac 1 -ar 48000 vo.wav
ffmpeg -v error -y -i /workspace/in/video.mp4 -vn -ac 1 -ar 48000 fx.wav
ffmpeg -hide_banner -i vo.wav -af silencedetect=noise=-40dB:d=0.08 -f null - 2> sil.txt || true
python3 - <<'PY'
import re, json, numpy as np, soundfile as sf, pyloudnorm as pyln
SR = 48000
VO_A, VO_B, B_WORD = 7.15, 23.4667 + 0.35, 14.31     # B_WORD: real onset of "Comment" in the take (scribe said 14.52)
vo, _ = sf.read('vo.wav'); fx, _ = sf.read('fx.wav')
txt = open('sil.txt').read()
st = [float(x) for x in re.findall(r'silence_start: ([\d.]+)', txt)]
en = [float(x) for x in re.findall(r'silence_end: ([\d.]+)', txt)]
split = 14.42
for s, e in zip(st, en):
    if s < 14.62 and e > 14.25: split = (max(s, 14.25) + min(e, 14.62)) / 2
a = vo[:int(split * SR)].copy(); b = vo[int(split * SR):].copy()
f = int(0.012 * SR); a[-f:] *= np.linspace(1, 0, f); b[:f] *= np.linspace(0, 1, f)
meter = pyln.Meter(SR)
lv = meter.integrated_loudness(vo)
g_vo = 10 ** ((-16.0 - lv) / 20); a *= g_vo; b *= g_vo
vo_track = np.zeros(len(fx))
def place(x, t):
    s0 = int(round(t * SR)); m = min(len(x), len(vo_track) - s0); vo_track[s0:s0 + m] += x[:m]
place(a, VO_A); place(b, VO_B + (split - B_WORD))
hold = slice(int(VO_A * SR), int(21.5 * SR))
lf_hold = meter.integrated_loudness(fx[hold])
g_fx = 10 ** ((-16.0 - 13.0 - lf_hold) / 20)            # beds ~13 LU under the voice while it speaks
lf_fall = meter.integrated_loudness(fx[:int(7.0 * SR)])
g_fx = min(g_fx, 10 ** ((-17.0 - lf_fall) / 20))          # but the voiceless opening stays a touch under the voice
mix = vo_track + fx * g_fx
L = meter.integrated_loudness(mix)
mix *= 10 ** ((-12.9 - L) / 20)
sf.write('mix.wav', mix, SR, subtype='FLOAT')
print(json.dumps({'split': round(split, 3), 'vo_lufs_raw': round(lv, 1), 'fx_hold_lufs': round(lf_hold, 1), 'g_fx_db': round(20 * np.log10(g_fx), 1), 'fx_fall_lufs': round(lf_fall, 1),
                  'fall_lufs': round(meter.integrated_loudness(mix[:int(7 * SR)]), 1), 'hold_lufs': round(meter.integrated_loudness(mix[hold]), 1),
                  'pre_limit_peak_db': round(20 * np.log10(np.abs(mix).max()), 1)}))
PY
ffmpeg -v error -y -i mix.wav -af "alimiter=limit=0.70:attack=2:release=60:level=false,aresample=48000" -c:a pcm_s16le lim.wav
ffmpeg -hide_banner -i lim.wav -af ebur128=peak=true -f null - 2>&1 | grep -E "I:|Peak:" | tail -2
DUR=$(ffprobe -v error -show_entries format=duration -of csv=p=0 /workspace/in/video.mp4)
ffmpeg -v error -y -i /workspace/in/video.mp4 -i lim.wav -map 0:v -map 1:a -c:v copy -c:a aac -b:a 192k -ar 48000 -t "$DUR" -movflags +faststart "$OUT/Tablio_needle_reel_v3.mp4"
ffprobe -v error -show_entries format=duration:stream=codec_type,width,height -of csv=p=0 "$OUT/Tablio_needle_reel_v3.mp4"
