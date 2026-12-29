"""诊断：高频段（镲片）自相关是否在真拍层级的 4 拍（小节）处呈现周期性，用于八度消歧。"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np  # noqa: E402

from calibrate import load_cached  # noqa: E402
from chartforge.onset import detect_onsets, spectral_flux  # noqa: E402
from chartforge.stft import magnitude_spectrogram, hann  # noqa: E402
from chartforge.tempo import autocorrelate  # noqa: E402

songs = json.loads((ROOT / "calibration" / "songs.local.json").read_text(encoding="utf-8"))["songs"]
ks = [0.5, 1, 2, 3, 4, 6, 8, 12, 16]
bands = {"高频>6k": (279, 513), "中高频1-6k": (47, 279)}
print("r(k·T) 高频段，k 以官方拍为单位")
print(f"{'歌曲':<20}{'频段':<12}" + "".join(f"k={k:<5}" for k in ks) + "  r(4)/r(8)  r(8)/r(16)")
for song in songs:
    y = load_cached(Path(song["path"]), 22050)
    res = detect_onsets(y, 22050, refine=False)
    fps = res.fps
    mag = magnitude_spectrogram(y, res.n_fft, res.hop_length)
    T = 60.0 * fps / song["bpm"]
    for name, (lo, hi) in bands.items():
        x = spectral_flux(mag[:, lo:hi])
        w = hann(5)
        x = np.convolve(x - x.mean(), w / w.sum(), mode="same")
        r, lags = autocorrelate(x, fps * 60.0 / 60.0 * 16, 8)
        vals = [float(np.interp(k * T, lags, r)) for k in ks]
        print(f"{song['title'][:16]:<20}{name:<12}" + "".join(f"{v:6.2f} " for v in vals)
              + f"   {vals[4] / vals[6]:6.2f}    {vals[6] / vals[8]:6.2f}")
