"""诊断：按官方 BPM 打印各首歌自相关 r(k·T) 在拍周期各倍数上的取值，看清 tatum / beat / measure 的层级结构。"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np  # noqa: E402

from calibrate import load_cached  # noqa: E402
from chartforge.onset import detect_onsets  # noqa: E402
from chartforge.tempo import autocorrelate  # noqa: E402
from chartforge.stft import hann  # noqa: E402

songs = json.loads((ROOT / "calibration" / "songs.local.json").read_text(encoding="utf-8"))["songs"]
ks = [0.25, 0.5, 1, 1.5, 2, 3, 4, 8]
bands = {
    "全频": (0, 513),
    "低频<250Hz": (1, 12),
    "中频": (12, 100),
    "高频>2.1kHz": (100, 513),
}
print("r(k·T)，k 以拍（四分音符）为单位；k<1 是细分，k=4 是小节，k=8 是两小节")
print(f"{'歌曲':<14}{'频段':<12}{'BPM':>5}  " + "  ".join(f"k={k:<4}" for k in ks))
for song in songs:
    y = load_cached(Path(song["path"]), 22050)
    res = detect_onsets(y, 22050, refine=False)
    fps = res.fps
    # 重新分频段算通量：需要幅度谱，这里直接用 detect_onsets 的 flux 做全频，再对分频段重算
    from chartforge.stft import magnitude_spectrogram
    from chartforge.onset import spectral_flux

    mag = magnitude_spectrogram(y, res.n_fft, res.hop_length)
    T = 60.0 * fps / song["bpm"]
    for name, (lo, hi) in bands.items():
        x = spectral_flux(mag[:, lo:hi])
        w = hann(5)
        x = np.convolve(x - x.mean(), w / w.sum(), mode="same")
        r, lags = autocorrelate(x, fps * 60.0 / 60.0 * 8, 8)
        vals = [float(np.interp(k * T, lags, r)) for k in ks]
        print(f"{song['title'][:12]:<14}{name:<12}{song['bpm']:>5}  " + "  ".join(f"{v:5.2f} " for v in vals))
    phase = np.mod(res.times * song["bpm"] / 60.0, 1.0)
    hist, _ = np.histogram(phase, bins=8, range=(0, 1))
    print(f"{'':<14}{'':<12}{'':>5}  onset 拍内相位直方图(8格): {hist}  n={len(res.times)}")
    print()
