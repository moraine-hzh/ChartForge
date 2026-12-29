"""先验网格搜索：对每组 (prior_bpm, prior_sigma, harmonic_decay)，报告每首歌
"最接近官方 BPM 的候选得分 / 最佳错误候选得分" 的比值。比值 > 1 表示官方 BPM 胜出，越大余量越大。
选择"最差余量"最大的那组参数。onset 包络只算一次。

用法：python scripts/grid_tempo.py
"""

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
from chartforge.tempo import estimate_tempo  # noqa: E402

songs = json.loads((ROOT / "calibration" / "songs.local.json").read_text(encoding="utf-8"))["songs"]
envelopes = []
for song in songs:
    y = load_cached(Path(song["path"]), 22050)
    res = detect_onsets(y, 22050, refine=False)
    envelopes.append((song, res.flux, res.fps, res.flux_low))


def margin(song, flux, fps, flux_low=None, **kw):
    """返回 (官方BPM最优候选得分 / 最强错误候选得分, 估计BPM, 最强错误候选BPM)。"""
    res = estimate_tempo(flux, fps, odf_low=flux_low, top_k=14, **kw)
    bpm = song["bpm"]
    true = [(b, s) for b, s in res.candidates if abs(b - bpm) / bpm < 0.03]
    wrong = [(b, s) for b, s in res.candidates if abs(b - bpm) / bpm >= 0.03]
    if not true:
        return 0.0, res.bpm, float("nan")
    ts = max(s for _, s in true)
    wb, ws = max(wrong, key=lambda c: c[1])
    return ts / ws, res.bpm, wb


names = [s["title"][:10] for s in songs]
print("margin = score(官方 BPM) / score(最强错误候选)；<1 即判错。括号内是最强错误候选相对官方 BPM 的倍数")
print(f"{'prior':>6}{'sigma':>6}{'decay':>7}{'lowW':>6}   " + "  ".join(f"{n:>14}" for n in names) + "   最差   全对?")
best = None
for low_weight in (0.0, 0.5, 1.0, 2.0):
    for prior in (115.0, 120.0, 125.0, 130.0, 135.0, 150.0):
        for sigma in (1.0, 1.5, 2.0):
            for decay in (1.0,):
                ms = []
                cells = []
                ok = True
                for song, flux, fps, flux_low in envelopes:
                    m, est, wb = margin(
                        song, flux, fps, flux_low, prior_bpm=prior, prior_sigma=sigma, harmonic_decay=decay,
                        low_weight=low_weight,
                    )
                    ms.append(m)
                    cells.append(f"{m:6.3f}({wb / song['bpm']:.2f})")
                    ok &= abs(est - song["bpm"]) < 1.0
                worst = min(ms)
                print(
                    f"{prior:>6.0f}{sigma:>6.1f}{decay:>7.1f}{low_weight:>6.1f}   "
                    + "  ".join(f"{c:>14}" for c in cells) + f"   {worst:.3f}  {'Y' if ok else 'n'}"
                )
                if ok and (best is None or worst > best[0]):
                    best = (round(worst, 4), prior, sigma, decay, low_weight)
print("\n最佳（全对且最差余量最大）: (worst, prior, sigma, decay, low_weight) =", best)
