"""诊断：全频权重 vs 低频带权重估计的拍相位，以及各自的落拍比例。

低频（底鼓 / 贝斯）在拍点上，用低频权重估计的相位应把低频重音放到拍线上；
用它裁决 rival_ratio ≈ 1 的半拍歧义。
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
from chartforge.beat import estimate_offset, on_beat_ratio  # noqa: E402
from chartforge.onset import detect_onsets  # noqa: E402


def main() -> int:
    songs = json.loads((ROOT / "calibration" / "songs.local.json").read_text(encoding="utf-8"))["songs"]
    hdr = (
        f"{'歌曲':<22}{'BPM':>5}{'全频相位':>9}{'低频相位':>9}{'相差(拍)':>9}{'rival':>7}"
        f"{'低频rival':>9}  | 低频权重强onset落拍线：全频相位  低频相位 | 全频权重：全频相位 低频相位"
    )
    print(hdr)
    print("-" * len(hdr))
    for song in songs:
        y = load_cached(Path(song["path"]), 22050)
        res = detect_onsets(y, 22050)
        bpm = float(song["bpm"])
        beat = 60.0 / bpm
        w_all = res.strengths
        w_low = res.flux_low[res.frames]
        w_low = w_low / w_low.max() if w_low.max() > 0 else w_all
        off_all, _, d_all = estimate_offset(res.times, w_all, bpm, return_diagnostics=True)
        off_low, _, d_low = estimate_offset(res.times, w_low, bpm, return_diagnostics=True)
        diff = ((off_low - off_all + beat / 2) % beat - beat / 2) / beat
        s_low_all = on_beat_ratio(res.times, w_low, bpm, off_all, tolerance_ms=30)
        s_low_low = on_beat_ratio(res.times, w_low, bpm, off_low, tolerance_ms=30)
        s_all_all = on_beat_ratio(res.times, w_all, bpm, off_all, tolerance_ms=30)
        s_all_low = on_beat_ratio(res.times, w_all, bpm, off_low, tolerance_ms=30)
        print(
            f"{song['title'][:18]:<22}{bpm:>5.0f}{off_all * 1000:>9.1f}{off_low * 1000:>9.1f}{diff:>+9.2f}"
            f"{d_all['rival_ratio']:>7.2f}{d_low['rival_ratio']:>9.2f}  |"
            f"  {s_low_all['strong_on_beat']:.3f}  {s_low_low['strong_on_beat']:.3f}     |   {s_all_all['strong_on_beat']:.3f}  {s_all_low['strong_on_beat']:.3f}"
        )
    return 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    raise SystemExit(main())
