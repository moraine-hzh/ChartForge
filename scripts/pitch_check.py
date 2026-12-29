"""真实歌曲上的音高交叉验证：默认 YIN vs librosa.pyin（同等预处理）。

用法（仓库根目录）：
    python scripts/pitch_check.py                 # 每首歌取 start~start+length 秒片段
    python scripts/pitch_check.py --start 30 --length 60 --json calibration/pitch_report.json

报告：有声率、共同有声帧 ±1 半音一致率、分歧中八度错误占比、音高段数与时长。
没有真实音高标注，所以只能看两个独立实现的一致程度；一致率高说明结果可信，
一致率低的片段在管线里应当靠置信度阈值被排除。
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np  # noqa: E402

from calibrate import load_cached  # noqa: E402
from chartforge.pitch import estimate_pitches, note_segments  # noqa: E402

PITCH_KW = dict(fmin=150.0, fmax=1600.0, pre_emphasis=0.97)  # 用户 docstring 的真实混音推荐


def compare(y: np.ndarray, sr: int) -> dict:
    t0 = time.perf_counter()
    yin = estimate_pitches(y, sr, **PITCH_KW)
    t_yin = time.perf_counter() - t0
    t0 = time.perf_counter()
    pyin = estimate_pitches(y, sr, backend="pyin", **PITCH_KW)
    t_pyin = time.perf_counter() - t0
    times = np.arange(0.0, len(y) / sr, 0.01)
    a, b = yin.midi_at(times), pyin.midi_at(times)
    both = np.isfinite(a) & np.isfinite(b)
    diff = np.abs(a[both] - b[both])
    agree = diff < 1.0
    octave = np.abs(diff - np.round(diff / 12.0) * 12.0) < 0.5
    segs_y, segs_p = note_segments(yin), note_segments(pyin)
    return {
        "voiced_yin": yin.voiced_ratio,
        "voiced_pyin": pyin.voiced_ratio,
        "common_ratio": float(both.mean()),
        "agree": float(agree.mean()) if len(diff) else float("nan"),
        "octave_share_of_disagree": float((octave & ~agree).sum() / max((~agree).sum(), 1)),
        "median_diff_semitones": float(np.median(diff)) if len(diff) else float("nan"),
        "n_seg_yin": len(segs_y),
        "n_seg_pyin": len(segs_p),
        "seg_dur_median_yin": float(np.median([s["end_s"] - s["start_s"] for s in segs_y])) if segs_y else 0.0,
        "conf_median_yin": float(np.median(yin.confidence[yin.confidence > 0])),
        "time_yin": t_yin,
        "time_pyin": t_pyin,
    }


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--songs", default=str(ROOT / "calibration" / "songs.local.json"))
    p.add_argument("--start", type=float, default=30.0)
    p.add_argument("--length", type=float, default=60.0)
    p.add_argument("--json", default=None)
    p.add_argument("--pre-emphasis", type=float, default=0.97)
    p.add_argument("--spectral-tilt", type=float, default=0.0)
    p.add_argument("--lowpass", type=float, default=None)
    p.add_argument("--fmin", type=float, default=150.0)
    p.add_argument("--fmax", type=float, default=1600.0)
    args = p.parse_args()
    global PITCH_KW
    PITCH_KW = dict(fmin=args.fmin, fmax=args.fmax, pre_emphasis=args.pre_emphasis, spectral_tilt=args.spectral_tilt, lowpass_hz=args.lowpass)
    songs = json.loads(Path(args.songs).read_text(encoding="utf-8"))["songs"]
    sr = 22050
    results = []
    for song in songs:
        y = load_cached(Path(song["path"]), sr)
        seg = y[int(args.start * sr) : int((args.start + args.length) * sr)]
        r = compare(seg, sr)
        r["title"] = song["title"]
        results.append(r)
    print(f"参数: {PITCH_KW}；片段 {args.start:.0f}~{args.start + args.length:.0f} s\n")
    hdr = f"{'歌曲':<26}{'有声率 yin/pyin':>16}{'共同':>6}{'一致率':>8}{'分歧中八度':>10}{'段数 yin/pyin':>14}{'段长中位':>9}{'耗时 yin/pyin':>14}"
    print(hdr)
    print("-" * len(hdr))
    for r in results:
        print(f"{r['title'][:24]:<26}{r['voiced_yin']:>7.2f}/{r['voiced_pyin']:<7.2f}{r['common_ratio']:>6.2f}{r['agree']:>8.3f}"
              f"{r['octave_share_of_disagree']:>10.2f}{r['n_seg_yin']:>7}/{r['n_seg_pyin']:<6}{r['seg_dur_median_yin']:>9.2f}"
              f"{r['time_yin']:>7.1f}/{r['time_pyin']:<6.1f}")
    print()
    print("一致率 = 共同有声帧上 |ΔMIDI| < 1 半音的比例；段 = note_segments（≥150 ms 的稳定音高段）。")
    if args.json:
        Path(args.json).write_text(json.dumps({"params": PITCH_KW, "results": results}, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    raise SystemExit(main())
