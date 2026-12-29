"""节拍网格验收：对校准集每首歌用官方 BPM 估计拍相位，报告强 onset 落拍线比例。

用法：python scripts/beat_check.py [--tol-ms 30]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np  # noqa: E402

from calibrate import load_cached  # noqa: E402
from chartforge.beat import build_beat_grid, quantize_onsets  # noqa: E402
from chartforge.onset import detect_onsets  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tol-ms", type=float, default=30.0)
    ap.add_argument("--songs", default=str(ROOT / "calibration" / "songs.local.json"))
    args = ap.parse_args()
    songs = json.loads(Path(args.songs).read_text(encoding="utf-8"))["songs"]

    tol = args.tol_ms
    print(f"容差 ±{tol:.0f} ms；strong = 强度前 30% 的 onset；随机基线 ≈ 2·容差/一拍时长")
    hdr = (
        f"{'歌曲':<26}{'BPM':>5}{'offset(ms)':>12}{'rival':>7}{'bar':>4}{'bar分数':>22}"
        f"{'强onset落拍':>10}{'随机基线':>9}{'强onset落格':>10}{'全部落16分格':>12}{'n':>6}"
    )
    print(hdr)
    print("-" * len(hdr))
    rows = []
    for song in songs:
        y = load_cached(Path(song["path"]), 22050)
        res = detect_onsets(y, 22050)
        bpm = float(song["bpm"])
        grid = build_beat_grid(res.times, res.strengths, bpm)
        stats = grid.on_beat_ratio(res.times, res.strengths, tolerance_ms=tol)
        beat = grid.beat_sec
        baseline = min(1.0, 2 * tol / 1000.0 / beat)
        q = quantize_onsets(res.times, bpm, grid.offset)
        types = np.array(q["grid_types"])
        on_grid = float((types != "off").mean())
        bars = "/".join(f"{s:.2f}" for s in grid.bar_scores)
        name = f"{song['title'][:20]}"
        print(
            f"{name:<26}{bpm:>5.0f}{grid.offset * 1000:>12.1f}{grid.rival_ratio:>7.2f}{grid.bar_start_mod:>4}{bars:>22}"
            f"{stats['strong_on_beat']:>10.3f}{baseline:>9.3f}{stats['strong_on_grid']:>10.3f}{on_grid:>12.3f}{len(res.times):>6}"
        )
        rows.append((song["title"], stats["strong_on_beat"], stats["strong_on_grid"], on_grid))
    print()
    print(f"强 onset 落拍线比例：最小 {min(r[1] for r in rows):.3f}，平均 {np.mean([r[1] for r in rows]):.3f}")
    print(f"强 onset 落任意细分格：最小 {min(r[2] for r in rows):.3f}，平均 {np.mean([r[2] for r in rows]):.3f}")
    print(f"全部 onset 落 16 分格（60ms 容差，假峰越少越接近 1）：最小 {min(r[3] for r in rows):.3f}")
    return 0


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    raise SystemExit(main())
