"""由 Bestdori 官方曲库元数据（data/bestdori/meta.json）构建经验 BPM 先验。

输出 calibration/bpm_prior.json：(bpms, weights) 两数组，按 log2 BPM 的高斯核密度估计，
只含聚合后的直方图 / 密度，不含任何曲目信息。

用法：python scripts/bpm_prior.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
META = ROOT / "data" / "bestdori" / "meta.json"
OUT = ROOT / "calibration" / "bpm_prior.json"


def main() -> int:
    rows = json.loads(META.read_text(encoding="utf-8"))
    bpms = np.array([r["bpm"] for r in rows if isinstance(r.get("bpm"), (int, float)) and r["bpm"] > 0], dtype=float)
    constant = [r for r in rows if isinstance(r.get("bpm"), (int, float)) and r.get("n_bpm_changes", 0) == 0]
    print(f"曲目 {len(rows)}，有 BPM 的 {len(bpms)}，恒速的 {len(constant)}")
    print(f"BPM：最小 {bpms.min():.0f}  P5 {np.percentile(bpms, 5):.0f}  中位 {np.median(bpms):.0f}  "
          f"P95 {np.percentile(bpms, 95):.0f}  最大 {bpms.max():.0f}")

    # 线性 BPM 直方图（10 BPM 一格）
    edges = np.arange(60, 281, 10)
    hist, _ = np.histogram(bpms, bins=edges)
    print("\n官方 BPM 直方图（每格 10 BPM）")
    for lo, c in zip(edges[:-1], hist):
        print(f"  {lo:3.0f}-{lo + 10:3.0f} {'#' * c} {c}")

    # 对数域核密度：h（log2 单位）= 1/12 八度 ≈ 6%
    grid = np.arange(60.0, 260.01, 0.5)
    log_b = np.log2(bpms)
    h = 1.0 / 12.0
    density = np.exp(-0.5 * ((np.log2(grid)[:, None] - log_b[None, :]) / h) ** 2).sum(axis=1)
    density /= density.max()
    # 底部抬一点，避免某段完全没有官方曲目时先验为 0 把候选彻底否决
    density = np.maximum(density, 0.05)

    def p(b):
        return float(np.interp(np.log2(b), np.log2(grid), density))

    print("\n八度对的先验密度 P(x) / P(2x)：")
    for lo, hi in ((88, 176), (95, 190), (74, 148), (77, 154), (94.5, 189), (148, 296), (154, 308)):
        print(f"  {lo:6.1f}: {p(lo):.3f}   {hi:6.1f}: {p(hi):.3f}   比值 {p(lo) / p(hi):.3f}")

    OUT.write_text(json.dumps({"bpms": grid.tolist(), "weights": density.tolist(),
                               "note": "Bestdori 官方曲库 BPM 的 log2 高斯核密度（h=1/12 八度），归一化到最大 1，下限 0.05",
                               "n_songs": int(len(bpms))}, ensure_ascii=False))
    print(f"\n已写入 {OUT}")
    return 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    raise SystemExit(main())
