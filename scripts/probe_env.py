"""环境探针（阶段 3 开头用；之后作为自检保留）。

报告：Python / 平台、核心依赖版本、FFmpeg 存在性与版本（解码依赖，P1-35）、
音高现成库（librosa + numba）在当前解释器上的可装可用性，以及 pyin / 自实现 YIN
各跑一段合成信号的冒烟结果与耗时。结论只陈述事实，不替调用方做主线选择。

用法（仓库根目录）：
    python scripts/probe_env.py
"""

from __future__ import annotations

import importlib
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402


def _version(name: str) -> str:
    try:
        mod = importlib.import_module(name)
    except Exception as exc:  # noqa: BLE001
        return f"不可导入（{type(exc).__name__}: {exc}）"
    return str(getattr(mod, "__version__", "未知"))


def probe_ffmpeg() -> dict:
    exe = shutil.which("ffmpeg")
    if exe is None:
        return {"found": False, "path": None, "version": None}
    try:
        out = subprocess.run([exe, "-version"], capture_output=True, text=True, encoding="utf-8", errors="replace").stdout
        first = out.splitlines()[0] if out else ""
    except OSError as exc:
        return {"found": True, "path": exe, "version": f"调用失败：{exc}"}
    return {"found": True, "path": exe, "version": first}


def _sine(seconds: float = 6.0, sr: int = 22050) -> np.ndarray:
    """440 Hz 基频 + 二次谐波（谐波系列只有一个基频，期望 f0 ≈ 440；
    别用 440+660 这类纯五度——混合波形的公共周期是 220 Hz，估出 220 是对的但容易误读）。"""
    t = np.arange(int(seconds * sr)) / sr
    return (0.3 * np.sin(2 * np.pi * 440.0 * t) + 0.1 * np.sin(2 * np.pi * 880.0 * t)).astype(np.float64)


def probe_pitch(sr: int = 22050) -> dict:
    from chartforge.pitch import estimate_pitches

    y = _sine(sr=sr)
    out = {}
    for backend in ("yin", "pyin"):
        t0 = time.perf_counter()
        try:
            res = estimate_pitches(y, sr, backend=backend, pre_emphasis=0.97)
            v = res.voiced
            med = float(np.median(res.f0[v])) if v.any() else float("nan")
            out[backend] = {"ok": True, "voiced_ratio": round(float(v.mean()), 3), "f0_median": round(med, 2),
                            "seconds": round(time.perf_counter() - t0, 2)}
        except Exception as exc:  # noqa: BLE001
            out[backend] = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
    return out


def main() -> int:
    print(f"Python      {sys.version.split()[0]}  {platform.platform()}  ({platform.architecture()[0]})")
    print(f"解释器      {sys.executable}")
    for name in ("numpy", "scipy", "soundfile"):
        print(f"{name:<12}{_version(name)}")
    ff = probe_ffmpeg()
    print(f"ffmpeg      {'找到: ' + str(ff['path']) if ff['found'] else '未找到（m4a/mp3 解码不可用）'}")
    if ff["found"]:
        print(f"            {ff['version']}")
    print("\n音高现成库：")
    for name in ("librosa", "numba", "soxr", "llvmlite"):
        print(f"  {name:<10}{_version(name)}")
    print("\n合成信号冒烟（6 s，440 Hz + 二次谐波 880 Hz，22050 Hz；首次调用含 numba JIT 预热）：")
    for backend, info in probe_pitch().items():
        print(f"  {backend:<6}{info}")
    return 0


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    raise SystemExit(main())
