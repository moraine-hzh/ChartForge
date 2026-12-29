"""短时傅里叶变换（STFT）—— 纯 numpy 实现，不依赖 scipy.signal / librosa。

数学定义
--------
设帧长 N = n_fft、帧移 H = hop_length（单位：样本）。采用 *中心化帧* 约定：第 m 帧以样本 m·H 为中心，
取窗口 [m·H − N/2, m·H + N/2) 内的信号片段，乘以窗函数 w[n] 后做 N 点 DFT，只保留非负频率：

    X[m, k] = Σ_{n=0}^{N-1} x[m·H + n − N/2] · w[n] · exp(−j·2π·k·n / N),     m = 0 .. M−1,  k = 0 .. N/2

    帧数        M   = 1 + ⌊len(x) / H⌋
    第 m 帧中心时刻  t_m = m·H / sr
    第 k 个 bin 中心频率 f_k = k·sr / N        （频率分辨率 Δf = sr / N）

信号两端做镜像填充（reflect），使第 0 帧的中心恰好是样本 0、最后一帧覆盖到信号末尾。

为什么要中心化
--------------
帧中心对齐到 m·H 之后，"帧索引 ↔ 时间"是严格的线性映射：onset / tempo 模块把峰值帧换算成时间时
直接用 t = m·H / sr，不需要再补偿半个窗长；而且不同窗长的 STFT（粗定位用长窗、精定位用短窗）
时间轴完全对齐，可以共享同一个时间网格。

Hann 窗（周期形式）
------------------
    w[n] = 0.5·(1 − cos(2π·n / N))，n = 0 .. N−1

主瓣宽 4 个 bin，旁瓣峰值约 −31.5 dB，旁瓣滚降 18 dB/oct，是时频分辨率折中的常用选择。
取"周期形式"（分母是 N 而不是 N−1，w[0] = w[N−1]）时，窗的 DFT 在所有非零整数 bin 上恰好为 0，
所以频率落在 bin 中心的正弦不会产生泄漏——tests/test_stft.py 验证了这一点。

实现要点
--------
* 分帧用 sliding_window_view 生成 (M, N) 的 *视图*（不复制内存），逐块乘窗后做 rfft，避免整首歌的
  加窗帧一次性驻留内存（3 分钟 @ 22050 Hz、H = 256 大约 1.5 万帧 × 1024 点 × 8 字节 ≈ 130 MB）。
* 实数信号的 DFT 满足共轭对称 X[N−k] = X[k]*，所以只需 k = 0 .. N/2（rfft），输出形状 (M, N/2 + 1)。
"""

from __future__ import annotations

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

__all__ = [
    "hann",
    "frame_count",
    "freqs",
    "frame_times",
    "frame_to_time",
    "time_to_frame",
    "stft",
    "magnitude_spectrogram",
]

# 每块大约 2^20 个样本（N = 1024 时约 1024 帧，8 MB float64），在内存与 Python 循环开销之间折中
_CHUNK_SAMPLES = 1 << 20


def hann(n: int) -> np.ndarray:
    """周期 Hann 窗 w[n] = 0.5·(1 − cos(2πn / N))。"""
    n = int(n)
    if n < 1:
        raise ValueError("window length must be >= 1")
    if n == 1:
        return np.ones(1)
    return 0.5 * (1.0 - np.cos(2.0 * np.pi * np.arange(n) / n))


def frame_count(n_samples: int, n_fft: int, hop_length: int, center: bool = True) -> int:
    """STFT 的帧数。中心化：1 + n // H；非中心化：1 + (n − N) // H（信号比帧短时为 0）。"""
    if hop_length <= 0:
        raise ValueError("hop_length must be > 0")
    if center:
        return 1 + n_samples // hop_length
    if n_samples < n_fft:
        return 0
    return 1 + (n_samples - n_fft) // hop_length


def freqs(n_fft: int, sr: int) -> np.ndarray:
    """每个 bin 的中心频率 f_k = k·sr / N，形状 (N/2 + 1,)。"""
    return np.fft.rfftfreq(int(n_fft), d=1.0 / float(sr))


def frame_times(n_frames: int, sr: int, hop_length: int) -> np.ndarray:
    """各帧中心时刻 t_m = m·H / sr。"""
    return np.arange(int(n_frames)) * (hop_length / float(sr))


def frame_to_time(frames, sr: int, hop_length: int) -> np.ndarray:
    """帧索引（可为小数）→ 秒。"""
    return np.asarray(frames, dtype=np.float64) * hop_length / float(sr)


def time_to_frame(times, sr: int, hop_length: int) -> np.ndarray:
    """秒 → 帧索引（可为小数）。"""
    return np.asarray(times, dtype=np.float64) * float(sr) / hop_length


def _padded_signal(y: np.ndarray, n_fft: int, center: bool) -> np.ndarray:
    """中心化模式下在两端各镜像填充 N/2 个样本。信号比填充长度还短时退化为边缘值填充。"""
    if not center:
        return y
    pad = n_fft // 2
    mode = "reflect" if len(y) > pad else "edge"
    return np.pad(y, (pad, pad), mode=mode)


def _iter_windowed_frames(y: np.ndarray, n_fft: int, hop_length: int, window: np.ndarray, center: bool):
    """逐块产出加窗后的帧，形状 (chunk, N)。第 m 帧的起点在（填充后的）信号里是 m·H。"""
    n_frames = frame_count(len(y), n_fft, hop_length, center)
    if n_frames <= 0:
        return
    view = sliding_window_view(_padded_signal(y, n_fft, center), n_fft)[::hop_length][:n_frames]
    chunk = max(1, _CHUNK_SAMPLES // n_fft)
    for start in range(0, n_frames, chunk):
        yield view[start : start + chunk] * window


def stft(
    y: np.ndarray,
    n_fft: int = 2048,
    hop_length: int = 512,
    window: np.ndarray | None = None,
    center: bool = True,
) -> np.ndarray:
    """短时傅里叶变换，返回复数谱，形状 (n_frames, n_fft // 2 + 1)，dtype complex128。

    参数
    ----
    y : 一维实信号
    n_fft : 帧长 N（样本）
    hop_length : 帧移 H（样本）
    window : 窗函数，长度必须是 n_fft；None 表示周期 Hann 窗
    center : True 时帧中心对齐 m·H（两端镜像填充）；False 时第 m 帧起点是样本 m·H（不填充）
    """
    y = np.ascontiguousarray(y, dtype=np.float64)
    if y.ndim != 1:
        raise ValueError(f"expected 1-D signal, got shape {y.shape}")
    if len(y) == 0:
        raise ValueError("empty signal")
    if window is None:
        window = hann(n_fft)
    else:
        window = np.asarray(window, dtype=np.float64)
        if window.shape != (n_fft,):
            raise ValueError(f"window length {len(window)} != n_fft {n_fft}")

    out = np.empty((frame_count(len(y), n_fft, hop_length, center), n_fft // 2 + 1), dtype=np.complex128)
    pos = 0
    for block in _iter_windowed_frames(y, n_fft, hop_length, window, center):
        out[pos : pos + len(block)] = np.fft.rfft(block, axis=-1)
        pos += len(block)
    return out


def magnitude_spectrogram(
    y: np.ndarray,
    n_fft: int = 2048,
    hop_length: int = 512,
    window: np.ndarray | None = None,
    center: bool = True,
) -> np.ndarray:
    """|STFT|，形状 (n_frames, n_fft // 2 + 1)，float64。与 np.abs(stft(...)) 相同，但不在内存里保留复数谱。"""
    y = np.ascontiguousarray(y, dtype=np.float64)
    if y.ndim != 1:
        raise ValueError(f"expected 1-D signal, got shape {y.shape}")
    if len(y) == 0:
        raise ValueError("empty signal")
    if window is None:
        window = hann(n_fft)
    else:
        window = np.asarray(window, dtype=np.float64)
        if window.shape != (n_fft,):
            raise ValueError(f"window length {len(window)} != n_fft {n_fft}")

    out = np.empty((frame_count(len(y), n_fft, hop_length, center), n_fft // 2 + 1), dtype=np.float64)
    pos = 0
    for block in _iter_windowed_frames(y, n_fft, hop_length, window, center):
        out[pos : pos + len(block)] = np.abs(np.fft.rfft(block, axis=-1))
        pos += len(block)
    return out
