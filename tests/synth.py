"""合成测试信号（纯 numpy）。

所有真值（onset 时间、频率、BPM）都是构造时已知的，用来验证分析模块的精度。
"""

from __future__ import annotations

import numpy as np

__all__ = ["sine", "impulse", "click_train"]


def sine(freq: float, duration: float, sr: int, amp: float = 1.0, phase: float = 0.0) -> np.ndarray:
    """单一频率的正弦波：x[n] = amp · sin(2π·freq·n / sr + phase)。"""
    n = int(round(duration * sr))
    t = np.arange(n) / sr
    return amp * np.sin(2.0 * np.pi * freq * t + phase)


def impulse(n_samples: int, position: int, amp: float = 1.0) -> np.ndarray:
    """单位脉冲 δ[n − position]。"""
    y = np.zeros(n_samples)
    y[position] += amp
    return y


def click_train(
    bpm: float,
    duration: float,
    sr: int,
    start: float = 0.5,
    freq: float = 1000.0,
    amp: float = 0.8,
    attack_ms: float = 0.5,
    decay_ms: float = 1.5,
    accents=None,
) -> tuple[np.ndarray, np.ndarray]:
    """节拍器式的 click 序列，间隔 = 60 / bpm 秒。

    每个 click = 频率 freq 的正弦短脉冲，包络 = attack_ms 的升余弦上升沿 + 时间常数 decay_ms 的指数衰减
    （截到 6 个时间常数，约 −52 dB）。上升沿从 0 开始，所以 click 的 *起点* 就是 onset 真值。

    参数
    ----
    accents : Sequence[float] | None
        逐拍振幅系数（循环使用），例如 (1.0, 0.3) 表示强拍 / 弱拍交替。None 表示全部等强。

    返回
    ----
    (y, onset_times)：y 是合成波形，onset_times 是每个 click 起始时刻（秒）。
    click 起始位置量化到整数样本，真值时间取量化后的 s0 / sr（避免引入亚样本误差去混淆分析误差）。
    """
    n_attack = max(1, int(round(attack_ms * 1e-3 * sr)))
    n_decay = int(round(6.0 * decay_ms * 1e-3 * sr))
    env = np.concatenate(
        [
            0.5 * (1.0 - np.cos(np.pi * np.arange(n_attack) / n_attack)),  # 0 → 1
            np.exp(-np.arange(n_decay) / (decay_ms * 1e-3 * sr)),  # 1 → 0
        ]
    )
    click = env * np.sin(2.0 * np.pi * freq * np.arange(len(env)) / sr)

    n = int(round(duration * sr))
    y = np.zeros(n)
    times = []
    period = 60.0 / bpm
    k = 0
    while True:
        s0 = int(round((start + k * period) * sr))
        if s0 + len(click) > n:
            break
        a = amp if accents is None else amp * accents[k % len(accents)]
        y[s0 : s0 + len(click)] += a * click
        times.append(s0 / sr)
        k += 1
    return y, np.asarray(times, dtype=np.float64)
