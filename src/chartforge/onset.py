"""谱通量（Spectral Flux）onset 检测 —— 纯 numpy 实现，不依赖 librosa.onset。

1. 谱通量（onset strength function, OSF）
-----------------------------------------
设 S[m, k] 为第 m 帧、第 k 个 bin 的幅度 |X[m, k]|（可选对数压缩）。谱通量是相邻帧幅度差的
*半波整流* 之和：

    flux[m] = Σ_k max(0, S[m, k] − S[m − lag, k])

    • 半波整流（只保留"上升"）：一个新音符 / 鼓点开始时，对应频带的能量 *增加*；上一个音的尾音在衰减，
      能量 *减少*，不算新事件。
    • 对所有频带求和：无论新事件是低频鼓还是高频镲片，都会让某些 bin 的能量上升，总通量出现峰值。
    • lag > 1：与 m − lag 帧比较，比较的时间跨度更长，对慢速滑音 / 颤音导致的 bin 间能量转移更鲁棒。
    • 对数压缩 S = ln(1 + γ·|X|)：压缩动态范围，让安静的音符（人声、吉他分解）也有可观的通量，
      代价是底噪被放大。gamma = None 表示线性幅度（教科书定义，阶段 1 的默认值）。

flux 的物理含义：第 m 帧相对前一帧 *新增的频谱面积*。onset 时刻 flux 出现一个尖峰。

2. 峰值拾取（peak picking）
---------------------------
flux 上的每个局部极大值都可能是 onset，用三个条件过滤（经典的自适应阈值峰值拾取规则，独立实现）：

    对候选帧 m：
    (a) 局部极大：     flux[m] == max(flux[m − pre_max .. m + post_max])
    (b) 高于自适应阈值（两条同时满足，μ[m] = mean(flux[m − pre_avg .. m + post_avg])）：
                        flux[m] ≥ μ[m] + δ          绝对门限：压掉静音 / 极安静段落的数值噪声
                        flux[m] ≥ ρ · μ[m]          相对门限：峰值必须比周围的活动水平高出 ρ 倍
    (c) 最小间隔：     与上一个已接受的 onset 相隔 ≥ wait 帧
    (d) 边界保护：     窗伸出信号首尾的帧不参与检测

    μ[m] 随信号起伏自动升降：安静段落里的小峰也能检出，密集 / 响亮段落里底噪抬升时阈值也抬高。
    flux 先按全局最大值归一化，所以 δ 是相对量（默认 0.05），ρ 默认 1.5。
    相对门限是针对 *平稳噪声* 的：白噪声、失真吉他长音、持续弦乐这类没有"新事件"的信号，通量只是围绕均值的
    随机起伏（N = 1024、H = 256 时约 ±15%），加性门限压不住；而 click 序列的峰值对比度在 5 倍以上。
    (c) 防止一个 onset 的肩峰 / 振铃被重复计数。
    (d) 的原因：信号在末尾被硬截断时，镜像填充会在边界制造一个频谱"拐点"，表现为末尾一帧上的假 onset。

3. 抛物线插值（亚帧精度）
------------------------
flux 峰的真实位置一般落在两帧之间。取峰及其左右邻居 (m−1, m, m+1) 三点拟合抛物线
p(x) = b + (c − a)·x/2 + (a − 2b + c)·x²/2，顶点

    d = 0.5 · (f[m−1] − f[m+1]) / (f[m−1] − 2·f[m] + f[m+1])，   m* = m + d，d ∈ (−1, 1)
    峰值时间 t* = (m + d)·H / sr

4. 时间偏差分析与两级定位（为什么需要"精定位"）
------------------------------------------------
由 stft.py 的脉冲性质：对 *脉冲*（瞬间起始的 click），|X[m, k]| ∝ w(s₀ − m·H + N/2)，即时频包络就是窗函数。
flux 是包络的差分，峰值出现在窗函数最陡处。对周期 Hann 窗 w(N/2 + d) = 0.5·(1 + cos(2πd/N))：

    flux[m] = 0.5·[cos(2πd/N) − cos(2π(d + H)/N)]，  d = s₀ − m·H
    ∂flux/∂d = 0  ⟹  sin(2π(d + H)/N) = sin(2πd/N)  ⟹  d = N/4 − H/2

即脉冲型 onset 的 flux 峰 *提前* (N/4 − H/2) 个样本。
对 *持续音*（阶跃型：bin 中心的正弦从 s₀ 起持续），|X[m, k₀]| ∝ Σ_{n ≥ n₀} w[n]（窗的部分和，n₀ = s₀ − m·H + N/2），
flux[m] ≈ H·w(n₀)，峰值在 n₀ = N/2 即 m·H = s₀——偏差为 0。
对非相干的噪声型起音（鼓），偏差介于两者之间（略提前）。所以 flux 峰的定位误差是 *单侧* 的，
上界 N/4 − H/2 个样本，由窗长决定，不是插值能解决的：N = 1024 @ 22050 Hz 约 5.8 ms；N = 256 时 2.2 ms。

→ 两级定位：第一级用长窗（N₁ = 1024，H₁ = 256）保证频率分辨率与峰值拾取的鲁棒性；
  第二级在每个粗检 onset 附近 ±N₁/2 样本范围内，用短窗（N₂ = 256，H₂ = 32）重新算谱通量并取局部最大值，
  再抛物线插值。短窗只在小片段上计算，开销可忽略；定位误差上界收紧到约 2.2 ms。
  偏差不做事后补偿：脉冲型 −2.2 ms、持续音 0 ms，补偿反而会把持续音推后。
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from .stft import magnitude_spectrogram

__all__ = [
    "OnsetResult",
    "spectral_flux",
    "pick_peaks",
    "parabolic_interpolate",
    "detect_onsets",
    "refine_onsets",
]


@dataclass
class OnsetResult:
    """onset 检测结果。

    times         精定位后的 onset 时间（秒），升序
    frames        第一级（粗）峰所在帧索引
    strengths     归一化谱通量峰值（0 .. 1），可作为"这个 onset 有多强"的度量
    coarse_times  第一级抛物线插值得到的时间（秒），精定位前
    flux          归一化 *前* 的谱通量曲线（全频带）
    fps           谱通量的帧率 = sr / hop_length
    flux_low      低频带（底鼓 / 贝斯，< LOW_BAND_HZ）的谱通量曲线，供 tempo.py 做"拍 vs 细分"判别
    """

    times: np.ndarray
    frames: np.ndarray
    strengths: np.ndarray
    coarse_times: np.ndarray
    flux: np.ndarray
    fps: float
    n_fft: int
    hop_length: int
    flux_low: np.ndarray | None = None

    def __len__(self) -> int:
        return len(self.times)


# 底鼓 / 贝斯频段上限。低频通量的自相关在"拍层级 vs 细分层级"上比全频带锐利得多：
# 拍点由底鼓 / 贝斯标记，八分 / 十六分细分主要由镲片、吉他标记。
LOW_BAND_HZ = 250.0


def _running_max(x: np.ndarray, half: int) -> np.ndarray:
    """沿最后一个轴（频率）做半宽 half 的滑动最大值：out[k] = max(x[k − half .. k + half])，边缘截断。"""
    out = x.copy()
    for d in range(1, half + 1):
        out[:, d:] = np.maximum(out[:, d:], x[:, :-d])
        out[:, :-d] = np.maximum(out[:, :-d], x[:, d:])
    return out


def spectral_flux(mag: np.ndarray, lag: int = 1, gamma: float | None = None, max_filter: int = 0) -> np.ndarray:
    """谱通量 flux[m] = Σ_k max(0, S[m, k] − S'[m − lag, k])，S = ln(1 + γ·|X|) 或 |X|。

    mag : 幅度谱，形状 (n_frames, n_bins)
    lag : 与多少帧之前比较（默认 1）
    gamma : 对数压缩系数；None / 0 表示线性幅度
    max_filter : SuperFlux 式频率轴滑动最大值的半宽（bin）。> 0 时参考帧 S' 取 m − lag 帧在 ±max_filter 个 bin 内
        的最大值。颤音 / 滑音让能量在相邻 bin 之间转移，严格逐 bin 比较会把它误当成"新能量"；
        对参考帧做局部最大值后，只要能量没有超过邻近 bin 原有的水平就不产生通量。
    前 lag 帧没有"前一帧"，置 0。
    """
    mag = np.asarray(mag, dtype=np.float64)
    if mag.ndim != 2:
        raise ValueError(f"expected 2-D magnitude spectrogram, got shape {mag.shape}")
    lag = int(lag)
    if lag < 1:
        raise ValueError("lag must be >= 1")
    flux = np.zeros(mag.shape[0])
    if mag.shape[0] > lag:
        s = np.log1p(gamma * mag) if gamma else mag
        ref = s[:-lag]
        if max_filter > 0:
            ref = _running_max(ref, int(max_filter))
        diff = s[lag:] - ref
        np.maximum(diff, 0.0, out=diff)
        flux[lag:] = diff.sum(axis=1)
    return flux


def _local_mean(x: np.ndarray, pre: int, post: int) -> np.ndarray:
    """逐点局部均值 mean(x[m − pre .. m + post])，窗口越界处按实际点数取平均。用前缀和 O(n) 计算。"""
    n = len(x)
    cs = np.concatenate(([0.0], np.cumsum(x, dtype=np.float64)))
    idx = np.arange(n)
    lo = np.maximum(idx - pre, 0)
    hi = np.minimum(idx + post + 1, n)
    return (cs[hi] - cs[lo]) / (hi - lo)


def pick_peaks(
    flux: np.ndarray,
    pre_max: int = 2,
    post_max: int = 2,
    pre_avg: int = 8,
    post_avg: int = 8,
    wait: int = 3,
    delta: float = 0.05,
    ratio: float = 1.5,
) -> np.ndarray:
    """峰值拾取，返回满足全部条件的峰帧索引（升序）。各参数含义见模块文档第 2 节。

    delta : 绝对门限 δ（加到局部均值上）
    ratio : 相对门限 ρ（局部均值乘上它）；设为 None / 0 关闭
    """
    flux = np.asarray(flux, dtype=np.float64)
    n = len(flux)
    if n == 0:
        return np.empty(0, dtype=np.int64)

    width = pre_max + post_max + 1
    padded = np.pad(flux, (pre_max, post_max), constant_values=-np.inf)
    is_max = flux >= sliding_window_view(padded, width).max(axis=1)
    local = _local_mean(flux, pre_avg, post_avg)
    above = flux >= local + delta
    if ratio:
        above &= flux >= ratio * local
    candidates = np.flatnonzero(is_max & above)
    if len(candidates) == 0:
        return candidates

    kept = [candidates[0]]
    for m in candidates[1:]:
        if m - kept[-1] >= wait:
            kept.append(m)
    return np.asarray(kept, dtype=np.int64)


def parabolic_interpolate(y: np.ndarray, m: int) -> tuple[float, float]:
    """三点抛物线插值，返回 (峰位置, 峰值)。峰位置是带小数的索引。端点或非严格极大时原样返回。"""
    y = np.asarray(y, dtype=np.float64)
    m = int(m)
    if len(y) == 0:
        return 0.0, 0.0
    if m <= 0 or m >= len(y) - 1:
        return float(m), float(y[m])
    a, b, c = y[m - 1], y[m], y[m + 1]
    denom = a - 2.0 * b + c
    if denom >= 0.0:  # 不是严格极大（数值噪声 / 平顶）
        return float(m), float(b)
    d = min(max(0.5 * (a - c) / denom, -1.0), 1.0)
    return m + d, b - 0.25 * (a - c) * d


def _nearest_pow2_samples(sr: int, ms: float) -> int:
    """最接近 ms 毫秒的 2 的幂次样本数：22050 Hz 下 46 ms → 1024，11.6 ms → 256。"""
    return 1 << int(round(math.log2(ms * 1e-3 * sr)))


def _enforce_min_interval(times: np.ndarray, min_interval: float):
    """按时间顺序保留与上一个已保留 onset 相隔 ≥ min_interval 的 onset，返回保留索引。"""
    keep = [0]
    for i in range(1, len(times)):
        if times[i] - times[keep[-1]] >= min_interval:
            keep.append(i)
    return np.asarray(keep, dtype=np.int64)


def detect_onsets(
    y: np.ndarray,
    sr: int,
    *,
    n_fft: int | None = None,
    hop_length: int | None = None,
    lag: int = 1,
    gamma: float | None = None,
    max_filter: int = 0,
    delta: float = 0.05,
    ratio: float | None = 1.5,
    pre_max: int = 2,
    post_max: int = 2,
    pre_avg: int = 8,
    post_avg: int = 8,
    min_interval: float = 0.035,
    refine: bool = True,
    refine_n_fft: int | None = None,
    refine_hop_length: int | None = None,
) -> OnsetResult:
    """从单声道信号检测 onset。

    参数
    ----
    n_fft, hop_length : 第一级窗长 / 帧移（样本）。None → 46 ms 窗、窗长/4 帧移（22050 Hz：1024 / 256）。
    lag, gamma, max_filter : 谱通量参数，见 spectral_flux。
    delta : 自适应阈值的绝对门限（相对归一化 flux）。
    ratio : 自适应阈值的相对门限 ρ；None 关闭。
    pre_max, post_max : 局部极大判定窗口（帧）。
    pre_avg, post_avg : 自适应阈值的局部均值窗口（帧）。
    min_interval : 两个 onset 的最小时间间隔（秒），默认 35 ms。
    refine : 是否启用第二级短窗精定位。
    refine_n_fft, refine_hop_length : 第二级窗长 / 帧移。None → 11.6 ms 窗、窗长/8 帧移（22050 Hz：256 / 32）。
    """
    y = np.ascontiguousarray(y, dtype=np.float64)
    if y.ndim != 1 or len(y) == 0:
        raise ValueError("y must be a non-empty 1-D signal")
    sr = int(sr)
    if n_fft is None:
        n_fft = _nearest_pow2_samples(sr, 46.0)
    if hop_length is None:
        hop_length = n_fft // 4
    if refine_n_fft is None:
        refine_n_fft = _nearest_pow2_samples(sr, 11.6)
    if refine_hop_length is None:
        refine_hop_length = max(1, refine_n_fft // 8)

    fps = sr / hop_length
    mag = magnitude_spectrogram(y, n_fft, hop_length)
    flux = spectral_flux(mag, lag=lag, gamma=gamma, max_filter=max_filter)
    lo_bin = 1  # 跳过 DC
    hi_bin = max(lo_bin + 1, int(round(LOW_BAND_HZ * n_fft / sr)))
    flux_low = spectral_flux(mag[:, lo_bin:hi_bin], lag=lag, gamma=gamma, max_filter=max_filter)

    def _empty() -> OnsetResult:
        z = np.empty(0)
        return OnsetResult(z, np.empty(0, dtype=np.int64), np.empty(0), z.copy(), flux, fps, n_fft, hop_length, flux_low)

    peak = flux.max()
    if peak <= 0.0:
        return _empty()
    norm = flux / peak

    wait = max(1, int(round(min_interval * fps)))
    frames = pick_peaks(norm, pre_max, post_max, pre_avg, post_avg, wait, delta, ratio)
    if len(frames) == 0:
        return _empty()
    # 边界保护：丢掉窗伸出信号首尾的帧（m·H − N/2 < 0 或 m·H + N/2 > len）
    half_window_frames = n_fft / (2.0 * hop_length)
    frames = frames[(frames >= half_window_frames) & (frames * hop_length + n_fft / 2.0 <= len(y))]
    if len(frames) == 0:
        return _empty()

    coarse = np.array([parabolic_interpolate(norm, m)[0] for m in frames]) * hop_length / sr
    if refine:
        times = refine_onsets(
            y, sr, coarse, n_fft, refine_n_fft, refine_hop_length, lag=lag, gamma=gamma, max_filter=max_filter
        )
        keep = _enforce_min_interval(times, min_interval)
        times, frames, coarse = times[keep], frames[keep], coarse[keep]
    else:
        times = coarse.copy()

    return OnsetResult(times, frames, norm[frames], coarse, flux, fps, n_fft, hop_length, flux_low)


def refine_onsets(
    y: np.ndarray,
    sr: int,
    times,
    coarse_n_fft: int,
    n_fft: int = 256,
    hop_length: int = 32,
    lag: int = 1,
    gamma: float | None = None,
    max_filter: int = 0,
) -> np.ndarray:
    """第二级精定位：在每个粗检时间 ±coarse_n_fft/2 样本范围内，用短窗谱通量重新找峰并抛物线插值。

    片段两端多取一个窗长，保证参与比较的帧的窗完全不碰 reflect 填充区；片段越界处补零。
    返回精定位后的时间（秒），顺序与输入一致。
    """
    y = np.asarray(y, dtype=np.float64)
    sr = int(sr)
    search = int(coarse_n_fft) // 2  # 搜索半径（样本）
    margin = int(n_fft) + search  # 片段每侧长度
    out = np.empty(len(times))
    for i, t in enumerate(np.asarray(times, dtype=np.float64)):
        center = int(round(t * sr))
        lo, hi = center - margin, center + margin
        seg = y[max(lo, 0) : min(hi, len(y))]
        seg = np.pad(seg, (max(0, -lo), max(0, hi - len(y))))
        flux = spectral_flux(
            magnitude_spectrogram(seg, n_fft, hop_length), lag=lag, gamma=gamma, max_filter=max_filter
        )
        # 候选帧：帧中心落在 [center − search, center + search]
        m_lo = max(int(np.ceil((center - search - lo) / hop_length)), lag)
        m_hi = min(int(np.floor((center + search - lo) / hop_length)), len(flux) - 1)
        if m_hi < m_lo:
            out[i] = t
            continue
        m = m_lo + int(np.argmax(flux[m_lo : m_hi + 1]))
        pos, _ = parabolic_interpolate(flux, m)
        out[i] = (lo + pos * hop_length) / sr
    return out
