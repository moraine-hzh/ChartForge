"""自相关（autocorrelation）BPM 估计 —— 纯 numpy 实现，不依赖 librosa.beat。

1. 自相关函数
--------------
对实值序列 x[n]（n = 0 .. L−1，这里是谱通量曲线，帧率 fps = sr / H），自相关函数定义为

    r[τ] = Σ_n x[n] · x[n + τ]

r[τ] 度量序列与自身平移 τ 后的相似度。若 onset 等间隔出现（周期 T 帧），则 r 在 τ = T, 2T, 3T, … 处出现峰值——
这是"节拍周期性"在自相关域的直接体现。

* FFT 加速（Wiener–Khinchin 定理）：r = IDFT(|DFT(x̃)|²)，x̃ 是 x 补零到 ≥ 2L 的结果。
  补零是为了避免循环卷积把结尾和开头"粘"在一起，保证得到线性自相关。
* 过采样：把功率谱 |X|² 补到 k 倍长度再做 IDFT，得到 τ 轴上 k 倍过采样的 r[τ]。这等价于对 r 做
  band-limited（sinc）插值，使 τ 可以取非整数，BPM 不再受帧量化的限制
  （帧率 86 fps 时，整数滞后在 120 BPM 附近一帧就是 ±0.7 BPM）。
* 去均值：先减去 x 的均值再算 r。否则常数分量会在 r[τ] 上叠加一个随 τ 线性衰减的"三角底座"
  （长度 L − τ 的重叠段之和），把最大值系统性地拉向短滞后（高 BPM）。
* 归一化：r[τ] / r[0]。归一化后 r[0] = 1，各峰值表示"该周期的相关程度"。
* 保留 r 随 τ 的衰减：r[kT] 正比于间隔为 kT 的 onset 对数（≈ L/T − k），长周期由更少的观测支撑。
  这与"取最短的一致周期"的感知倾向一致，所以不做无偏修正。
* 预平滑：对 x 做 5 点 Hann 平滑。onset 的时间抖动会让 r 的峰变矮变宽，平滑等价于对 r 做同样的平滑
  （r_s = r ⊛ r_hann），提升鲁棒性，也保证过采样插值有意义。

2. 从自相关到 BPM
------------------
周期 T（帧）↔ BPM：T = 60·fps / BPM，BPM = 60·fps / T。

直接取 r 在 [T_min, T_max] 内的最大峰有经典的"倍频 / 半频错误"：
* onset 同时出现在拍点和半拍细分（八分音符）时，r 在 T/2 处也有峰，直接取最大会得到 2×BPM；
* r 随 τ 衰减时最大值总在最小 τ 处，倾向高 BPM；只看最长周期又会掉到半速。

谐波求和（harmonic summation）评分：对候选 BPM b，其周期 τ_b = 60·fps / b，评分

    S(b) = Σ_{h=1}^{H} (1/h) · r(h · τ_b)          （H = 4）

真实节拍周期 T 的所有整数倍都是 r 的峰，所以 b = 60·fps/T 得分高；
b 对应 T/2（倍速）时 r(T/2) 往往没有峰（除非有细分），h ≥ 2 的项也只是 T 的部分倍数，得分低；
b 对应 2T（半速）时 h·2T 只覆盖 T 的偶数倍峰，加上 1/h 权重和 r 随 τ 的衰减，得分也低于正确值。

感知先验：人对节拍速度的感知近似对数正态。

    P(b) = exp( −0.5 · (log2(b / b₀) / σ)² )

最终得分 = S(b) · P(b)，取最大者为 BPM。默认 b₀ = 130 BPM、σ = 2 个八度——几乎是平先验，
只压住 < 60 或 > 250 的极端值。这是真实歌曲校准（5 首，88~190 BPM）的结论：八度歧义时
ACF 本身给不出足够余量（エガクミライ 88 vs 176 得分比 2.53 : 2.57，Masquerade 190 vs 95
是 2.30 : 2.38），任何"偏爱某个速度区间"的先验都会救一首、伤另一首；Bestdori 全曲库
（847 首）的中位数虽是 164 BPM，但用它做经验先验等于把慢歌判成倍速，所以只作诊断、不作默认。
真正把余量拉开的是低频带 ACF 融合（odf_low / low_weight，默认权重 1.0）：低频段的拍点
结构比全频带干净，校准集 5/5 全对、最大误差 0.06 BPM。

合成信号注意：带强弱拍循环的 click（如 1.0 / 0.3 / 0.6 / 0.3）在偶数拍更强，自相关在
2 拍处比 1 拍强，"150 BPM 带 2 拍重音"和"75 BPM 的 8 分音符"本质歧义，平先验下会取慢的；
先验和 low_weight 都不解决这类歧义，应直接指定 BPM 或按候选列表二次决策。

所以本模块同时返回按得分排序的候选列表，供谱面阶段按难度 / 密度二次决策；用户也可以把
prior_sigma 设为 None 关闭先验、或直接指定 BPM。

b 在 [min_bpm, max_bpm] 上以 0.01 BPM 步长扫描，候选峰再做抛物线插值取亚格点位置。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .onset import detect_onsets, parabolic_interpolate
from .stft import hann

__all__ = ["TempoResult", "autocorrelate", "estimate_tempo", "estimate_tempo_from_audio"]


@dataclass
class TempoResult:
    """BPM 估计结果。

    bpm         最佳估计（先验加权后的得分最大者）
    score       最佳估计的得分
    candidates  按得分降序的候选 (bpm, score)，用于八度歧义的二次决策
    bpm_grid    扫描用的 BPM 网格
    scores      每个网格点上的最终得分 S(b)·P(b)
    acf         归一化自相关 r[τ]（过采样）
    acf_lags    τ 轴（帧，过采样后的非整数网格）
    fps         输入 onset 包络的帧率
    """

    bpm: float
    score: float
    candidates: list[tuple[float, float]]
    bpm_grid: np.ndarray
    scores: np.ndarray
    acf: np.ndarray
    acf_lags: np.ndarray
    fps: float
    acf_low: np.ndarray | None = None


def autocorrelate(x: np.ndarray, max_lag: float, oversample: int = 8) -> tuple[np.ndarray, np.ndarray]:
    """去均值、归一化、过采样的线性自相关。返回 (r, lags)：r[τ] 的 τ 取 0 .. max_lag，步长 1/oversample（帧）。"""
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 1 or len(x) < 2:
        raise ValueError("x must be a 1-D sequence with at least 2 samples")
    if oversample < 1:
        raise ValueError("oversample must be >= 1")
    x = x - x.mean()
    n = len(x)
    nfft = 1 << max(1, (2 * n - 1).bit_length())  # ≥ 2n，补零避免循环卷积
    power = np.abs(np.fft.rfft(x, nfft)) ** 2
    n_out = int(round(max_lag * oversample)) + 1
    # |X|² 隐式补零到 nfft·oversample/2 + 1 个点再 IDFT ⇒ τ 轴过采样 oversample 倍。
    # 这等价于对 r 做 band-limited 插值：r_over[m] = r(m / oversample)，在整数滞后处与原 r 完全一致。
    # 细节：补零后原 Nyquist bin（索引 nfft/2）不再是"半权重"端点，会被当成全权重的普通 bin，
    # 多出一项 |X_{N/2}|²·cos(πm) 的交替干扰；把它减半即可精确还原。
    if oversample > 1:
        power = power.copy()
        power[-1] *= 0.5
    r = np.fft.irfft(power, n=nfft * oversample)[:n_out]
    if r[0] <= 0:
        raise ValueError("x has zero variance (constant or empty); no periodicity to measure")
    r = r / r[0]
    lags = np.arange(n_out, dtype=np.float64) / oversample
    return r, lags


def _prepare_envelope(odf: np.ndarray, smooth_frames: int) -> np.ndarray:
    x = np.asarray(odf, dtype=np.float64)
    if x.ndim != 1 or len(x) < 2 or not np.any(x):
        raise ValueError("odf must be a non-zero 1-D sequence with at least 2 samples")
    if smooth_frames and smooth_frames > 1:
        w = hann(smooth_frames)
        x = np.convolve(x - x.mean(), w / w.sum(), mode="same")
    return x


def _harmonic_sum(r: np.ndarray, lags: np.ndarray, tau: np.ndarray, n_harmonics: int, decay: float) -> np.ndarray:
    """S(τ) = Σ_h r(h·τ) / h^decay，r 在非整数滞后处线性插值。"""
    out = np.zeros_like(tau)
    for h in range(1, n_harmonics + 1):
        out += np.interp(h * tau, lags, r, right=0.0) / h**decay
    return out


def estimate_tempo(
    odf: np.ndarray,
    fps: float,
    *,
    odf_low: np.ndarray | None = None,
    low_weight: float = 1.0,
    min_bpm: float = 60.0,
    max_bpm: float = 250.0,
    n_harmonics: int = 4,
    harmonic_decay: float = 1.0,
    smooth_frames: int = 5,
    oversample: int = 8,
    prior_bpm: float = 130.0,
    prior_sigma: float | None = 2.0,
    prior_table: tuple[np.ndarray, np.ndarray] | None = None,
    bpm_step: float = 0.01,
    top_k: int = 6,
) -> TempoResult:
    """从 onset 包络（谱通量曲线）估计 BPM。算法见模块文档。

    参数
    ----
    odf : onset 强度包络，例如 OnsetResult.flux（全频带）
    fps : 包络的帧率（= sr / hop_length）
    odf_low : 低频带（底鼓 / 贝斯）包络，例如 OnsetResult.flux_low。给出且 low_weight > 0 时，
        得分 = 全频带谐波和 + low_weight × 低频带谐波和。低频带在"拍层级 vs 细分层级"上更锐利。
    low_weight : 低频带谐波和的权重，默认 1.0（0 关闭）
    min_bpm, max_bpm : 搜索范围
    n_harmonics : 谐波求和用到的最大倍数 H
    harmonic_decay : 谐波权重 w_h = 1 / h^harmonic_decay。1.0 是经典的 1/h；越大越依赖滞后 = 周期本身的那一项
    smooth_frames : 预平滑窗长（帧），≤ 1 关闭
    oversample : 自相关滞后轴的过采样倍数
    prior_bpm, prior_sigma : 对数正态先验的中心与 log2 标准差；prior_sigma=None 关闭先验
    prior_table : (bpms, weights) 两数组，按 log2 BPM 插值的经验先验（例如官方曲库 BPM 直方图），
        优先于 prior_bpm / prior_sigma
    bpm_step : BPM 扫描步长
    top_k : 候选列表长度
    """
    if not (0.0 < min_bpm < max_bpm):
        raise ValueError("need 0 < min_bpm < max_bpm")
    x = _prepare_envelope(odf, smooth_frames)

    # 需要的最长滞后 = 最慢 BPM 的周期 × H
    max_lag = fps * 60.0 / min_bpm * n_harmonics
    r, lags = autocorrelate(x, max_lag, oversample)

    grid = np.arange(min_bpm, max_bpm + bpm_step / 2.0, bpm_step)
    tau = 60.0 * fps / grid  # 每个候选 BPM 对应的周期（帧，非整数）
    harmonic = _harmonic_sum(r, lags, tau, n_harmonics, harmonic_decay)

    r_low = None
    if odf_low is not None and low_weight > 0.0:
        try:
            r_low, _ = autocorrelate(_prepare_envelope(odf_low, smooth_frames), max_lag, oversample)
        except ValueError:  # 低频带没有能量（例如无贝斯 / 底鼓的段落）
            r_low = None
        if r_low is not None:
            harmonic = harmonic + low_weight * _harmonic_sum(r_low, lags, tau, n_harmonics, harmonic_decay)

    if prior_table is not None:
        xs, ws = (np.asarray(a, dtype=np.float64) for a in prior_table)
        prior = np.interp(np.log2(grid), np.log2(xs), ws)
        prior = prior / prior.max() if prior.max() > 0 else np.ones_like(grid)
    elif prior_sigma:
        prior = np.exp(-0.5 * (np.log2(grid / prior_bpm) / prior_sigma) ** 2)
    else:
        prior = np.ones_like(grid)
    scores = harmonic * prior

    # 候选 = 得分曲线的局部极大，按得分降序，每个再做抛物线插值取亚格点
    inner = scores[1:-1]
    peaks = np.flatnonzero((inner > scores[:-2]) & (inner >= scores[2:])) + 1
    if len(peaks) == 0:
        peaks = np.array([int(np.argmax(scores))])
    peaks = peaks[np.argsort(scores[peaks])[::-1]][:top_k]

    candidates: list[tuple[float, float]] = []
    for i in peaks:
        pos, val = parabolic_interpolate(scores, int(i))
        pos = float(min(max(pos, 0.0), len(grid) - 1))
        candidates.append((float(grid[0] + pos * bpm_step), float(val)))
    candidates.sort(key=lambda c: c[1], reverse=True)

    return TempoResult(
        bpm=candidates[0][0],
        score=candidates[0][1],
        candidates=candidates,
        bpm_grid=grid,
        scores=scores,
        acf=r,
        acf_lags=lags,
        fps=float(fps),
        acf_low=r_low,
    )


def estimate_tempo_from_audio(y: np.ndarray, sr: int, low_weight: float = 1.0, **kwargs) -> TempoResult:
    """便捷入口：单声道信号 → 谱通量 onset 包络（全频带 + 低频带）→ 自相关 BPM。其余关键字参数透传给 estimate_tempo。"""
    onsets = detect_onsets(y, sr, refine=False)
    return estimate_tempo(onsets.flux, onsets.fps, odf_low=onsets.flux_low, low_weight=low_weight, **kwargs)
