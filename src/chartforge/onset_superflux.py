"""SuperFlux onset 检测 —— 原型 superflux_prototype 并入版（纯 numpy）。

与 onset_band.detect_onsets 同接口、同返回类（onset_band.OnsetResult），
可直接 A/B 替换；与 onset.py（GLM 全频带谱通量主线）的关系同
onset_band 模块文档：并行候选，不自行接管 chart.py。

并入时相对原型的三处改动（算法本体不变）：
1. 删内部 STFT，改吃共享前端 stft.magnitude_spectrogram（中心化帧：
   第 m 帧中心时刻 = m·hop/sr；原型经 onset_prototype 的非中心化帧、
   帧中心 = (m·hop + n_fft/2)/sr，时间轴等价、帧网格平移半窗）。
2. strengths 归一到 0-1（本曲最大值 = 1，与 onset.py/onset_band
   同口径）；原型是 ODF/δ、约 1 起步无上界。
3. 来源标注只标注、不进取舍：单 ODF 峰值拾取不看频带来源，标签在
   检出之后才贴（见方法第 5 步）；改 BAND_WEIGHTS 只改
   sources/band_strengths，不改 times/strengths/检出集合
   （tests/test_onset_superflux.py 有回归测试锁这条）。

方法（Böck & Widmer, DAFx 2013）：
1. STFT（共享前端，Hann，n_fft=2048、hop=128 与 onset_band 一致）。
2. 对数频率滤波器组：四分之一音间隔三角滤波器（27.5Hz–16kHz，
   上限截到 Nyquist），先聚合幅度再 log10(1+x) 压缩。
   线性 bin 三频带均值换成对数频率轴：低频分辨率够、高频不稀释，
   且半音移动在轴上恒为固定带数，是最大值滤波能吸收颤音的前提。
3. 频率轴最大值滤波：当前帧每带与 μ 帧前（约 10ms）同带及左右
   邻带（±1 带 = ±50 音分）的最大值比，正差分求和得 ODF。
   颤音/揉弦让谱峰在邻带间搬家，邻居刚才有能量就不算新音；
   真 onset 是能量凭空出现，峰保留。
4. 峰值拾取（Dixon/Böck 式，替代 onset_band 的 0.5s 中位数+MAD
   长窗）：pre/post max 各 30ms 内为局部最大，超过局部均值
   （pre 100ms / post 70ms）+ δ，最小间隔 min_interval_s。
   长窗门限在副歌高密度段会被整段抬高吃掉软旋律，短窗没有这问题。
5. 来源标注：不用滤波器组通量（原型实测高频偏置严重：镲每拍都在、
   窄带通量均值碾压低中频，合成混音来源准确率 0）。改用
   onset_band 的线性 bin 三频带通量（log 幅度正差分、每 bin 均值），
   峰帧 ±3 帧窗内取各带最大值、乘先验权重，最大者为来源，
   合成混音准确率与 onset_band 同档。单 ODF 拾取不做跨带合并，
   merge_window_s 参数仅为接口兼容保留；标签不回头影响检出集合。
6. 时域精修与 onset_band 相同：粗定位附近找能量包络对数导数最大处。

参数说明：
    k            峰值拾取 δ 的倍率，δ = k * 0.15（ODF 量纲与
                 onset_band 的峰值/门限不同，k 语义不通用，A/B 时
                 分别调）
    bands_per_octave  24 = 四分之一音（论文原值）；12 = 半音可比

已知限制：
- 单 ODF 拾取：强鼓点同刻的弱旋律不会单独成峰（onset_band 分频带
  拾取能分开），来源标注靠 band_strengths 里两边都高来识别同刻。
- 最大值滤波吸收 ±50 音分内的谱峰移动，滑音跨度大时仍会冒峰；
  legato 换音（能量不变、音高换）依然漏检，需音高轨迹辅助。
- δ 是绝对量，对录音电平/编曲密度敏感；音频已做峰值归一化，
  真实歌曲上仍需扫 δ 出 precision-recall 曲线，别报单点。
- strengths 是相对量（本曲最大值 = 1），跨曲/跨段落不可直接比较。
- 首尾半窗（默认约 46ms）内的 onset 不检（边界保护，见代码注释）。
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np

# 与 onset_band 同接口：OnsetResult/BANDS/频带通量/时域精修/强度归一
# 直接 import 共享，不复制实现——两边改一处另一边自动跟上，
# A/B 对比时返回类型也是同一个类。
from .onset_band import (BANDS, BAND_WEIGHTS, OnsetResult, _band_flux,
                         _empty, _normalize_strengths, _refine_time)
from .stft import frame_times as _frame_times
from .stft import freqs as _freqs
from .stft import magnitude_spectrogram

__all__ = ["OnsetResult", "detect_onsets"]


@lru_cache(maxsize=8)
def _filterbank(sr, n_fft, bands_per_octave=24, fmin=27.5, fmax=16000.0):
    """四分之一音三角滤波器组，返回 (矩阵 (n_bands, n_bins), 带中心频率)。"""
    fmax = min(fmax, sr / 2)
    n_bands = int(np.floor(bands_per_octave * np.log2(fmax / fmin))) + 1
    centers = fmin * 2.0 ** (np.arange(n_bands) / bands_per_octave)
    # 三角滤波器左右脚在相邻带中心
    left = fmin * 2.0 ** ((np.arange(n_bands) - 1) / bands_per_octave)
    right = fmin * 2.0 ** ((np.arange(n_bands) + 1) / bands_per_octave)
    freqs = _freqs(n_fft, sr)
    fb = np.zeros((n_bands, len(freqs)))
    for b in range(n_bands):
        rising = (freqs - left[b]) / max(centers[b] - left[b], 1e-9)
        falling = (right[b] - freqs) / max(right[b] - centers[b], 1e-9)
        fb[b] = np.maximum(0.0, np.minimum(rising, falling))
    return fb, centers


def _superflux_odf(mag, sr, n_fft, hop, bands_per_octave=24):
    """返回 (odf, 带中心频率)。"""
    fb, centers = _filterbank(sr, n_fft, bands_per_octave)
    # 先聚合后对数（论文顺序）；幅度先除 n_fft 归一到 ~1 量级，
    # 否则 log10(1+x) 在大 x 处把相对变化压没
    filtered = (mag @ fb.T) / n_fft
    log_spec = np.log10(1.0 + filtered * 100.0)
    # 差分间隔 μ ≈ 10ms（帧数不足时封顶，免 ref_shifted 行数超帧数）
    mu = min(max(1, int(round(0.010 * sr / hop))), max(1, len(mag) - 1))
    # 频率轴最大值滤波：参考帧每带取 ±1 带最大值（边缘复制填充）
    padded = np.pad(log_spec, ((0, 0), (1, 1)), mode="edge")
    ref = np.maximum(np.maximum(padded[:, :-2], padded[:, 1:-1]),
                     padded[:, 2:])
    ref_shifted = np.vstack([np.repeat(ref[:1], mu, axis=0), ref[:-mu]])
    flux = np.maximum(log_spec - ref_shifted, 0.0)  # (n_frames, n_bands)
    flux[:mu] = 0.0  # 边界帧不参与（共享前端镜像填充的拐点假峰）
    odf = flux.sum(axis=1)
    return odf, centers


def _pick_peaks(odf, hop_s, delta, min_interval_s):
    """Dixon/Böck 式峰值拾取：局部最大 + 局部均值+δ + 最小间隔。"""
    n = len(odf)
    if n == 0 or odf.max() <= 0:
        return np.array([], dtype=int)
    pre_max = max(1, int(round(0.030 / hop_s)))
    post_max = pre_max
    pre_avg = max(1, int(round(0.100 / hop_s)))
    post_avg = max(1, int(round(0.070 / hop_s)))
    # 滑动窗口最大值/均值用 stride 窗口直接算（3 分钟音频 hop128
    # 约 3 万帧，窗口 ~35 帧，矩阵 3 万×35 无压力）
    def window_stat(x, pre, post, fn):
        padded = np.pad(x, (pre, post), mode="edge")
        win = np.lib.stride_tricks.sliding_window_view(padded, pre + post + 1)
        return fn(win, axis=1)

    local_max = window_stat(odf, pre_max, post_max, np.max)
    local_mean = window_stat(odf, pre_avg, post_avg, np.mean)
    cand = np.where((odf >= local_max) & (odf > local_mean + delta))[0]
    cand = cand[(cand > 0) & (cand < n - 1)]
    if len(cand) == 0:
        return cand
    # 最小间隔：按 ODF 从大到小贪心保留（强峰优先挤掉邻近弱峰；
    # 只看 ODF 大小，不看来源标签——标签此时还没贴）
    min_dist = max(1, int(round(min_interval_s / hop_s)))
    order = cand[np.argsort(-odf[cand])]
    keep = np.zeros(n, dtype=bool)
    blocked = np.zeros(n, dtype=bool)
    for idx in order:
        if blocked[idx]:
            continue
        keep[idx] = True
        lo = max(0, idx - min_dist + 1)
        hi = min(n, idx + min_dist)
        blocked[lo:hi] = True
    return np.where(keep)[0]


def detect_onsets(audio, sr, n_fft=2048, hop=128, k=4.0,
                  min_interval_s=0.05, merge_window_s=0.03,
                  bands_per_octave=24):
    if k <= 0 or min_interval_s <= 0 or bands_per_octave <= 0:
        raise ValueError(
            f"k/min_interval_s/bands_per_octave 须为正: "
            f"{k}, {min_interval_s}, {bands_per_octave}")
    audio = np.asarray(audio, dtype=np.float64)
    if audio.ndim > 2:
        raise ValueError(f"audio 须为一维或 (样本, 声道)，收到 shape={audio.shape}")
    if audio.ndim == 2:
        audio = audio.mean(axis=1)
    audio = np.nan_to_num(audio)
    if len(audio) == 0 or sr <= 0:
        return _empty()
    peak_amp = np.max(np.abs(audio))
    if peak_amp > 0:
        audio = audio / peak_amp

    # 共享前端：中心化帧，第 m 帧中心时刻 m·hop/sr
    mag = magnitude_spectrogram(audio, n_fft, hop)
    odf, _ = _superflux_odf(mag, sr, n_fft, hop, bands_per_octave)
    band_flux = _band_flux(mag, sr, n_fft)
    hop_s = hop / sr
    frame_times = _frame_times(mag.shape[0], sr, hop)

    delta = k * 0.15
    peaks = _pick_peaks(odf, hop_s, delta, min_interval_s)
    # 边界保护（与 onset.py/onset_band 同口径）：窗伸出信号首尾的帧
    # 吃的是镜像填充，粗定位落在首尾半窗内的峰丢弃。
    lo_t = (n_fft / 2) / sr
    hi_t = (len(audio) - n_fft / 2) / sr
    peaks = peaks[(frame_times[peaks] >= lo_t) & (frame_times[peaks] <= hi_t)]
    if len(peaks) == 0:
        return _empty()

    times, strengths, sources, band_str, coarse = [], [], [], [], []
    for p in peaks:
        # 来源标注（检出之后才贴，不进取舍）：峰帧 ±3 帧窗内三频带
        # 通量最大值（ODF 峰与各带通量峰有几帧时差，窗太窄标不准，
        # 原型实测 ±3 帧最优）
        lo = max(0, p - 3)
        bs = band_flux[:, lo:p + 4].max(axis=1) * BAND_WEIGHTS
        t_coarse = frame_times[p]
        times.append(_refine_time(audio, sr, t_coarse))
        coarse.append(t_coarse)
        # 原始强度 ODF/δ（约 1 起步无上界），出口统一归一到 0-1
        strengths.append(float(odf[p] / delta))
        sources.append(BANDS[int(np.argmax(bs))][0])
        band_str.append(bs)

    order = np.argsort(times)
    return OnsetResult(
        times=np.array(times)[order],
        strengths=_normalize_strengths(np.array(strengths))[order],
        sources=np.array(sources, dtype=object)[order],
        band_strengths=np.array(band_str)[order],
        coarse_times=np.array(coarse)[order],
    )
