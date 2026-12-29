"""共享前端：一次 STFT 派生 ODF / 频段 / chroma / 能量包络。

背景
----
管线里多处各自重算同一张幅度谱：onset.detect_onsets 算一遍
（全频 flux + 低频 flux_low），chart._energy_envelope 又算一遍
（帧 RMS + 谱质心），诊断脚本分频段通量再算一遍，section 特征
再算一遍。本模块把"一张主幅度谱派生全部帧级曲线"收成一个入口，
供后续管线改造时共享；本任务只新建模块 + 测试，不改 chart.py /
onset.py 的现有调用（等价性由 tests/test_frontend.py 锁住：
odf / odf_low / chroma / rms / centroid 与现有实现逐点一致）。

主分辨率（与 onset 第一级一致）
------------------------------
n_fft 默认取最接近 46 ms 的 2 的幂（22050 Hz → 1024），
hop_length 默认 n_fft//4（256，fps≈86.1）。派生量：
- odf       全频谱通量（onset.spectral_flux，含 DC bin，与
            detect_onsets 的 flux 同口径）
- odf_low   低频（<250 Hz，底鼓/贝斯）谱通量，bin 切法与
            detect_onsets 的 flux_low 完全一致（跳过 DC）
- band_flux 各频段谱通量，频段在 bin 上无缝划分 [1, n_bins)，
            故各段之和 = 跳过 DC 的全频通量
- band_rms  各频段帧 RMS（Parseval，与 chart._energy_envelope
            同公式分频段版）
- chroma    同窗 chroma (12, n_frames)，fusion.chroma_from_
            magnitude 同口径（55~2000 Hz 功率折叠）。注意：这是
            粗纹理 chroma，见下"第二分辨率"。
- rms / centroid  帧 RMS 与归一化谱质心（0~1），与
            chart._energy_envelope 逐点一致

第二分辨率：chroma 长窗（保留，不要强行共享主 STFT）
----------------------------------------------------
chroma 需要的频率分辨率与 onset 相反：22050 Hz 下主窗 1024 点
一个 bin = 21.5 Hz = C4 处 1.4 个半音，Hann 主瓣本身跨音级，
同窗 chroma 的音级串扰大（fusion 文档实测相邻音级漏约 12%），
只够段落级粗纹理（section 特征就是这么用的）。和声变化比
onset 慢（≥一拍），所以 chroma/HCDF 保留独立长窗第二分辨率：
chroma_long 默认 8192 点窗（372 ms，bin 2.7 Hz = C4 处 0.18
半音）、hop 1024（≈21.5 fps），经 fusion.chroma_from_signal
流式折叠、不驻留整张长窗谱。两个分辨率时间轴都遵循 stft.py
中心化约定（帧 m 中心 = m·hop/sr），可按时间对齐插值。
long_chroma=False 时跳过（省一次长窗变换），字段为 None。

接口
----
compute_frontend(y, sr, ...) -> Frontend（dataclass，字段见下）
DEFAULT_BANDS：默认频段（Hz），与 scripts/diag_acf.py 的
低<250 / 中 / 高>2.1k 划分对齐（那边是 bin 写死的 1024 口径，
这里按 Hz 换算，换 sr/n_fft 不漂移）。
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .fusion import chroma_from_magnitude, chroma_from_signal
from .onset import LOW_BAND_HZ, spectral_flux
from .stft import frame_times, freqs, hann, magnitude_spectrogram

__all__ = ["Frontend", "compute_frontend", "DEFAULT_BANDS"]

# (名称, 下限 Hz, 上限 Hz)；上限 None = Nyquist。频段须首尾相接、
# 覆盖 [0, Nyquist]，bin 划分时跳过 DC（bin 0 不进任何频段）。
DEFAULT_BANDS = (
    ("low", 0.0, LOW_BAND_HZ),      # 底鼓 / 贝斯
    ("mid", LOW_BAND_HZ, 2100.0),   # 人声基频 / 吉他主体
    ("high", 2100.0, None),         # 镲片 / 齿音 / 泛音
)


@dataclass
class Frontend:
    """一次 STFT 的全部派生曲线。帧 m 中心时刻 = m·hop_length/sr。

    magnitude   主幅度谱 (n_frames, n_bins)，留给还要自算特征的下游
    freqs       各 bin 中心频率 (n_bins,)
    times       各帧中心时刻 (n_frames,)
    fps         主帧率 sr/hop_length
    odf         全频谱通量 (n_frames,)（含 DC，与 onset flux 同口径）
    odf_low     低频谱通量 (n_frames,)（与 onset flux_low 同口径）
    band_flux   {频段名: 谱通量}，各段 bin 无缝划分 [1, n_bins)
    band_rms    {频段名: 帧 RMS}
    band_bins   {频段名: (lo_bin, hi_bin)} 实际 bin 切分（诊断用）
    chroma      同窗粗 chroma (12, n_frames)
    chroma_long 长窗 chroma (12, n_long_frames) 或 None（第二分辨率）
    chroma_long_fps / chroma_long_times  长窗帧率与帧中心时刻
    rms         帧 RMS (n_frames,)
    centroid    归一化谱质心 0~1 (n_frames,)
    """

    magnitude: np.ndarray
    freqs: np.ndarray
    times: np.ndarray
    fps: float
    n_fft: int
    hop_length: int
    odf: np.ndarray
    odf_low: np.ndarray
    band_flux: dict = field(default_factory=dict)
    band_rms: dict = field(default_factory=dict)
    band_bins: dict = field(default_factory=dict)
    chroma: np.ndarray | None = None
    chroma_long: np.ndarray | None = None
    chroma_long_fps: float | None = None
    chroma_long_times: np.ndarray | None = None
    rms: np.ndarray | None = None
    centroid: np.ndarray | None = None


def _nearest_pow2_samples(sr: int, ms: float) -> int:
    """最接近 ms 毫秒的 2 的幂次样本数（与 onset 同口径：46 ms→1024@22050）。"""
    return 1 << int(round(math.log2(ms * 1e-3 * sr)))


def _band_bin_ranges(bands, bin_freqs: np.ndarray) -> dict:
    """频段 Hz 定义 -> bin 切分 {name: (lo, hi)}，无缝划分 [1, n_bins)。

    相邻频段共用同一条边界 bin（前段 hi = 后段 lo），保证各段
    通量之和恰好等于跳过 DC 的全频通量，不重不漏。边界取
    第一个 >= 上限频率的 bin（与 onset flux_low 的 round 切法
    不同：flux_low 单独按 onset 口径切，见 compute_frontend）。
    """
    n_bins = len(bin_freqs)
    ranges = {}
    lo = 1  # 跳过 DC
    for i, (name, f_lo, f_hi) in enumerate(bands):
        if i == len(bands) - 1:
            hi = n_bins
        else:
            hi = int(np.searchsorted(bin_freqs, f_hi, side="left"))
            hi = min(max(hi, lo + 1), n_bins - (len(bands) - 1 - i))
        ranges[name] = (lo, hi)
        lo = hi
    return ranges


def _validate_bands(bands, sr: int) -> tuple:
    bands = tuple(bands)
    if not bands:
        raise ValueError("bands 不能为空")
    names = [b[0] for b in bands]
    if len(set(names)) != len(names):
        raise ValueError(f"频段名重复: {names}")
    prev_hi = 0.0
    for i, (name, f_lo, f_hi) in enumerate(bands):
        if abs(f_lo - prev_hi) > 1e-9:
            raise ValueError(
                f"频段须首尾相接覆盖 [0, Nyquist]：{name} 下限 {f_lo} != 上一段上限 {prev_hi}")
        if f_hi is None:
            if i != len(bands) - 1:
                raise ValueError("只有最后一段上限可以是 None（Nyquist）")
            prev_hi = sr / 2.0
        else:
            if not f_lo < f_hi <= sr / 2.0:
                raise ValueError(f"频段 {name} 须满足 下限<上限<=sr/2，收到 {f_lo}~{f_hi}")
            prev_hi = float(f_hi)
    if abs(prev_hi - sr / 2.0) > 1e-9:
        raise ValueError(f"最后一段上限须为 Nyquist（{sr / 2.0} Hz 或 None），收到 {prev_hi}")
    return bands


def compute_frontend(
    y: np.ndarray,
    sr: int,
    *,
    n_fft: int | None = None,
    hop_length: int | None = None,
    lag: int = 1,
    gamma: float | None = None,
    max_filter: int = 0,
    bands=DEFAULT_BANDS,
    long_chroma: bool = True,
    chroma_n_fft: int = 8192,
    chroma_hop_length: int = 1024,
) -> Frontend:
    """单声道信号 -> 共享前端派生量（见模块 docstring）。

    lag/gamma/max_filter 透传 onset.spectral_flux，ODF 与频段
    通量共用同一组参数。long_chroma=True（默认）额外算长窗
    chroma 第二分辨率；只要主分辨率时关掉省一次长窗变换。
    """
    y = np.ascontiguousarray(y, dtype=np.float64)
    if y.ndim != 1 or len(y) == 0:
        raise ValueError("y 须为非空一维信号")
    sr = int(sr)
    if sr <= 0:
        raise ValueError(f"sr 须为正，收到 {sr}")
    if n_fft is None:
        n_fft = _nearest_pow2_samples(sr, 46.0)
    n_fft = int(n_fft)
    if hop_length is None:
        hop_length = n_fft // 4
    hop_length = int(hop_length)
    if n_fft < 16 or hop_length < 1:
        raise ValueError(f"须 n_fft>=16 且 hop_length>=1，收到 {n_fft}/{hop_length}")
    bands = _validate_bands(bands, sr)

    mag = magnitude_spectrogram(y, n_fft, hop_length)
    bin_freqs = freqs(n_fft, sr)
    times = frame_times(mag.shape[0], sr, hop_length)
    flux_kw = dict(lag=lag, gamma=gamma, max_filter=max_filter)

    odf = spectral_flux(mag, **flux_kw)
    # odf_low 与 detect_onsets 逐字同切法（round 取 bin、跳过 DC），
    # 保证 tempo 的 odf_low 口径不变；band_flux 的 low 段边界
    # 按 searchsorted 切，可能差 1 个 bin，两者不要混用。
    lo_bin = 1
    hi_bin = max(lo_bin + 1, int(round(LOW_BAND_HZ * n_fft / sr)))
    odf_low = spectral_flux(mag[:, lo_bin:hi_bin], **flux_kw)

    band_bins = _band_bin_ranges(bands, bin_freqs)
    band_flux = {name: spectral_flux(mag[:, lo:hi], **flux_kw)
                 for name, (lo, hi) in band_bins.items()}

    # 帧 RMS / 谱质心：与 chart._energy_envelope 同公式
    # （Parseval：Σ(w·x)² = (|X0|² + 2Σ|Xk|² + |X_{N/2}|²)/N，再除以窗能量 Σw²）
    power = mag ** 2
    n_bins = mag.shape[1]
    w = hann(n_fft)
    denom = n_fft * np.sum(w ** 2)

    def _rms_of(lo: int, hi: int) -> np.ndarray:
        # [lo, hi) bin 的加权功率和：内部 bin 权重 2，DC/Nyquist 权重 1
        seg = power[:, lo:hi]
        weights = np.full(hi - lo, 2.0)
        if lo == 0:
            weights[0] = 1.0
        if hi == n_bins:
            weights[-1] = 1.0
        return np.sqrt(np.maximum(seg @ weights, 0.0) / denom)

    rms = _rms_of(0, n_bins)
    band_rms = {name: _rms_of(lo, hi) for name, (lo, hi) in band_bins.items()}
    amp = mag[:, 1:]
    centroid_hz = (amp * bin_freqs[1:]).sum(axis=1) / np.maximum(amp.sum(axis=1), 1e-12)
    centroid = np.clip(centroid_hz / (sr / 2.0), 0.0, 1.0)

    chroma = chroma_from_magnitude(mag, bin_freqs)
    chroma_long = chroma_long_fps = chroma_long_times = None
    if long_chroma:
        chroma_long, chroma_long_fps = chroma_from_signal(
            y, sr, n_fft=int(chroma_n_fft), hop_length=int(chroma_hop_length))
        chroma_long_times = frame_times(chroma_long.shape[1], sr, int(chroma_hop_length))

    return Frontend(
        magnitude=mag,
        freqs=bin_freqs,
        times=times,
        fps=sr / hop_length,
        n_fft=n_fft,
        hop_length=hop_length,
        odf=odf,
        odf_low=odf_low,
        band_flux=band_flux,
        band_rms=band_rms,
        band_bins=band_bins,
        chroma=chroma,
        chroma_long=chroma_long,
        chroma_long_fps=chroma_long_fps,
        chroma_long_times=chroma_long_times,
        rms=rms,
        centroid=centroid,
    )
