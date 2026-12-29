"""分频带谱通量 onset 检测（频带来源标注）—— 原型 onset_prototype 并入版。

与 onset.py（GLM 全频带谱通量）的分工：onset.py 是现行主线（粗检 +
短窗精定位、flux/flux_low 喂 tempo）；本模块是并行候选，重点不在刷
click 精度，而在**频带来源标注**：写谱时区分鼓点和旋律音符（鼓点决定
拍位骨架、双押时机；旋律决定轨道走向和长按），所以每个 onset 带来源
标签。是否、何时切主线由 A/B（scripts/onset_ab.py，合成信号）与真实
歌曲校准决定，本模块不自行接管 chart.py。

并入时相对原型的三处改动（算法本体不变）：
1. 删内部 STFT，改吃共享前端 stft.magnitude_spectrogram（中心化帧：
   第 m 帧中心时刻 = m·hop/sr，两端镜像填充；原型是非中心化帧、
   帧中心 = (m·hop + n_fft/2)/sr，时间轴等价、帧网格平移半窗）。
2. strengths 归一到 0-1（按本曲最大值归一，与 onset.py 的
   norm[frames] 同口径）；原型是峰值/门限之和、约 1 起步无上界，
   下游 select/beat 的强度权重默认 0-1 量级，不能直接喂。
3. 来源标注只标注、不进取舍：峰值拾取与跨频带合并只看通量与时间，
   不看来源标签；BAND_WEIGHTS 只决定标签取哪个频带（argmax），
   改权重只改 sources/band_strengths，不改 times/strengths/检出集合
   （tests/test_onset_band.py 有回归测试锁这条）。

方法：
1. STFT（共享前端，Hann 窗，默认 n_fft=2048、hop=128）算幅度谱。
2. 分三个频带各算一条谱通量曲线（log 幅度正差分、每 bin 均值）：
   - low  20–150 Hz：底鼓、贝斯基频
   - mid  150–2000 Hz：旋律/人声基频与低次谐波
   - high 2000 Hz 以上：踩镲、军鼓噪声、打击乐
3. 每条曲线独立做自适应门限峰值拾取：门限 = 局部中位数 +
   k * 局部 MAD（滑动窗口约 0.5s），峰值须为局部极大且相邻
   峰间隔 >= min_interval（默认 50ms，16 分 @300BPM 的下限）。
   分频带拾取的好处：强鼓点不会把同时刻的弱旋律音盖掉，
   反之亦然；代价是同一事件可能在多个频带各报一次，靠第 4 步合并。
4. 跨频带合并：时间差 <= merge_window（默认 30ms）的各频带 onset
   合并为一个事件，来源标签 = 加权原始通量最大的频带
   （权重见 BAND_WEIGHTS）；同时保留三频带加权通量，生成器可自行再判
   （如 low 与 mid 都强 = 鼓+旋律同刻，适合双押）。合并只按时间，
   来源不参与保留/丢弃决定（见上第 3 条）。
5. 两级定位精修：谱通量峰对脉冲型 onset 系统性提前（窗长一半
   量级）。粗定位用通量峰帧，精修在时域做：取粗定位前 20ms 到
   后 60ms 的波形，算短时能量包络（2ms 平滑），找包络对数导数
   最大处作为真实起点；找不到明显上升沿时退回粗定位。

接口：
    detect_onsets(audio, sr) -> OnsetResult
        times      (N,) float 秒，已精修，升序
        strengths  (N,) float 0-1（本曲最大值归一，最大者 = 1）
        sources    (N,) str   'low'/'mid'/'high' 主导频带（仅标注）
        band_strengths (N,3)  low/mid/high 加权原始通量（未归一）
        coarse_times (N,)     精修前粗定位，供偏差诊断

注意：本模块的 OnsetResult 与 onset.py 的同名类字段不同（那边是
frames/flux/fps/flux_low），不是同一个类；onset_superflux 与本模块
共用本类（原型期即如此），三者 A/B 时按 times/strengths 对齐即可。

已知限制：
- 贝斯与底鼓同在 low 频带，分不开；生成器靠节拍位置区分
  （底鼓在正拍、贝斯常跟和弦根音走），本模块只标 low。
- 军鼓横跨 mid/high，标签可能在两者间跳；band_strengths 里
  两边都高就是军鼓特征。
- 持续音内部的音高滑动（滑音、颤音）不产生新 onset，符合
  写谱需要（长按不重触发）——但颤音跨 bin 搬家仍会冒假峰
  （原型实测颤音长音假峰多），那是 onset_superflux 的主场。
- 极密段落（32 分连打）min_interval=50ms 会漏，EXPERT 谱面
  本身也很少写到那个密度，可调小到 30ms。
- strengths 是相对量（本曲最大值 = 1）：安静段落的弱音与副歌
  强音不可跨曲比较，跨段落比较也受全曲最强事件支配。
- 精修后偶有同刻重复：两频带粗定位差超过 merge_window 未合并、
  精修又吸附到同一上升沿（原型即有，合成 click 22 检出含 2 对
  同刻重复，重复者 strength 接近 0）；下游同格合并留最强可吸收，
  本模块未做精修后去重（保持原型行为，A/B 时计入密度/精确率）。
- 首尾半窗（默认约 46ms）内的 onset 不检（边界保护，见代码注释）。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import signal as sp_signal

from .stft import frame_times as _frame_times
from .stft import freqs as _freqs
from .stft import magnitude_spectrogram

__all__ = ["BANDS", "BAND_WEIGHTS", "OnsetResult", "detect_onsets"]

BANDS = [("low", 20.0, 150.0), ("mid", 150.0, 2000.0), ("high", 2000.0, None)]
# 来源标注的音乐显著性先验：镲声几乎每拍都在，若按原始通量
# 直接比会盖过旋律；生成器关心的是鼓/旋律骨架，高频只在
# 独自出现时才标 high。权重只进标签 argmax 与 band_strengths，
# 不进峰值拾取/合并取舍（见模块文档第 3 条）。
BAND_WEIGHTS = np.array([1.0, 1.15, 0.65])


@dataclass
class OnsetResult:
    times: np.ndarray
    strengths: np.ndarray
    sources: np.ndarray
    band_strengths: np.ndarray
    coarse_times: np.ndarray

    def __len__(self):
        return len(self.times)


def _empty() -> OnsetResult:
    return OnsetResult(np.array([]), np.array([]),
                       np.array([], dtype=object),
                       np.zeros((0, 3)), np.array([]))


def _band_flux(mag, sr, n_fft):
    """三频带谱通量，返回 (3, n_frames)。onset_superflux 的来源标注共用。"""
    freqs = _freqs(n_fft, sr)
    log_mag = np.log1p(mag * 10.0)
    diff = np.diff(log_mag, axis=0, prepend=log_mag[:1])
    diff = np.maximum(diff, 0.0)
    fluxes = []
    for _, lo, hi in BANDS:
        mask = freqs >= lo
        if hi is not None:
            mask &= freqs < hi
        # 用每 bin 平均而非求和：三频带 bin 数差两个数量级，
        # 求和会让 high 永远碾压，来源标注全偏高频
        fluxes.append(diff[:, mask].mean(axis=1))
    return np.array(fluxes)  # (3, n_frames)


def _adaptive_peaks(flux, hop_s, k=4.0, min_interval_s=0.05):
    """自适应门限峰值拾取，返回 (帧索引, 归一化强度=峰值/门限, 原始通量)。"""
    n = len(flux)
    if n == 0 or flux.max() <= 0:
        return np.array([], dtype=int), np.array([]), np.array([])
    win = max(5, int(round(0.5 / hop_s)) | 1)  # ~0.5s 奇数窗
    # 局部中位数与 MAD：门限曲线变化慢，抽稀 4 倍算再插值，
    # 全分辨率 medfilt 是性能瓶颈（3 分钟音频占大半耗时）
    dec = 4
    sub = flux[::dec]
    sub_win = max(5, (win // dec) | 1)
    sub_med = sp_signal.medfilt(sub, sub_win)
    sub_mad = sp_signal.medfilt(np.abs(sub - sub_med), sub_win)
    xs = np.arange(len(sub)) * dec
    med = np.interp(np.arange(n), xs, sub_med)
    mad = np.interp(np.arange(n), xs, sub_mad)
    # 门限下限：全局 90 分位的 8%，防静音段门限塌到 0 乱报
    floor = np.percentile(flux, 90) * 0.08
    threshold = med + k * 1.4826 * mad + floor
    min_dist = max(1, int(round(min_interval_s / hop_s)))
    peaks, _ = sp_signal.find_peaks(flux, height=threshold, distance=min_dist)
    # 边界帧不参与（共享前端镜像填充在首尾制造的拐点假峰）
    peaks = peaks[(peaks > 0) & (peaks < n - 1)]
    if len(peaks) == 0:
        return peaks, np.array([]), np.array([])
    return peaks, flux[peaks] / np.maximum(threshold[peaks], 1e-12), flux[peaks]


def _refine_time(audio, sr, coarse_s):
    """时域精修：在粗定位附近找能量包络上升沿最陡处。onset_superflux 共用。"""
    # 粗定位系统性偏早（通量在 onset 进入窗时就涨），真实起点
    # 在粗定位之后：搜索窗向后开 [−20ms, +60ms]
    lo = max(0, int((coarse_s - 0.02) * sr))
    hi = min(len(audio), int((coarse_s + 0.06) * sr))
    if hi - lo < int(0.01 * sr):
        return coarse_s
    seg = audio[lo:hi].astype(np.float64)
    # 2ms 平滑的能量包络（反射填充防边缘假上升沿）
    win = max(1, int(0.002 * sr))
    padded = np.pad(seg ** 2, win, mode="reflect")
    env = np.convolve(padded, np.ones(win) / win, mode="same")[win:-win]
    log_env = np.log(env + 1e-12)
    deriv = np.diff(log_env)
    # 上升沿须有足够陡度，否则退回粗定位
    idx = int(np.argmax(deriv))
    if deriv[idx] < 0.02:  # 每样本对数增量太小 = 无明显起点
        return coarse_s
    return (lo + idx) / sr


def _normalize_strengths(strengths: np.ndarray) -> np.ndarray:
    """strength 归一到 0-1（本曲最大值 = 1，与 onset.py 同口径）。"""
    if len(strengths) == 0:
        return strengths
    peak = float(np.max(strengths))
    if peak <= 0:
        return np.zeros_like(strengths)
    return strengths / peak


def detect_onsets(audio, sr, n_fft=2048, hop=128, k=4.0,
                  min_interval_s=0.05, merge_window_s=0.03):
    if k <= 0 or min_interval_s <= 0 or merge_window_s < 0:
        raise ValueError(
            f"k/min_interval_s 须为正、merge_window_s 须非负: "
            f"{k}, {min_interval_s}, {merge_window_s}")
    audio = np.asarray(audio, dtype=np.float64)
    if audio.ndim > 2:
        raise ValueError(f"audio 须为一维或 (样本, 声道)，收到 shape={audio.shape}")
    if audio.ndim == 2:  # 立体声取均值
        audio = audio.mean(axis=1)
    audio = np.nan_to_num(audio)
    if len(audio) == 0 or sr <= 0:
        return _empty()
    peak_amp = np.max(np.abs(audio))
    if peak_amp > 0:
        audio = audio / peak_amp

    # 共享前端：中心化帧，第 m 帧中心时刻 m·hop/sr
    mag = magnitude_spectrogram(audio, n_fft, hop)
    fluxes = _band_flux(mag, sr, n_fft)
    hop_s = hop / sr
    frame_times = _frame_times(mag.shape[0], sr, hop)

    # 边界保护（与 onset.py 同口径）：窗伸出信号首尾的帧吃的是镜像
    # 填充，通量峰是填充拐点不是真事件，粗定位落在首尾半窗内的丢弃。
    # 代价：开头/结尾半窗（默认约 46ms）内的真 onset 检不出。
    lo_t = (n_fft / 2) / sr
    hi_t = (len(audio) - n_fft / 2) / sr
    events = []  # (time, band_idx, norm_strength, raw_flux)
    for b in range(3):
        peaks, norm, raw = _adaptive_peaks(fluxes[b], hop_s, k, min_interval_s)
        for p, s, r in zip(peaks, norm, raw):
            if lo_t <= frame_times[p] <= hi_t:
                events.append((frame_times[p], b, float(s), float(r)))
    if not events:
        return _empty()
    events.sort()

    # 跨频带合并：只按时间窗，不看来源（来源不进取舍）
    merged = []
    cur = [events[0]]
    for ev in events[1:]:
        if ev[0] - cur[-1][0] <= merge_window_s:
            cur.append(ev)
        else:
            merged.append(cur)
            cur = [ev]
    merged.append(cur)

    times, strengths, sources, band_str, coarse = [], [], [], [], []
    for group in merged:
        # 来源标注用加权原始通量，不用峰值/门限：后者测的是
        # "意外程度"，高频带间歇性强、门限极低，永远碾压。
        # 这一步只产出标签与 band_strengths，不决定事件去留。
        bs = np.zeros(3)
        for _, b, s, r in group:
            bs[b] = max(bs[b], r * BAND_WEIGHTS[b])
        # 粗定位取最强频带事件的时间
        t_coarse = max(group, key=lambda e: e[2])[0]
        t_refined = _refine_time(audio, sr, t_coarse)
        times.append(t_refined)
        coarse.append(t_coarse)
        strengths.append(float(sum(e[2] for e in group)))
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
