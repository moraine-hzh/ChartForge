"""ChartForge 音高估计：YIN 基频跟踪（只依赖 numpy）+ 封装。整合自用户的 YIN 原型（第二轮版）。

背景：项目原则是核心只依赖 numpy / scipy，音高估计允许用现成库。本模块以自实现的 YIN
（de Cheveigné & Kawahara, 2002）为默认后端——它是 librosa.pyin 的基础算法，原理清楚、实现短、
无额外依赖；`backend="pyin"` 作为可选后端（需要 pip install librosa），用于交叉验证。

原理（四步）：
1. 差分函数 d(τ) = Σ_j (x_j - x_{j+τ})²。信号以周期 T 重复时，
   τ = T 处差分接近 0。展开为能量项减 2 倍自相关，交叉项用 FFT
   批量算（所有帧一起 rfft），避免逐帧逐 τ 的 Python 循环。
2. 累积均值归一化 d'(τ) = d(τ) / ((1/τ) Σ_{k=1..τ} d(k))，d'(0)=1。
   这一步消除 d 随 τ 增大而整体下降的趋势，抑制倍周期（低八度）错误。
3. 绝对阈值：在 [τ_min, τ_max] 内找第一个 d' < threshold 的局部极小；
   找不到就退而取全局最小。取"第一个"而不是"最深的"，是为了避免
   把周期判成真实值的整数倍。
4. 抛物线插值：用极小点左右各一个 d' 值拟合抛物线，顶点给出
   亚样本精度的周期，f0 = sr / τ̂。

置信度取 1 - d'(τ̂) 并截断到 [0, 1]：周期性越强 d' 越接近 0、
置信度越接近 1；噪声帧 d' 接近 1、置信度低；静音帧能量为 0，
直接给 f0=0、置信度 0。

真实混音的鲁棒性（2026-12-27 合成混音实测，见 test_yin_prototype.py）：
人声旋律 + 三音和弦垫音 + 鼓点噪声时，裸 YIN 会锁到和弦的共同周期
（根音/低八度），旋律命中率 0。开预加重 pre_emphasis=0.97（y[n] =
x[n] - 0.97·x[n-1]，等效高通、压低频伴奏）后命中率约 0.91；再把
fmin 抬到 150 避开低音区约 0.92。鼓点噪声本身影响很小（命中率
0.975）。纯净信号/独奏不需要预加重，默认关闭；真实歌曲建议开。

第二轮审查（颤音/滑音/气声/高音区/贝斯线，合成信号实测）：
- 颤音（±50 cents、5 Hz）和滑音（0.5 秒滑一个八度）裸 YIN 命中率
  均为 1.0，中位误差约 3 cents；frame_length=512 更准（约 1.4 cents）
  但低音区窗长不够，默认仍 1024。smooth_f0 已改为只替换偏离邻域
  中位数超过 0.75 半音的帧，否则会把颤音压平（p90 误差 22 cents）。
- 女声高音区 800~1200 Hz 命中率 1.0、误差 <0.25%；但基频超过
  fmax 时会高置信度锁到半频（1300 Hz 在 fmax=1200 时测成 650），
  故默认 fmax 抬到 1600，留颤音余量。
- 气声/白噪声是硬伤：SNR 10 dB 命中率 0.94，5 dB 只剩约 0.15，
  且置信度仍有 0.77（误导）。预加重放大高频噪声、更糟。开
  lowpass_hz=2500 后 SNR 5 dB 回到 1.0；SNR 0 dB 仍基本不可用
  （约 0.16），且低通后噪声自相关会给出虚高置信度，别只看置信度。
- 强贝斯线（55~82 Hz、谐波丰富、总能量超过人声）裸 YIN 命中率 0，
  预加重只能救回约一半。spectral_tilt=1.5（频谱按 f^1.5 倾斜、
  压低频抬高频）单独即可把命中率拉回 1.0；但倾斜会放大气声噪声，
  贝斯+气声并存时用 spectral_tilt=1.5 + lowpass_hz=2000
  （SNR 10 dB 命中率约 0.98，5 dB 仍失败）。低通压太低会切掉
  人声高次谐波：贝斯极强时 lowpass_hz=2000 命中率掉到 0.63、
  3000 仍是 1.0，截止频率要按噪声和贝斯谁更凶权衡。高通滤波
  切掉贝斯基频没用，谐波串的周期还在，照样锁。

与 librosa.pyin 的差异：
- pyin 在 YIN 之上加了概率化处理：对每个候选周期按 d' 分布算概率，
  再用 HMM（隐马尔可夫模型）做帧间平滑，输出 voiced 标志。
  本原型逐帧独立估计，帧间平滑靠可选的 smooth_f0() 中值滤波+
  八度折叠后处理，效果弱于 HMM 但够谱面生成用。
- pyin 默认 fmin/fmax 面向人声（C2~C7 量级）；这里默认 50~1600 Hz，
  覆盖邦多利主唱音域并留有余量，可按需调。
- 纯时域差分对强伴奏混音的鲁棒性弱于 pyin，ChartForge 里只在
  旋律显著、置信度高的帧使用。

封装接口（chart 管线用这些）：
- estimate_pitches(audio, sr, backend="yin", ...) -> PitchResult：每帧 f0 / 置信度 / MIDI，
  低置信帧 MIDI = NaN（"无音高"）。backend 可选 "yin" / "pyin"（阶段 4 调参默认，
  真实混音推荐）/ "fusion"（pyin 主 + yin 高置信补帧）/ "auto"（pyin voiced 过低
  整首切 yin），取舍数据见 estimate_pitches docstring；
- PitchResult.diagnostics：pitch_voiced_ratio 等字段，可直接并入 chart diagnostics；
- note_segments(result) -> list[dict]：置信度达标且音高稳定的连续区间，供长按判定与轨道音高映射。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = [
    "PitchResult",
    "estimate_pitches",
    "note_segments",
    "midi_of",
    "f0_of_midi",
    "yin_pitch",
    "smooth_f0",
]

_BATCH_FRAMES = 2048  # FFT 批量处理的帧数上限，控制内存


def _difference_function_batch(
    frames: np.ndarray, window: int, tau_max: int
) -> np.ndarray:
    """批量差分函数。frames: (n, window + tau_max)，返回 (n, tau_max + 1)。"""
    seg_len = frames.shape[1]
    head = frames[:, :window]
    # 交叉项 c(τ) = Σ_j head_j · x_{j+τ}，FFT 互相关一次算完所有帧
    n_fft = 1 << int(np.ceil(np.log2(seg_len + window)))
    cross = np.fft.irfft(
        np.fft.rfft(frames, n_fft, axis=1)
        * np.conj(np.fft.rfft(head, n_fft, axis=1)),
        n_fft,
        axis=1,
    )[:, : tau_max + 1]
    # 能量项用前缀和
    energy = np.concatenate(
        (np.zeros((frames.shape[0], 1)), np.cumsum(frames**2, axis=1)), axis=1
    )
    e_head = energy[:, window : window + 1]
    e_tail = energy[:, window : window + tau_max + 1] - energy[:, : tau_max + 1]
    d = e_head + e_tail - 2.0 * cross
    d[:, 0] = 0.0
    return np.maximum(d, 0.0)  # 浮点误差可能给出微小负值


def _cmndf_batch(d: np.ndarray) -> np.ndarray:
    """批量累积均值归一化差分函数 d'(τ)。"""
    out = np.ones_like(d)
    cumsum = np.cumsum(d[:, 1:], axis=1)
    taus = np.arange(1, d.shape[1])
    nonzero = cumsum > 0  # 纯静音行 cumsum 为 0，保持 1 避免除零
    out[:, 1:] = np.where(nonzero, d[:, 1:] * taus / np.where(nonzero, cumsum, 1.0), 1.0)
    return out


def _pick_tau_batch(
    cmndf: np.ndarray, tau_min: int, tau_max: int, threshold: float
) -> np.ndarray:
    """每行选周期：第一个低于阈值的局部极小，否则全局最小。"""
    search = cmndf[:, tau_min : tau_max + 1]
    below = search < threshold
    has_below = below.any(axis=1)
    first = np.argmax(below, axis=1)  # 无 below 时为 0，下面用 has_below 区分
    taus = np.where(has_below, tau_min + first, tau_min + np.argmin(search, axis=1))
    # 沿下降方向走到谷底（每帧至多几步）
    for i in range(cmndf.shape[0]):
        if not has_below[i]:
            continue
        tau = taus[i]
        while tau < tau_max and cmndf[i, tau + 1] < cmndf[i, tau]:
            tau += 1
        taus[i] = tau
    return taus


def _parabolic_peak_batch(y: np.ndarray, idx: np.ndarray) -> np.ndarray:
    """批量抛物线插值求极小点位置（亚样本精度）。"""
    rows = np.arange(y.shape[0])
    idx_clipped = np.clip(idx, 1, y.shape[1] - 2)
    a, b, c = y[rows, idx_clipped - 1], y[rows, idx_clipped], y[rows, idx_clipped + 1]
    denom = a - 2.0 * b + c
    shift = np.where(denom != 0, 0.5 * (a - c) / np.where(denom != 0, denom, 1.0), 0.0)
    return np.where((idx <= 0) | (idx >= y.shape[1] - 1), idx.astype(float), idx + shift)


def _spectral_shape(
    audio: np.ndarray, sr: int, tilt: float, lowpass_hz: float | None
) -> np.ndarray:
    """零相位 FFT 频谱整形：f^tilt 倾斜 + 低通（升余弦边沿）。

    离线采谱可用整段 FFT；tilt>0 压低频伴奏/贝斯、抬人声谐波，
    lowpass 压气声等高频噪声。两者可叠加（见模块 docstring 实测）。
    """
    spectrum = np.fft.rfft(audio)
    freqs = np.fft.rfftfreq(len(audio), 1.0 / sr)
    gain = (np.maximum(freqs, 20.0) / 440.0) ** tilt
    if lowpass_hz is not None:
        u = np.clip((np.log2(np.maximum(freqs, 1e-9) / lowpass_hz) / 0.5 + 1) / 2, 0, 1)
        gain = gain * (1.0 - u**2 * (3.0 - 2.0 * u))
    return np.fft.irfft(spectrum * gain, len(audio))


def _check_params(sr, fmin, fmax, frame_length, hop_length, spectral_tilt, lowpass_hz):
    if sr <= 0:
        raise ValueError(f"sr 必须为正，收到 {sr}")
    if not 0 < fmin < fmax:
        raise ValueError(f"须 0 < fmin < fmax，收到 fmin={fmin}, fmax={fmax}")
    if frame_length < 16 or hop_length < 1:
        raise ValueError("frame_length 至少 16、hop_length 至少 1")
    if not np.isfinite(spectral_tilt):
        raise ValueError(f"spectral_tilt 须为有限数，收到 {spectral_tilt}")
    if lowpass_hz is not None and not 0 < lowpass_hz < sr / 2:
        raise ValueError(f"lowpass_hz 须在 (0, sr/2) 内，收到 {lowpass_hz}")


def _preprocess(
    audio: np.ndarray, sr: int, pre_emphasis: float, spectral_tilt: float, lowpass_hz: float | None
) -> np.ndarray:
    """两个后端共用的预处理：转 float64 单声道、NaN/Inf 置 0、频谱整形、预加重。空输入返回空数组。"""
    audio = np.asarray(audio, dtype=np.float64)
    if audio.ndim == 2:
        audio = audio.mean(axis=1)
    audio = audio.ravel()
    if len(audio) == 0:
        return audio
    audio = np.nan_to_num(audio, nan=0.0, posinf=0.0, neginf=0.0)
    if spectral_tilt or lowpass_hz is not None:
        audio = _spectral_shape(audio, sr, spectral_tilt, lowpass_hz)
    if pre_emphasis:
        audio = np.append(audio[0], audio[1:] - pre_emphasis * audio[:-1])
    return audio


def _tau_bounds(sr: int, fmin: float, fmax: float) -> tuple[int, int]:
    """周期搜索范围（样本）：τ_min = floor(sr/fmax)，τ_max = ceil(sr/fmin)。"""
    return max(2, int(np.floor(sr / fmax))), int(np.ceil(sr / fmin))


def _periodicity(
    audio: np.ndarray,
    sr: int,
    frame_length: int,
    hop_length: int,
    fmin: float,
    fmax: float,
    f0: np.ndarray,
    start_offset: int = 0,
) -> np.ndarray:
    """在给定基频 f0 处评估 YIN 的 d'(τ̂)，返回 1 − min d'(τ̂−1..τ̂+1)。

    用于 pyin 后端：librosa 的 voiced_prob 是 HMM 之前的观测概率质量，
    多音混音上普遍偏低（合成混音中位约 0.24，而 Viterbi 判为有声），
    与 YIN 的 1 − d' 不是同一量纲。改在 pyin 选出的周期上算 d'，
    两个后端的 confidence 含义就统一为"该周期上的周期性"，可共用 conf_threshold。
    第 i 帧从 start_offset + i·hop 开始，积分窗长 frame_length（与 yin_pitch 相同）。
    """
    tau_min, tau_max = _tau_bounds(sr, fmin, fmax)
    segment_length = frame_length + tau_max
    n = len(f0)
    need = start_offset + segment_length + (n - 1) * hop_length
    if len(audio) < need:
        audio = np.pad(audio, (0, need - len(audio)))
    starts = start_offset + np.arange(n) * hop_length
    taus_all = np.clip(np.rint(sr / np.maximum(f0, 1e-9)).astype(int), tau_min, tau_max)
    conf = np.zeros(n)
    offsets = np.array([-1, 0, 1])
    for lo in range(0, n, _BATCH_FRAMES):
        hi = min(lo + _BATCH_FRAMES, n)
        frames = np.ascontiguousarray(np.lib.stride_tricks.sliding_window_view(audio, segment_length)[starts[lo:hi]])
        silent = np.max(np.abs(frames), axis=1) < 1e-6
        cmndf = _cmndf_batch(_difference_function_batch(frames, frame_length, tau_max))
        neighbours = np.clip(taus_all[lo:hi][:, None] + offsets, tau_min, tau_max)
        best = np.min(cmndf[np.arange(hi - lo)[:, None], neighbours], axis=1)
        conf[lo:hi] = np.where((f0[lo:hi] > 0) & ~silent, np.clip(1.0 - best, 0.0, 1.0), 0.0)
    return conf


def yin_pitch(
    audio: np.ndarray,
    sr: int,
    frame_length: int = 1024,
    hop_length: int = 512,
    fmin: float = 50.0,
    fmax: float = 1600.0,
    threshold: float = 0.1,
    pre_emphasis: float = 0.0,
    spectral_tilt: float = 0.0,
    lowpass_hz: float | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """逐帧估计基频。

    参数：
        audio: 单声道 float 音频（一维）；二维按 (样本, 声道) 取均值混为单声道。
            空数组返回空结果；NaN/Inf 样本按 0 处理；短于一帧的音频补零算一帧。
        sr: 采样率
        frame_length: 差分函数的积分窗长（样本数）。须明显大于最长周期
            sr/fmin；默认 1024 在 22050 Hz 下约 46 ms。
        hop_length: 帧移
        fmin/fmax: 基频搜索范围（Hz）
        threshold: YIN 绝对阈值，越小越严格（原论文推荐 0.1~0.15）
        pre_emphasis: 预加重系数，0 关闭。真实混音建议 0.97，
            压低频伴奏、防锁到和弦根音（见模块 docstring 实测）。
            气声噪声大时不要开（放大高频噪声）。
        spectral_tilt: 频谱倾斜指数，0 关闭。强贝斯/低频伴奏建议 1.5，
            比预加重压得狠；会放大气声噪声，与 lowpass_hz 叠加用。
        lowpass_hz: 低通截止频率，None 关闭。气声/噪声建议 2000~2500。

    返回 (f0, confidence, times)：
        f0: 每帧基频 Hz，静音帧为 0
        confidence: 0~1，1 - d'(τ̂)
        times: 每帧中心时间（秒）
    """
    _check_params(sr, fmin, fmax, frame_length, hop_length, spectral_tilt, lowpass_hz)
    audio = _preprocess(audio, sr, pre_emphasis, spectral_tilt, lowpass_hz)
    if len(audio) == 0:
        return np.zeros(0), np.zeros(0), np.zeros(0)

    tau_min, tau_max = _tau_bounds(sr, fmin, fmax)
    segment_length = frame_length + tau_max
    if len(audio) < segment_length:
        audio = np.pad(audio, (0, segment_length - len(audio)))
    starts = np.arange(0, len(audio) - segment_length + 1, hop_length)

    f0 = np.zeros(len(starts))
    confidence = np.zeros(len(starts))
    for lo in range(0, len(starts), _BATCH_FRAMES):
        batch_starts = starts[lo : lo + _BATCH_FRAMES]
        frames = np.lib.stride_tricks.sliding_window_view(audio, segment_length)[
            batch_starts
        ]
        silent = np.max(np.abs(frames), axis=1) < 1e-6
        cmndf = _cmndf_batch(
            _difference_function_batch(np.ascontiguousarray(frames), frame_length, tau_max)
        )
        taus = _pick_tau_batch(cmndf, tau_min, tau_max, threshold)
        tau_hat = _parabolic_peak_batch(cmndf, taus)
        rows = np.arange(len(batch_starts))
        f0[lo : lo + len(batch_starts)] = np.where(silent, 0.0, sr / tau_hat)
        confidence[lo : lo + len(batch_starts)] = np.where(
            silent, 0.0, np.clip(1.0 - cmndf[rows, taus], 0.0, 1.0)
        )

    times = (starts + frame_length / 2) / sr
    return f0, confidence, times


def smooth_f0(
    f0: np.ndarray,
    confidence: np.ndarray | None = None,
    window: int = 5,
    conf_threshold: float = 0.5,
) -> np.ndarray:
    """中值滤波 + 八度折叠后处理，压逐帧 YIN 的八度跳变和孤立野点。

    只用置信度达标的帧算邻域中位数（log2 域）；与中位数差超过
    半个八度（比值 > √2）的帧先按八度折叠回中位数附近。折叠后
    仍偏离中位数超过 0.75 半音的帧才用中位数替换，其余保留原值——
    全帧中值滤波会把 ±50 cents 颤音压平（p90 误差从约 5 涨到
    22 cents）。未达标帧保持 0（无声），不硬填。
    window 为奇数帧数，默认 5（hop 512@22050 约 116 ms）。
    """
    f0 = np.asarray(f0, dtype=np.float64).copy()
    if len(f0) == 0:
        return f0
    voiced = f0 > 0
    if confidence is not None:
        voiced &= np.asarray(confidence) >= conf_threshold
    if not voiced.any():
        return np.where(voiced, f0, 0.0)

    log_f0 = np.where(voiced, np.log2(np.maximum(f0, 1e-9)), np.nan)
    half = window // 2
    padded = np.pad(log_f0, half, constant_values=np.nan)
    windows = np.lib.stride_tricks.sliding_window_view(padded, window)
    has = np.isfinite(windows).any(axis=1)  # 整窗无声的帧没有中位数（有声帧必为 True）
    median = np.zeros(len(f0))
    median[has] = np.nanmedian(windows[has], axis=1)
    median = np.where(has, median, log_f0)

    # 八度折叠：差超过半八度就整八度搬回中位数附近
    diff = log_f0 - median
    folded = log_f0 - np.round(diff)
    use_folded = voiced & (np.abs(diff) > 0.5)
    smoothed_log = np.where(use_folded, folded, log_f0)
    # 只替换仍偏离中位数过远的孤立野点，保留颤音/滑音的真实轨迹
    outlier = voiced & (np.abs(smoothed_log - median) > 0.75 / 12)
    smoothed_log = np.where(outlier, median, smoothed_log)
    return np.where(voiced, 2.0**smoothed_log, 0.0)


# ---------------------------------------------------------------- 封装

def midi_of(f0: np.ndarray) -> np.ndarray:
    """频率 → MIDI 音高：m = 69 + 12·log2(f / 440)。f ≤ 0 或 NaN 处给 NaN。"""
    f0 = np.asarray(f0, dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        out = 69.0 + 12.0 * np.log2(f0 / 440.0)
    return np.where(np.isfinite(out) & (f0 > 0), out, np.nan)


def f0_of_midi(midi: np.ndarray) -> np.ndarray:
    """MIDI 音高 → 频率：f = 440·2^((m − 69) / 12)。"""
    return 440.0 * 2.0 ** ((np.asarray(midi, dtype=np.float64) - 69.0) / 12.0)


@dataclass
class PitchResult:
    """逐帧音高。

    times       每帧中心时刻（秒）
    f0          基频 Hz，无声帧为 0（smooth 后）
    confidence  0 ~ 1，YIN 为 1 − d'(τ̂)
    midi        MIDI 音高；无声或置信度 < conf_threshold 的帧为 NaN
    backend     "yin" / "pyin" / "fusion" / "auto:pyin" / "auto:yin"
    frame_source 逐帧来源码 int8：0 无音高、1 pyin、2 yin（单后端亦填）
    voiced_ratio_pyin / voiced_ratio_yin
                fusion/auto 时两个子后端各自的 voiced ratio（合并/切换前，
                各按其 conf 门）；单后端时只填自己那个，另一个为 None
    fill_ratio  fusion 时 yin 补入帧占总帧比例；非 fusion 为 None
    """

    times: np.ndarray
    f0: np.ndarray
    confidence: np.ndarray
    midi: np.ndarray
    backend: str
    hop_length: int
    frame_length: int
    conf_threshold: float = 0.5
    frame_source: np.ndarray | None = None
    voiced_ratio_pyin: float | None = None
    voiced_ratio_yin: float | None = None
    fill_ratio: float | None = None

    @property
    def voiced(self) -> np.ndarray:
        return np.isfinite(self.midi)

    @property
    def voiced_ratio(self) -> float:
        return float(self.voiced.mean()) if len(self.midi) else 0.0

    @property
    def diagnostics(self) -> dict:
        """可直接并入 chart diagnostics/meta 的 JSON 可序列化字典。

        字段名（协调者接线用）：pitch_backend / pitch_voiced_ratio /
        pitch_voiced_ratio_pyin / pitch_voiced_ratio_yin / pitch_fill_ratio /
        pitch_n_frames / pitch_n_voiced / pitch_conf_threshold。
        """
        return {
            "pitch_backend": self.backend,
            "pitch_voiced_ratio": self.voiced_ratio,
            "pitch_voiced_ratio_pyin": self.voiced_ratio_pyin,
            "pitch_voiced_ratio_yin": self.voiced_ratio_yin,
            "pitch_fill_ratio": self.fill_ratio,
            "pitch_n_frames": int(len(self.midi)),
            "pitch_n_voiced": int(self.voiced.sum()),
            "pitch_conf_threshold": float(self.conf_threshold),
        }

    def midi_at(self, times: np.ndarray) -> np.ndarray:
        """任意时刻的音高：对有声帧线性插值；离最近有声帧超过 1.5 个帧移的视为无声（NaN）。"""
        v = self.voiced
        times = np.asarray(times, dtype=np.float64)
        if v.sum() < 1:
            return np.full(times.shape, np.nan)
        vt, vm = self.times[v], self.midi[v]
        out = np.interp(times, vt, vm, left=np.nan, right=np.nan)
        idx = np.searchsorted(vt, times)
        left = vt[np.clip(idx - 1, 0, len(vt) - 1)]
        right = vt[np.clip(idx, 0, len(vt) - 1)]
        gap = np.minimum(np.abs(times - left), np.abs(right - times))
        hop_s = float(self.times[1] - self.times[0]) if len(self.times) > 1 else self.hop_length / 22050.0
        out[gap > 1.5 * hop_s] = np.nan
        return out


def _pyin_backend(y, sr, *, fmin, fmax, frame_length, hop_length, **kw):
    try:
        import librosa  # noqa: WPS433（可选依赖，按需导入）
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "backend='pyin' 需要 librosa：pip install librosa（或改用默认的 backend='yin'）"
        ) from exc
    # 阶段 4 调参默认（校准五首 + 合成真值，见 estimate_pitches docstring）：
    # librosa 默认 no_trough_prob=0.01 / beta_parameters=(2,18) 在真实混音上
    # HMM voiced 判定过严（voiced 0.03~0.18）；放宽到 0.1 / (2,8) 后五首
    # voiced 0.13~0.50 且相邻帧跳变 >6 半音占比仍为 0。调用方可显式覆盖。
    kw.setdefault("no_trough_prob", 0.1)
    kw.setdefault("beta_parameters", (2, 8))
    center = kw.pop("center", False)
    if len(y) < frame_length:  # 与 yin_pitch 一致：不足一帧补零算一帧（librosa 会直接抛异常）
        y = np.pad(y, (0, frame_length - len(y)))
    f0, voiced_flag, _ = librosa.pyin(
        y, fmin=fmin, fmax=fmax, sr=sr, frame_length=frame_length, hop_length=hop_length, center=center, **kw
    )
    f0 = np.nan_to_num(np.asarray(f0, dtype=np.float64), nan=0.0)
    f0 = np.where(np.asarray(voiced_flag, dtype=bool), f0, 0.0)
    # center=True 时 librosa 先在两端各补 frame_length//2 再分帧，帧 i 中心是 i·hop；
    # center=False 时帧 i 从 i·hop 开始，中心是 i·hop + frame_length/2（与 yin_pitch 一致）。
    pad = frame_length // 2 if center else 0
    if center:
        y = np.pad(y, (pad, pad), mode=kw.get("pad_mode", "constant"))
        times = np.arange(len(f0)) * hop_length / sr
    else:
        times = (np.arange(len(f0)) * hop_length + frame_length / 2) / sr
    conf = _periodicity(y, sr, frame_length, hop_length, fmin, fmax, f0, start_offset=pad)
    return f0, conf, times


def _run_single(audio, sr, backend, *, conf_threshold, smooth, frame_length,
                hop_length, fmin, fmax, backend_kwargs) -> PitchResult:
    """在已预处理的 audio 上跑单个后端（yin/pyin），不重复预处理。"""
    if backend == "yin":
        kw = dict(backend_kwargs)
        threshold = kw.pop("threshold", 0.1)
        if kw:
            raise TypeError(f"yin 后端不认识参数 {sorted(kw)}")
        f0, conf, times = yin_pitch(
            audio, sr, frame_length=frame_length, hop_length=hop_length,
            fmin=fmin, fmax=fmax, threshold=threshold,
        )
    else:  # pyin
        f0, conf, times = _pyin_backend(
            audio, sr, fmin=fmin, fmax=fmax, frame_length=frame_length,
            hop_length=hop_length, **backend_kwargs,
        )
    if smooth:
        f0 = smooth_f0(f0, conf, conf_threshold=conf_threshold)
    voiced = (f0 > 0) & (conf >= conf_threshold)
    midi = np.where(voiced, midi_of(f0), np.nan)
    source = np.where(voiced, 1 if backend == "pyin" else 2, 0).astype(np.int8)
    result = PitchResult(
        times=np.asarray(times, dtype=np.float64),
        f0=np.asarray(f0, dtype=np.float64),
        confidence=np.asarray(conf, dtype=np.float64),
        midi=midi, backend=backend, hop_length=int(hop_length),
        frame_length=int(frame_length), conf_threshold=float(conf_threshold),
        frame_source=source,
    )
    if backend == "pyin":
        result.voiced_ratio_pyin = result.voiced_ratio
    else:
        result.voiced_ratio_yin = result.voiced_ratio
    return result


def _merge_fusion(pyin: PitchResult, yin: PitchResult, fill_conf_threshold: float) -> PitchResult:
    """pyin 有声帧为主，pyin 无声处用 yin 高置信帧补（同帧网格、按下标对齐）。"""
    n = min(len(pyin.midi), len(yin.midi))
    pm, ym = pyin.midi[:n], yin.midi[:n]
    fill = ~np.isfinite(pm) & np.isfinite(ym) & (yin.confidence[:n] >= fill_conf_threshold)
    midi = np.where(np.isfinite(pm), pm, np.where(fill, ym, np.nan))
    f0 = np.where(np.isfinite(midi), f0_of_midi(np.nan_to_num(midi)), 0.0)
    conf = np.where(np.isfinite(pm), pyin.confidence[:n], yin.confidence[:n])
    source = np.where(np.isfinite(pm), 1, np.where(fill, 2, 0)).astype(np.int8)
    return PitchResult(
        times=pyin.times[:n], f0=f0, confidence=conf, midi=midi,
        backend="fusion", hop_length=pyin.hop_length,
        frame_length=pyin.frame_length, conf_threshold=pyin.conf_threshold,
        frame_source=source,
        voiced_ratio_pyin=pyin.voiced_ratio, voiced_ratio_yin=yin.voiced_ratio,
        fill_ratio=float(fill.mean()) if n else 0.0,
    )


def estimate_pitches(
    audio: np.ndarray,
    sr: int,
    *,
    backend: str = "yin",
    conf_threshold: float | None = None,
    smooth: bool = True,
    frame_length: int = 1024,
    hop_length: int = 512,
    fmin: float = 50.0,
    fmax: float = 1600.0,
    pre_emphasis: float = 0.0,
    spectral_tilt: float = 0.0,
    lowpass_hz: float | None = None,
    fill_conf_threshold: float = 0.6,
    auto_voiced_threshold: float = 0.10,
    **backend_kwargs,
) -> PitchResult:
    """逐帧音高估计。真实混音建议 pre_emphasis=0.97（见模块 docstring）。

    后端：
    - "yin"：自实现 YIN，conf_threshold 默认 0.5。
    - "pyin"：librosa.pyin，阶段 4 调参默认 no_trough_prob=0.1、
      beta_parameters=(2, 8)（见 _pyin_backend），conf_threshold 默认 0.4。
      校准五首（fmin=150/fmax=1600/pre_emphasis=0.97）voiced ratio
      0.131~0.505、候选 onset 音高覆盖 0.185~0.521、相邻帧跳变 >6 半音
      占比 0；调参前（librosa 默认 + conf 0.5）voiced 仅 0.030~0.181。
      conf 门不能照搬 yin 的 0.5：pyin 的 τ 由 HMM 选、d'(τ) 系统性高于
      yin 自选 τ 的 d'，0.5 会误杀大量正确帧；降到 0.3 覆盖更高
      （voiced 0.215~0.600）但合成真值（旋律+垫音+贝斯+鼓、含休止）上
      休止段误报有声率从 conf 0.4 的 0.013 涨到 0.462，故默认取 0.4。
    - "fusion"：调参 pyin 为主 + yin 补 pyin 无声且 yin confidence >=
      fill_conf_threshold（默认 0.6）的帧。五首实测补入仅占 0.19%~0.39%
      帧、onset 覆盖 +0.2~0.5 个百分点，同时引入 0.1%~0.6% 的 >6 半音
      跳变——调参后增益可忽略，保留作可选策略，不作推荐默认。
      fusion 要求两后端同帧网格，不支持 center=True。
    - "auto"：先跑调参 pyin，voiced_ratio < auto_voiced_threshold
      （默认 0.10）时整首切 yin；结果 backend 标 "auto:pyin"/"auto:yin"，
      两个子后端的 voiced ratio 都记在结果上。调参后五首 pyin 均
      >= 0.131 且稳定性全面优于 yin（yin >6 半音跳变 4.9%~8.7%），
      auto 主要作 pyin 异常缺席时的保险。

    预加重 / 频谱倾斜 / 低通对所有后端一视同仁（预处理先于后端，fusion/
    auto 两个子后端共用同一份预处理音频）。低置信帧 MIDI 记 NaN。
    backend_kwargs：yin 接收 threshold；pyin 接收 librosa.pyin 参数
    （center、resolution、switch_prob、no_trough_prob、beta_parameters 等，
    显式传入可覆盖调参默认）；fusion/auto 中 threshold 归 yin、其余归 pyin。
    结果 diagnostics 属性可直接并入 chart diagnostics（字段名见 PitchResult）。
    """
    if backend not in ("yin", "pyin", "fusion", "auto"):
        raise ValueError(
            f"未知音高后端 {backend!r}，可选 'yin' / 'pyin' / 'fusion' / 'auto'")
    if not 0.0 <= fill_conf_threshold <= 1.0:
        raise ValueError(f"fill_conf_threshold 须在 [0, 1] 内，收到 {fill_conf_threshold}")
    if not 0.0 <= auto_voiced_threshold <= 1.0:
        raise ValueError(f"auto_voiced_threshold 须在 [0, 1] 内，收到 {auto_voiced_threshold}")
    if conf_threshold is None:
        conf_threshold = 0.5 if backend == "yin" else 0.4
    _check_params(sr, fmin, fmax, frame_length, hop_length, spectral_tilt, lowpass_hz)
    audio = _preprocess(audio, sr, pre_emphasis, spectral_tilt, lowpass_hz)
    if len(audio) == 0:
        return PitchResult(np.zeros(0), np.zeros(0), np.zeros(0), np.zeros(0),
                           backend, int(hop_length), int(frame_length),
                           float(conf_threshold), frame_source=np.zeros(0, dtype=np.int8))
    common = dict(smooth=smooth, frame_length=frame_length, hop_length=hop_length,
                  fmin=fmin, fmax=fmax)
    if backend in ("yin", "pyin"):
        return _run_single(audio, sr, backend, conf_threshold=conf_threshold,
                           backend_kwargs=backend_kwargs, **common)
    kw = dict(backend_kwargs)
    yin_kw = {"threshold": kw.pop("threshold")} if "threshold" in kw else {}
    if backend == "fusion" and kw.get("center"):
        raise ValueError("fusion 要求 pyin/yin 同帧网格，不支持 center=True")
    pyin = _run_single(audio, sr, "pyin", conf_threshold=conf_threshold,
                       backend_kwargs=kw, **common)
    if backend == "auto" and pyin.voiced_ratio >= auto_voiced_threshold:
        pyin.backend = "auto:pyin"
        return pyin
    # yin 子后端用自己的 conf 门 0.5（fusion 时放宽到 fill 门以便补帧判定）
    yin_gate = min(0.5, fill_conf_threshold) if backend == "fusion" else 0.5
    yin = _run_single(audio, sr, "yin", conf_threshold=yin_gate,
                      backend_kwargs=yin_kw, **common)
    if backend == "fusion":
        return _merge_fusion(pyin, yin, fill_conf_threshold)
    yin.backend = "auto:yin"
    yin.voiced_ratio_pyin = pyin.voiced_ratio
    return yin

def note_segments(result: PitchResult, min_duration: float = 0.15, pitch_tol: float = 1.0) -> list[dict]:
    """把有声帧串成"音高段"：置信度达标、音高稳定（与段中位音高差 ≤ pitch_tol 半音、相邻帧跳变 < pitch_tol）。

    返回 [{start_s, end_s, midi_median, conf_mean, n_frames}]，按时间升序。短于 min_duration 的段丢弃。
    """
    v = result.voiced
    times, midi, conf = result.times, result.midi, result.confidence
    segs: list[dict] = []
    start = None
    vals: list[float] = []
    for i in range(len(v) + 1):
        ok = i < len(v) and v[i]
        if ok and start is not None:
            med = float(np.median(vals))
            if abs(midi[i] - midi[i - 1]) >= pitch_tol or abs(midi[i] - med) > pitch_tol:
                ok = False  # 音高变了：当前段在此帧前结束，当前帧另起新段
                _close_segment(segs, times, start, i, vals, conf, min_duration)
                start, vals = None, []
        if ok and start is None:
            start = i
            vals = []
        if ok:
            vals.append(float(midi[i]))
        elif start is not None:
            _close_segment(segs, times, start, i, vals, conf, min_duration)
            start, vals = None, []
    return segs


def _close_segment(segs, times, start, end, vals, conf, min_duration):
    if end <= start or not vals:
        return
    start_s = float(times[start])
    end_s = float(times[end - 1]) + (float(times[1] - times[0]) if len(times) > 1 else 0.0)
    if end_s - start_s < min_duration:
        return
    segs.append({
        "start_s": start_s,
        "end_s": end_s,
        "midi_median": float(np.median(vals)),
        "conf_mean": float(np.mean(conf[start:end])),
        "n_frames": int(end - start),
    })
