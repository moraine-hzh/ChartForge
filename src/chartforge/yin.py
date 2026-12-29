"""YIN 基频估计——对照/兜底实现（只依赖 numpy），不自动启用。

状态（关卡 2 子任务 D）：管线默认音高后端是 pitch.py 的
estimate_pitches（内置同源 YIN + 可选 pyin 后端）。本模块是
原型的独立仓库版，只作对照验证与显式兜底：没有任何管线代码
import 它，pitch.py 的 pyin 后端缺 librosa 时抛 ImportError、
绝不偷偷 fallback 到这里（或偷偷换成 yin 后端）——换后端必须
由调用方显式选择并在结果里标明 backend。

背景：ChartForge 项目环境是 Python 3.15，librosa 大概率还没有对应轮子，
所以音高估计准备自己实现。YIN（de Cheveigné & Kawahara, 2002）是
librosa.pyin 的基础算法，原理清楚、实现短，适合手写。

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
"""

import numpy as np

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

    audio = np.asarray(audio, dtype=np.float64)
    if audio.ndim == 2:
        audio = audio.mean(axis=1)
    audio = audio.ravel()
    if len(audio) == 0:
        return np.zeros(0), np.zeros(0), np.zeros(0)
    audio = np.nan_to_num(audio, nan=0.0, posinf=0.0, neginf=0.0)
    if spectral_tilt or lowpass_hz is not None:
        audio = _spectral_shape(audio, sr, spectral_tilt, lowpass_hz)
    if pre_emphasis:
        audio = np.append(audio[0], audio[1:] - pre_emphasis * audio[:-1])

    tau_min = max(2, int(np.floor(sr / fmax)))
    tau_max = int(np.ceil(sr / fmin))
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
    with np.errstate(all="ignore"):
        median = np.nanmedian(windows, axis=1)
    median = np.where(np.isnan(median), log_f0, median)

    # 八度折叠：差超过半八度就整八度搬回中位数附近
    diff = log_f0 - median
    folded = log_f0 - np.round(diff)
    use_folded = voiced & (np.abs(diff) > 0.5)
    smoothed_log = np.where(use_folded, folded, log_f0)
    # 只替换仍偏离中位数过远的孤立野点，保留颤音/滑音的真实轨迹
    outlier = voiced & (np.abs(smoothed_log - median) > 0.75 / 12)
    smoothed_log = np.where(outlier, median, smoothed_log)
    return np.where(voiced, 2.0**smoothed_log, 0.0)
