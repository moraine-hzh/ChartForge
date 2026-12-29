"""ChartForge 段落结构检测（帧级分级版，与 section.py 并存待 A/B）。

状态（关卡 2 子任务 D）：本模块是 section_detect 原型的仓库版，
与仓库现有 section.py（段落分 P10/P90 分级版）两套并存，由
scripts/section_ab.py 在合成信号上 A/B；输的一套后续删除，
本任务不删 section.py，chart.py 仍用 section.py。两套差异：
- 分级参照：本版帧级能量分 p10-p90 + 向中心收缩；section.py
  用段落分自身的 P10/P90（段数<4 时 min-max）。
- 本版有相邻相似段合并（_merge_similar），section.py 没有。
- fade 头尾合并：本版要求均值只低 4-10 dB（真·安静 outro
  低 10 dB 以上保留）；section.py 只要求低 4 dB 以上。
- 特征 STFT 两版都已换成仓库自实现 stft.magnitude_spectrogram
  （原型用 scipy.signal.stft，帧对齐不同，A/B 时注意）。

用途
----
写谱密度要跟段落走（主歌疏、副歌密、尾杀最密），生成器需要先把一首歌
切成段落，并给每段一个能量等级，本模块输出段落边界 + 每段能量等级 +
建议的密度倍率，供 chart 生成层直接消费。

方法（经典 MIR 路线，无训练数据）
--------------------------------
1. 特征提取：STFT 幅度谱 -> 24 个对数频带（音色）+ 12 维 chroma（和声）
   + log RMS（响度）+ 谱通量（起音密度代理）。帧率约 10 Hz，
   再做约 1 秒的滑动平均平滑，压掉单个音符级的变化，只留段落级纹理。
2. 自相似矩阵 SSM：特征向量余弦相似度。同段内部相似度高、跨段低，
   SSM 上呈现块状结构，段落交界处是棋盘格图案。
3. Foote novelty curve：把高斯渐变的棋盘格核沿 SSM 对角线滑动相关
   （Foote 2000, "Automatic audio segmentation using a measure of audio
   novelty"），核中心压在交界处时响应最大，得到 novelty 曲线，
   峰值即候选边界。这是音乐结构分割的经典方法，现代系统仍以它为骨架，
   常与 chroma/MFCC 特征组合使用。
4. 能量对比 novelty：SSM 对"音色相同、只是变密变响"的段落变化
   （典型的主歌->副歌）不敏感，所以再算一条一维对比曲线：
   比较边界前后窗口的平均 log RMS 与平均谱通量之差的绝对值，
   与 SSM novelty 归一化后加权融合。
5. 峰值拾取：scipy.signal.find_peaks，最小段长约束 + 自适应突出度门限
   （中位数 + k*MAD），避免固定门限在不同歌曲上失效。
6. 相邻合并：能量分接近且音色质心几乎相同的相邻段并回一段
   （编曲渐强会在 verse 内部切假边界）。
7. 能量等级：每段平均响度与起音密度合成能量分，以全曲帧级能量分的
   p10-p90 为参照映射到 1-5 级并向中心收缩，避免段数少时
   min-max 归一化把小跨度拉成 1/5 两极。密度倍率建议与
   《官方写谱配置规律》的段落倍率对齐（主歌约 0.6-0.8、副歌 1.0、
   尾杀 1.1-1.2）。

已知限制
--------
- 渐变过渡（fade / build-up 长达数秒）边界落在过渡区间内
  （合成测试中靠近过渡起点）；生成器应再用 snap_to_bars
  把边界吸附到最近的小节线。
- 音色与能量都几乎不变的段落切换（如同配器换旋律）检不出，
  这是 novelty 类方法的固有短板，需要重复结构分析才能补。
- 核宽决定最小可检段长：默认核 8 秒、最小段长 6 秒；
  4 秒短 intro 合成测试可检出（边界裕量为最小段长的 0.6 倍），
  再短的段落会被合并，可调小 min_section_s / kernel_s。
- 头尾单调 fade in/out 不切段（并入相邻段），避免密度倍率误砍；
  但真·安静 outro 与 fade out 形态接近时也会被并掉。
- 能量等级以帧级 p10-p90 为参照：重复段落（两次副歌）等级一致；
  全曲能量跨度极小时统一给 3 级，不硬分级。
- intro 与 verse 配器相同时边界可能漏检（novelty 本就弱），
  合并段等级取平均，对密度的影响小于切错段。

接口
----
detect_sections(audio, sr) -> list[dict]
    每段: {start_s, end_s, energy_db, onset_density,
           energy_level(1-5), density_multiplier}
detect_sections_from_features(features, frame_rate, energy_db=None, flux=None)
    已有特征时直接用（features: (n_frames, n_dim)）。
snap_to_bars(sections, bpm, offset_s=0, beats_per_bar=4)
    边界吸附到小节线，供生成器切密度前调用。
"""

from __future__ import annotations

import numpy as np
from scipy import signal  # 仅用通用工具 signal.find_peaks（峰值拾取），不做频谱分析

from .stft import magnitude_spectrogram  # 项目自实现的 STFT（不使用 scipy.signal.stft）

__all__ = ["detect_sections", "detect_sections_from_features",
           "extract_features", "snap_to_bars"]

# 能量等级 -> 密度倍率建议（对齐官方写谱配置规律的段落倍率推测值）
_LEVEL_MULTIPLIER = {1: 0.6, 2: 0.75, 3: 0.9, 4: 1.0, 5: 1.15}


# ---------------------------------------------------------------- 特征提取

def extract_features(audio: np.ndarray, sr: int,
                     frame_rate: float = 10.0) -> dict:
    """音频 -> 段落级特征。返回 dict(times, features, energy_db, flux)。

    features 每行 = [24 对数频带 log 能量 | 12 chroma]，已做约 1 秒平滑；
    energy_db 为每帧 RMS 的 dB 值；flux 为归一化谱通量（起音密度代理）。
    """
    audio = np.asarray(audio, dtype=np.float64)
    if audio.ndim == 2:  # 立体声取均值，别把交织样本当单声道
        audio = audio.mean(axis=1)
    audio = np.nan_to_num(audio.ravel())
    if sr <= 0:
        raise ValueError("sr 必须为正")
    if audio.size == 0:
        return {"times": np.zeros(0), "features": np.zeros((0, 36)),
                "energy_db": np.zeros(0), "flux": np.zeros(0)}

    hop = max(1, int(round(sr / frame_rate)))
    n_fft = 2048
    # 自实现 STFT 的中心化帧：第 m 帧中心时刻 = m·hop / sr，输出 (frames, bins)，这里转成 (freq, frames)
    # 与 section.py 同一特征前端，保证 A/B 差异只来自分级/合并/fade 规则，不来自 STFT 对齐。
    mag = magnitude_spectrogram(audio, n_fft, hop).T
    freqs = np.fft.rfftfreq(n_fft, 1.0 / sr)
    times = np.arange(mag.shape[1]) * hop / sr
    power = mag ** 2

    # 24 个对数频带（50 Hz - 8 kHz）log 能量：音色纹理
    edges = np.geomspace(50.0, min(8000.0, sr / 2), 25)
    bands = np.zeros((24, mag.shape[1]))
    for i in range(24):
        sel = (freqs >= edges[i]) & (freqs < edges[i + 1])
        if sel.any():
            bands[i] = power[sel].mean(axis=0)
    log_bands = np.log(bands + 1e-12)

    # 12 维 chroma：把频谱能量按音级折叠（和声纹理）
    chroma = np.zeros((12, mag.shape[1]))
    valid = freqs > 30.0
    midi = np.round(69 + 12 * np.log2(freqs[valid] / 440.0)).astype(int)
    for pc in range(12):
        sel = (midi % 12) == pc
        if sel.any():
            chroma[pc] = power[valid][sel].sum(axis=0)
    chroma /= (chroma.sum(axis=0, keepdims=True) + 1e-12)

    # 每帧时域 RMS（dB）与谱通量。注意不能用频谱功率均值代替：
    # 能量集中的纯音会在均值上显得比宽频信号更响，与听感相反。
    n_frames = mag.shape[1]
    centers = (times * sr).astype(int)
    half = n_fft // 2
    csum = np.concatenate([[0.0], np.cumsum(audio ** 2)])
    lo = np.clip(centers - half, 0, audio.size)
    hi = np.clip(centers + half, lo + 1, audio.size)
    frame_rms = np.sqrt((csum[hi] - csum[lo]) / (hi - lo))
    energy_db = 20 * np.log10(frame_rms + 1e-12)
    flux = np.zeros(mag.shape[1])
    if mag.shape[1] > 1:
        diff = np.diff(mag, axis=1)
        flux[1:] = np.sqrt((np.maximum(diff, 0) ** 2).sum(axis=0))
        flux /= (flux.max() + 1e-12)

    features = np.vstack([log_bands, 2.0 * chroma]).T  # chroma 加权
    # 约 1 秒滑动平均：压音符级抖动，留段落级纹理
    win = max(1, int(round(frame_rate)))
    if win > 1 and features.shape[0] > win:
        kernel = np.ones(win) / win
        features = np.apply_along_axis(
            lambda c: np.convolve(c, kernel, mode="same"), 0, features)
        energy_db = np.convolve(energy_db, kernel, mode="same")
        flux = np.convolve(flux, kernel, mode="same")

    return {"times": times, "features": features,
            "energy_db": energy_db, "flux": flux}


# ---------------------------------------------------------------- novelty

def _checkerboard_novelty(features: np.ndarray, half_kernel: int) -> np.ndarray:
    """Foote 棋盘格核沿 SSM 对角线相关，返回 novelty 曲线。

    核为高斯渐变棋盘格：左上/右下象限为正、右上/左下为负；
    核中心落在段落交界时正象限压高相似块、负象限压低相似块，响应最大。
    """
    n = features.shape[0]
    if n < 4:
        return np.zeros(n)
    # 标准化后余弦相似度
    x = features - features.mean(axis=0, keepdims=True)
    norm = np.linalg.norm(x, axis=1, keepdims=True)
    x = x / (norm + 1e-12)
    ssm = x @ x.T

    L = min(half_kernel, n // 2)
    if L < 2:
        return np.zeros(n)
    # 高斯渐变：离核中心越远权重越小
    axis = np.arange(-L, L)
    gauss = np.exp(-(axis ** 2) / (2 * (L / 2) ** 2))
    sign = np.where(axis < 0, 1.0, -1.0)
    kernel = np.outer(sign * gauss, sign * gauss)  # 棋盘格

    # 沿对角线滑动：novelty[i] = sum(kernel * SSM[i-L:i+L, i-L:i+L])
    # 用积分图加速不了带符号核，直接逐点算，n~1200/L~40 时约 8M 次乘加
    padded = np.pad(ssm, L, mode="edge")
    novelty = np.zeros(n)
    for i in range(n):
        novelty[i] = np.sum(kernel * padded[i:i + 2 * L, i:i + 2 * L])
    novelty /= (np.abs(kernel).sum() + 1e-12)
    return novelty


def _contrast_novelty(values: np.ndarray, half_window: int) -> np.ndarray:
    """一维对比曲线：|后窗口均值 - 前窗口均值|，抓能量/密度突变。"""
    n = values.size
    if n < 4:
        return np.zeros(n)
    L = min(half_window, n // 2)
    if L < 1:
        return np.zeros(n)
    csum = np.concatenate([[0.0], np.cumsum(values)])
    idx = np.arange(n)
    before_lo = np.maximum(idx - L, 0)
    after_hi = np.minimum(idx + L, n)
    before = (csum[idx] - csum[before_lo]) / np.maximum(idx - before_lo, 1)
    after = (csum[after_hi] - csum[idx]) / np.maximum(after_hi - idx, 1)
    return np.abs(after - before)


def _normalize(curve: np.ndarray) -> np.ndarray:
    """稳健归一化到约 [0, 1]：减中位数、除 95 分位跨度。"""
    if curve.size == 0:
        return curve
    med = np.median(curve)
    scale = np.percentile(curve, 95) - med
    if scale <= 1e-12:
        return np.zeros_like(curve)
    return np.clip((curve - med) / scale, 0.0, 1.5)


# ---------------------------------------------------------------- 主入口

def detect_sections_from_features(
        features: np.ndarray, frame_rate: float,
        energy_db: np.ndarray | None = None,
        flux: np.ndarray | None = None,
        min_section_s: float = 6.0,
        kernel_s: float = 8.0,
        prominence_k: float = 3.0) -> list[dict]:
    """由特征序列检段落。返回段落 dict 列表（时间单位秒）。"""
    features = np.asarray(features, dtype=np.float64)
    n = features.shape[0]
    duration = n / frame_rate
    if n < 8 or duration < min_section_s:
        return [_make_section(0.0, duration, energy_db, flux,
                              frame_rate, level=3)]

    half_kernel = max(2, int(round(kernel_s / 2 * frame_rate)))
    # 注：试过多尺度（半宽小核）融合，小核 novelty 在短段落处呈平台、
    # 反而抹掉短 intro 的峰，故只用大核；段内假边界靠相邻合并处理。
    novelty = _normalize(_checkerboard_novelty(features, half_kernel))

    # 能量/密度对比与 SSM novelty 融合（主歌->副歌常只是变密变响）
    weights = [1.0]
    curves = [novelty]
    if energy_db is not None and np.size(energy_db) == n:
        curves.append(_normalize(_contrast_novelty(
            np.asarray(energy_db, dtype=np.float64), half_kernel)))
        weights.append(0.7)
    if flux is not None and np.size(flux) == n:
        curves.append(_normalize(_contrast_novelty(
            np.asarray(flux, dtype=np.float64), half_kernel)))
        weights.append(0.7)
    fused = np.average(np.vstack(curves), axis=0, weights=weights)

    # 峰值拾取：最小段长 + 自适应突出度（k*MAD），并设绝对下限 0.15。
    # 无真边界时归一化会把噪声放大、MAD 极小，只靠自适应门限会切出
    # 假段落；合成测试中假峰突出度 <0.04、真边界 >0.8，下限取 0.15。
    med = np.median(fused)
    mad = np.median(np.abs(fused - med)) + 1e-9
    peaks, _ = signal.find_peaks(
        fused,
        distance=max(1, int(round(min_section_s * frame_rate))),
        prominence=max(prominence_k * mad, 0.15))
    # 边界不能贴着开头/结尾（不足最小段长的头尾并入相邻段）
    margin = min_section_s * frame_rate * 0.6
    peaks = peaks[(peaks >= margin) & (peaks <= n - margin)]

    # 头尾 fade 不是段落切换：同质曲结尾 fade out 会被能量对比曲线
    # 切出一个假的低能量段，密度倍率被误砍。首/末段若呈单调
    # 渐强/渐弱且均值略低于相邻段，视为 fade 并入相邻段；
    # 但均值低出 10dB 以上的是真·安静 outro/intro（密度本就该砍），保留。
    if energy_db is not None and np.size(energy_db) == n and peaks.size:
        edb = np.asarray(energy_db, dtype=np.float64)

        def _trend_db(lo, hi):
            seg = edb[lo:hi]
            if seg.size < 6:
                return 0.0, float(seg.mean()) if seg.size else 0.0
            third = max(1, seg.size // 3)
            return float(seg[-third:].mean() - seg[:third].mean()), \
                float(seg.mean())

        # 判 fade 看两条：均值只低 4-10 dB（原规则），或段首能量
        # 与相邻段接近、随后单调衰减（连续 fade、无阶跃）。后者是
        # 仓库 STFT 前端下补的：fade 到 0 的长尾段均值可低出
        # 10 dB 以上，原型靠 scipy STFT 的弱 novelty 没切出峰才
        # 没暴露；真·安静 outro 段首就已低 20 dB 量级（阶跃），
        # 不会被这条误并。合成实测：fade 段首三分之一仅低约
        # 4 dB、趋势 -14 dB；quiet outro 段首低约 23 dB。
        def _edge_db(lo, hi, head):
            seg = edb[lo:hi]
            third = max(1, seg.size // 3)
            return float(seg[:third].mean() if head else seg[-third:].mean())

        trend, mean_db = _trend_db(int(peaks[-1]), n)
        _, prev_db = _trend_db(int(peaks[-2]) if peaks.size > 1 else 0,
                               int(peaks[-1]))
        head_db = _edge_db(int(peaks[-1]), n, head=True)
        if trend < -8.0 and (prev_db - 10.0 < mean_db < prev_db - 4.0
                             or prev_db - 6.0 < head_db < prev_db + 2.0):  # 段首与前段接近（不是更响的真副歌）
            peaks = peaks[:-1]
        if peaks.size:
            trend, mean_db = _trend_db(0, int(peaks[0]))
            _, next_db = _trend_db(int(peaks[0]),
                                   int(peaks[1]) if peaks.size > 1 else n)
            tail_db = _edge_db(0, int(peaks[0]), head=False)
            if trend > 8.0 and (next_db - 10.0 < mean_db < next_db - 4.0
                                or next_db - 6.0 < tail_db < next_db + 2.0):
                peaks = peaks[1:]

    bounds = [0.0] + [float(p / frame_rate) for p in peaks] + [duration]

    # 相邻合并：编曲渐强（verse 后半加乐器）会在段内切一刀，
    # 切出的两段能量分接近、音色质心也几乎相同，应并回一段；
    # 真段落切换（主歌->副歌）能量分差通常 >0.4，不受影响。
    bounds = _merge_similar(bounds, features, energy_db, flux, frame_rate)

    # 每段能量分 = 响度与起音密度的合成。等级映射不用段落分的
    # min-max（段数少时小跨度会被拉满成 1/5 两极，倍率 0.6 vs 1.15
    # 过激），改用全曲帧级能量分的 p10-p90 做参照，再向中心收缩：
    # 只有真正贴近全曲最弱/最强纹理的段才拿到 1/5 级。
    raw = []
    for start, end in zip(bounds[:-1], bounds[1:]):
        raw.append(_section_energy(start, end, energy_db, flux, frame_rate))
    scores = np.array([r[0] for r in raw])
    levels = _levels_from_scores(scores, energy_db, flux)

    return [_make_section(start, end, energy_db, flux, frame_rate,
                          level=int(level), energy=raw[i])
            for i, (start, end, level)
            in enumerate(zip(bounds[:-1], bounds[1:], levels))]


def _merge_similar(bounds, features, energy_db, flux, frame_rate,
                   score_eps=0.20, sim_min=0.99):
    """迭代合并相邻的相似段（能量分差小且特征质心余弦高）。"""
    bounds = list(bounds)
    while len(bounds) > 2:
        merged = False
        for i in range(len(bounds) - 2):
            a, b, c = bounds[i], bounds[i + 1], bounds[i + 2]
            s1 = _section_energy(a, b, energy_db, flux, frame_rate)[0]
            s2 = _section_energy(b, c, energy_db, flux, frame_rate)[0]
            if abs(s1 - s2) >= score_eps:
                continue
            lo, mid, hi = (int(round(t * frame_rate)) for t in (a, b, c))
            c1 = features[lo:mid].mean(axis=0)
            c2 = features[mid:hi].mean(axis=0)
            denom = np.linalg.norm(c1) * np.linalg.norm(c2)
            sim = float(c1 @ c2 / denom) if denom > 1e-12 else 0.0
            if sim >= sim_min:
                bounds.pop(i + 1)
                merged = True
                break
        if not merged:
            break
    return bounds


def _levels_from_scores(scores, energy_db, flux):
    """段落能量分 -> 1-5 级：帧级 p10-p90 参照 + 向中心收缩防两极。"""
    if scores.size <= 1 or energy_db is None:
        return np.full(scores.size, 3, dtype=int)
    frame_score = np.asarray(energy_db, dtype=np.float64) / 6.0
    if flux is not None and np.size(flux) == np.size(energy_db):
        frame_score = frame_score + np.asarray(flux, dtype=np.float64) * 2.0
    lo, hi = np.percentile(frame_score, [10, 90])
    if hi - lo < 0.3:  # 全曲能量几乎不变：不硬分级
        return np.full(scores.size, 3, dtype=int)
    frac = np.clip((scores - lo) / (hi - lo), 0.0, 1.0)
    frac = 0.5 + 0.75 * (frac - 0.5)  # 收缩：极端等级要真极端才给
    return np.clip(np.round(1 + frac * 4), 1, 5).astype(int)


def _section_energy(start, end, energy_db, flux, frame_rate):
    """返回 (合成能量分, 平均 dB, 平均通量)。无能量信息时全 0。"""
    lo = int(round(start * frame_rate))
    hi = max(lo + 1, int(round(end * frame_rate)))
    db = float(np.mean(energy_db[lo:hi])) if energy_db is not None else 0.0
    fl = float(np.mean(flux[lo:hi])) if flux is not None else 0.0
    # dB 每 6 约翻倍响度感，通量 0-1；粗合成够分级用
    return db / 6.0 + fl * 2.0, db, fl


def _make_section(start, end, energy_db, flux, frame_rate,
                  level, energy=None):
    if energy is None:
        energy = _section_energy(start, end, energy_db, flux, frame_rate)
    _, db, fl = energy
    return {
        "start_s": round(float(start), 3),
        "end_s": round(float(end), 3),
        "energy_db": round(db, 2),
        "onset_density": round(fl, 4),
        "energy_level": int(level),
        "density_multiplier": _LEVEL_MULTIPLIER[int(level)],
    }


def detect_sections(audio: np.ndarray, sr: int, **kwargs) -> list[dict]:
    """音频直接检段落。kwargs 同 detect_sections_from_features。"""
    frame_rate = kwargs.pop("frame_rate", 10.0)
    feats = extract_features(audio, sr, frame_rate=frame_rate)
    if feats["features"].shape[0] == 0:
        return []
    return detect_sections_from_features(
        feats["features"], frame_rate,
        energy_db=feats["energy_db"], flux=feats["flux"], **kwargs)


def snap_to_bars(sections: list[dict], bpm: float, offset_s: float = 0.0,
                 beats_per_bar: int = 4,
                 max_shift_s: float | None = None) -> list[dict]:
    """把段落边界吸附到最近的小节线，返回新列表（不改原列表）。

    段落切换在音乐上几乎都落在小节线上，novelty 峰值有零点几秒
    误差、渐变过渡还会偏，生成器用段落切密度前应先吸附。
    offset_s 为第一拍（小节线原点）的时间，与节拍网格的 offset 对齐；
    max_shift_s 限制最大移动量，超出则保留原边界（防吸附到错误小节）。
    吸附后塌缩成零长或倒序的段落会被合并掉，能量字段保留原段的。
    """
    if bpm <= 0:
        raise ValueError("bpm 必须为正")
    if not sections:
        return []
    bar_s = 60.0 / bpm * beats_per_bar
    if max_shift_s is None:
        max_shift_s = bar_s / 2
    bounds = [sections[0]["start_s"]] + [s["end_s"] for s in sections]
    snapped = [bounds[0]]
    for b in bounds[1:-1]:
        k = round((b - offset_s) / bar_s)
        cand = offset_s + k * bar_s
        snapped.append(cand if abs(cand - b) <= max_shift_s else b)
    snapped.append(bounds[-1])
    out = []
    for sec, start, end in zip(sections, snapped[:-1], snapped[1:]):
        if end - start < 0.5:  # 塌缩段并入下一段（靠下一段 start 覆盖）
            if out:
                out[-1] = {**out[-1], "end_s": round(float(end), 3)}
            continue
        out.append({**sec, "start_s": round(float(start), 3),
                    "end_s": round(float(end), 3)})
    if out:  # 首尾与原曲对齐，段间无缝
        out[0]["start_s"] = sections[0]["start_s"]
        out[-1]["end_s"] = sections[-1]["end_s"]
        for prev, cur in zip(out[:-1], out[1:]):
            cur["start_s"] = prev["end_s"]
    return out


if __name__ == "__main__":
    # 合成演示：疏-密-疏-最密四段
    rng = np.random.default_rng(0)
    sr = 22050

    def tone(freq, dur, amp, harmonics=1):
        t = np.arange(int(dur * sr)) / sr
        y = sum(np.sin(2 * np.pi * freq * h * t) / h
                for h in range(1, harmonics + 1))
        return amp * y / np.sqrt(sum(1.0 / h ** 2 for h in range(1, harmonics + 1)))  # 等 RMS 归一化

    def section(dur, base, amp, harmonics, beat_hz, noise_amp):
        y = tone(base, dur, amp, harmonics) + tone(base * 1.5, dur, amp * 0.6,
                                                   harmonics)
        step = int(sr / beat_hz)
        for s in range(0, y.size, step):  # 鼓点噪声
            seg = rng.standard_normal(min(800, y.size - s))
            y[s:s + seg.size] += noise_amp * seg * np.exp(
                -np.arange(seg.size) / 150)
        return y

    song = np.concatenate([
        section(10, 220, 0.15, 1, 1, 0.05),    # 主歌：疏、静、正弦
        section(10, 220, 0.45, 6, 4, 0.30),    # 副歌：密、响、锯齿感
        section(8, 330, 0.18, 2, 1.5, 0.06),   # 间奏：疏、换调
        section(10, 220, 0.55, 8, 6, 0.40),    # 尾杀：最密最响
    ])
    for sec in detect_sections(song, sr):
        print(sec)
