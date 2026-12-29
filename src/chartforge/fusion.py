"""融合模块（只依赖 numpy）：唯一拥有 downbeat（小节相位）与倍频（半速 / 倍速）判定权的地方。

整合自 fusion 原型。规矩（阶段 3 提示词 P0-11 裁决），逐条落到代码结构上：
1. 证据按族去重：同一族的证据先在族内合并（归一后取均值），族权重只乘一次。
   低频 / kick / 贝斯根音算一族（low），onset 重音只计一次（accent 族），重复喂同一信号不翻倍计票。
2. 军鼓只定奇偶拍相位：snare 证据只进 downbeat 判定，传进倍频判定会被显式剔除并记入 excluded
   （140 half-time 与 70 正常律动的军鼓序列同构，军鼓单独消不了倍频）。
3. on_beat_ratio 不作倍频证据：半速拍线是原速子集，落拍比例分辨不了倍频。传进来同样剔除并记录。
4. 已吸附小节线的段落边界不得作相位证据（循环论证）：section 证据带 snapped=True 时剔除并记录。
5. 倍频判定与相位判定分开做、分开报置信度：两个决定各自返回 scores、confidence（第一名与第二名的归一间隔）、
   per_family 贡献明细、excluded 剔除清单。置信度低就明说歧义，不硬选——调用方据此交人工核对。
6. HCDF 和声变化：hcdf_from_chroma 把 chroma 投影到 6 维调性质心空间（Harte & Sandler 2006），平滑后差分取
   变化量曲线；峰值落在哪个小节相位上就给哪个相位投票，聚合投票不依赖单点精度。

证据的统一形态（特征模块产出，本模块消费）：
    {"family": "low"|"accent"|"hcdf"|"snare"|"section"|...,
     "scores": 一维数组，长度 = 候选数（相位判定为 beats_per_bar，倍频判定为 len(bpm_candidates)），
     "snapped": 仅 section 族用，True 表示边界已吸附小节线}
族权重是先验值（待真实歌曲校准，留参数可覆盖）。

本模块的流程入口 fuse_grid：tempo 模块给的 BPM 候选集（通常含半速 / 原速）→ 倍频证据（双先验分别报）
→ 选定 BPM 的拍相位 → 小节相位证据 → downbeat 判定。beat.estimate_offset 只在这里被调用做拍相位搜索，
beat.estimate_bar_phase 降为 accent 族证据的便捷封装，不再做决定。
"""

from __future__ import annotations

import numpy as np

from .beat import estimate_offset
from .onset import parabolic_interpolate, pick_peaks
from .stft import _iter_windowed_frames, freqs, hann

# 族权重先验（待真实歌曲校准；相对量级：独立通道各占一份，同族重复证据不增权）。
# 倍频侧与相位侧分开，因为同一族在两个判定里的可信度不同（如 section 对倍频是强证据）。
PHASE_FAMILY_WEIGHTS = {
    "low": 1.0,       # kick/低频/贝斯根音（同族去重）
    "accent": 0.8,    # onset 重音，只计一次
    "hcdf": 1.0,      # 和声变化，独立于鼓点的通道
    "snare": 0.9,     # 军鼓 backbeat 对比度，只定相位
    "section": 0.7,   # 未吸附的段落边界
}
OCTAVE_FAMILY_WEIGHTS = {
    "prior": 1.0,          # log 高斯 tempo 先验
    "bar_duration": 0.8,   # 小节时长合理性（平台随先验中心）
    "section": 1.0,        # 段落边界落在估计小节线上
    "alternation": 0.8,    # 奇偶拍交替剖面（Smith 2010 思路）
    "subdivision": 0.6,    # hat 细分率与候选 BPM 的匹配
    "acf": 1.0,            # tempo 模块的周期性得分（自相关谐波和），唯一的周期证据，只计一次
}
# 倍频判定明文剔除的族：军鼓消不了倍频，落拍比例分辨不了倍频。
OCTAVE_EXCLUDED_FAMILIES = {"snare", "on_beat_ratio"}

# 倍频歧义报告门槛（产品层兜底，用户裁决：倍频误判网格仍对、不严重；拿不准报
# 「慢/快二选一」让用户选、不硬判；慢歌少数、120+/150+ 主流，绝不影响中速/快速
# 曲判别——所以这里只报歧义、永不改 chosen，也不对判定做不对称门槛）。
# 校准样本（关卡 3 实测，慢候选 alt = 慢候选拍格上的奇偶交替对比度）：
#   判错翻倍：エガク 88→176（conf 0.215, alt_slow 0.169）、Embrace 76→152（0.285, 0.234）
#   判对：148（0.292, 0.020）、154（0.309, 0.147）、189（0.161, 0.057）、
#         190（0.138, 0.008）、长歌 159.94（0.380, 0.009）、现场 195.02（0.353, 0.002）
#   待人工：钢琴曲选慢 95.04（conf 0.296）、原慢歌样本选 199.97（0.141, alt_slow 0.099）
# 置信度单独分不开对错（判错 0.215/0.285 与判对 0.138–0.309 完全重叠），任何
# 「置信低于 X 就翻/就报」的单门槛都会误伤 189/190；能分开的是慢候选层本身的
# 交替结构：真慢歌的慢拍格有强弱交替（alt_slow 高），真快歌的慢候选只是算术
# 半速、慢层无结构（alt_slow≈0，154 的 0.147 是判对样本里最高、贴着门槛）。
# 样本量小（真实歌曲 10 首），门槛是保守版：误报代价只是多问用户一次二选一，
# 漏报才是静默翻倍；有更多慢歌样本后应复校，尤其 154 这类贴线样本。
AMBIGUITY_SLOW_MAX_BPM = 100.0   # 只对「慢候选 <100」的倍频对报歧义，主流速度不打扰
AMBIGUITY_ALT_STRONG = 0.15      # 慢层交替结构明显
AMBIGUITY_CONF_STRONG = 0.32     # 且融合置信未达此值 → 报
AMBIGUITY_ALT_WEAK = 0.08        # 慢层有弱结构
AMBIGUITY_CONF_WEAK = 0.15       # 且置信极低 → 报
AMBIGUITY_CONF_CHOSEN_SLOW = 0.32  # 已选慢速但置信未达此值 → 报（可能是误减半）
# borderline 灵敏度（只进报告、不改 ambiguous 判定与用户提示）：未报歧义
# 但 alt_slow 高 0.03 或置信低 0.05 就会触发的，标 borderline 并在
# reason 里写明离触发差多少（如 Requiem alt 0.147 贴 0.15 强门槛）。
# 判对样本里只有 Requiem 命中，其余中速/快速样本不标。
AMBIGUITY_BORDERLINE_ALT = 0.03
AMBIGUITY_BORDERLINE_CONF = 0.05


# ---------------------------------------------------------------- HCDF

def _tonal_centroid_matrix() -> np.ndarray:
    """12 维 chroma -> 6 维调性质心投影矩阵（Harte & Sandler 2006）。

    五度圈/三度关系在该空间距离小，和弦变化表现为质心移动。
    """
    r1, r2, r3 = 1.0, 1.0, 0.5
    m = np.zeros((6, 12))
    for l in range(12):
        m[0, l] = r1 * np.sin(l * 7 * np.pi / 6)
        m[1, l] = r1 * np.cos(l * 7 * np.pi / 6)
        m[2, l] = r2 * np.sin(l * 3 * np.pi / 2)
        m[3, l] = r2 * np.cos(l * 3 * np.pi / 2)
        m[4, l] = r3 * np.sin(l * 2 * np.pi / 3)
        m[5, l] = r3 * np.cos(l * 2 * np.pi / 3)
    return m


def hcdf_from_chroma(chroma, smooth_sigma_frames: float = 2.0) -> np.ndarray:
    """chroma (12, n_frames) -> HCDF 变化量曲线 (n_frames,)。

    每帧 chroma 先 L1 归一（能量变化不算和声变化），投影到
    调性质心空间，高斯平滑后取相邻帧欧氏距离。峰值即和声
    变化点。原论文变化检测 F 值约 64.9%（2006 年初步实验），
    本模块只用聚合投票，单点误差会被平均掉。
    """
    c = np.asarray(chroma, dtype=float)
    if c.ndim != 2 or c.shape[0] != 12:
        raise ValueError("chroma 形状须为 (12, n_frames)")
    norms = np.abs(c).sum(axis=0, keepdims=True)
    c = c / np.maximum(norms, 1e-12)
    centroid = _tonal_centroid_matrix() @ c  # (6, n)
    if smooth_sigma_frames > 0 and c.shape[1] > 2:
        radius = max(1, int(3 * smooth_sigma_frames))
        x = np.arange(-radius, radius + 1)
        kernel = np.exp(-0.5 * (x / smooth_sigma_frames) ** 2)
        kernel /= kernel.sum()
        centroid = np.stack([
            np.convolve(np.pad(row, radius, mode="edge"), kernel, mode="valid")
            for row in centroid
        ])
    diff = np.diff(centroid, axis=1)
    curve = np.sqrt((diff ** 2).sum(axis=0))
    return np.concatenate([[0.0], curve])


def _fold_matrix(f, fmin: float, fmax: float) -> tuple[np.ndarray, np.ndarray]:
    """频点 → 音级的折叠矩阵 (12, n_sel) 与选中的频点掩码。

    每个频点按 midi = 69 + 12·log2(f/440) 取最近音级（硬分配，容差 ±0.5 半音）。不做相邻音级线性插值：
    频点离音级中心 0.18 半音就被算成"18% 属于隔壁"，主瓣能量会漏给邻音级（合成纯音实测 12%）。
    """
    f = np.asarray(f, dtype=float)
    sel = (f >= fmin) & (f <= fmax)
    if not sel.any():
        raise ValueError("fmin~fmax 内没有频点")
    midi = 69.0 + 12.0 * np.log2(np.maximum(f[sel], 1e-6) / 440.0)
    pc = np.mod(np.rint(midi), 12).astype(int)
    fold = np.zeros((12, int(sel.sum())))
    fold[pc, np.arange(fold.shape[1])] = 1.0
    return fold, sel


def chroma_from_magnitude(mag: np.ndarray, freqs: np.ndarray, fmin: float = 55.0, fmax: float = 2000.0) -> np.ndarray:
    """幅度谱 (n_frames, n_bins) → chroma (12, n_frames)，按功率（幅度平方）累加。

    只取 fmin~fmax（A1 ~ 2 kHz）的频点折到 12 音级。注意线性频率 STFT 在低频的频点宽度：
    22050 Hz 下 1024 点一个频点 = 21.5 Hz = C4 处 1.4 个半音，主瓣本身跨音级；chroma 要用长窗
    （见 chroma_from_signal）。
    """
    mag = np.asarray(mag, dtype=float)
    if mag.ndim != 2:
        raise ValueError("mag 形状须为 (n_frames, n_bins)")
    freqs = np.asarray(freqs, dtype=float)
    if freqs.size != mag.shape[1]:
        raise ValueError(f"freqs 长度 {freqs.size} 与频点数 {mag.shape[1]} 不一致")
    fold, sel = _fold_matrix(freqs, fmin, fmax)
    return ((mag[:, sel] ** 2) @ fold.T).T


def chroma_from_signal(y: np.ndarray, sr: int, n_fft: int = 8192, hop_length: int = 1024,
                       fmin: float = 55.0, fmax: float = 2000.0) -> tuple[np.ndarray, float]:
    """单声道信号 → chroma (12, n_frames) 与帧率 fps。长窗 STFT 只派生 chroma / HCDF：
    和声变化比 onset 慢（≥ 一拍），22050 Hz 下 8192 点 = 372 ms 窗（频点 2.7 Hz = C4 处 0.18 半音），
    帧移 1024 ≈ 21.5 fps。与 onset 的短窗 STFT 共用 stft 的加窗 / rfft 实现，按帧块流式折叠不占大内存。
    """
    y = np.ascontiguousarray(y, dtype=np.float64)
    if y.ndim != 1 or len(y) == 0:
        raise ValueError("y 须为非空一维信号")
    window = hann(int(n_fft))
    fold, sel = _fold_matrix(freqs(int(n_fft), int(sr)), fmin, fmax)
    out = []
    for block in _iter_windowed_frames(y, int(n_fft), int(hop_length), window, True):
        power = np.abs(np.fft.rfft(block, axis=-1))[:, sel] ** 2
        out.append(power @ fold.T)
    return np.concatenate(out, axis=0).T, float(sr) / int(hop_length)


def curve_peaks(curve, fps: float, hop_length: int, sr: int, *, delta: float = 0.05, ratio: float = 1.5,
                min_interval: float = 0.1) -> tuple[np.ndarray, np.ndarray]:
    """通用曲线取峰（低频通量 / HCDF 共用 onset 的自适应阈值取峰器）→ (times, strengths)。

    strengths 按曲线峰值归一到 0..1；抛物线插值精定位到亚帧。
    """
    x = np.asarray(curve, dtype=float)
    peak = x.max() if x.size else 0.0
    if peak <= 0:
        return np.empty(0), np.empty(0)
    norm = x / peak
    wait = max(1, int(round(min_interval * fps)))
    frames = pick_peaks(norm, 2, 2, 8, 8, wait, delta, ratio)
    if frames.size == 0:
        return np.empty(0), np.empty(0)
    refined = np.array([parabolic_interpolate(norm, int(m))[0] for m in frames])
    return refined * hop_length / sr, norm[frames]


# ------------------------------------------------------------ 证据合并

def _normalize_scores(scores: np.ndarray) -> np.ndarray:
    """分数向量归一到 [0,1]，保留族内对比度。

    不能用 min-max 拉伸：先验这类弱证据（候选 119/120/121 BPM
    分数几乎相等）会被拉成满格判别力，置信度虚高。改除以最大值：
    分数接近的候选归一后仍接近，族权重乘的是真实对比度。
    全平/全零返回全零（无信息）；含负分按 log 分数处理
    （exp(s-max)，差 1 分约 e 倍支持度）。
    """
    s = np.asarray(scores, dtype=float).ravel()
    if not np.all(np.isfinite(s)):
        raise ValueError("证据分数含 NaN/Inf")
    if s.max() - s.min() < 1e-12:
        return np.zeros_like(s)
    if s.min() < 0:
        return np.exp(s - s.max())
    return s / s.max()


def _merge_evidence(evidence, n_candidates, weights, excluded_families=()):
    """按族去重合并证据，返回 (总分, per_family 明细, excluded 清单)。

    同族多份证据：各自归一后取均值，族权重只乘一次——重复喂
    同一信号（kick 与低频能量本质同源）不会翻倍计票。
    """
    by_family: dict[str, list[np.ndarray]] = {}
    excluded = []
    for ev in evidence:
        family = ev["family"]
        if family in excluded_families:
            excluded.append({"family": family, "reason": "该族不进此判定"})
            continue
        if family == "section" and ev.get("snapped"):
            excluded.append({"family": family,
                             "reason": "段落边界已吸附小节线，作证据是循环论证"})
            continue
        if family not in weights:
            # 拼错族名不能静默拿默认权重计票；新族须先在权重表登记
            raise ValueError(
                f"未知证据族 {family!r}，须先登记权重（weights 参数可加）")
        scores = np.asarray(ev["scores"], dtype=float).ravel()
        if scores.size != n_candidates:
            raise ValueError(
                f"证据族 {family} 分数长度 {scores.size} != 候选数 {n_candidates}")
        by_family.setdefault(family, []).append(_normalize_scores(scores))

    total = np.zeros(n_candidates)
    per_family = {}
    for family, vecs in by_family.items():
        merged = np.mean(vecs, axis=0)
        weight = weights[family]
        contribution = weight * merged
        total += contribution
        per_family[family] = {
            "weight": weight,
            "n_evidence": len(vecs),
            "merged_scores": merged,
            "contribution": contribution,
        }
    return total, per_family, excluded


def _decide(total: np.ndarray) -> tuple[int, float]:
    """取最高分候选；置信度 = (第一-第二)/第一，全平或无证据为 0。"""
    order = np.argsort(-total)
    best = int(order[0])
    if total[best] <= 1e-12:
        return best, 0.0
    second = total[order[1]] if total.size > 1 else 0.0
    return best, float((total[best] - second) / total[best])


# ------------------------------------------------------------ 两个判定

def decide_downbeat(evidence, beats_per_bar: int = 4,
                    weights: dict | None = None) -> dict:
    """小节相位判定：返回相位 k（0..beats_per_bar-1）与置信度。

    k 的含义：拍线序列里第 k 拍是小节第一拍（downbeat）。
    军鼓证据在此合法（只定相位）；已吸附的段落边界被剔除。
    """
    if int(beats_per_bar) != beats_per_bar or beats_per_bar < 1:
        raise ValueError(f"beats_per_bar 须为正整数: {beats_per_bar}")
    w = dict(PHASE_FAMILY_WEIGHTS)
    if weights:
        w.update(weights)
    total, per_family, excluded = _merge_evidence(evidence, beats_per_bar, w)
    phase, confidence = _decide(total)
    return {
        "phase": phase,
        "confidence": confidence,
        "scores": total,
        "per_family": per_family,
        "excluded": excluded,
        "ambiguous": confidence < 0.15,
    }


def decide_octave(bpm_candidates, evidence,
                  weights: dict | None = None) -> dict:
    """倍频判定：在 BPM 候选集（通常含半速/原速/倍速）中选一个。

    军鼓与 on_beat_ratio 证据明文剔除并记入 excluded。
    与相位判定分开报置信度。
    """
    candidates = [float(b) for b in bpm_candidates]
    if not candidates or any(not np.isfinite(b) or b <= 0 for b in candidates):
        raise ValueError(f"bpm_candidates 须为正有限数: {bpm_candidates}")
    w = dict(OCTAVE_FAMILY_WEIGHTS)
    if weights:
        w.update(weights)
    total, per_family, excluded = _merge_evidence(
        evidence, len(candidates), w,
        excluded_families=OCTAVE_EXCLUDED_FAMILIES)
    idx, confidence = _decide(total)
    return {
        "bpm": candidates[idx],
        "index": idx,
        "confidence": confidence,
        "scores": total,
        "per_family": per_family,
        "excluded": excluded,
        "ambiguous": confidence < 0.15,
    }


def octave_ambiguity(bpm_candidates, chosen_bpm, confidence, *, scores=None,
                     alternation=None, octave_agree=True) -> dict:
    """倍频歧义报告（产品层兜底）：拿不准时报「慢/快二选一」，不改判定。

    只看包含 chosen 的倍频对 (慢, 快≈2×慢)，且慢候选 < AMBIGUITY_SLOW_MAX_BPM
    才可能报歧义——120+/150+ 主流曲的半速候选若 ≥100 不打扰，慢候选 <100 的
    快歌也要慢层真有交替结构才报（门槛校准见模块顶部常量注释）。
    alternation 为逐候选奇偶交替对比度（与 bpm_candidates 同序，fuse_grid 已算）；
    不给 alternation 时不凭置信单独报（判对的 189/190 置信比判错的还低，单看
    置信必误报），只保留双先验不一致与「选慢但置信低」两条。
    单候选（给定 BPM 的入口就是单候选）永不报歧义。
    返回 JSON 可序列化 dict：ambiguous / candidates=[慢, 快] / chosen /
    confidence / margin（相对间隔，与 decide_octave 的 confidence 同定义）/
    score_margin（倍频对内 chosen 分 − alternative 分，无 scores 时 None；
    不是与全体第二名的差，第三候选不掺进来）/ alternation_slow /
    alternation_fast / reason，外加报告质量字段：rule（触发/未触发的规则 id）、
    severity（high/medium/low/none，证据强弱供分诊，不改判定）、
    borderline（未报歧义但离触发只差灵敏度扰动的贴线样本，只进报告、
    不出用户提示）、alternative_bpm（二选一的另一端）、chosen_is
    （slow/fast/None）、chosen_score / alternative_score。
    """
    candidates = [float(b) for b in bpm_candidates]
    if not candidates or any(not np.isfinite(b) or b <= 0 for b in candidates):
        raise ValueError(f"bpm_candidates 须为正有限数: {bpm_candidates}")
    chosen = float(chosen_bpm)
    conf = float(confidence)
    if not np.isfinite(chosen) or chosen <= 0 or not np.isfinite(conf):
        raise ValueError(f"chosen_bpm/confidence 不合法: {chosen_bpm}, {confidence}")
    if alternation is not None:
        if len(alternation) != len(candidates):
            raise ValueError(
                f"alternation 长度 {len(alternation)} != 候选数 {len(candidates)}")
        if any(not np.isfinite(float(a)) for a in alternation):
            raise ValueError(f"alternation 含 NaN/Inf: {alternation}")
    if scores is not None:
        if len(scores) != len(candidates):
            raise ValueError(
                f"scores 长度 {len(scores)} != 候选数 {len(candidates)}")
        if any(not np.isfinite(float(v)) for v in scores):
            raise ValueError(f"scores 含 NaN/Inf: {scores}")

    # 找包含 chosen 的倍频对：chosen 是慢端或快端都行（容差 2%，与 octave_candidates 一致）
    pair = slow_idx = fast_idx = None
    for i, slow in enumerate(candidates):
        for j, fast in enumerate(candidates):
            if abs(fast / slow - 2.0) > 0.04:
                continue
            if min(abs(chosen - slow) / slow, abs(chosen - fast) / fast) <= 0.02:
                pair, slow_idx, fast_idx = (slow, fast), i, j
                break
        if pair:
            break
    alt_slow = None if (alternation is None or pair is None) \
        else float(alternation[slow_idx])
    alt_fast = None if (alternation is None or pair is None) \
        else float(alternation[fast_idx])
    chosen_is = alternative = None
    chosen_score = alternative_score = score_margin = None
    if pair is not None:
        slow, fast = pair
        chosen_is = "slow" if abs(chosen - slow) / slow <= 0.02 else "fast"
        alternative = fast if chosen_is == "slow" else slow
        if scores is not None:
            chosen_score = float(scores[slow_idx if chosen_is == "slow"
                                         else fast_idx])
            alternative_score = float(scores[fast_idx if chosen_is == "slow"
                                              else slow_idx])
            score_margin = chosen_score - alternative_score

    def result(ambiguous, rule, severity, reason, borderline=False):
        return {
            "ambiguous": bool(ambiguous),
            "candidates": [float(pair[0]), float(pair[1])] if pair else [chosen],
            "chosen": chosen,
            "confidence": conf,
            "margin": conf,
            "score_margin": score_margin,
            "chosen_score": chosen_score,
            "alternative_score": alternative_score,
            "alternation_slow": alt_slow,
            "alternation_fast": alt_fast,
            "rule": rule,
            "severity": severity,
            "borderline": bool(borderline),
            "alternative_bpm": alternative,
            "chosen_is": chosen_is,
            "reason": reason,
        }

    def fast_trigger(alt, c):
        """chosen 为快端时的两档触发（强交替/弱交替+极低置信）。"""
        if alt is not None and alt >= AMBIGUITY_ALT_STRONG \
                and c < AMBIGUITY_CONF_STRONG:
            return "alt_strong"
        if alt is not None and alt >= AMBIGUITY_ALT_WEAK \
                and c < AMBIGUITY_CONF_WEAK:
            return "alt_weak"
        return None

    if pair is None:
        return result(False, "no_pair", "none",
                      "无倍频候选对（单候选/给定 BPM 或候选非八度关系），不报歧义")
    slow, fast = pair
    if slow >= AMBIGUITY_SLOW_MAX_BPM:
        return result(False, "mainstream", "none",
                      f"慢候选 {slow:.1f} ≥ {AMBIGUITY_SLOW_MAX_BPM:.0f}，属主流速度区，不报歧义")
    if not octave_agree:
        return result(True, "prior_disagreement", "medium",
                      f"双先验（120/150）倍频结论不一致，慢 {slow:.1f} / 快 {fast:.1f} 拿不准")
    if chosen_is == "slow":
        if conf < AMBIGUITY_CONF_CHOSEN_SLOW:
            severity = "high" if conf < 0.10 else \
                "medium" if conf < 0.20 else "low"
            return result(True, "chosen_slow_low_conf", severity,
                          f"已选慢速 {slow:.1f} 但置信 {conf:.3f} < {AMBIGUITY_CONF_CHOSEN_SLOW}，"
                          f"可能是快歌 {fast:.1f} 被误减半")
        borderline = conf - AMBIGUITY_BORDERLINE_CONF \
            < AMBIGUITY_CONF_CHOSEN_SLOW
        return result(False, "chosen_slow_confident", "none",
                      f"选慢速 {slow:.1f} 且置信 {conf:.3f} 达标，不报歧义"
                      + (f"（贴线：置信低 {AMBIGUITY_BORDERLINE_CONF} 就会报）"
                         if borderline else ""),
                      borderline=borderline)
    # chosen 为快端：慢层交替结构 + 置信两档（见顶部校准表）
    rule = fast_trigger(alt_slow, conf)
    if rule == "alt_strong":
        severity = "high" if alt_slow >= 0.20 or conf < 0.10 else "medium"
        return result(True, rule, severity,
                      f"慢候选 {slow:.1f} 层有强弱交替结构（alt {alt_slow:.3f} ≥ "
                      f"{AMBIGUITY_ALT_STRONG}）且置信 {conf:.3f} < {AMBIGUITY_CONF_STRONG}，"
                      f"可能是慢歌被翻倍到 {fast:.1f}")
    if rule == "alt_weak":
        return result(True, rule, "high" if conf < 0.10 else "medium",
                      f"置信极低（{conf:.3f} < {AMBIGUITY_CONF_WEAK}）且慢候选 {slow:.1f} "
                      f"层有弱交替结构（alt {alt_slow:.3f} ≥ {AMBIGUITY_ALT_WEAK}）")
    # 未触发：灵敏度贴线检查（只标 borderline，不改判定、不出提示）
    borderline = alt_slow is not None and (
        fast_trigger(alt_slow + AMBIGUITY_BORDERLINE_ALT, conf) is not None
        or fast_trigger(alt_slow, conf - AMBIGUITY_BORDERLINE_CONF) is not None)
    return result(False, "no_trigger", "none",
                  f"慢候选 {slow:.1f} 层交替结构 "
                  f"{'未知' if alt_slow is None else 'alt ' + format(alt_slow, '.3f')}"
                  f"、置信 {conf:.3f} 未达歧义门槛，按快歌 {fast:.1f} 处理不报歧义"
                  + (f"（贴线 borderline：alt 高 {AMBIGUITY_BORDERLINE_ALT} 或置信低 "
                     f"{AMBIGUITY_BORDERLINE_CONF} 就会报，留意慢层结构）"
                     if borderline else ""),
                  borderline=borderline)


def octave_ambiguity_prompt(amb: dict) -> str | None:
    """歧义 dict → 给用户的二选一提示（不歧义返回 None）。CLI 与报告共用。"""
    if not amb or not amb.get("ambiguous"):
        return None
    slow, fast = amb["candidates"][0], amb["candidates"][1]
    other = amb.get("alternative_bpm") or (
        fast if abs(amb["chosen"] - slow) < abs(amb["chosen"] - fast) else slow)
    severity = {"high": "证据强", "medium": "证据中", "low": "证据弱"}.get(
        amb.get("severity"), "")
    return (f"⚠ 倍频歧义（二选一{('，' + severity) if severity else ''}）："
            f"慢 {slow:.1f} BPM / 快 {fast:.1f} BPM，"
            f"当前按 {amb['chosen']:.1f} 生成（置信 {amb['confidence']:.3f}；{amb['reason']}）。\n"
            f"  倍频误判拍线网格仍兼容，主要影响密度目标与小节划分；若实际是另一速度，"
            f"重跑加 --given-bpm {other:.1f}（别名 --bpm {other:.1f}，标注 bpm_source=given）；"
            f"若当前速度无误，无须处理。")


def fuse(bpm_candidates, octave_evidence, phase_evidence,
         beats_per_bar: int = 4, octave_weights: dict | None = None,
         phase_weights: dict | None = None) -> dict:
    """顶层入口：倍频与相位分开判定、分开报置信度，互不借分。"""
    return {
        "octave": decide_octave(bpm_candidates, octave_evidence,
                                weights=octave_weights),
        "downbeat": decide_downbeat(phase_evidence, beats_per_bar,
                                    weights=phase_weights),
    }


# -------------------------------------------------------- 特征提取助手

def _fold_to_phase(times, strengths, bpm, offset, beats_per_bar):
    """把事件按拍位置折叠到小节相位，返回每相位的强度和。

    strengths 缺省（None）按每事件强度 1 计。
    """
    if bpm <= 0:
        raise ValueError(f"bpm 须为正: {bpm}")
    times = np.asarray(times, dtype=float).ravel()
    if strengths is None:
        strengths = np.ones(len(times))
    strengths = np.asarray(strengths, dtype=float).ravel()
    if len(strengths) != len(times):
        raise ValueError(
            f"times/strengths 长度不一致: {len(times)} vs {len(strengths)}")
    beat = 60.0 / bpm
    pos = np.rint((times - offset) / beat).astype(int)
    out = np.zeros(beats_per_bar)
    np.add.at(out, pos % beats_per_bar, strengths)
    return out


def extract_phase_evidence(bpm, offset, beats_per_bar=4,
                           onset_times=None, onset_strengths=None,
                           low_times=None, low_strengths=None,
                           snare_times=None, snare_strengths=None,
                           hcdf_times=None, hcdf_values=None,
                           section_boundaries=None,
                           section_snapped=False) -> list[dict]:
    """原始信号 -> 相位证据列表（只供特征，不做决定）。

    snare 分数取 backbeat 模型：相位 k 假设下军鼓应落在
    k+1、k+3 拍，分数 = 落在预期位置的军鼓强度占比形态。
    HCDF 峰按所在拍折叠投票。
    """
    evidence = []
    if low_times is not None:
        evidence.append({"family": "low", "scores": _fold_to_phase(
            low_times, low_strengths, bpm, offset, beats_per_bar)})
    if onset_times is not None:
        evidence.append({"family": "accent", "scores": _fold_to_phase(
            onset_times, onset_strengths, bpm, offset, beats_per_bar)})
    if hcdf_times is not None:
        evidence.append({"family": "hcdf", "scores": _fold_to_phase(
            hcdf_times, hcdf_values, bpm, offset, beats_per_bar)})
    if snare_times is not None:
        if beats_per_bar != 4:
            # backbeat 模型只定义在 4/4；其他拍号硬套 k+1/k+3 是编造证据
            raise ValueError(
                f"snare backbeat 模型只支持 4/4，beats_per_bar={beats_per_bar}")
        folded = _fold_to_phase(snare_times, snare_strengths,
                                bpm, offset, beats_per_bar)
        # 假设 downbeat 在 k：军鼓预期在 k+1、k+3（4/4 backbeat）
        scores = np.array([
            folded[(k + 1) % beats_per_bar] + folded[(k + 3) % beats_per_bar]
            for k in range(beats_per_bar)])
        evidence.append({"family": "snare", "scores": scores})
    if section_boundaries is not None:
        ones = np.ones(len(section_boundaries))
        evidence.append({
            "family": "section",
            "scores": _fold_to_phase(section_boundaries, ones,
                                     bpm, offset, beats_per_bar),
            "snapped": bool(section_snapped),
        })
    return evidence


def extract_octave_evidence(bpm_candidates, offset=0.0, beats_per_bar=4,
                            prior_center=120.0, prior_octaves=1.4,
                            section_boundaries=None,
                            beat_strengths=None,
                            hat_rate_hz=None) -> list[dict]:
    """BPM 候选集 -> 倍频证据列表（只供特征，不做决定）。

    - prior：log 高斯 tempo 先验（Ellis 2007，中心可调；
      邦多利曲库 150、通用 120，双先验分别调用各报一次）。
    - bar_duration：小节时长落先验中心 ±0.5 八度平台最合理。
    - section：段落边界与候选小节线的对齐度（高斯核）。
    - alternation：奇偶拍强度交替对比度在候选拍格上的形态。
      beat_strengths 是按最细候选拍格折叠的逐拍强度序列时，
      半速候选会把强弱拍并进同一拍、交替消失——此处简化为
      调用方直接给的逐候选对比度数组也可（见测试）。
    - subdivision：hat 细分率与候选 8 分/16 分格的匹配。
    军鼓与 on_beat_ratio 不在此列，也不要往里加。
    """
    candidates = np.asarray(bpm_candidates, dtype=float).ravel()
    if candidates.size == 0 or not np.all(np.isfinite(candidates)) \
            or np.any(candidates <= 0):
        raise ValueError(f"bpm_candidates 须为正有限数: {bpm_candidates}")
    if prior_center <= 0 or prior_octaves <= 0:
        raise ValueError("prior_center/prior_octaves 须为正")
    evidence = []

    log_ratio = np.log2(candidates / prior_center)
    evidence.append({"family": "prior",
                     "scores": np.exp(-0.5 * (log_ratio / prior_octaves) ** 2)})

    bar_s = beats_per_bar * 60.0 / candidates
    # 小节时长平台以先验中心的小节时长为中心 ±0.5 八度
    # （中心 120 -> 2 秒，平台 1.41-2.83 秒 ≈ 85-170 BPM）。
    # 原 2-4 秒平台对应 60-120 BPM，与 tempo 先验中心自相矛盾，
    # 会把 140 判成 70（归一化保留对比度后实测暴露）。
    center_bar = beats_per_bar * 60.0 / prior_center
    dist = np.maximum(0.0, np.abs(np.log2(bar_s / center_bar)) - 0.5)
    evidence.append({"family": "bar_duration", "scores": np.exp(-2.0 * dist)})

    if section_boundaries is not None and len(section_boundaries):
        bounds = np.asarray(section_boundaries, dtype=float)
        scores = []
        for bpm in candidates:
            bar = beats_per_bar * 60.0 / bpm
            phase = (bounds - offset) % bar
            dist_s = np.minimum(phase, bar - phase)
            scores.append(np.exp(-0.5 * (dist_s / 0.15) ** 2).mean())
        evidence.append({"family": "section", "scores": np.array(scores)})

    if beat_strengths is not None:
        alt = np.asarray(beat_strengths, dtype=float).ravel()
        if alt.size != candidates.size:
            raise ValueError(
                f"beat_strengths 须为逐候选对比度，长度 {alt.size} "
                f"!= 候选数 {candidates.size}")
        evidence.append({"family": "alternation", "scores": alt})

    if hat_rate_hz is not None:
        if hat_rate_hz < 0:
            raise ValueError(f"hat_rate_hz 不能为负: {hat_rate_hz}")
        # hat 每秒击数 / 每拍秒数 = 每拍细分；接近 2 或 4 最合理
        per_beat = hat_rate_hz * 60.0 / candidates
        scores = np.exp(-0.5 * (np.log2(np.maximum(per_beat, 1e-6) / 2.0)) ** 2)
        evidence.append({"family": "subdivision", "scores": scores})

    return evidence


def octave_candidates(tempo_candidates, min_bpm: float = 60.0, max_bpm: float = 250.0,
                      rel_tol: float = 0.02) -> list[float]:
    """由 tempo 模块的候选 (bpm, score) 列表构造倍频候选集：最佳候选及其半速 / 倍速（落在范围内的）。

    只取八度关系（×0.5 / ×1 / ×2），其它候选不进倍频判定——倍频歧义本质就是八度歧义。
    """
    if not tempo_candidates:
        raise ValueError("tempo_candidates 为空")
    b0 = float(tempo_candidates[0][0])
    out = []
    for mult in (0.5, 1.0, 2.0):
        b = b0 * mult
        if min_bpm <= b <= max_bpm:
            out.append(b)
    # 若 tempo 候选里有更接近的实测值（如 94.53 而不是 94.5），用它
    refined = []
    for b in out:
        near = min(tempo_candidates, key=lambda c: abs(c[0] - b))
        refined.append(float(near[0]) if abs(near[0] - b) / b <= rel_tol else b)
    return sorted(set(round(b, 4) for b in refined))


def beat_alternation_contrast(onset_times, strengths, bpm, offset, tol_ms: float = 60.0) -> float:
    """奇偶拍强度交替对比度：各拍线 ±tol 内的 onset 强度和，偶拍均值与奇拍均值的相对差。

    半速候选把原速的强弱两拍并进一拍，交替消失 → 对比度低；原速候选保留强弱交替 → 高。
    倍速候选的交替也高（正拍 vs 反拍），由先验 / 小节时长 / 周期性证据压回去。
    """
    if bpm <= 0:
        raise ValueError(f"bpm 须为正: {bpm}")
    times = np.asarray(onset_times, dtype=float).ravel()
    w = np.asarray(strengths, dtype=float).ravel()
    if times.size == 0:
        return 0.0
    beat = 60.0 / bpm
    rel = (times - offset) / beat
    nearest = np.rint(rel)
    on = (np.abs(rel - nearest) * beat <= tol_ms / 1000.0) & np.isfinite(nearest)
    idx = nearest[on].astype(np.int64)
    if idx.size == 0:
        return 0.0
    idx = idx - idx.min()
    s = np.zeros(int(idx.max()) + 1)
    np.add.at(s, idx, w[on])
    if s.size < 8:
        return 0.0
    me, mo = s[0::2].mean(), s[1::2].mean()
    return float(abs(me - mo) / (me + mo + 1e-12))


def section_bar_alignment(bounds, bpm, offset, beats_per_bar: int = 4, sigma_s: float = 0.15,
                          step_ms: float = 10.0) -> tuple[float, float]:
    """未吸附段落边界与候选小节格的对齐度：小节格相位未知，对相位 φ 做一维搜索取最优。

    返回 (最优对齐分 0..1, 对应的小节格相位 φ 秒 ∈ [0, bar))。
    注意原始分对候选不公平：倍速候选的小节格是半速候选的超集，边界永远更容易落线，原始分结构性偏向
    快候选。倍频判定用 section_alignment_z 的标准化分，原始分只作展示。
    """
    bounds = np.asarray(bounds, dtype=float).ravel()
    if bounds.size == 0:
        return 0.0, 0.0
    bar = beats_per_bar * 60.0 / bpm
    n_steps = max(int(round(bar * 1000.0 / step_ms)), 8)
    phis = np.linspace(0.0, bar, n_steps, endpoint=False)
    rel = np.mod(bounds[None, :] - offset - phis[:, None], bar)
    d = np.minimum(rel, bar - rel)
    scores = np.exp(-0.5 * (d / sigma_s) ** 2).mean(axis=1)
    i = int(np.argmax(scores))
    return float(scores[i]), float(phis[i])


def section_alignment_z(bounds, bpm, offset, beats_per_bar: int = 4, sigma_s: float = 0.15,
                        n_null: int = 200, seed: int = 0) -> tuple[float, float]:
    """段落边界小节格对齐分的标准化：z = (原始分 − 随机边界均值) / 随机边界标准差。

    随机边界 = 同样数量、均匀撒在真实边界的时间跨度内、同样做相位搜索。小节格越密（BPM 越快）随机边界
    越容易碰线，这一步把"格密带来的便宜"扣掉。边界少于 2 条时 z = 0（无信息）。
    返回 (原始分, z)。
    """
    bounds = np.asarray(bounds, dtype=float).ravel()
    raw, _phi = section_bar_alignment(bounds, bpm, offset, beats_per_bar, sigma_s)
    if bounds.size < 2 or bpm <= 0:
        return raw, 0.0
    lo, hi = float(bounds.min()), float(bounds.max())
    rng = np.random.default_rng(seed)
    if hi - lo < 1e-6:
        return raw, 0.0
    null = np.array([section_bar_alignment(rng.uniform(lo, hi, bounds.size), bpm, offset, beats_per_bar, sigma_s)[0]
                     for _ in range(int(n_null))])
    std = float(null.std())
    return raw, float((raw - null.mean()) / std) if std > 1e-9 else 0.0


def _to_jsonable(obj):
    """numpy 数组 / 标量 → 可 JSON 序列化的 Python 对象（报告用）。"""
    if isinstance(obj, dict):
        return {k: _to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return [float(v) for v in obj.tolist()]
    if isinstance(obj, (np.floating, np.integer)):
        return float(obj)
    return obj


def fuse_grid(onset_times, onset_strengths, bpm_candidates, *, acf_scores=None,
              low_times=None, low_strengths=None, hcdf_times=None, hcdf_values=None,
              section_boundaries=None, beats_per_bar: int = 4,
              prior_centers=(120.0, 150.0), prior_octaves: float = 1.4,
              octave_weights=None, phase_weights=None, sigma_ms: float = 25.0,
              section_evidence: str = "z") -> dict:
    """倍频 + 小节相位一次判完（流程入口）。

    1. 每个倍频候选各做拍相位搜索（estimate_offset），得 offset 与 rival_ratio；
    2. 倍频证据：prior / bar_duration（每个先验中心各报一次）、section（逐候选用各自 offset 做小节格对齐，
       section_evidence="z" 用随机边界标准化的 z 分，"raw" 用原始对齐分（偏向快候选，只作对照），"none" 不用）、
       alternation（逐候选奇偶交替对比度）、acf（tempo 模块周期性得分，只计一次）；
    3. 每个先验中心各做一次 decide_octave；prior_centers[0] 的结论为主线，其它作对照；
    4. 选定 BPM 上的小节相位证据（low / accent / hcdf / section 未吸附）→ decide_downbeat。
    返回 dict（全部可 JSON 序列化）：bpm, offset, bar_start_mod, bar_scores, octave（主线结论）,
    octave_by_prior（各先验中心结论）, octave_ambiguity（慢/快二选一歧义报告，只报不改判定）、
    downbeat, candidates（逐候选 offset / rival / 各族原始分）。
    """
    cands = sorted(set(float(b) for b in bpm_candidates))
    if not cands:
        raise ValueError("bpm_candidates 为空")
    if section_evidence not in ("z", "raw", "none"):
        raise ValueError(f"section_evidence 只能是 z/raw/none: {section_evidence!r}")
    per_c = []
    for b in cands:
        off, score, diag = estimate_offset(onset_times, onset_strengths, b, sigma_ms=sigma_ms,
                                           return_diagnostics=True)
        per_c.append({"bpm": b, "offset": float(off), "score": float(score),
                      "rival_ratio": float(diag["rival_ratio"]),
                      "alternation": beat_alternation_contrast(onset_times, onset_strengths, b, off)})
    bpms = np.array([c["bpm"] for c in per_c])
    alternation = np.array([c["alternation"] for c in per_c])
    align = align_z = None
    has_sections = section_boundaries is not None and len(section_boundaries) >= 2
    if has_sections:
        pairs = [section_alignment_z(section_boundaries, c["bpm"], c["offset"], beats_per_bar) for c in per_c]
        align = np.array([p[0] for p in pairs])
        # z 分低于随机基线 = 没有证据，截到 0（否则"两个候选都比随机差"会被归一化成强相对偏好）
        align_z = np.maximum(np.array([p[1] for p in pairs]), 0.0)
    acf = None
    if acf_scores is not None:
        # tempo 候选按 BPM 就近对齐（容差 2%）；没有实测值的候选记 0
        acf = np.zeros(len(cands))
        for i, c in enumerate(per_c):
            near = min(acf_scores, key=lambda s: abs(float(s[0]) - c["bpm"]))
            if abs(float(near[0]) - c["bpm"]) / c["bpm"] <= 0.02:
                acf[i] = float(near[1])

    decisions = []
    for center in prior_centers:
        ev = [
            {"family": "prior", "scores": np.exp(-0.5 * (np.log2(bpms / center) / prior_octaves) ** 2)},
            {"family": "bar_duration", "scores": np.exp(-2.0 * np.maximum(
                0.0, np.abs(np.log2((beats_per_bar * 60.0 / bpms) / (beats_per_bar * 60.0 / center))) - 0.5))},
            {"family": "alternation", "scores": alternation},
        ]
        if align is not None and section_evidence != "none":
            ev.append({"family": "section", "scores": align_z if section_evidence == "z" else align})
        if acf is not None:
            ev.append({"family": "acf", "scores": acf})
        decisions.append({"prior_center": float(center), **decide_octave(bpms, ev, weights=octave_weights)})
    main = decisions[0]
    # 消融（只对主线先验）：去掉某一族后倍频判定变成谁——报告用来看哪一族是决定性的
    ablation = {}
    totals = np.asarray(main["scores"], dtype=float)
    for fam, p in main["per_family"].items():
        rest = totals - np.asarray(p["contribution"], dtype=float)
        ablation[fam] = float(bpms[int(np.argmax(rest))]) if rest.max() > 1e-12 else None
    chosen = per_c[int(main["index"])]
    bpm, offset = chosen["bpm"], chosen["offset"]

    bounds = None if section_boundaries is None else np.asarray(section_boundaries, dtype=float)
    phase_ev = extract_phase_evidence(
        bpm, offset, beats_per_bar, onset_times=onset_times, onset_strengths=onset_strengths,
        low_times=low_times, low_strengths=low_strengths, hcdf_times=hcdf_times, hcdf_values=hcdf_values,
        section_boundaries=bounds, section_snapped=False)
    down = decide_downbeat(phase_ev, beats_per_bar, weights=phase_weights)
    total = np.asarray(down["scores"], dtype=float)
    return {
        "bpm": float(bpm),
        "offset": float(offset),
        "rival_ratio": chosen["rival_ratio"],
        "bar_start_mod": int(down["phase"]),
        "bar_scores": [float(v) for v in (total / total.max() if total.max() > 0 else total)],
        "bar_confidence": float(down["confidence"]),
        "bar_ambiguous": bool(down["ambiguous"]),
        "octave": _to_jsonable(main),
        "octave_by_prior": _to_jsonable(decisions),
        "octave_main_prior": float(prior_centers[0]),
        "octave_agree": all(abs(d["bpm"] - main["bpm"]) < 1e-6 for d in decisions),
        # 产品层兜底：只报慢/快二选一歧义，永不改上面的 chosen（见 octave_ambiguity）
        "octave_ambiguity": octave_ambiguity(
            bpms, main["bpm"], main["confidence"], scores=main["scores"],
            alternation=alternation,
            octave_agree=all(abs(d["bpm"] - main["bpm"]) < 1e-6 for d in decisions)),
        "octave_ablation": ablation,
        "downbeat": _to_jsonable(down),
        "candidates": _to_jsonable(per_c),
        "section_alignment": None if align is None else [float(v) for v in align],
        "section_alignment_z": None if align_z is None else [float(v) for v in align_z],
        "section_evidence": section_evidence,
        "acf": None if acf is None else [float(v) for v in acf],
        "alternation": [float(v) for v in alternation],
    }
