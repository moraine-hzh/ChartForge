"""ChartForge 节拍网格（只依赖 numpy）。整合自用户的 beat_grid 原型。

背景：上游已有 onset 检测（时间+强度）和 BPM 估计，本模块把 onset
量化到拍线细分格上，供谱面生成使用。

为什么是相位搜索而不是动态规划：官方谱按恒定 BPM 写，拍线是一列等间隔的线，
只差一个相位参数 φ ∈ [0, 一拍)。此时"找最优拍线序列"退化为对 φ 的一维全局搜索，
下面的目标函数直接枚举 φ 求全局最优；动态规划（Ellis 2007）只有在拍间隔允许逐拍漂移
（变速、自由速度）时才有必要，它的解在强周期约束下就收敛到这里的相位解。

三个核心函数：
1. estimate_offset(onset_times, strengths, bpm)
   相位搜索求最优拍线相位 offset（第一拍在音频中的时间，秒）。
   目标函数：强 onset 落在拍点/细分格上的加权得分。
   每个 onset 对某个相位的贡献 = 强度 * 位置权重 * 距离衰减，
   位置权重按细分层级分：整拍 1.0、8 分位 0.6、16 分位 0.35、
   三连位 0.3，格外 0。距离衰减用高斯核（sigma 默认 25ms），
   容忍 onset 检测抖动。相位在一拍内以 1ms 步长粗搜，再抛物线
   插值精修到亚毫秒。
2. quantize_onsets(onset_times, bpm, offset, subdivisions)
   把每个 onset 吸附到最近的细分格（默认 4/8/16 分 + 三连），
   输出拍数（float，1.0 = 一拍）、吸附误差（秒，吸附后-原始）、
   命中格类型。吸附时按层级优先：先看整拍格，误差在容差内就
   吸附整拍，避免强拍被吸到相邻 16 分格上；逐层放宽。
3. on_beat_ratio(onset_times, strengths, bpm, offset, tolerance)
   强 onset 落拍比例统计：强度前 X% 的 onset 中，落在整拍
   容差内的比例，以及落在任意细分格容差内的比例。用于验收
   BPM/offset 是否对齐（对齐时强拍落拍比例应显著高于随机）。

设计说明：
- offset 只定义到一拍以内（相位），绝对小节位置由生成器另行决定；
  返回值在 [0, beat_duration) 内。小节起点（3/4、4/4 的第一拍
  落在哪个整拍上）用 estimate_bar_phase 按重音强度另行估计；
  弱起小节的音符量化后拍数为负，属正常，生成器按小节线平移。
- 目标函数对弱拍噪声鲁棒：弱 onset 权重低，随机位置的贡献
  在相位搜索中被平均掉；强 onset 的峰值主导最优相位。
- 等强度歧义：若整拍与 8 分位 onset 强度相等，相位差半拍的
  两个解得分几乎相同，估计结果由抖动决定。estimate_offset 的
  return_diagnostics 会给出 rival_ratio（最优相位四分之一拍以外
  的最高分 / 最优分），接近 1 说明相位不可靠，需靠重音或段落
  信息消歧，不要直接采信。
- 变速曲用 tempo map：quantize_onsets_tempo_map 接受
  [(起始拍, BPM), ...]，拍数跨段连续；estimate_offset 仍按段
  调用（每段 BPM 不同），段间相位由 tempo map 的拍-时换算衔接。
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

__all__ = [
    "BeatGrid",
    "build_beat_grid",
    "estimate_offset",
    "quantize_onsets",
    "quantize_onsets_tempo_map",
    "beats_to_times",
    "times_to_beats",
    "estimate_bar_phase",
    "on_beat_ratio",
]

# 细分格定义：(名称, 一拍内的格数, 位置权重)
# 三连单独处理：位置在 1/3、2/3 拍。
_GRID_LEVELS = [
    ("quarter", 1, 1.0),
    ("eighth", 2, 0.6),
    ("sixteenth", 4, 0.35),
]
_TRIPLET_WEIGHT = 0.3


def _grid_positions(include_triplets: bool = True):
    """返回一拍内所有细分格位置（拍为单位）及各自权重。"""
    pos = {}
    for _name, div, w in _GRID_LEVELS:
        for k in range(div):
            p = k / div
            # 同位置取最高层级权重（整拍 > 8分 > 16分）
            if p not in pos or w > pos[p]:
                pos[p] = w
    if include_triplets:
        for p in (1 / 3, 2 / 3):
            if p not in pos:
                pos[p] = _TRIPLET_WEIGHT
    positions = np.array(sorted(pos.keys()))
    weights = np.array([pos[p] for p in positions])
    return positions, weights


def _clean_inputs(onset_times, strengths):
    """校验并清洗 onset 输入：长度不一致报错，非有限值丢弃。"""
    times = np.asarray(onset_times, dtype=float).ravel()
    w = np.asarray(strengths, dtype=float).ravel()
    if times.size != w.size:
        raise ValueError("onset_times 与 strengths 长度不一致")
    ok = np.isfinite(times) & np.isfinite(w)
    return times[ok], np.clip(w[ok], 0.0, None)


def estimate_offset(
    onset_times,
    strengths,
    bpm: float,
    sigma_ms: float = 25.0,
    step_ms: float = 1.0,
    include_triplets: bool = True,
    return_diagnostics: bool = False,
):
    """相位搜索求最优拍线相位。

    参数：
        onset_times: onset 时间（秒），一维数组
        strengths:   对应强度（非负），与 onset_times 等长
        bpm:         已估计的 BPM
        sigma_ms:    距离衰减高斯核宽度（毫秒）
        step_ms:     相位粗搜步长（毫秒）
    返回：
        (offset_seconds, best_score)
        offset 在 [0, 60/bpm) 内，表示第一拍位置（模一拍）。
        return_diagnostics=True 时多返回 dict，含 rival_ratio
        （见模块说明的等强度歧义）和 n_used。
    """
    if bpm <= 0:
        raise ValueError("bpm 必须为正")
    times, w_onset = _clean_inputs(onset_times, strengths)
    if times.size == 0:
        if return_diagnostics:
            return 0.0, 0.0, {"rival_ratio": 1.0, "n_used": 0}
        return 0.0, 0.0
    if w_onset.sum() <= 0:
        w_onset = np.ones_like(w_onset)

    beat = 60.0 / bpm
    sigma = sigma_ms / 1000.0
    positions, grid_w = _grid_positions(include_triplets)

    # onset 在一拍内的相位（相对 offset=0）
    phase = np.mod(times, beat)  # (N,)

    # 候选相位：一拍内按 step_ms 取样
    n_steps = max(int(round(beat * 1000.0 / step_ms)), 8)
    candidates = np.linspace(0.0, beat, n_steps, endpoint=False)  # (M,)

    # 对每个候选 offset，onset 相对拍线的位置 = (phase - offset) mod beat，
    # 换算成拍为单位后与各格位置求环形距离。
    rel = np.mod(phase[None, :] - candidates[:, None], beat) / beat  # (M, N)
    # 与每个格位置的距离：(M, N, G)，取加权高斯的最大贡献
    d = np.abs(rel[:, :, None] - positions[None, None, :])
    d = np.minimum(d, 1.0 - d) * beat  # 环形距离，秒
    contrib = grid_w[None, None, :] * np.exp(-0.5 * (d / sigma) ** 2)
    best_per_onset = contrib.max(axis=2)  # (M, N)
    scores = best_per_onset @ w_onset  # (M,)

    idx = int(np.argmax(scores))
    best_score = float(scores[idx])

    # 抛物线插值精修（环形邻居）
    y0 = scores[(idx - 1) % n_steps]
    y1 = scores[idx]
    y2 = scores[(idx + 1) % n_steps]
    denom = y0 - 2 * y1 + y2
    if denom < 0:
        delta = 0.5 * (y0 - y2) / denom  # 以步长为单位，[-0.5, 0.5]
        delta = float(np.clip(delta, -0.5, 0.5))
    else:
        delta = 0.0
    step = beat / n_steps
    offset = float(np.mod(candidates[idx] + delta * step, beat))
    if return_diagnostics:
        # 竞争相位：与最优相位环形距离 >= 1/4 拍的最高分。
        # 等强度 8 分时 +半拍处得分与最优几乎相等，ratio -> 1。
        dist_steps = np.minimum(
            np.abs(np.arange(n_steps) - idx),
            n_steps - np.abs(np.arange(n_steps) - idx),
        )
        rival = scores[dist_steps >= n_steps / 4].max()
        diag = {
            "rival_ratio": float(rival / best_score) if best_score > 0 else 1.0,
            "n_used": int(times.size),
        }
        return offset, best_score, diag
    return offset, best_score


def quantize_onsets(
    onset_times,
    bpm: float,
    offset: float,
    subdivisions=("quarter", "eighth", "sixteenth", "triplet"),
    tolerance_ms: float = 60.0,
):
    """把 onset 吸附到最近的细分格。

    在所有启用层的格中选吸附目标，带层级奖励：粗格（整拍/8分）
    在距离上占便宜，避免强拍因抖动被吸到相邻细格；但奖励有限
    （整拍 15ms、8分 8ms、三连 4ms），真 16 分音符不会被吸到
    三连格上。最近格误差超过 tolerance 时仍吸附最近格，
    grid_type 标 "off" 表示吸附不可靠。

    返回 dict：
        beats:       吸附后的拍数（float 数组，0 = offset 处第一拍）
        errors_ms:   吸附误差（毫秒，吸附后时间 - 原始时间）
        grid_types:  每个 onset 的格类型字符串列表
    """
    times = np.asarray(onset_times, dtype=float).ravel()
    if bpm <= 0:
        raise ValueError("bpm 必须为正")
    beat = 60.0 / bpm
    rel_beats = (times - offset) / beat
    beats_out, types_out = _quantize_beats(
        rel_beats, np.full(times.shape, beat), subdivisions, tolerance_ms)
    snapped_times = offset + beats_out * beat
    return {
        "beats": beats_out,
        "errors_ms": (snapped_times - times) * 1000.0,
        "grid_types": types_out,
    }


def _quantize_beats(rel_beats, local_beat_sec, subdivisions, tolerance_ms):
    """拍域量化核心。local_beat_sec 为每个 onset 处的一拍时长（秒），
    变速时逐个不同；层级奖励和容差按秒计。非有限拍数标 off。"""
    tol = tolerance_ms / 1000.0
    layer_defs = [
        ("quarter", [0.0], 0.015),
        ("eighth", [0.0, 0.5], 0.008),
        ("triplet", [1 / 3, 2 / 3], 0.004),
        ("sixteenth", [0.0, 0.25, 0.5, 0.75], 0.0),
    ]
    frac_list, type_list, bonus_list = [], [], []
    for name, fracs, bonus in layer_defs:
        if name in subdivisions:
            for f in fracs:
                frac_list.append(f)
                type_list.append(name)
                bonus_list.append(bonus)
    if not frac_list:
        raise ValueError("subdivisions 不能为空")
    frac_list.append(1.0)
    type_list.append(type_list[0])
    bonus_list.append(bonus_list[0])
    fracs = np.array(frac_list)
    bonuses = np.array(bonus_list)

    rel_beats = np.asarray(rel_beats, dtype=float)
    finite = np.isfinite(rel_beats)
    safe = np.where(finite, rel_beats, 0.0)
    n = safe.size
    base = np.floor(safe)
    cand_beats = base[:, None] + fracs[None, :]
    err = np.abs(cand_beats - safe[:, None]) * local_beat_sec[:, None]
    nearest = np.argmin(err - bonuses[None, :], axis=1)
    beats_out = cand_beats[np.arange(n), nearest]
    nearest_err = err[np.arange(n), nearest]
    types_out = [
        type_list[nearest[i]] if finite[i] and nearest_err[i] <= tol else "off"
        for i in range(n)
    ]
    beats_out = np.where(finite, beats_out, np.nan)
    return beats_out, types_out


def _tempo_map_arrays(tempo_map, offset):
    """tempo_map: [(起始拍, BPM), ...]，首段起始拍须为 0。
    返回 (段起始拍, 段起始时间, 每拍时长)。"""
    segs = sorted((float(b), float(bpm)) for b, bpm in tempo_map)
    if not segs or segs[0][0] != 0.0:
        raise ValueError("tempo_map 首段起始拍必须为 0")
    if any(bpm <= 0 for _, bpm in segs):
        raise ValueError("tempo_map 中 BPM 必须为正")
    start_beats = np.array([b for b, _ in segs])
    beat_secs = np.array([60.0 / bpm for _, bpm in segs])
    start_times = np.empty(len(segs))
    start_times[0] = offset
    for i in range(1, len(segs)):
        start_times[i] = start_times[i - 1] + (
            start_beats[i] - start_beats[i - 1]) * beat_secs[i - 1]
    return start_beats, start_times, beat_secs


def beats_to_times(beats, tempo_map, offset):
    """拍数 -> 时间（秒），支持变速。负拍数按首段速度外推（弱起）。"""
    start_beats, start_times, beat_secs = _tempo_map_arrays(tempo_map, offset)
    b = np.asarray(beats, dtype=float)
    idx = np.clip(np.searchsorted(start_beats, b, side="right") - 1,
                  0, len(start_beats) - 1)
    return start_times[idx] + (b - start_beats[idx]) * beat_secs[idx]


def times_to_beats(times, tempo_map, offset):
    """时间（秒）-> 拍数，支持变速。offset 前的时间拍数为负。"""
    start_beats, start_times, beat_secs = _tempo_map_arrays(tempo_map, offset)
    t = np.asarray(times, dtype=float)
    idx = np.clip(np.searchsorted(start_times, t, side="right") - 1,
                  0, len(start_times) - 1)
    return start_beats[idx] + (t - start_times[idx]) / beat_secs[idx]


def quantize_onsets_tempo_map(
    onset_times,
    tempo_map,
    offset: float,
    subdivisions=("quarter", "eighth", "sixteenth", "triplet"),
    tolerance_ms: float = 60.0,
):
    """变速版量化：tempo_map=[(起始拍, BPM), ...]，拍数跨段连续。
    返回格式同 quantize_onsets。"""
    times = np.asarray(onset_times, dtype=float).ravel()
    start_beats, start_times, beat_secs = _tempo_map_arrays(tempo_map, offset)
    rel_beats = times_to_beats(times, tempo_map, offset)
    idx = np.clip(np.searchsorted(start_beats, rel_beats, side="right") - 1,
                  0, len(start_beats) - 1)
    beats_out, types_out = _quantize_beats(
        rel_beats, beat_secs[idx], subdivisions, tolerance_ms)
    snapped = beats_to_times(beats_out, tempo_map, offset)
    return {
        "beats": beats_out,
        "errors_ms": (snapped - times) * 1000.0,
        "grid_types": types_out,
    }


def estimate_bar_phase(onset_times, strengths, bpm, offset, beats_per_bar=4):
    """onset 重音按整拍折叠的得分（accent 族证据的便捷封装，不再做决定）。

    阶段 3 P0-11：小节相位由 fusion.decide_downbeat 拥有（融合 accent / low / hcdf / section 等族），
    本函数只是 accent 族的一种算 法（落拍容差 60 ms 内的强度和），保留给旧调用与测试。
    offset 只定拍相位，小节线位置靠重音：统计每个整拍位置（拍数 mod beats_per_bar）的 onset
    强度总和。返回 (bar_start_mod, scores)：scores 归一化到最大 1，各值接近说明重音不明显。
    """
    if bpm <= 0:
        raise ValueError("bpm 必须为正")
    if beats_per_bar < 2:
        raise ValueError("beats_per_bar 至少为 2")
    times, w = _clean_inputs(onset_times, strengths)
    beat = 60.0 / bpm
    rel_beats = (times - offset) / beat
    nearest_int = np.round(rel_beats)
    on_beat = np.abs(rel_beats - nearest_int) * beat <= 0.06
    scores = np.zeros(beats_per_bar)
    for mod in range(beats_per_bar):
        sel = on_beat & (np.mod(nearest_int, beats_per_bar) == mod)
        scores[mod] = w[sel].sum()
    if scores.max() > 0:
        scores = scores / scores.max()
    return int(np.argmax(scores)), scores


def on_beat_ratio(
    onset_times,
    strengths,
    bpm: float,
    offset: float,
    tolerance_ms: float = 50.0,
    strong_fraction: float = 0.3,
):
    """强 onset 落拍比例统计。

    取强度最高的 strong_fraction 比例 onset（至少 1 个），统计：
        strong_on_beat:  落在整拍 tolerance 内的比例
        strong_on_grid:  落在任意细分格（含三连）tolerance 内的比例
        all_on_beat:     全部 onset 落整拍的比例（对照）
        n_strong / n_total
    对齐正确时 strong_on_beat 应显著高于随机基线
    （随机基线约 2*tolerance/beat_duration）。
    """
    if bpm <= 0:
        raise ValueError("bpm 必须为正")
    times, w = _clean_inputs(onset_times, strengths)
    beat = 60.0 / bpm
    tol = tolerance_ms / 1000.0
    if times.size == 0:
        return {
            "strong_on_beat": 0.0,
            "strong_on_grid": 0.0,
            "all_on_beat": 0.0,
            "n_strong": 0,
            "n_total": 0,
        }

    rel = np.mod(times - offset, beat)  # 相对拍线位置，秒
    dist_beat = np.minimum(rel, beat - rel)
    positions, _ = _grid_positions(include_triplets=True)
    grid_sec = positions * beat
    d = np.abs(rel[:, None] - grid_sec[None, :])
    d = np.minimum(d, beat - d)
    dist_grid = d.min(axis=1)

    n_strong = max(1, int(round(times.size * strong_fraction)))
    strong_idx = np.argsort(w)[::-1][:n_strong]

    return {
        "strong_on_beat": float(np.mean(dist_beat[strong_idx] <= tol)),
        "strong_on_grid": float(np.mean(dist_grid[strong_idx] <= tol)),
        "all_on_beat": float(np.mean(dist_beat <= tol)),
        "n_strong": int(n_strong),
        "n_total": int(times.size),
    }


# ---------------------------------------------------------------- 封装

@dataclass(frozen=True)
class BeatGrid:
    """恒速节拍网格：拍线时刻 t_k = offset + k·beat_sec，k 取全体整数。

    offset          第一拍位置（秒），落在 [0, beat_sec) 内。符号约定：解码时间轴 t=0 = 解码输出的第一个采样，
                    正值 = 第一拍在音频 t=0 之后（click 全链路实测，见 tests/test_decode_chain.py）
    bar_start_mod   小节第一拍的拍数 mod beats_per_bar：(k − bar_start_mod) % beats_per_bar == 0 的 k 是小节头
    rival_ratio     相位歧义诊断（estimate_offset），接近 1 表示整拍/8 分位等强度、相位不可靠
    bar_scores      各小节位置的总证据分（归一化到最大 1），各值接近说明小节相位不可靠
    bar_confidence  融合模块的小节相位置信度（第一名与第二名的归一间隔），0 表示无信息
    bar_ambiguous   融合模块标记的歧义（置信度 < 0.15），调用方应交人工核对
    fusion          融合明细（倍频结论、各先验中心对照、各族贡献），由 fusion.fuse_grid 填
    """

    bpm: float
    offset: float
    bar_start_mod: int = 0
    beats_per_bar: int = 4
    rival_ratio: float = 1.0
    bar_scores: tuple = ()
    bar_confidence: float = 0.0
    bar_ambiguous: bool = False
    fusion: dict = field(default_factory=dict)

    @property
    def beat_sec(self) -> float:
        return 60.0 / self.bpm

    @property
    def bar_sec(self) -> float:
        return self.beat_sec * self.beats_per_bar

    @property
    def first_barline(self) -> float:
        """第一小节线绝对时间（秒）：t ≥ 0 的第一条小节线 = offset + bar_start_mod·beat_sec。"""
        return self.offset + self.bar_start_mod * self.beat_sec

    @property
    def beat_sec(self) -> float:
        return 60.0 / self.bpm

    @property
    def bar_sec(self) -> float:
        return self.beat_sec * self.beats_per_bar

    def time_of_beat(self, beats) -> np.ndarray:
        """拍数（可为小数、可为负=弱起）→ 秒。"""
        return self.offset + np.asarray(beats, dtype=np.float64) * self.beat_sec

    def beat_of_time(self, times) -> np.ndarray:
        """秒 → 拍数。"""
        return (np.asarray(times, dtype=np.float64) - self.offset) / self.beat_sec

    def quantize(self, onset_times, **kwargs) -> dict:
        """把 onset 吸附到细分格，返回 dict(beats, errors_ms, grid_types)，见 quantize_onsets。"""
        return quantize_onsets(onset_times, self.bpm, self.offset, **kwargs)

    def on_beat_ratio(self, onset_times, strengths, **kwargs) -> dict:
        return on_beat_ratio(onset_times, strengths, self.bpm, self.offset, **kwargs)

    def bar_reliable(self, min_ratio: float = 1.3) -> bool:
        """小节相位是否可信：最高分至少是次高的 min_ratio 倍。

        有融合明细时按融合置信度判（confidence = (第一−第二)/第一，等价于 第一/第二 ≥ 1/(1−confidence)），
        多族归一分之和被压缩在 0.66~1，直接比倍数会永远不可信；无融合明细（重音一族）时退回比倍数。
        """
        if self.fusion:
            return (not self.bar_ambiguous) and self.bar_confidence >= 1.0 - 1.0 / min_ratio
        s = sorted(self.bar_scores, reverse=True)
        return len(s) < 2 or (s[1] <= 0.0 or s[0] / s[1] >= min_ratio)

    def bar_index(self, beats) -> np.ndarray:
        """拍数 → 小节序号（从第一个小节头开始为 0；小节头之前的拍为负）。"""
        return np.floor((np.asarray(beats, dtype=np.float64) - self.bar_start_mod) / self.beats_per_bar)


def build_beat_grid(onset_times, strengths, bpm: float, beats_per_bar: int = 4, **kwargs) -> BeatGrid:
    """由 onset 时间与强度、已知 BPM 求拍相位与小节相位（只用 onset 重音一族）。kwargs 透传给 estimate_offset。

    正式流程不走这里：fusion.fuse_grid 在多族证据上一次判完倍频与小节相位。本函数留给只需要重音的
    简单场景与测试。
    """
    offset, _score, diag = estimate_offset(
        onset_times, strengths, bpm, return_diagnostics=True, **kwargs
    )
    bar_start_mod, bar_scores = estimate_bar_phase(
        onset_times, strengths, bpm, offset, beats_per_bar=beats_per_bar
    )
    return BeatGrid(
        bpm=float(bpm),
        offset=float(offset),
        bar_start_mod=int(bar_start_mod),
        beats_per_bar=int(beats_per_bar),
        rival_ratio=float(diag["rival_ratio"]),
        bar_scores=tuple(float(s) for s in bar_scores),
    )
