#!/usr/bin/env python3
"""ChartForge 五档生成主流程骨架。

串联生成层模块：section_detect（段落倍率）-> note_select（取舍）
-> lane_assign（轨道 DP）-> export.to_bestdori（导出）。
本文件只做编排与裁决层，不重写各模块内部算法：

- 密度账裁决：目标 NPS 用 note_select.scaled_nps_interval
  （锚点区间两端同乘 sqrt(bpm/160) × 长歌因子，快歌上界封顶）；
  段落倍率按时长加权归一（加权均值=1）并封峰，
  2 秒窗峰值上限 = min(10.0, 全曲均值 NPS × 1.8)，
  局部硬约束 > 峰值封顶 > 平均落点，达不到降目标不补偿加密。
- 声部仲裁表：EASY 跟鼓骨架、NORMAL 跟人声/旋律、
  HARD 双线但小节内单层（逐小节选主导层）、EX/SP 多层；
  人声段人声权重高于伴奏、间奏跟主奏。来源标注质量
  未验证前只做权重调整，不硬删候选（EASY 例外：非鼓
  候选大幅降权但不删除，保底供给）。
- 长按保底：HARD 及以上长按占比低于下限时，从已有
  sustain 证据的 tap 事件转化（只动已有 onset），
  不超过 long_ratio_cap；EASY/NORMAL 不保底。逐档报转化数。
- 重复段落镜像接口：段落带 repeat_group_id 时，
  后续出现默认复用首次 pattern 的镜像（lane -> 6-lane，
  方向滑键同步翻方向），镜像后过冲突检查。
  接口先行，置信度低时调用方应只共享密度不启用镜像。
- 阶段 5 双押跨度与绿条跨轨 reshape（assign_lanes 之后、
  镜像之前）：lane_assign DP 无跨度/轨迹目标（阶段 4 双押
  跨度>=4 仅 13%、绿条全直条，官方样本跨度>=4 占 53-65%、
  Slide 占绿条 44-72% 且轨迹范围>=2 为常态），本层按
  note_select 的计划（或难度配额兜底）后处理落位：双押拉到
  目标跨度（大跨优先强拍/段落点在计划层已定）、绿条生成
  slide 斜移 / fold 折线可见中点 / hidden_arc（SP 小数轨
  隐藏弧）轨迹，逐候选过另一手撞轨（轨迹期间其他按下距
  轨迹 >=1 轨、尾时刻 >=2 轨，官方样本零撞轨）、纵连、尾
  邻接、横向速度、同手旅行、峰值（fold 可见中点新增判定）
  检查，不合格逐级降级（翻方向/换形状/缩范围/直条、双押
  退近跨度/原样），降级计数进报告不静默。轨迹存
  Assigned.trajectories（与 lanes 等长，节点 (beat,lane,hidden)），
  内部 dict 写 connections，Bestdori 导出后注入 connections
  （export 的 dict 路径本就支持 hidden/小数轨，但旧
  to_bestdori 的 offset 语义与阶段 4 往返口径要保留，故不
  切换导出入口）。主流水线 chart.py 已在 assign_lanes 后
  同样调用 reshape_doubles_and_greens（plans=events）并把
  trajectories 经 adapters 带进 ChartNote.connections，
  内部 dict 与 Bestdori 导出都保留 hidden/小数轨节点。

输入候选 GenCandidate = note_select.Candidate 字段 + source
（drum/vocal/melody/other）+ vocal（是否人声段）。
只依赖 numpy 与同包生成层模块。合成输入见 test 文件。
导出走仓库 export.to_bestdori（beat 0 = 音频 0，offset 烘进拍数），
内部 dict 先适配成 chart.Chart 再导出，坏谱面由导出层抛错不静默修。
报告含 lane_assign.slider_report 的滑条第四节验收四项。
"""
from __future__ import annotations

import copy
import math
from dataclasses import dataclass

import numpy as np

from .note_select import (DIFFICULTIES as SELECT_DIFF, Candidate,
                                   NoteEvent, _quota_counts, chart_stats,
                                   long_song_factor, scaled_nps_interval,
                                   select_notes, target_nps)
from .lane_assign import (DIFFICULTIES as LANE_DIFF, Event as LaneEvent,
                          assign_lanes, slider_report)
from .chart import Chart, ChartNote
from .export import to_bestdori

DIFFICULTY_ORDER = ("EASY", "NORMAL", "HARD", "EXPERT", "SPECIAL")
# 峰值分难度（反哺轮 O，与 note_select 同表）：官方峰值/均值
# 2.56/2.04/1.64/1.69/1.75、峰值中位 3/4/7/10.5/12.5
PEAK_ABS_CAP = {"EASY": 10.0, "NORMAL": 10.0, "HARD": 10.0,
                "EXPERT": 11.5, "SPECIAL": 13.0}
PEAK_MEAN_MULT = {"EASY": 2.4, "NORMAL": 2.0, "HARD": 1.8,
                  "EXPERT": 1.8, "SPECIAL": 1.9}
# 绿条保底（反哺轮 O，阶段 6E 上调）：官方绿条 head
# 17.1/19.7/18.2/16.5/18.8%，生成实测 head 占比仍低约
# 3-5pp（供给/重叠约束），floor 向官方下限靠：双押按压
# 口径下调后事件数变多、绿条尾 press 占比同步稀释，保底
# 补回绿条总量（Slide 占比由 reshape 晋升补偿守住）
LONG_FLOOR = {"EASY": 0.15, "NORMAL": 0.175, "HARD": 0.16,
              "EXPERT": 0.145, "SPECIAL": 0.165}
# 段落倍率分难度（段落与压力 §8.2）：能量级 1-5 -> 倍率，
# 摆幅随难度收窄（低难主歌 0.3-0.5×副歌，高难 >=0.6×）
_LEVEL_MULT_BY_DIFF = {
    "EASY":    {1: 0.45, 2: 0.60, 3: 0.80, 4: 1.00, 5: 1.30},
    "NORMAL":  {1: 0.50, 2: 0.65, 3: 0.85, 4: 1.00, 5: 1.25},
    "HARD":    {1: 0.55, 2: 0.70, 3: 0.88, 4: 1.00, 5: 1.20},
    "EXPERT":  {1: 0.65, 2: 0.78, 3: 0.92, 4: 1.00, 5: 1.15},
    "SPECIAL": {1: 0.68, 2: 0.80, 3: 0.92, 4: 1.00, 5: 1.12},
}
# 检测器能量级旧共用表（density_multiplier 反查能量级用）
_LEVEL_MULT_OLD = {1: 0.6, 2: 0.75, 3: 0.9, 4: 1.0, 5: 1.15}

# 声部仲裁表：难度 -> {source: 权重倍率}（人声段/间奏再叠加修正）
VOICE_TABLE = {
    "EASY":    {"drum": 1.0, "vocal": 0.35, "melody": 0.35, "other": 0.25},
    "NORMAL":  {"drum": 0.7, "vocal": 1.0, "melody": 1.0, "other": 0.5},
    "HARD":    {"drum": 0.9, "vocal": 0.9, "melody": 0.9, "other": 0.6},
    "EXPERT":  {"drum": 1.0, "vocal": 1.0, "melody": 1.0, "other": 0.8},
    "SPECIAL": {"drum": 1.0, "vocal": 1.0, "melody": 1.0, "other": 0.8},
}


@dataclass
class GenCandidate:
    beat: float
    strength: float = 0.5
    pitch: float | None = None
    sustain_beats: float = 0.0
    centroid: float = 0.5
    source: str = "other"      # drum / vocal / melody / other
    vocal: bool = False        # 是否人声段


@dataclass
class Section:
    start_s: float
    end_s: float
    density_multiplier: float = 1.0
    repeat_group_id: int | None = None
    vocal: bool = False


def sections_from_detected(detected: list[dict]) -> list[Section]:
    """section_detect.detect_sections 的 dict 输出 -> Section。

    检测器目前不产 repeat_group_id / vocal（重复组与人声段待补），
    dict 里有就透传，没有就用默认（不镜像、人声标记靠候选自身）。
    """
    return [Section(start_s=float(s["start_s"]), end_s=float(s["end_s"]),
                    density_multiplier=float(s.get("density_multiplier", 1.0)),
                    repeat_group_id=s.get("repeat_group_id"),
                    vocal=bool(s.get("vocal", False)))
            for s in detected]


def _coerce_sections(sections) -> list[Section] | None:
    """sections 可传 Section 列表或 section_detect 的 dict 列表。"""
    if not sections:
        return None
    if isinstance(sections[0], dict):
        return sections_from_detected(sections)
    return list(sections)


# ---------------------------------------------------------------- 密度账

def density_budget(difficulty: str, bpm: float, duration_s: float,
                   sections=None, *, density_scale: float = 1.0,
                   section_mult_floor: float | None = None) -> dict:
    """一档的密度账：目标区间/均值/峰值上限/归一后段落倍率。

    density_scale：整体目标 NPS 缩放（>1 稍微加难，峰值绝对上限
    不随之放宽）；section_mult_floor：归一后段落倍率下限，抬
    低能量段配额（不重新归一，总量由 density_scale 锚定，
    高能量段不被摊薄到原水平以下靠调用方配 scale）。
    """
    if difficulty not in SELECT_DIFF:
        raise ValueError(f"未知难度档位: {difficulty}")
    if bpm <= 0 or duration_s <= 0:
        raise ValueError(f"bpm/duration_s 须为正: {bpm}, {duration_s}")
    if density_scale <= 0:
        raise ValueError(f"density_scale 须为正: {density_scale}")
    if section_mult_floor is not None and section_mult_floor <= 0:
        raise ValueError(f"section_mult_floor 须为正: {section_mult_floor}")
    sections = _coerce_sections(sections)
    params = SELECT_DIFF[difficulty]
    lo, hi = scaled_nps_interval(params, bpm, duration_s)
    lo, hi = lo * density_scale, hi * density_scale
    mean = target_nps(params, bpm, duration_s) * density_scale
    peak_cap = min(PEAK_ABS_CAP[difficulty],
                   mean * PEAK_MEAN_MULT[difficulty])
    # 段落倍率分难度重映射：检测器倍率反查能量级，再按本档表
    # 取倍率（归一化在 normalize_section_mults 内做）
    if sections:
        table = _LEVEL_MULT_BY_DIFF[difficulty]
        remapped = []
        for s in sections:
            level = min(_LEVEL_MULT_OLD,
                        key=lambda k: abs(_LEVEL_MULT_OLD[k]
                                          - s.density_multiplier))
            remapped.append(Section(
                start_s=s.start_s, end_s=s.end_s,
                density_multiplier=table[level],
                repeat_group_id=s.repeat_group_id, vocal=s.vocal))
        sections = remapped
    mults = normalize_section_mults(sections, duration_s,
                                    max_mult=peak_cap / mean if mean else 1.0)
    if section_mult_floor is not None:
        mults = [max(m, section_mult_floor) for m in mults]
    return {"nps_interval": (lo, hi), "mean_nps": mean,
            "peak_cap_nps": peak_cap, "long_song_factor": long_song_factor(duration_s),
            "section_mults": mults,
            "density_scale": density_scale,
            "section_mult_floor": section_mult_floor,
            "target_notes": mean * duration_s}


def normalize_section_mults(sections, duration_s, max_mult):
    """段落倍率时长加权归一（全曲均值=1）后封峰；封峰损失不补偿。

    段落未覆盖全曲时，未覆盖部分按倍率 1.0 计入加权均值——
    否则单个高倍率段会被归一成 1.0、密度形状整个丢失。
    假设段落互不重叠（重叠时覆盖时长按段落时长之和计）。
    """
    sections = _coerce_sections(sections)
    if not sections:
        return []
    weights = np.array([max(0.0, s.end_s - s.start_s) for s in sections])
    mults = np.array([s.density_multiplier for s in sections], dtype=float)
    if weights.sum() <= 0:
        return [1.0] * len(sections)
    uncovered = max(0.0, duration_s - weights.sum())
    mean = (float(np.dot(weights, mults)) + uncovered) / max(
        duration_s, weights.sum(), 1e-9)
    mults = mults / max(1e-9, mean)
    mults = np.minimum(mults, max_mult)
    return [float(m) for m in mults]


def _section_of(sections, time_s):
    for i, s in enumerate(sections or []):
        if s.start_s <= time_s < s.end_s:
            return i
    return None


# ---------------------------------------------------------------- 声部仲裁

def apply_voice_arbitration(cands: list[GenCandidate], difficulty: str,
                            bpm: float) -> list[Candidate]:
    """按仲裁表调 strength，输出 note_select.Candidate 列表。

    HARD 小节内单层：逐小节比较鼓层与旋律层（vocal+melody）
    总强度，弱层降权到 0.3，强层保持。人声段 vocal ×1.15、
    drum ×0.85；间奏 melody ×1.1、vocal 不适用。
    """
    table = VOICE_TABLE[difficulty]
    bar_layer: dict[int, str] = {}
    if difficulty == "HARD":
        sums: dict[int, dict[str, float]] = {}
        for c in cands:
            bar = int(c.beat // 4)
            layer = "drum" if c.source == "drum" else "melody"
            sums.setdefault(bar, {"drum": 0.0, "melody": 0.0})[layer] += c.strength
        bar_layer = {b: max(v, key=v.get) for b, v in sums.items()}
    out = []
    for c in cands:
        w = table.get(c.source, 0.5)
        if c.vocal and c.source == "vocal":
            w *= 1.15
        elif c.vocal and c.source == "drum":
            w *= 0.85
        elif not c.vocal and c.source == "melody":
            w *= 1.1
        if difficulty == "HARD":
            layer = "drum" if c.source == "drum" else "melody"
            if bar_layer.get(int(c.beat // 4)) != layer:
                w *= 0.3
        out.append(Candidate(beat=c.beat,
                             strength=float(np.clip(c.strength * w, 0.0, 1.0)),
                             pitch=c.pitch, sustain_beats=c.sustain_beats,
                             centroid=c.centroid))
    return out


# ---------------------------------------------------------------- 长按保底

def ensure_long_floor(events: list[NoteEvent], sustain_by_beat: dict,
                      difficulty: str) -> int:
    """长按占比低于下限时转化有 sustain 证据的 tap。返回转化数。

    只动已有 onset；转化后占比不超过 long_ratio_cap；五档全
    保底（反哺轮 O，floor 见 LONG_FLOOR）。双押事件可转化
    一颗为绿条头（绿条头+tap 双押，官方占双押组 21-30%）；
    异手双绿重叠放行（重叠 <= 短条 50%、同时 <=2 条、头不同
    拍），但重叠段内不得有其他事件（双锁无手可打会 dropped）。
    阶段 6E：合成事件不转化（sustain_by_beat 按拍查会把同拍
    未选真实候选的持续证据借给补点，发明绿条头）；正拍/8 分
    位优先于 16 分位；短绿（<=0.5 拍）第一遍受配额封顶
    （官方短绿占绿条 H0/EX15.3/SP32.7%），仍缺量第二遍放行。
    """
    floor = LONG_FLOOR.get(difficulty, 0.0)
    if floor <= 0 or not events:
        return 0
    cap = SELECT_DIFF[difficulty].long_ratio_cap
    min_long = SELECT_DIFF[difficulty].min_long_beats
    n_long = sum(1 for e in events if e.kinds and "long" in e.kinds)
    need = math.ceil(floor * len(events)) - n_long
    if need <= 0:
        return 0
    max_long = int(cap * len(events))
    converted = 0
    # 优先转化 sustain 最长、正拍/8 分位、强度最高的真实 tap
    def _phase_tier(e):
        if abs(e.beat - round(e.beat)) < 1e-6:
            return 0
        return 1 if abs(e.beat * 2 - round(e.beat * 2)) < 1e-6 else 2
    cands = sorted((e for e in events
                    if "long" not in e.kinds and "tap" in e.kinds
                    and not getattr(e, "synthetic", False)
                    and sustain_by_beat.get(round(e.beat, 6), 0.0) >= min_long),
                   key=lambda e: (_phase_tier(e),
                                  -sustain_by_beat[round(e.beat, 6)],
                                  -e.strength))
    long_intervals = [(e.beat, e.ends[j][0]) for e in events
                      for j, k in enumerate(e.kinds)
                      if k == "long" and j < len(e.ends) and e.ends[j]]
    beats_sorted = sorted(e.beat for e in events)
    _SHORT_CAP = {"HARD": 0.04, "EXPERT": 0.16, "SPECIAL": 0.36}
    n_short = sum(1 for lo, hi in long_intervals if hi - lo <= 0.5 + 1e-9)
    short_cap = int(math.ceil(_SHORT_CAP.get(difficulty, 1.0)
                              * max(1, n_long + need)))
    for allow_short in (False, True):
     for e in cands:
        if converted >= need or n_long + converted >= max_long:
            break
        if "long" in e.kinds:
            continue
        sustain = sustain_by_beat[round(e.beat, 6)]
        # 尾向上吸附 8 分格（与 note_select snap_long_end 同口径）
        end_beat = math.ceil((e.beat + sustain) * 2 - 1e-9) / 2
        if not allow_short and end_beat - e.beat <= 0.5 + 1e-9 \
                and n_short >= short_cap:
            continue
        # 尾邻接事件（尾前 0.25 拍内到尾后）间隔 <0.25 拍逐格
        # 缩尾并复查（新尾可能落到更早事件），与 note_select
        # 3b 同规矩；绿条内部事件不算尾后
        nxt = None
        while True:
            nxt = next((b for b in beats_sorted
                        if b > e.beat + 1e-9
                        and b >= end_beat - 0.25 + 1e-9), None)
            if nxt is None or nxt - end_beat >= 0.25 - 1e-9:
                break
            if end_beat - 0.5 - e.beat < max(min_long, 1.0) - 1e-9:
                break
            end_beat -= 0.5
        if end_beat - e.beat < min_long - 1e-9:
            continue
        if nxt is not None and nxt - end_beat < 0.25 - 1e-9:
            continue
        # 异手重叠放行条件（见 docstring）
        overlaps = [(lo, hi) for lo, hi in long_intervals
                    if not (end_beat <= lo or e.beat >= hi)]
        if len(overlaps) >= 2:
            continue
        bad = False
        for lo, hi in overlaps:
            ov_lo, ov_hi = max(e.beat, lo), min(end_beat, hi)
            if abs(e.beat - lo) < 1e-9 or (ov_hi - ov_lo) > 0.5 * min(
                    end_beat - e.beat, hi - lo) + 1e-9:
                bad = True
                break
            # 双锁段内有其他事件 -> 无手可打，不转化
            if any(ov_lo < b < ov_hi for b in beats_sorted
                   if abs(b - e.beat) > 1e-9):
                bad = True
                break
        if bad:
            continue
        j = e.kinds.index("tap")
        kinds = list(e.kinds); kinds[j] = "long"
        ends = list(e.ends) + [None] * (e.n_notes - len(e.ends))
        ends[j] = (end_beat, None)
        e.kinds = tuple(kinds)
        e.ends = tuple(ends)
        long_intervals.append((e.beat, end_beat))
        converted += 1
        if end_beat - e.beat <= 0.5 + 1e-9:
            n_short += 1
    return converted


# ---------------------------------------------------------------- 峰值封顶

def _note_times(events, bpm, offset_ms):
    """判定音符时刻（秒）：双押每键、长按头尾各计 1。"""
    beat_s = 60.0 / bpm
    times = []
    for e in events:
        t = offset_ms / 1000.0 + e.beat * beat_s
        times.extend([t] * e.n_notes)
        # 长按尾逐颗查（双押第二颗是长按时 kinds[0] 不是 long）
        for kind, end in zip(e.kinds, e.ends):
            if kind == "long" and end:
                times.append(offset_ms / 1000.0 + end[0] * beat_s)
    return sorted(times)


def peak_nps(events, bpm, offset_ms=0.0, window_s=2.0) -> float:
    times = _note_times(events, bpm, offset_ms)
    if not times:
        return 0.0
    arr = np.array(times)
    counts = np.searchsorted(arr, arr + window_s) - np.arange(len(arr))
    return float(counts.max() / window_s)


def enforce_peak_cap(events, bpm, peak_cap, offset_ms=0.0):
    """2 秒窗峰值超上限时删最弱 tap（局部约束优先于平均）。返回删除数。"""
    removed = 0
    events = list(events)
    while peak_nps(events, bpm, offset_ms) > peak_cap + 1e-9:
        # 找最密窗口，删其中最弱的单 tap
        times = _note_times(events, bpm, offset_ms)
        arr = np.array(times)
        counts = np.searchsorted(arr, arr + 2.0) - np.arange(len(arr))
        start = arr[int(np.argmax(counts))]
        beat_s = 60.0 / bpm
        in_win = [e for e in events
                  if start <= offset_ms / 1000.0 + e.beat * beat_s < start + 2.0
                  and e.n_notes == 1 and e.kinds == ("tap",)]
        if not in_win:
            break  # 窗内无可删 tap，不硬删长按/双押，报告峰值即可
        victim = min(in_win, key=lambda e: e.strength)
        events.remove(victim)
        removed += 1
    return events, removed


# ------------------------------------------------- 阶段5 双押跨度/绿条轨迹

def _span_class(span: int) -> int:
    return 0 if span <= 2 else 1 if span == 3 else 2


def _lane_at(nodes, beat: float) -> float:
    """轨迹节点列在 beat 处的轨位（分段线性）。"""
    if beat <= nodes[0][0]:
        return float(nodes[0][1])
    for (b0, l0, _), (b1, l1, _) in zip(nodes, nodes[1:]):
        if beat <= b1:
            if b1 <= b0:
                return float(l1)
            return float(l0 + (l1 - l0) * (beat - b0) / (b1 - b0))
    return float(nodes[-1][1])


def _smooth(u: float) -> float:
    return u * u * (3.0 - 2.0 * u)


def _green_nodes(shape, head_beat, head_lane, end_beat, direction,
                 excursion, end_delta):
    """按形状生成轨迹节点 [(beat, lane, hidden)]，越界返回 None。"""
    dur = end_beat - head_beat
    if dur <= 0:
        return None
    extreme = head_lane + direction * excursion
    end_lane = head_lane + direction * end_delta
    if shape == "straight":
        return [(head_beat, float(head_lane), False),
                (end_beat, float(head_lane), False)]
    if shape == "relay":    # 同轨可见中继节点（仍是 Long 元素）
        mid = round((head_beat + dur / 2.0) * 4) / 4.0
        if not head_beat < mid < end_beat:
            return None
        return [(head_beat, float(head_lane), False),
                (mid, float(head_lane), False),
                (end_beat, float(head_lane), False)]
    if not (0 <= extreme <= 6 and 0 <= end_lane <= 6):
        return None
    if shape == "slide":
        return [(head_beat, float(head_lane), False),
                (end_beat, float(end_lane), False)]
    if shape == "step":     # 阶梯：中点先到半程轨位再到尾
        mid = round((head_beat + dur / 2.0) * 4) / 4.0
        if not head_beat < mid < end_beat:
            return None
        mid_lane = head_lane + direction * max(1, (excursion + 1) // 2)
        if not 0 <= mid_lane <= 6:
            return None
        return [(head_beat, float(head_lane), False),
                (mid, float(mid_lane), False),
                (end_beat, float(end_lane), False)]
    if shape == "fold":
        mid = round((head_beat + dur / 2.0) * 4) / 4.0
        if not head_beat < mid < end_beat:
            return None
        return [(head_beat, float(head_lane), False),
                (mid, float(extreme), False),
                (end_beat, float(end_lane), False)]
    if shape == "zigzag":   # 双折：极值 -> 返回 -> 极值尾
        m1 = round((head_beat + dur / 3.0) * 4) / 4.0
        m2 = round((head_beat + dur * 2.0 / 3.0) * 4) / 4.0
        if not head_beat < m1 < m2 < end_beat:
            return None
        back_lane = head_lane + direction * min(end_delta,
                                               max(0, excursion - 1))
        return [(head_beat, float(head_lane), False),
                (m1, float(extreme), False),
                (m2, float(back_lane), False),
                (end_beat, float(extreme), False)]
    if shape == "hidden_arc":
        step = 0.0625 if dur <= 2.0 else 0.125
        n = max(2, int(round(dur / step)))
        nodes = []
        for i in range(n + 1):
            u = i / n
            if end_delta >= excursion:      # 单调弧：头->尾平滑
                lane = head_lane + (end_lane - head_lane) * _smooth(u)
            elif u <= 0.5:                  # 弧出：头->极值
                lane = head_lane + (extreme - head_lane) * _smooth(u * 2)
            else:                           # 弧回：极值->尾
                lane = extreme + (end_lane - extreme) * _smooth(u * 2 - 1)
            nodes.append((head_beat + dur * u, round(float(lane), 4),
                          0 < i < n))
        return nodes
    return None


def reshape_doubles_and_greens(assigned, difficulty: str = "EXPERT", *,
                               plans=None, bpm: float = 160.0,
                               peak_cap_nps: float | None = None):
    """阶段 5 后处理：双押目标跨度落位 + 绿条跨轨轨迹。

    assigned: lane_assign.Assigned 列表（不改输入，返回深拷贝）。
    plans: 与 assigned 等长的计划列表，元素可为 note_select
        NoteEvent（取 double_span/trajectories）、dict
        {double_span, trajectories} 或 None；缺计划的双押/绿条
        按难度配额兜底（大跨优先小节头、slide 优先长持续）。
        plans=None 时全部兜底——主流水线 chart.py 接入只需
        assign_lanes 后调用本函数并透传 trajectories。
    peak_cap_nps: fold 可见中点新增判定须过的 2 秒窗峰值上限，
        None 时不查峰值（只计数报告）。
    返回 (assigned, report)。轨迹写 Assigned.trajectories
    （与 lanes 等长，long 处为 {shape, nodes}，其余 None），
    长按尾轨同步写 ends。冲突检查与降级规则见模块 docstring。
    """
    params = SELECT_DIFF[difficulty]
    lane_params = LANE_DIFF[difficulty]
    allowed = tuple(lane_params.lanes)
    strict = difficulty not in ("EXPERT", "SPECIAL")
    # 与 lane_assign 同口径：E/N 同轨 <=0.5 拍禁（官方纵连为 0）
    min_gap = 0.500001 if difficulty in ("EASY", "NORMAL") \
        else 0.5 if strict else 0.25
    out = copy.deepcopy(list(assigned))
    for a in out:
        if not hasattr(a, "trajectories") or a.trajectories is None:
            a.trajectories = tuple(None for _ in a.lanes)

    def plan_of(i):
        if not plans or i >= len(plans) or plans[i] is None:
            return {}
        p = plans[i]
        if isinstance(p, dict):
            return p
        return {"double_span": getattr(p, "double_span", None),
                "trajectories": getattr(p, "trajectories", None)}

    # ---- 占用表：按下（头/单键/双押每键）与长按尾
    presses = []   # dict(beat, lane, hand, kind, ev, idx)
    tails = []     # dict(beat, lane, ev, idx)
    for i, a in enumerate(out):
        if a.dropped:
            continue
        for j, lane in enumerate(a.lanes):
            kind = a.kinds[j] if j < len(a.kinds) else "tap"
            presses.append({"beat": a.beat, "lane": lane,
                            "hand": a.hands[j] if j < len(a.hands) else j,
                            "kind": kind, "ev": i, "idx": j})
            if kind == "long" and j < len(a.ends) and a.ends[j]:
                tails.append({"beat": a.ends[j][0],
                              "lane": lane if a.ends[j][1] is None
                              else a.ends[j][1], "ev": i, "idx": j})
    press_times_s = sorted(
        [p["beat"] * 60.0 / bpm for p in presses]
        + [t["beat"] * 60.0 / bpm for t in tails])

    def peak_ok_with(beat):
        if peak_cap_nps is None or not math.isfinite(peak_cap_nps):
            return True
        t = beat * 60.0 / bpm
        cap_notes = peak_cap_nps * 2.0
        starts = [t] + [x for x in press_times_s if t - 2.0 < x <= t]
        for s in starts:
            cnt = sum(1 for x in press_times_s if s <= x < s + 2.0)
            if cnt + 1 > cap_notes + 1e-9:
                return False
        return True

    def same_lane_run(beat, lane, direction):
        """同轨连打 run 长度（相邻间隔 <0.5 拍链），direction -1 向前。"""
        beats = sorted(p["beat"] for p in presses if p["lane"] == lane)
        run, cur = 0, beat
        seq = [b for b in beats if b < beat - 1e-9][::-1] \
            if direction < 0 else [b for b in beats if b > beat + 1e-9]
        for b in seq:
            if abs(cur - b) < 0.5 - 1e-9:
                run += 1
                cur = b
            else:
                break
        return run

    def press_lane_ok(beat, lane, own_ev, own_idx, exempt_own_ev=False):
        """新按下（双押改轨/fold 中点）与现有占用是否冲突。
        双押改轨时同事件另一颗也在改，整事件豁免（跨度另查）；
        fold 中点只豁免绿条本身，同刻伙伴按下仍须跨 >=2。
        同刻按下总数封顶 2（中点撞上双押即三押，旧版只查
        轨距会放行远轨三押）。"""
        same_beat = sum(1 for p in presses
                        if abs(p["beat"] - beat) < 1e-9
                        and not (p["ev"] == own_ev
                                 and (exempt_own_ev
                                      or p["idx"] == own_idx)))
        if same_beat + (2 if exempt_own_ev else 1) > 2:
            return False
        for p in presses:
            if p["ev"] == own_ev and (exempt_own_ev or p["idx"] == own_idx):
                continue
            gap = abs(p["beat"] - beat)
            if gap < 1e-9:
                # 同刻其他按下：双押相邻轨违规，须跨 >=2
                if abs(p["lane"] - lane) < 2:
                    return False
            elif p["lane"] == lane and gap < min_gap - 1e-9:
                return False
        if not strict:
            # EX/SP 同轨 <0.5 连打 run<=3（本颗计入）
            for direction in (-1, 1):
                near = [p["beat"] for p in presses
                        if p["lane"] == lane
                        and 0 < direction * (p["beat"] - beat) < 0.5 - 1e-9]
                if near and same_lane_run(beat, lane, direction) >= 3:
                    return False
        for t in tails:
            if t["ev"] == own_ev and t["idx"] == own_idx:
                continue
            if abs(t["beat"] - beat) < 1e-9:
                if abs(t["lane"] - lane) <= 1:
                    return False
            elif t["lane"] == lane and abs(t["beat"] - beat) < 0.5 - 1e-9:
                return False
        return True

    # ---- 绿条计划兜底（无计划长按按配额分形状）
    green_refs = [(i, j) for i, a in enumerate(out) if not a.dropped
                  for j in range(len(a.lanes))
                  if j < len(a.kinds) and a.kinds[j] == "long"
                  and j < len(a.ends) and a.ends[j]]
    green_plan = {}
    unplanned = []
    for i, j in green_refs:
        trajs = plan_of(i).get("trajectories") or ()
        plan = trajs[j] if j < len(trajs) else None
        if plan:
            green_plan[(i, j)] = dict(plan)
        else:
            unplanned.append((i, j))
    if unplanned:
        def dur_of(ref):
            i, j = ref
            return out[i].ends[j][0] - out[i].beat
        ordered = sorted(unplanned, key=lambda r: -dur_of(r))
        n_slide = _quota_counts(len(ordered),
                                (params.green_slide_frac,
                                 1.0 - params.green_slide_frac))[0]
        slides = ordered[:n_slide]
        n_hidden, n_fold, n_plain = _quota_counts(
            len(slides), (params.green_hidden_frac,
                          (1.0 - params.green_hidden_frac)
                          * params.green_fold_frac,
                          (1.0 - params.green_hidden_frac)
                          * (1.0 - params.green_fold_frac)))
        shapes = (["hidden_arc"] * n_hidden + ["fold"] * n_fold
                  + ["slide"] * n_plain)
        # 形态变体与 note_select 计划同规矩（阶段 6E）
        n_step = n_zig = 0
        for k, ref in enumerate(slides):
            if shapes[k] == "slide" and dur_of(ref) >= 1.5:
                n_step += 1
                if n_step % 2 == 1:
                    shapes[k] = "step"
            elif shapes[k] == "fold" and dur_of(ref) >= 3.0 \
                    and difficulty in ("EXPERT", "SPECIAL"):
                n_zig += 1
                if n_zig % 2 == 1:
                    shapes[k] = "zigzag"
        max_exc = 1 if difficulty == "EASY" else 2
        n_exc1 = _quota_counts(len(slides),
                               (params.green_excursion1_frac,
                                1.0 - params.green_excursion1_frac))[0]
        n_exc3 = _quota_counts(len(slides),
                               (params.green_excursion3_frac,
                                1.0 - params.green_excursion3_frac))[0]
        for k, (i, j) in enumerate(slides):
            shape = shapes[k]
            head_lane = out[i].lanes[j]
            excursion = 3 if k < n_exc3 else \
                1 if k >= len(slides) - n_exc1 else max_exc
            green_plan[(i, j)] = {
                "shape": shape,
                "excursion": excursion,
                "end_delta": excursion if shape in
                ("slide", "step", "zigzag")
                else (min(k % 2, excursion) if shape == "fold"
                      else min((0, 1, 2, 1)[k % 4], excursion)),
                "direction": 1 if head_lane <= 3 else -1}
        n_relay = 0
        for ref in ordered[n_slide:]:
            shape = "straight"
            if difficulty in ("HARD", "EXPERT", "SPECIAL") \
                    and dur_of(ref) >= 2.0:
                n_relay += 1
                if n_relay % 3 == 1:
                    shape = "relay"
            green_plan[ref] = {"shape": shape, "excursion": 0,
                               "end_delta": 0, "direction": 0}

    # 原直条撞轨数（reshape 前口径，区分引入与原谱已有）
    collisions_before = 0
    for i, j in green_refs:
        a = out[i]
        for p in presses:
            if p["ev"] == i and p["idx"] == j:
                continue
            if a.beat < p["beat"] < a.ends[j][0] and \
                    abs(p["lane"] - a.lanes[j]) < 1.0 - 1e-9:
                collisions_before += 1

    # ---- 绿条落位（长持续优先，冲突降级）
    chosen_traj = {}       # (ev, idx) -> (shape, nodes)
    green_fallback = 0
    added_mids = 0
    min_node_gap = None

    def green_candidate_ok(i, j, shape, nodes):
        head_beat, head_lane = nodes[0][0], nodes[0][1]
        end_beat, end_lane = nodes[-1][0], nodes[-1][1]
        if int(end_lane) not in allowed:
            return False
        dur = end_beat - head_beat
        # 尾段横向速度（slider_report 口径）与中段速度
        if max(0.0, abs(end_lane - head_lane) - 1) / dur \
                > lane_params.tail_slide_speed + 1e-9:
            return False
        for (b0, l0, h0), (b1, l1, h1) in zip(nodes, nodes[1:]):
            dt = b1 - b0
            if dt <= 0:
                return False
            if h0 or h1:    # hidden 段按原始斜率（官方弧线斜率）
                if abs(l1 - l0) / dt > lane_params.max_slide_speed + 1e-9:
                    return False
            else:
                if dt < lane_params.min_node_gap_beats - 1e-9:
                    return False
                if max(0.0, abs(l1 - l0) - 1) / dt \
                        > lane_params.max_slide_speed + 1e-9:
                    return False
        visible_beats = {round(b, 6) for b, _, h in nodes if not h}
        for p in presses:
            if p["ev"] == i and p["idx"] == j:
                continue
            b, lane = p["beat"], p["lane"]
            if head_beat < b < end_beat:
                # 另一手不撞轨：距轨迹 >=1 轨（可见节点同刻须 >=2）
                need = 2.0 if round(b, 6) in visible_beats else 1.0
                if abs(lane - _lane_at(nodes, b)) < need - 1e-9:
                    return False
            elif abs(b - end_beat) < 1e-9:
                if abs(lane - end_lane) <= 1:
                    return False
            elif lane == end_lane and abs(b - end_beat) < 0.5 - 1e-9:
                return False
        for t in tails:
            if t["ev"] == i and t["idx"] == j:
                continue
            if head_beat < t["beat"] < end_beat:
                if abs(t["lane"] - _lane_at(nodes, t["beat"])) < 1.0 - 1e-9:
                    return False
        for (oi, oj), (_shape, onodes) in chosen_traj.items():
            if (oi, oj) == (i, j):
                continue    # 晋升时自身旧轨迹不算冲突
            lo = max(head_beat, onodes[0][0])
            hi = min(end_beat, onodes[-1][0])
            if lo >= hi:
                continue
            samples = {lo, hi}
            samples.update(b for b, _, _ in nodes if lo <= b <= hi)
            samples.update(b for b, _, _ in onodes if lo <= b <= hi)
            # 节点间中点也查：两条折线可在节点间交叉（zigzag）
            ordered_samples = sorted(samples)
            samples.update((x + y) / 2.0 for x, y in
                           zip(ordered_samples, ordered_samples[1:]))
            for b in samples:
                if abs(_lane_at(nodes, b) - _lane_at(onodes, b)) < 1.0 - 1e-9:
                    return False
        # fold 可见中点是新增判定：纵连/尾邻接/峰值
        for b, lane, hidden in nodes[1:-1]:
            if hidden:
                continue
            if not press_lane_ok(b, int(lane), i, j):
                return False
            if not peak_ok_with(b):
                return False
        return True

    def green_candidates(i, j, plan):
        a = out[i]
        head_beat, head_lane = a.beat, a.lanes[j]
        end_beat = a.ends[j][0]
        shape = plan.get("shape", "straight")
        exc = int(plan.get("excursion", 0))
        end_d = int(plan.get("end_delta", 0))
        direction = int(plan.get("direction", 0)) or \
            (1 if head_lane <= 3 else -1)
        tries = []
        def add(s, d, e, ed):
            key = (s, d, e, ed)
            if key not in tries:
                tries.append(key)
        if shape == "relay":
            add("relay", 0, 0, 0)
        if shape not in ("straight", "relay") and exc > 0:
            add(shape, direction, exc, end_d)
            add(shape, -direction, exc, end_d)
            if shape == "hidden_arc":
                # 单调弧扫过的轨位带比返回弧窄，撞轨时先试它，
                # 再缩范围保 hidden 形态，最后才退可见 slide
                add(shape, direction, exc, exc)
                add(shape, -direction, exc, exc)
                if exc > 1:
                    add(shape, direction, exc - 1,
                        min(end_d, exc - 1))
                    add(shape, -direction, exc - 1,
                        min(end_d, exc - 1))
            alt = "slide" if shape in ("fold", "hidden_arc", "step") \
                else "fold"
            add(alt, direction, exc, exc if alt == "slide" else end_d % 2)
            add(alt, -direction, exc, exc if alt == "slide" else end_d % 2)
            if exc > 1:
                add(shape, direction, exc - 1, min(end_d, exc - 1))
                add(shape, -direction, exc - 1, min(end_d, exc - 1))
                add("slide", direction, exc - 1, exc - 1)
                add("slide", -direction, exc - 1, exc - 1)
        add("straight", 0, 0, 0)
        for s, d, e, ed in tries:
            nodes = _green_nodes(s, head_beat, head_lane, end_beat,
                                 d, e, ed)
            if nodes is not None:
                yield s, nodes

    green_order = sorted(
        green_refs,
        key=lambda r: (green_plan[r]["shape"] == "straight",
                       -(out[r[0]].ends[r[1]][0] - out[r[0]].beat)))
    for i, j in green_order:
        plan = green_plan[(i, j)]
        picked = None
        for shape, nodes in green_candidates(i, j, plan):
            if green_candidate_ok(i, j, shape, nodes):
                picked = (shape, nodes)
                break
        if picked is None:      # 直条也冲突（原谱已有问题）：保直条
            a = out[i]
            picked = ("straight",
                      _green_nodes("straight", a.beat, a.lanes[j],
                                   a.ends[j][0], 0, 0, 0))
        shape, nodes = picked
        if shape != plan.get("shape"):
            green_fallback += 1
        chosen_traj[(i, j)] = picked
        a = out[i]
        trajs = list(a.trajectories) + [None] * (len(a.lanes)
                                                 - len(a.trajectories))
        trajs[j] = {"shape": shape, "nodes": nodes}
        a.trajectories = tuple(trajs)
        ends = list(a.ends)
        ends[j] = (nodes[-1][0], int(nodes[-1][1]))
        a.ends = tuple(ends)
        for t in tails:
            if t["ev"] == i and t["idx"] == j:
                t["lane"] = int(nodes[-1][1])
        for b, lane, hidden in nodes[1:-1]:
            if not hidden:
                added_mids += 1
                presses.append({"beat": b, "lane": int(lane),
                                "hand": a.hands[j], "kind": "long_mid",
                                "ev": i, "idx": j})
                press_times_s.append(b * 60.0 / bpm)
        vis = [b for b, _, h in nodes if not h]
        for b0, b1 in zip(vis, vis[1:]):
            gap = b1 - b0
            min_node_gap = gap if min_node_gap is None \
                else min(min_node_gap, gap)

    # ---- Slide 晋升补偿（阶段 6E）：计划配额在落位时被冲突
    # 降级/保底转化直条稀释（阶段 5 实测 Slide 占绿条
    # H33.0/EX39.4/SP62.5% vs 配额 33.8/42.4/65.4%），落位后
    # 实测非直条数低于配额目标时，把最长的直条/relay 逐条
    # 晋升为跨轨形态（同一套撞轨/纵连/峰值检查），补到目标
    # 或候选耗尽。幅度>=2 目标同步守：缺幅度先试 excursion2。
    green_promoted = 0
    if green_refs and params.green_slide_frac > 0:
        def _is_slide_shape(s):
            return s not in ("straight", "relay")
        target_slides = int(round(params.green_slide_frac
                                  * len(green_refs)))
        target_amp2 = int(round(target_slides
                                * (1.0 - params.green_excursion1_frac)))
        n_slides = sum(1 for s, _n in chosen_traj.values()
                       if _is_slide_shape(s))
        straight_refs = sorted(
            (r for r in green_refs
             if not _is_slide_shape(chosen_traj[r][0])),
            key=lambda r: -(out[r[0]].ends[r[1]][0] - out[r[0]].beat))
        for i, j in straight_refs:
            if n_slides >= target_slides:
                break
            a = out[i]
            dur = a.ends[j][0] - a.beat
            amp2_now = sum(
                1 for _s, nodes in chosen_traj.values()
                if max(l for _, l, _ in nodes)
                - min(l for _, l, _ in nodes) >= 2 - 1e-9)
            exc = 2 if amp2_now < target_amp2 else 1
            if dur >= 2.5 and amp2_now < target_amp2 \
                    and green_promoted % 4 == 3:
                shape_try = "zigzag"
            elif difficulty == "SPECIAL":
                shape_try = "hidden_arc"
            elif dur >= 1.5 and green_promoted % 2 == 0:
                shape_try = "step"
            elif green_promoted % 3 == 2:
                shape_try = "fold"
            else:
                shape_try = "slide"
            plan_try = {
                "shape": shape_try, "excursion": exc,
                "end_delta": exc if shape_try in
                ("slide", "step", "zigzag", "hidden_arc") else 0,
                "direction": 1 if a.lanes[j] <= 3 else -1}
            picked = None
            for shape, nodes in green_candidates(i, j, plan_try):
                if not _is_slide_shape(shape):
                    continue
                if green_candidate_ok(i, j, shape, nodes):
                    picked = (shape, nodes)
                    break
            if picked is None:
                continue
            # 撤掉旧 relay 可见中点占用（晋升形态中点另行登记）
            old_shape, old_nodes = chosen_traj[(i, j)]
            for b, _lane, hidden in old_nodes[1:-1]:
                if hidden:
                    continue
                presses[:] = [p for p in presses
                              if not (p["ev"] == i and p["idx"] == j
                                      and p["kind"] == "long_mid"
                                      and abs(p["beat"] - b) < 1e-9)]
                t_mid = b * 60.0 / bpm
                if t_mid in press_times_s:
                    press_times_s.remove(t_mid)
                added_mids -= 1
            shape, nodes = picked
            chosen_traj[(i, j)] = picked
            trajs = list(a.trajectories)
            trajs[j] = {"shape": shape, "nodes": nodes}
            a.trajectories = tuple(trajs)
            ends = list(a.ends)
            ends[j] = (nodes[-1][0], int(nodes[-1][1]))
            a.ends = tuple(ends)
            for t in tails:
                if t["ev"] == i and t["idx"] == j:
                    t["lane"] = int(nodes[-1][1])
            for b, lane, hidden in nodes[1:-1]:
                if not hidden:
                    added_mids += 1
                    presses.append({"beat": b, "lane": int(lane),
                                    "hand": a.hands[j],
                                    "kind": "long_mid",
                                    "ev": i, "idx": j})
                    press_times_s.append(b * 60.0 / bpm)
            vis = [b for b, _, h in nodes if not h]
            for b0, b1 in zip(vis, vis[1:]):
                gap = b1 - b0
                min_node_gap = gap if min_node_gap is None \
                    else min(min_node_gap, gap)
            n_slides += 1
            green_promoted += 1

    # ---- 双押目标跨度（计划优先，缺计划按配额兜底）
    double_refs = [i for i, a in enumerate(out)
                   if not a.dropped and len(a.lanes) == 2]
    span_before = [out[i].lanes[1] - out[i].lanes[0] for i in double_refs]
    target_span = {}
    unplanned_d = []
    for i in double_refs:
        span = plan_of(i).get("double_span")
        if span:
            target_span[i] = int(span)
        else:
            unplanned_d.append(i)
    if unplanned_d:
        def d_priority(k_i):
            k, i = k_i
            a = out[i]
            bar = 1.0 if abs(a.beat % 4) < 1e-6 else 0.0
            half = 0.5 if abs(a.beat % 2) < 1e-6 else 0.0
            spread = (k * 0.6180339887) % 1.0   # 确定性打散同优先级
            return (bar + half, spread)
        ordered = [i for _, i in sorted(enumerate(unplanned_d),
                                        key=d_priority, reverse=True)]
        n_near, n_mid, n_big = _quota_counts(len(ordered),
                                             params.double_span_mix)
        n4, n5, n6 = _quota_counts(n_big, params.double_big_mix)
        spans = [6] * n6 + [5] * n5 + [4] * n4 + [3] * n_mid + [2] * n_near
        for i, span in zip(ordered, spans):
            target_span[i] = span

    def hand_travel_ok(beat, lane, hand, own_ev):
        """同手前后按下旅行：距离随间隔放宽（硬上限+软代价）。"""
        cost = 0.0
        for p in presses:
            if p["ev"] == own_ev or p["hand"] != hand:
                continue
            dt = abs(p["beat"] - beat)
            if dt < 1e-9 or dt > 2.0:
                continue
            dist = abs(p["lane"] - lane)
            if dist > max(2, math.ceil(8 * dt)):
                return None
            cost += max(0.0, dist - 2) ** 2 / max(dt, 0.25)
        return cost

    double_unmet = 0
    double_skipped_long = 0
    # 轨道分布目标（官方 130 张中位数）：双押量校准到官方组占比
    # 后，双押改轨若只按移动量取最小并以左轨升序破同分，会系统
    # 性把左手推到 lane0（实测 EX lane0 23.8%）。候选代价加入
    # 当前分布与目标的偏差（顺序贪心均衡）+ 同轨近邻软惩罚 +
    # 同手旅行代价，分布/纵连/交替一起守。
    _LANE_TARGET = {
        "EASY": (0.0, 0.238, 0.239, 0.010, 0.248, 0.259, 0.0),
        "NORMAL": (0.140, 0.178, 0.171, 0.008, 0.165, 0.180, 0.154),
        "HARD": (0.146, 0.173, 0.164, 0.014, 0.172, 0.183, 0.151),
        "EXPERT": (0.147, 0.168, 0.157, 0.048, 0.162, 0.169, 0.144),
        "SPECIAL": (0.138, 0.161, 0.165, 0.043, 0.166, 0.164, 0.139),
    }[difficulty]
    lane_counts = [0] * 7
    for p_ in presses:
        if 0 <= p_["lane"] <= 6:
            lane_counts[int(p_["lane"])] += 1
    n_press = max(1, sum(lane_counts))

    def lane_deficit_cost(lanes, orig):
        cost = 0.0
        for lane in lanes:
            share = lane_counts[lane] / n_press
            cost += 25.0 * (share - _LANE_TARGET[lane])
        return cost

    # 同轨按下拍索引（双押改轨时 lane 会变，索引只作软代价近似，
    # 硬约束仍走 press_lane_ok 全表查）
    import bisect as _bisect
    _lane_beats = {lane: sorted(p_["beat"] for p_ in presses
                                if p_["lane"] == lane)
                   for lane in range(7)}

    def jack_soft_cost(beat, lane, own_ev):
        beats = _lane_beats.get(lane, [])
        i = _bisect.bisect_left(beats, beat - 1.0)
        cost = 0.0
        while i < len(beats) and beats[i] <= beat + 1.0:
            gap = abs(beats[i] - beat)
            if gap > 1e-9:      # 同刻是双押伙伴/自身，不计
                cost += 2.0 if gap < 0.5 - 1e-9 else 0.6
            i += 1
        return cost

    # 大跨优先落位（先占宽轨对，近跨后填）
    for i in sorted(double_refs, key=lambda i: -target_span[i]):
        a = out[i]
        kinds = [a.kinds[j] if j < len(a.kinds) else "tap"
                 for j in range(2)]
        if "long" in kinds:
            # 绿条头轨已定轨迹，双押含绿条不改轨（官方此类双押
            # 跨度由绿条头+另一手决定，留待 lane_assign 层）
            double_skipped_long += 1
            continue
        target = target_span[i]
        orig = a.lanes
        candidates = []
        for left in allowed:
            for right in allowed:
                span = right - left
                if span < 2:
                    continue
                # 方向滑键半区约束（与 lane_assign 同口径）
                ok = True
                for j, lane in enumerate((left, right)):
                    if kinds[j] == "slide":
                        direction = a.directions[j] \
                            if j < len(a.directions) else None
                        if direction == "left" and lane > 2:
                            ok = False
                        if direction == "right" and lane < 4:
                            ok = False
                if not ok:
                    continue
                class_pen = abs(_span_class(span) - _span_class(target)) * 10
                move = abs(left - orig[0]) + abs(right - orig[1])
                candidates.append((class_pen + abs(span - target) * 3
                                   + move
                                   + lane_deficit_cost((left, right), orig),
                                   left, right))
        candidates.sort()
        picked = None
        for base_cost, left, right in candidates:
            lanes = (left, right)
            travel = 0.0
            ok = True
            for j, lane in enumerate(lanes):
                if not press_lane_ok(a.beat, lane, i, j, exempt_own_ev=True):
                    ok = False
                    break
                # 轨迹期间不撞轨（绿条占用中另一手）
                for (oi, oj), (_s, nodes) in chosen_traj.items():
                    if nodes[0][0] < a.beat < nodes[-1][0] and \
                            abs(lane - _lane_at(nodes, a.beat)) < 1.0 - 1e-9:
                        ok = False
                        break
                if not ok:
                    break
                tc = hand_travel_ok(a.beat, lane, a.hands[j], i)
                if tc is None:
                    ok = False
                    break
                travel += tc
            if ok:
                total = base_cost + 0.3 * travel + sum(
                    jack_soft_cost(a.beat, lane, i) for lane in lanes)
                if picked is None or total < picked[1]:
                    picked = (lanes, total)
        if picked is None:
            double_unmet += 1
            continue
        lanes = picked[0]
        if lanes != orig:
            a.lanes = lanes
            for lane in orig:
                lane_counts[lane] -= 1
            for lane in lanes:
                lane_counts[lane] += 1
            for p in presses:
                if p["ev"] == i and p["idx"] in (0, 1):
                    p["lane"] = lanes[p["idx"]]

    span_after = [out[i].lanes[1] - out[i].lanes[0] for i in double_refs]

    def span_dist(spans):
        n = max(1, len(spans))
        return {"n": len(spans),
                "near_le2": sum(1 for s in spans if s <= 2) / n,
                "mid_3": sum(1 for s in spans if s == 3) / n,
                "big_ge4": sum(1 for s in spans if s >= 4) / n,
                "mean": float(np.mean(spans)) if spans else 0.0}

    shapes_count = {}
    for shape, _nodes in chosen_traj.values():
        shapes_count[shape] = shapes_count.get(shape, 0) + 1
    # 最终撞轨自检（轨迹期间其他按下距轨迹 <1 轨）
    collisions = 0
    for (i, j), (_s, nodes) in chosen_traj.items():
        for p in presses:
            if p["ev"] == i and p["idx"] == j:
                continue
            if nodes[0][0] < p["beat"] < nodes[-1][0] and \
                    abs(p["lane"] - _lane_at(nodes, p["beat"])) < 1.0 - 1e-9:
                collisions += 1
    report = {
        "doubles": span_dist(span_after),
        "doubles_before": span_dist(span_before),
        "double_target_met": sum(
            1 for i, s in zip(double_refs, span_after)
            if s == target_span[i]),
        "double_big_on_bar": sum(
            1 for i, s in zip(double_refs, span_after)
            if s >= 4 and abs(out[i].beat % 4) < 1e-6),
        "double_unmet": double_unmet,
        "double_skipped_long": double_skipped_long,
        "greens": len(chosen_traj),
        "green_shapes": shapes_count,
        "green_range_ge2": sum(
            1 for _s, nodes in chosen_traj.values()
            if max(l for _, l, _ in nodes)
            - min(l for _, l, _ in nodes) >= 2 - 1e-9),
        "green_head_tail_ge2": sum(
            1 for _s, nodes in chosen_traj.values()
            if abs(nodes[-1][1] - nodes[0][1]) >= 2 - 1e-9),
        "green_fallback": green_fallback,
        "green_promoted": green_promoted,
        "green_slide_frac": (
            sum(1 for s, _n in chosen_traj.values()
                if s not in ("straight", "relay"))
            / max(1, len(chosen_traj))),
        "green_visible_nodes_mean": (
            float(np.mean([sum(1 for _b, _l, h in nodes if not h)
                           for _s, nodes in chosen_traj.values()]))
            if chosen_traj else 0.0),
        "added_visible_mids": added_mids,
        "min_visible_node_gap": min_node_gap,
        "trajectory_collisions": collisions,
        "trajectory_collisions_before": collisions_before,
    }
    return out, report


# ---------------------------------------------------------------- 重复镜像

def mirror_assigned(assigned, beat_offset: float):
    """把一段已分配事件镜像平移到 beat_offset 处（接口）。

    lane -> 6-lane，方向滑键 left<->right 同步翻，长按尾轨同步镜像，
    左右手同步翻（HAND_L=0 <-> HAND_R=1）。双押镜像后轨道升序
    顺序翻转，kinds/directions/ends/end_flicks/hands 必须跟着
    每颗音符一起重排，不能只 sort lanes——否则粉键/长按会落到
    对面那颗的轨道上。
    """
    out = []
    for a in assigned:
        b = copy.deepcopy(a)
        b.beat = a.beat + beat_offset
        b.time_ms = a.time_ms  # 调用方按 beat 重算，见 _to_internal_chart
        n = len(a.lanes)

        def pick(seq, i, default=None):
            return seq[i] if i < len(seq) else default

        notes = []
        for i in range(n):
            end = pick(a.ends, i)
            notes.append({
                "lane": 6 - a.lanes[i],
                "hand": {0: 1, 1: 0}.get(pick(a.hands, i), pick(a.hands, i)),
                "kind": pick(a.kinds, i, "tap"),
                "direction": {"left": "right", "right": "left"}.get(
                    pick(a.directions, i), pick(a.directions, i)),
                "end": (end[0] + beat_offset,
                        6 - end[1] if end[1] is not None else None)
                       if end else None,
                "end_flick": bool(pick(a.end_flicks, i, False)),
                # 阶段5 轨迹同步镜像：节点拍平移、轨位 6-lane
                "trajectory": (
                    {"shape": pick(a.trajectories, i)["shape"],
                     "nodes": [(nb + beat_offset, 6.0 - nl, nh)
                               for nb, nl, nh
                               in pick(a.trajectories, i)["nodes"]]}
                    if getattr(a, "trajectories", None)
                    and pick(a.trajectories, i) else None),
            })
        notes.sort(key=lambda x: x["lane"])
        b.lanes = tuple(x["lane"] for x in notes)
        b.hands = tuple(x["hand"] for x in notes)
        b.kinds = tuple(x["kind"] for x in notes)
        b.directions = tuple(x["direction"] for x in notes)
        b.ends = tuple(x["end"] for x in notes)
        b.end_flicks = tuple(x["end_flick"] for x in notes)
        b.trajectories = tuple(x["trajectory"] for x in notes)
        out.append(b)
    return out


def apply_repeat_mirror(assigned, sections, bpm, offset_ms=0.0):
    """重复段落后续出现用首次 pattern 镜像替换。返回 (assigned, 替换段数)。

    置信度由调用方把关：只对 repeat_group_id 相同的段落启用。
    镜像后与段外事件同拍冲突的镜像事件丢弃（冲突检查）。
    注意冲突检查只查同拍：镜像长按尾越出段界、与段外长按同轨
    重叠未查，正式版启用镜像前要补（见审查记录）。
    """
    sections = _coerce_sections(sections)
    if not sections:
        return assigned, 0
    beat_s = 60.0 / bpm
    groups: dict[int, list[Section]] = {}
    for s in sections:
        if s.repeat_group_id is not None:
            groups.setdefault(s.repeat_group_id, []).append(s)
    replaced = 0
    result = list(assigned)
    for secs in groups.values():
        if len(secs) < 2:
            continue
        secs = sorted(secs, key=lambda s: s.start_s)
        first = secs[0]
        f_lo = (first.start_s - offset_ms / 1000.0) / beat_s
        f_hi = (first.end_s - offset_ms / 1000.0) / beat_s
        pattern = [a for a in result if f_lo <= a.beat < f_hi]
        if not pattern:
            continue
        for sec in secs[1:]:
            lo = (sec.start_s - offset_ms / 1000.0) / beat_s
            hi = (sec.end_s - offset_ms / 1000.0) / beat_s
            offset_beats = lo - f_lo
            mirrored = [m for m in mirror_assigned(pattern, offset_beats)
                        if lo <= m.beat < hi]
            outside_beats = {round(a.beat, 6) for a in result
                             if not (lo <= a.beat < hi)}
            mirrored = [m for m in mirrored
                        if round(m.beat, 6) not in outside_beats]
            result = [a for a in result if not (lo <= a.beat < hi)] + mirrored
            replaced += 1
    result.sort(key=lambda a: a.beat)
    return result, replaced


# ---------------------------------------------------------------- 主流程

def generate_one(cands: list[GenCandidate], bpm: float, duration_s: float,
                 difficulty: str, sections: list[Section] | None = None,
                 offset_ms: float = 0.0, use_mirror: bool = False) -> dict:
    sections = _coerce_sections(sections)
    budget = density_budget(difficulty, bpm, duration_s, sections)
    beat_s = 60.0 / bpm
    # 段落倍率注入候选（归一封峰后）
    work = copy.deepcopy(cands)
    if sections:
        for c in work:
            idx = _section_of(sections, offset_ms / 1000.0 + c.beat * beat_s)
            if idx is not None:
                c.vocal = sections[idx].vocal
    select_cands = apply_voice_arbitration(work, difficulty, bpm)
    if sections:
        for gc, sc in zip(work, select_cands):
            idx = _section_of(sections, offset_ms / 1000.0 + gc.beat * beat_s)
            sc.section_mult = budget["section_mults"][idx] if idx is not None else 1.0
    events = select_notes(select_cands, bpm, duration_s, difficulty,
                          offset_ms=offset_ms,
                          peak_cap_nps=budget["peak_cap_nps"])
    sustain_by_beat: dict = {}
    for c in cands:  # 同拍多层候选取最大 sustain
        k = round(c.beat, 6)
        sustain_by_beat[k] = max(sustain_by_beat.get(k, 0.0), c.sustain_beats)
    long_converted = ensure_long_floor(events, sustain_by_beat, difficulty)
    events, peak_removed = enforce_peak_cap(events, bpm,
                                            budget["peak_cap_nps"], offset_ms)
    lane_events = [LaneEvent(time_ms=e.time_ms, beat=e.beat,
                             n_notes=e.n_notes, pitches=e.pitches,
                             strength=e.strength, kinds=e.kinds,
                             ends=e.ends, directions=e.directions,
                             end_flicks=e.end_flicks,
                             double_span=e.double_span,
                             trajectories=e.trajectories) for e in events]
    assigned, cost = assign_lanes(lane_events, difficulty=difficulty)
    # 阶段 5：双押跨度 + 绿条跨轨落位（计划与 events 等长对齐；
    # 镜像在其后，轨迹随 mirror_assigned 同步翻转）
    assigned, reshape_report = reshape_doubles_and_greens(
        assigned, difficulty, plans=events, bpm=bpm,
        peak_cap_nps=budget["peak_cap_nps"])
    mirrored_sections = 0
    if use_mirror and sections:
        assigned, mirrored_sections = apply_repeat_mirror(
            assigned, sections, bpm, offset_ms)
    chart = _to_internal_chart(assigned, bpm, difficulty, offset_ms)
    bestdori, warnings = _export_bestdori(chart)
    stats = chart_stats(events, duration_s)
    # stats 是轨道分配前的取舍层口径；demoted/dropped 后实际谱面
    # 音符数以 chart 为准，两者都报，免得拿取舍层 NPS 当成品 NPS
    # 长按按可见节点计数（fold 可见中点计 1，hidden 不计，
    # 与官方音符数口径一致）
    chart_notes = sum(
        sum(1 for c in n["connections"] if not c.get("hidden"))
        if n["type"] == "long" and n.get("connections")
        else 1 + (1 if n["type"] == "long" else 0)
        for n in chart["notes"])
    report = {
        "difficulty": difficulty,
        "budget": {k: v for k, v in budget.items() if k != "section_mults"},
        "section_mults": budget["section_mults"],
        "stats": stats,
        "chart_notes": chart_notes,
        "chart_nps": chart_notes / duration_s if duration_s else 0.0,
        # 峰值含 reshape 新增的 fold 可见中点（events 口径不含）
        "peak_nps_2s": _assigned_peak_nps(assigned, bpm, offset_ms),
        "long_converted": long_converted,
        "peak_removed": peak_removed,
        "mirrored_sections": mirrored_sections,
        "demoted": sum(1 for a in assigned if a.demoted),
        "dropped": sum(1 for a in assigned if a.dropped),
        "export_warnings": warnings,
        "assign_cost": cost,
        # 滑条判定第四节验收四项（节点间隔/横向速度/尾后间隔/节点数）；
        # slider_report 只看头尾，fold 可见中点的节点数/间隔用
        # reshape 报告补齐
        "slider": _slider_with_reshape(assigned, difficulty,
                                       reshape_report),
        "reshape": reshape_report,
    }
    return {"chart": chart, "bestdori": bestdori, "report": report,
            "assigned": assigned, "events": events}


def _assigned_peak_nps(assigned, bpm, offset_ms=0.0, window_s=2.0):
    """成品峰值：按下 + 长按尾 + fold 可见中点（hidden 不计）。"""
    beat_s = 60.0 / bpm
    times = []
    for a in assigned:
        if a.dropped:
            continue
        times.extend([offset_ms / 1000.0 + a.beat * beat_s] * len(a.lanes))
        for i, kind in enumerate(a.kinds):
            if kind != "long":
                continue
            traj = None
            if getattr(a, "trajectories", None) and i < len(a.trajectories):
                traj = a.trajectories[i]
            if traj:
                times.extend(offset_ms / 1000.0 + b * beat_s
                             for b, _l, hidden in traj["nodes"][1:]
                             if not hidden)
            elif i < len(a.ends) and a.ends[i]:
                times.append(offset_ms / 1000.0 + a.ends[i][0] * beat_s)
    if not times:
        return 0.0
    arr = np.array(sorted(times))
    counts = np.searchsorted(arr, arr + window_s) - np.arange(len(arr))
    return float(counts.max() / window_s)


# 公开别名：chart.py 主流水线与 generate_one 同口径报峰值/滑条
assigned_peak_nps = _assigned_peak_nps


def _slider_with_reshape(assigned, difficulty, reshape_report):
    """slider_report + reshape 可见中点补齐（节点数/最小间隔）。"""
    slider = slider_report(assigned, difficulty)
    if reshape_report.get("added_visible_mids"):
        slider = dict(slider)
        # 实际轨迹可见节点数（zigzag 4 节点，旧版写死 3）
        actual = 0
        for a in assigned:
            for traj in getattr(a, "trajectories", None) or ():
                if traj:
                    actual = max(actual, sum(
                        1 for _b, _l, h in traj["nodes"] if not h))
        slider["max_visible_nodes"] = max(
            slider.get("max_visible_nodes") or 0, actual, 3)
        gap = reshape_report.get("min_visible_node_gap")
        if gap is not None and (slider.get("min_node_gap_beats") is None
                                or gap < slider["min_node_gap_beats"]):
            slider["min_node_gap_beats"] = gap
    return slider


def _to_internal_chart(assigned, bpm, difficulty, offset_ms):
    beat_ms = 60000.0 / bpm
    notes = []
    for a in assigned:
        if a.dropped or not a.lanes:
            continue
        for i, lane in enumerate(a.lanes):
            kind = a.kinds[i] if i < len(a.kinds) else "tap"
            note = {"time_ms": offset_ms + a.beat * beat_ms, "lane": lane,
                    "type": kind}
            if kind == "long" and i < len(a.ends) and a.ends[i]:
                note["end_ms"] = offset_ms + a.ends[i][0] * beat_ms
                if a.ends[i][1] is not None:
                    note["end_lane"] = a.ends[i][1]
                if i < len(a.end_flicks) and a.end_flicks[i]:
                    note["end_flick"] = True
                # 阶段5 轨迹 -> 内部 connections（export dict 路径
                # 支持 hidden/小数轨；直条也写，与 Bestdori 对齐）
                traj = None
                if getattr(a, "trajectories", None) \
                        and i < len(a.trajectories):
                    traj = a.trajectories[i]
                if traj:
                    note["connections"] = [
                        {"time_ms": offset_ms + b * beat_ms,
                         "lane": float(l),
                         **({"hidden": True} if hidden else {})}
                        for b, l, hidden in traj["nodes"]]
            if kind == "slide":
                note["direction"] = (a.directions[i]
                                     if i < len(a.directions) and a.directions[i]
                                     else "left")
                note["width"] = 1
            notes.append(note)
    return {"meta": {"title": "", "bpm": bpm, "offset_ms": offset_ms,
                     "difficulty": difficulty},
            "notes": notes}


def _export_bestdori(chart: dict):
    """内部 dict -> (Bestdori 数组, 警告列表)，走仓库 export.to_bestdori。

    beat 0 = 音频 0、offset 烘进拍数。坏谱面（lane 越界/长按尾<=头/
    同刻同轨重复）由 to_bestdori 抛 ValueError，不静默修谱；
    当前内部格式无 width 超界等软警告来源，warnings 恒为空列表，
    保留字段与原报告口径一致。阶段 5 轨迹经 ChartNote.connections
    直接进导出（hidden/小数轨保留，类型 Long/Slide 由 export
    按全程同轨与否判定），offset 语义与阶段 4 完全不变。
    """
    meta = chart.get("meta", {})
    notes = []
    duration_ms = 0.0
    for n in chart.get("notes", []):
        notes.append(ChartNote(
            time_ms=float(n["time_ms"]), lane=int(n["lane"]),
            type=n["type"], end_ms=n.get("end_ms"),
            end_lane=n.get("end_lane"),
            end_flick=bool(n.get("end_flick", False)),
            direction=n.get("direction"),
            connections=([dict(c) for c in n["connections"]]
                         if n.get("connections") else None)))
        duration_ms = max(duration_ms, float(n["time_ms"]),
                          float(n.get("end_ms") or 0.0))
    obj = Chart(title=meta.get("title", ""),
                difficulty=meta.get("difficulty", ""),
                bpm=float(meta["bpm"]),
                offset_ms=float(meta.get("offset_ms", 0.0)),
                bar_start_mod=0, duration_ms=duration_ms, notes=notes)
    return to_bestdori(obj), []


def generate_all(cands: list[GenCandidate], bpm: float, duration_s: float,
                 sections: list[Section] | None = None,
                 offset_ms: float = 0.0, use_mirror: bool = False) -> dict:
    """五档全生成：分析层候选共享，生成层逐档跑。"""
    return {d: generate_one(cands, bpm, duration_s, d, sections,
                            offset_ms, use_mirror)
            for d in DIFFICULTY_ORDER}


slider_with_reshape = _slider_with_reshape
