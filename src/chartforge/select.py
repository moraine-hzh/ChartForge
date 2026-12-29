"""ChartForge onset 取舍与音符类型决策。

上游（onset 检测 + 节拍量化）给出远多于谱面需要的候选 onset，
本模块按难度密度目标选子集，并决定每颗音符的类型：
tap / long（长按）/ flick（粉键）/ directional（方向滑键，SPECIAL 特有），
以及哪些正拍事件升级为双押。输出事件字段与 lane.Event
对齐（time_ms/beat/n_notes/pitches/kinds/ends/directions/end_flicks），
可直接喂给轨道分配器。chart.py 负责把候选池喂进来；第一版管线把
double/flick/directional 比例清零，只出 tap + 长按。

参数依据《官方谱密度统计》《官方写谱配置规律》：
- NPS 目标（全曲平均）：EASY 1.0-1.7、NORMAL 2.0-3.0、HARD 4.0-5.0、
  EXPERT 6.0-8.5、SPECIAL 7.0-9.5，取区间中点为目标，慢歌按 BPM 缩放
  （88 BPM 的エガクミライ EXPERT 只有 4.01，密度随 BPM 浮动）。
- 双押占比：EASY 0、NORMAL <=5%、HARD 约 10%、EXPERT/SPECIAL 15-20%，
  只落在正拍、相邻间隔 NORMAL/HARD >=2 拍、EXPERT >=1 拍。
- 粉键占比：EASY/NORMAL 不生成、HARD 约 5%、EXPERT 8-12%；
  SPECIAL 把一部分乐句收尾粉键换成方向滑键。粉键后间隔 >=8 分。
- 细分封顶：EASY 4 分、NORMAL 8 分、HARD 8 分为主+少量 16 分、
  EXPERT/SPECIAL 16 分放开。8 分是骨架，16 分是点缀。
- 段落倍率：主歌 0.6-0.8、副歌 1.0、尾杀 1.1-1.2、前奏尾奏 0.4-0.6，
  以配额形式分配到各段，总量仍锚定全曲目标 NPS。
- 长按：持续音（能量持续 + 音高稳定）生成，尾部在乐句收尾/重音处带粉键；
  长按期间另一只手密度减半（段内候选打分打折实现近似）。

打分 = 拍位权重（小节头 1.0 / 正拍 0.85 / 8 分 0.6 / 16 分 0.35 /
三连 0.3，与节拍网格原型的层级权重一致）+ onset 强度 + 段落倍率，
贪心按分选，约束为最小间隔、细分封顶、段落配额（软上限）。
小节头判定与段落配额分桶都按 bar_start_mod 对齐（弱起小节的拍数为负）。
只依赖 numpy。
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# ---------------------------------------------------------------- 参数表

@dataclass
class SelectParams:
    name: str
    nps_lo: float
    nps_hi: float
    nps_target: float          # 区间中点，160 BPM 基准
    min_gap_beats: float       # 相邻事件最小间隔（拍）
    allow_16th_frac: float     # 16 分位事件占已选比例上限（0=不许）
    double_ratio: float        # 双押事件占全部事件比例目标
    min_double_gap: float      # 相邻双押最小间隔（拍）
    flick_ratio: float         # 粉键占音符数比例目标
    directional_ratio: float   # 方向滑键占比（仅 SPECIAL）
    long_ratio_cap: float      # 长按占事件比例上限
    min_long_beats: float      # 长按最短持续（拍）


DIFFICULTIES = {
    "EASY":    SelectParams("EASY",    1.0, 1.7, 1.35, 1.0,  0.0,  0.00, 99.0, 0.00, 0.00, 0.10, 1.0),
    "NORMAL":  SelectParams("NORMAL",  2.0, 3.0, 2.50, 0.5,  0.0,  0.04, 2.0,  0.00, 0.00, 0.12, 1.0),
    "HARD":    SelectParams("HARD",    4.0, 5.0, 4.50, 0.25, 0.15, 0.10, 2.0,  0.05, 0.00, 0.14, 0.5),
    "EXPERT":  SelectParams("EXPERT",  6.0, 8.5, 7.25, 0.25, 1.0,  0.17, 1.0,  0.10, 0.00, 0.14, 0.5),
    "SPECIAL": SelectParams("SPECIAL", 7.0, 9.5, 8.25, 0.25, 1.0,  0.17, 1.0,  0.06, 0.04, 0.14, 0.5),
}


def target_nps(params: SelectParams, bpm: float) -> float:
    """慢歌密度下浮：以 160 BPM 为基准按 sqrt 缩放，封顶在区间上界。"""
    scaled = params.nps_target * float(np.sqrt(max(bpm, 40.0) / 160.0))
    return float(min(scaled, params.nps_hi))


# ---------------------------------------------------------------- 数据结构

@dataclass
class Candidate:
    beat: float
    strength: float = 0.5            # onset 强度 0-1
    pitch: float | None = None       # MIDI 音高，可空
    sustain_beats: float = 0.0       # 持续音长度（拍），0=非持续音
    centroid: float = 0.5            # 频谱质心归一化 0-1，越大音色越硬
    section_mult: float = 1.0        # 所在段落密度倍率


@dataclass
class NoteEvent:
    """与 lane_assign_prototype.Event 字段对齐。"""
    time_ms: float
    beat: float
    n_notes: int = 1
    pitches: tuple = ()
    strength: float = 1.0
    kinds: tuple = ("tap",)
    ends: tuple = (None,)            # long: (end_beat, end_lane|None)
    directions: tuple = (None,)
    end_flicks: tuple = (False,)


# ---------------------------------------------------------------- 持续音检测

def detect_sustains(candidates, frame_beats, energy, pitch_midi,
                    conf=None, energy_ratio=0.45, pitch_tol=1.0):
    """用能量/音高帧给候选标注 sustain_beats（原地修改并返回）。

    从 onset 后逐帧看：能量不低于 onset 处能量的 energy_ratio、
    且音高与 onset 处音高差 <= pitch_tol 半音（有音高帧时），
    持续到条件破坏或下一个更强 onset 出现为止。
    frame_beats/energy/pitch_midi 为等长数组（pitch 可含 nan）。
    """
    fb = np.asarray(frame_beats, dtype=float)
    en = np.asarray(energy, dtype=float)
    pm = np.asarray(pitch_midi, dtype=float)
    if fb.size == 0:
        return candidates
    for cand in candidates:
        i0 = int(np.searchsorted(fb, cand.beat))
        if i0 >= fb.size:
            cand.sustain_beats = 0.0
            continue
        e0 = max(en[i0], 1e-6)
        p0 = pm[i0] if np.isfinite(pm[i0]) else cand.pitch
        end = cand.beat
        for j in range(i0, fb.size):
            if en[j] < energy_ratio * e0:
                break
            if p0 is not None and np.isfinite(pm[j]) and abs(pm[j] - p0) > pitch_tol:
                break
            end = fb[j]
        cand.sustain_beats = max(0.0, float(end - cand.beat))
    return candidates


# ---------------------------------------------------------------- 打分与取舍

def _grid_class(beat: float, bar_start_mod: int = 0, beats_per_bar: int = 4) -> str:
    """拍位类别：bar/beat/8th/16th/triplet/other。

    bar_start_mod 为小节头的拍数 mod beats_per_bar（见 beat.BeatGrid），
    必须传对，否则弱起小节之后的第一个正拍会被当成小节头。
    """
    frac = beat - np.floor(beat)
    for name, step in (("beat", 1.0), ("8th", 0.5), ("16th", 0.25)):
        if abs(frac / step - round(frac / step)) < 1e-6:
            if name != "beat":
                return name
            return "bar" if (int(round(beat)) - bar_start_mod) % beats_per_bar == 0 else "beat"
    if abs(frac * 3 - round(frac * 3)) < 1e-6:
        return "triplet"
    return "other"


_POS_W = {"bar": 1.0, "beat": 0.85, "8th": 0.6, "16th": 0.35,
          "triplet": 0.3, "other": 0.15}


def _score(cand: Candidate, pos_w=_POS_W, bar_start_mod: int = 0, beats_per_bar: int = 4) -> float:
    return (1.2 * pos_w[_grid_class(cand.beat, bar_start_mod, beats_per_bar)]
            + 1.0 * float(np.clip(cand.strength, 0.0, 1.0))
            + 0.5 * (cand.section_mult - 1.0))


def select_notes(candidates, bpm, duration_s, difficulty="EXPERT",
                 offset_ms=0.0, rng_seed=0, bar_start_mod: int = 0,
                 beats_per_bar: int = 4, pos_weights: dict | None = None):
    """主入口：候选 onset -> NoteEvent 列表（按拍排序）。

    candidates: Candidate 列表（beat 已量化到细分格，0 = 网格第一拍，可为负 = 弱起）。
    duration_s: 谱面时长（秒），NPS 分母。
    bar_start_mod / beats_per_bar: 小节相位，用于小节头判定与段落配额分桶。
    pos_weights: 覆盖拍位权重（拍相位不可靠时把正拍/8 分拉平，见 chart.py）。
    """
    params = DIFFICULTIES[difficulty] if isinstance(difficulty, str) else difficulty
    pos_w = dict(_POS_W if pos_weights is None else pos_weights)
    score = lambda c: _score(c, pos_w, bar_start_mod, beats_per_bar)  # noqa: E731
    grid_class = lambda b: _grid_class(b, bar_start_mod, beats_per_bar)  # noqa: E731
    cands = sorted(candidates, key=lambda c: c.beat)
    if not cands or duration_s <= 0:
        return []
    beat_ms = 60000.0 / bpm
    nps_t = target_nps(params, bpm)
    # 目标音符数（含双押第二颗、长按尾判的近似折算在选后校准）
    target_notes = nps_t * duration_s

    # ---- 1) 先定长按：持续音候选按强度取，占比封顶，长按占时段内打折
    long_cands = [c for c in cands
                  if c.sustain_beats >= params.min_long_beats
                  and grid_class(c.beat) in ("bar", "beat", "8th")]
    long_cands.sort(key=lambda c: -score(c))
    max_longs = int(params.long_ratio_cap * target_notes)
    longs: list[Candidate] = []
    for c in long_cands:
        if len(longs) >= max_longs:
            break
        end = c.beat + c.sustain_beats
        if any(not (end <= l.beat or c.beat >= l.beat + l.sustain_beats)
               for l in longs):
            continue  # 长按互不重叠（双绿条只放水段，第一版不做）
        longs.append(c)
    long_ids = {id(c) for c in longs}

    def in_long(beat):
        return any(l.beat < beat <= l.beat + l.sustain_beats for l in longs)

    # ---- 2) 段落配额：按倍率分预算（软上限 1.2 倍），总量锚定 target
    # 以小节为桶统计倍率加权时长；桶按小节相位对齐，弱起小节从 0 起编号
    bar_of = {id(c): b for c, b in zip(
        cands, np.floor((np.array([c.beat for c in cands]) - bar_start_mod) / beats_per_bar).astype(int))}
    n_bars = max(bar_of.values()) - min(bar_of.values()) + 1
    shift = min(bar_of.values())
    bar_of = {k: v - shift for k, v in bar_of.items()}
    bar_mult = np.ones(n_bars)
    for b in range(n_bars):
        vals = [c.section_mult for c in cands if bar_of[id(c)] == b]
        if vals:
            bar_mult[b] = float(np.median(vals))
    bar_quota = (target_notes * (1.0 - params.double_ratio
                                 / (1.0 + params.double_ratio))
                 * bar_mult / bar_mult.sum())  # 每小节音符预算（扣双押预留）

    # 双押第二颗不占选事件名额，预留出来免得 NPS 超标
    select_goal = target_notes * (1.0 - params.double_ratio
                                  / (1.0 + params.double_ratio))

    # ---- 3) 贪心选事件
    scored = sorted(cands, key=lambda c: -score(c) *
                    (0.45 if in_long(c.beat) and id(c) not in long_ids else 1.0))
    selected: list[Candidate] = []
    sel_beats: list[float] = []
    bar_used = np.zeros(n_bars)
    n_16th = 0
    # 长按先入选（头+尾计 2 音符）
    for c in longs:
        selected.append(c)
        sel_beats.append(c.beat)
        bar_used[bar_of[id(c)]] += 2
    note_count = 2 * len(longs)

    def try_accept(c, quota_slack):
        nonlocal n_16th, note_count
        cls = grid_class(c.beat)
        if cls == "16th":
            if params.allow_16th_frac <= 0:
                return False
            if n_16th >= params.allow_16th_frac * max(1, len(selected)):
                return False
        if cls in ("triplet", "other") and params.name in ("EASY", "NORMAL"):
            return False
        for b in sel_beats:
            if abs(b - c.beat) < params.min_gap_beats - 1e-9:
                return False
        bar = bar_of[id(c)]
        if bar_used[bar] + 1 > bar_quota[bar] * quota_slack + 1:
            return False
        selected.append(c)
        sel_beats.append(c.beat)
        bar_used[bar] += 1
        note_count += 1
        if cls == "16th":
            n_16th += 1
        return True

    for c in scored:
        if note_count >= select_goal:
            break
        if id(c) in long_ids:
            continue
        try_accept(c, quota_slack=1.2)
    # 配额卡住导致没选够时放宽配额再补一轮（间隔/细分约束不放宽）
    if note_count < select_goal * 0.92:
        for c in scored:
            if note_count >= select_goal:
                break
            if id(c) in long_ids or c in selected:
                continue
            try_accept(c, quota_slack=99.0)

    selected.sort(key=lambda c: c.beat)
    events: list[NoteEvent] = []
    for c in selected:
        is_long = id(c) in long_ids
        events.append(NoteEvent(
            time_ms=offset_ms + c.beat * beat_ms,
            beat=c.beat,
            pitches=(c.pitch,),
            strength=float(np.clip(c.strength, 0.0, 1.0)),
            kinds=("long",) if is_long else ("tap",),
            ends=((c.beat + c.sustain_beats, None),) if is_long else (None,),
        ))
    cand_of = {id(ev): c for ev, c in zip(events, selected)}

    # ---- 4) 双押升级：正拍强事件，间隔约束，占比目标
    if params.double_ratio > 0:
        want = int(round(params.double_ratio * len(events)))
        pool = [ev for ev in events
                if abs(ev.beat - round(ev.beat)) < 1e-6
                and ev.kinds[0] != "long"]
        pool.sort(key=lambda ev: -score(cand_of[id(ev)]))
        doubles: list[float] = []
        for ev in pool:
            if len(doubles) >= want:
                break
            if any(abs(ev.beat - d) < params.min_double_gap - 1e-9
                   for d in doubles):
                continue
            if in_long(ev.beat):
                continue
            ev.n_notes = 2
            ev.kinds = (ev.kinds[0], "tap")
            ev.pitches = (ev.pitches[0], None)
            ev.ends = (ev.ends[0], None)
            ev.directions = (None, None)
            ev.end_flicks = (False, False)
            doubles.append(ev.beat)

    # ---- 5) 粉键 / 方向键：乐句结尾 + 高音 + 硬音色打分，占比控制
    total_notes = sum(ev.n_notes + (1 if ev.kinds[0] == "long" else 0)
                      for ev in events)
    flick_want = int(round(params.flick_ratio * total_notes))
    dir_want = int(round(params.directional_ratio * total_notes))
    if flick_want + dir_want > 0:
        pitches = [ev.pitches[0] for ev in events if ev.pitches[0] is not None]
        p_hi = np.percentile(pitches, 75) if pitches else None
        scored_ev = []
        for i, ev in enumerate(events):
            if ev.kinds[0] == "long" or ev.n_notes > 1:
                continue
            c = cand_of[id(ev)]
            nxt = events[i + 1].beat if i + 1 < len(events) else ev.beat + 4
            gap_after = nxt - ev.beat
            s = 0.0
            if gap_after >= 1.0:
                s += 2.0                      # 乐句结尾
            if abs(ev.beat - round(ev.beat)) < 1e-6:
                s += 0.8                      # 正拍收束
            if p_hi is not None and ev.pitches[0] is not None \
                    and ev.pitches[0] >= p_hi:
                s += 1.0                      # 高单音
            s += 0.8 * c.centroid             # 硬音色
            s += 0.5 * c.strength
            scored_ev.append((s, ev, gap_after))
        scored_ev.sort(key=lambda t: -t[0])
        placed: list[float] = []
        n_dir = 0
        for s, ev, gap_after in scored_ev:
            if len(placed) >= flick_want + dir_want:
                break
            if gap_after < 0.5 - 1e-9:
                continue                      # 粉键后间隔 >=8 分
            if any(abs(ev.beat - p) < 1.0 - 1e-9 for p in placed):
                continue                      # 粉键不连放
            # SPECIAL：乐句结尾的高分粉键优先换方向键
            if dir_want > 0 and n_dir < dir_want and s >= 2.0:
                ev.kinds = ("directional",)
                # 方向按音高分侧：高音右滑、低音左滑（轨道分配再校验半区）
                med = np.median(pitches) if pitches else 0
                ev.directions = ("right" if (ev.pitches[0] or med) >= med
                                 else "left",)
                n_dir += 1
            else:
                ev.kinds = ("flick",)
            placed.append(ev.beat)

    # ---- 6) 长按尾粉键：尾部落在正拍且后面有呼吸/乐句收尾
    if params.flick_ratio > 0:
        for i, ev in enumerate(events):
            if ev.kinds[0] != "long":
                continue
            end_beat = ev.ends[0][0]
            nxt = events[i + 1].beat if i + 1 < len(events) else end_beat + 4
            # 尾落在正拍附近、尾后留 16 分给松手滑动，且是乐句收尾
            # （尾后呼吸 >=1 拍）或硬音色重音，普通长音尾不带
            c = cand_of[id(ev)]
            if abs(end_beat - round(end_beat)) < 0.26 \
                    and nxt - end_beat >= 0.25 \
                    and (nxt - end_beat >= 1.0 or c.centroid >= 0.65):
                ev.end_flicks = (True,) + ev.end_flicks[1:]

    return events


def chart_stats(events, duration_s):
    """验收统计：NPS 与类型占比（长按头尾各计 1，与官方计数口径一致）。"""
    notes = sum(ev.n_notes + (1 if ev.kinds[0] == "long" else 0)
                for ev in events)
    kinds = [k for ev in events for k in ev.kinds]
    return {
        "events": len(events),
        "notes": notes,
        "nps": notes / duration_s if duration_s else 0.0,
        "double_ratio": (sum(1 for ev in events if ev.n_notes > 1)
                         / max(1, len(events))),
        "flick_ratio": kinds.count("flick") / max(1, notes),
        "directional_ratio": kinds.count("directional") / max(1, notes),
        "long_ratio": kinds.count("long") / max(1, len(events)),
        "end_flicks": sum(1 for ev in events if any(ev.end_flicks)),
    }
