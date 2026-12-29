"""ChartForge 轨道分配优化器原型：Viterbi 动态规划。

输入量化后的音符事件（同一时刻 1 个或 2 个音符），输出每个音符的轨道与用手。
状态 = (左手位置, 右手位置, 上一手, 距上次双押拍数, 左手锁, 右手锁)；
手只在击打时移动，位置即上次击打的轨道（-1 表示尚未用过）。
转移枚举本事件的全部合法分配，代价见 CostWeights。

音符种类（Event.kinds，与 pitches 一一对应，缺省全 tap）：
- "tap" 单键；"flick" 粉键（任意方向滑，HARD 起；EASY/NORMAL 降为 tap）；
- "long" 长按/滑条：Event.ends[i] = (end_beat, end_lane 或 None)，
  击打的手被锁定到 end_beat，期间只能另一只手打点（一手锁绿条另一手打点）；
  end_flicks[i]=True 表示尾带粉键，松手后同手立刻再打有回收惩罚；
- "directional" 方向滑键（SPECIAL 特有）：Event.directions[i]="left"/"right"，
  左滑只能 lane 0-2、右滑只能 lane 4-6（中间轨不放），同侧手优先；
  非 SPECIAL 降为 flick（HARD）或 tap（EASY/NORMAL）并标记 demoted。
双押可混合种类（绿条+单点、双绿条、蓝+粉等）；双押期间一只手被长按锁住时
自动降为单键（保留哪颗由 DP 按丢弃代价决定，长按丢弃代价最高）；
双手都被锁时事件无法击打，输出 dropped=True 的空分配（生成器应避免这种谱面）。

硬约束（来自《官方写谱配置规律》）：
- 不交叉手：左手位置恒 <= 右手位置；双押两键不相邻、不交叉。
- 一手锁在长按上时，另一只手不能打它按着的那一轨；松手的同一瞬间不能在同轨再按。
- EASY 只用中间 5 轨（lane 1-5）、无双押、无粉键；NORMAL 不生成粉键。
- 双押只在正拍（beat 为整数）；非正拍双押自动降为单键（除非参数放行）。
软代价：音高映射偏好（高音靠右）、左右手交替奖励、同轨连打惩罚
（间隔 < 8 分时）、大跳惩罚（位移平方 + 超速惩罚）、粉键后同手回收惩罚、
长按期间另一手快打的密度惩罚。音高缺失（pitches 为空或含 None）时退化为
中间偏好 + 避免同轨重复 + 轻微游走奖励，不会塌缩到同一轨反复打。
只依赖 numpy（核心是纯 Python 字典 DP，numpy 用于音高归一化等辅助）。
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import permutations

import numpy as np

LANES = 7
HAND_L, HAND_R, HAND_BOTH, HAND_NONE = 0, 1, 2, 3
KINDS = ("tap", "flick", "long", "directional")
_DROP_COST = {"long": 2.0, "directional": 1.0, "flick": 1.0, "tap": 0.5}


@dataclass
class Event:
    time_ms: float
    beat: float                      # 拍数，正拍为整数
    n_notes: int = 1                 # 1 单键 / 2 双押（上游决定，优化器只分配轨道）
    pitches: tuple = ()              # MIDI 音高，长度 = n_notes，可空、可含 None
    strength: float = 1.0            # onset 强度 0-1（暂未进代价，保留接口）
    kinds: tuple = ()                # 每颗音符种类，缺省全 "tap"
    ends: tuple = ()                 # long 的 (end_beat, end_lane|None)，其余 None
    directions: tuple = ()           # directional 的 "left"/"right"，其余 None
    end_flicks: tuple = ()           # long 尾是否带粉键


@dataclass
class DifficultyParams:
    name: str = "EXPERT"
    lanes: tuple = (0, 1, 2, 3, 4, 5, 6)
    allow_double: bool = True
    allow_offbeat_double: bool = False
    allow_flick: bool = True
    allow_directional: bool = False
    allow_same_lane_16th: bool = False     # 同轨 16 分连打（纵连）：EXPERT/SPECIAL 放开（仍限 3 连）
    min_double_gap_beats: float = 1.0   # 相邻双押最小间隔（拍）
    pitch_midi_lo: float = 55.0         # 音高映射范围：lo->最左允许轨
    pitch_midi_hi: float = 79.0         # hi->最右允许轨


@dataclass
class CostWeights:
    w_pitch: float = 1.0        # |lane - 音高目标轨|
    w_move: float = 0.35        # 手位移（每轨）
    w_jump: float = 0.55        # 位移平方项，大跳额外惩罚
    w_speed: float = 2.0        # 超过舒适手速（轨/秒）的部分
    comfy_speed: float = 14.0   # 舒适手速 轨/秒
    alternation_bonus: float = 0.8    # 与上一手不同（交替）奖励
    same_hand_fast: float = 1.2       # 同手连打且间隔 <8 分的惩罚
    same_lane_fast: float = 2.5       # 同轨连打且间隔 <8 分的惩罚（纵连）
    center_bias: float = 0.05   # 无音高时轻微偏好中间轨
    double_gap_penalty: float = 3.0   # 双押间隔不足最小拍数
    repeat_lane_no_pitch: float = 0.6  # 无音高时同轨重复惩罚（防塌缩）
    repeat_hand_lane_no_pitch: float = 0.5  # 无音高时同手回自己上次轨道惩罚（防两轨摆动）
    walk_bonus_no_pitch: float = 0.15  # 无音高时相邻轨游走奖励
    flick_recovery: float = 1.0       # 粉键/方向键后 <8 分同手再打惩罚
    tail_flick_recovery: float = 1.0  # 长按尾粉键松手后同手立刻再打惩罚
    lock_density: float = 0.5         # 一手锁长按时另一手 <8 分快打惩罚
    wrong_side_hand: float = 1.0      # 方向滑键用异侧手惩罚
    slide_cross: float = 1.5          # 滑条尾轨越过另一手当前位置惩罚


DIFFICULTIES = {
    "EASY": DifficultyParams("EASY", lanes=(1, 2, 3, 4, 5), allow_double=False,
                             allow_flick=False, min_double_gap_beats=99),
    "NORMAL": DifficultyParams("NORMAL", allow_flick=False, min_double_gap_beats=2.0),
    "HARD": DifficultyParams("HARD", min_double_gap_beats=2.0),
    "EXPERT": DifficultyParams("EXPERT", min_double_gap_beats=1.0, allow_same_lane_16th=True),
    "SPECIAL": DifficultyParams("SPECIAL", allow_directional=True,
                                min_double_gap_beats=1.0, allow_same_lane_16th=True),
}


@dataclass
class Assigned:
    time_ms: float
    beat: float
    lanes: tuple        # 长度 0/1/2，升序（0 = dropped）
    hands: tuple        # 与 lanes 对应，HAND_L/HAND_R
    demoted: bool = False   # 双押被降为单键，或种类被降级
    kinds: tuple = ()       # 与 lanes 对应（降级后的实际种类）
    directions: tuple = ()
    ends: tuple = ()
    dropped: bool = False   # 双手都被长按锁住，整事件无法击打


def _pitch_target(pitch, params: DifficultyParams) -> float:
    lo, hi = params.lanes[0], params.lanes[-1]
    t = (pitch - params.pitch_midi_lo) / max(1e-6, params.pitch_midi_hi - params.pitch_midi_lo)
    return lo + float(np.clip(t, 0.0, 1.0)) * (hi - lo)


def _notes(ev: Event, params: DifficultyParams):
    """规范化本事件音符：返回 (notes, forced_demoted)。
    note = dict(kind, pitch, end, direction, end_flick)。"""
    n = max(1, min(2, ev.n_notes))
    forced = ev.n_notes > 2
    def pick(seq, i, default=None):
        return seq[i] if i < len(seq) else default
    notes = []
    for i in range(n):
        kind = pick(ev.kinds, i, "tap") or "tap"
        if kind not in KINDS:
            raise ValueError(f"未知音符种类 {kind!r}")
        direction = pick(ev.directions, i)
        if kind == "directional":
            if direction not in ("left", "right"):
                raise ValueError("directional 必须给 directions left/right")
            if not params.allow_directional:
                kind = "flick" if params.allow_flick else "tap"
                direction = None
                forced = True
        if kind == "flick" and not params.allow_flick:
            kind = "tap"
            forced = True
        end = pick(ev.ends, i)
        if kind == "long":
            if end is None or end[0] <= ev.beat:
                raise ValueError("long 必须给 ends=(end_beat>beat, end_lane|None)")
            if end[1] is not None and end[1] not in params.lanes:
                raise ValueError(f"end_lane {end[1]} 不在允许轨 {params.lanes}")
        notes.append({"kind": kind, "pitch": pick(ev.pitches, i),
                      "end": end if kind == "long" else None,
                      "direction": direction,
                      "end_flick": bool(pick(ev.end_flicks, i, False))})
    return notes, forced


def _lane_allowed(note, lane, params):
    if note["kind"] == "directional":
        return lane <= 2 if note["direction"] == "left" else lane >= 4
    return lane in params.lanes


def _static_cost(note, lane, hand, params, w: CostWeights):
    """与状态无关的代价：音高映射/中间偏好/方向键异侧手。"""
    cost = 0.0
    if note["pitch"] is not None:
        cost += w.w_pitch * abs(lane - _pitch_target(note["pitch"], params))
    else:
        center = (params.lanes[0] + params.lanes[-1]) / 2.0
        cost += w.center_bias * abs(lane - center)
    if note["kind"] == "directional":
        same_side = (note["direction"] == "left") == (hand == HAND_L)
        if not same_side:
            cost += w.wrong_side_hand
    return cost


class _Opt:
    """一个候选分配，字段预计算好供 DP 内层直接用。"""
    __slots__ = ("tier", "lanes", "hands", "kinds", "directions", "ends",
                 "end_flicks", "demoted", "static", "mask", "nl", "nr",
                 "nlast", "is_double", "has_pitch", "locks")
    def __init__(self, tier, placed, demoted, static):
        # placed: [(note, lane, hand), ...] 已按 lane 升序
        self.tier = tier
        self.lanes = tuple(p[1] for p in placed)
        self.hands = tuple(p[2] for p in placed)
        self.kinds = tuple(p[0]["kind"] for p in placed)
        self.directions = tuple(p[0]["direction"] for p in placed)
        self.ends = tuple(p[0]["end"] for p in placed)
        self.end_flicks = tuple(p[0]["end_flick"] for p in placed)
        self.demoted = demoted
        self.static = static
        self.mask = 0
        self.nl = self.nr = -1
        self.locks = {}     # hand -> (until_q, end_lane, end_flick)
        for note, lane, hand in placed:
            self.mask |= 1 << hand
            if hand == HAND_L:
                self.nl = lane
            else:
                self.nr = lane
            if note["kind"] == "long":
                end_beat, end_lane = note["end"]
                self.locks[hand] = (round(end_beat * 4),
                                    lane if end_lane is None else end_lane,
                                    note["end_flick"])
        self.is_double = len(placed) == 2
        self.nlast = HAND_BOTH if self.is_double else self.hands[0]
        self.has_pitch = tuple(p[0]["pitch"] is not None for p in placed)


def _options(ev: Event, params: DifficultyParams, w: CostWeights):
    """本事件全部候选，按 tier 分组：0 完整 / 1 降单键 / 2 整事件丢弃。
    DP 每状态只用能打的最高 tier（长按锁手时自动降级）。"""
    notes, forced = _notes(ev, params)
    on_beat = abs(ev.beat - round(ev.beat)) < 1e-6
    want_double = len(notes) == 2 and params.allow_double and \
        (on_beat or params.allow_offbeat_double)
    tiers = [[], [], []]
    if want_double:
        seen = set()
        for perm in permutations(notes):     # 哪颗音符去左手（音高/种类对应）
            for l in params.lanes:
                if not _lane_allowed(perm[0], l, params):
                    continue
                for r in params.lanes:
                    if r - l < 2 or not _lane_allowed(perm[1], r, params):
                        continue
                    key = (l, r, perm[0]["kind"], perm[1]["kind"],
                           perm[0]["pitch"], perm[1]["pitch"])
                    if key in seen:
                        continue
                    seen.add(key)
                    static = _static_cost(perm[0], l, HAND_L, params, w) + \
                        _static_cost(perm[1], r, HAND_R, params, w)
                    if perm[0]["pitch"] is None and perm[1]["pitch"] is None:
                        static -= 0.1 * min(r - l, 4)   # 无音高双押偏好拉开
                    tiers[0].append(_Opt(0, [(perm[0], l, HAND_L),
                                             (perm[1], r, HAND_R)], forced, static))
    if not tiers[0]:
        # 单键事件，或双押被难度/非正拍强制降级（tier 0 即降级后形态）
        for note in notes:
            for lane in params.lanes:
                if not _lane_allowed(note, lane, params):
                    continue
                for hand in (HAND_L, HAND_R):
                    tiers[0].append(_Opt(0, [(note, lane, hand)],
                                         forced or len(notes) == 2,
                                         _static_cost(note, lane, hand, params, w)))
    else:
        # 完整双押存在时备好降单键候选（锁手时用），含丢弃另一颗的代价
        for keep in notes:
            drop = notes[1] if keep is notes[0] else notes[0]
            for lane in params.lanes:
                if not _lane_allowed(keep, lane, params):
                    continue
                for hand in (HAND_L, HAND_R):
                    tiers[1].append(_Opt(1, [(keep, lane, hand)], True,
                                         _static_cost(keep, lane, hand, params, w)
                                         + _DROP_COST[drop["kind"]]))
    tiers[2].append(_dropped_opt(notes))
    return tiers


def _dropped_opt(notes):
    opt = _Opt.__new__(_Opt)
    opt.tier, opt.lanes, opt.hands = 2, (), ()
    opt.kinds = opt.directions = opt.ends = opt.end_flicks = ()
    opt.demoted, opt.mask, opt.nl, opt.nr = True, 0, -1, -1
    opt.static = 5.0 + sum(_DROP_COST[n["kind"]] for n in notes)
    opt.locks, opt.is_double, opt.nlast, opt.has_pitch = {}, False, HAND_NONE, ()
    return opt


def assign_lanes(events, difficulty="EXPERT", weights: CostWeights | None = None,
                 beam: int = 320):
    """Viterbi 分配。events 须按时间升序。返回 (list[Assigned], 总代价)。
    beam 为每步保留状态上限（0/None = 不剪枝，全状态 DP）。"""
    params = DIFFICULTIES[difficulty] if isinstance(difficulty, str) else difficulty
    w = weights or CostWeights()
    if not events:
        return [], 0.0
    for a, b in zip(events, events[1:]):
        if b.beat < a.beat - 1e-9:
            raise ValueError("events 须按 beat 升序")

    cap = params.min_double_gap_beats
    cap_q = round(cap * 4) if cap < 90 else 10 ** 9
    # 状态: (lpos, rpos, last_hand, since_double_q, l_lock, r_lock)
    # lock = None 或 (until_q, end_lane, end_flick)
    dp = {(-1, -1, HAND_NONE, cap_q, None, None): 0.0}
    back = []
    prev_ev = None
    prev_kinds = ()
    for ev in events:
        tiers = _options(ev, params, w)
        beat_q = round(ev.beat * 4)
        dt = max(1e-3, (ev.time_ms - prev_ev.time_ms) / 1000.0) if prev_ev else 1.0
        dbeat = (ev.beat - prev_ev.beat) if prev_ev else 99.0
        fast = dbeat < 0.5 - 1e-9
        # 位移代价表（只依赖 dist 与 dt，每事件算一次）
        move = [0.0] * 7
        for dist in range(1, 7):
            c = w.w_move * dist + w.w_jump * max(0, dist - 2) ** 2
            speed = dist / dt
            if speed > w.comfy_speed:
                c += w.w_speed * (speed - w.comfy_speed) * dt
            move[dist] = c
        prev_single_flick = prev_ev is not None and len(prev_kinds) == 1 and \
            prev_kinds[0] in ("flick", "directional")
        ndp, nback = {}, {}
        for state, base in dp.items():
            lpos, rpos, last_hand, since_q, l_lock, r_lock = state
            # 长按到期：手释放，位置落到尾轨；尾粉键记回收惩罚手
            tail_flick_hand = -1
            rel_l = rel_r = -2   # 本拍刚松手的那一轨（-2 = 无）
            if l_lock is not None and l_lock[0] <= beat_q:
                if l_lock[2] and fast:
                    tail_flick_hand = HAND_L
                rel_l = l_lock[1]
                lpos, l_lock = l_lock[1], None
            if r_lock is not None and r_lock[0] <= beat_q:
                if r_lock[2] and fast:
                    tail_flick_hand = HAND_R
                rel_r = r_lock[1]
                rpos, r_lock = r_lock[1], None
            free_mask = (0 if l_lock else 1) | (0 if r_lock else 2)
            locked = l_lock is not None or r_lock is not None
            # 一手锁在长按上时，另一只手不能打它按着的那一轨（只禁交叉会放行
            # lpos == rpos，官方谱没有"按着绿条同轨再打"）；-2 表示无锁（-1 是"该手未用"）
            blocked_r = l_lock[1] if l_lock is not None else -2
            blocked_l = r_lock[1] if r_lock is not None else -2
            prev_lanes = (lpos,) if last_hand == HAND_L else \
                (rpos,) if last_hand == HAND_R else (lpos, rpos)
            for tier_opts in tiers:
                feasible = [o for o in tier_opts if o.mask & ~free_mask == 0]
                if not feasible:
                    continue
                for o in feasible:
                    nl = o.nl if o.nl >= 0 else lpos
                    nr = o.nr if o.nr >= 0 else rpos
                    if nl >= 0 and nr >= 0 and nl > nr:
                        continue    # 交叉手，硬禁止
                    if o.nr == blocked_r or o.nl == blocked_l:
                        continue
                    # 松手的同一瞬间任何一只手都不能在同轨再按（长按尾接长按头 / 单点），
                    # 松手判定和按下判定撞在同一轨同一时刻
                    if o.nl in (rel_l, rel_r) or o.nr in (rel_l, rel_r):
                        continue
                    # EASY/NORMAL/HARD 不允许纵连：与上一事件间隔 < 8 分时，
                    # 任何一颗都不能落在上一事件打过的轨上（EXPERT/SPECIAL 放开，靠软代价限 3 连）
                    if fast and not params.allow_same_lane_16th and any(l in prev_lanes for l in o.lanes):
                        continue
                    c = base + o.static
                    if o.nl >= 0 and lpos >= 0:
                        c += move[abs(o.nl - lpos)]
                    if o.nr >= 0 and rpos >= 0:
                        c += move[abs(o.nr - rpos)]
                    if prev_ev is not None and o.lanes:
                        if not o.is_double:
                            hand = o.hands[0]
                            if last_hand in (HAND_L, HAND_R):
                                if hand != last_hand:
                                    c -= w.alternation_bonus
                                elif fast:
                                    c += w.same_hand_fast
                                    if prev_single_flick:
                                        c += w.flick_recovery
                            if fast and o.lanes[0] in prev_lanes:
                                c += w.same_lane_fast
                            if not o.has_pitch[0] and len(prev_lanes) == 1 \
                                    and prev_lanes[0] >= 0:
                                d = abs(o.lanes[0] - prev_lanes[0])
                                if d == 0:
                                    c += w.repeat_lane_no_pitch
                                elif d <= 2:
                                    c -= w.walk_bonus_no_pitch
                            if not o.has_pitch[0]:
                                own = lpos if hand == HAND_L else rpos
                                if own >= 0 and o.lanes[0] == own:
                                    c += w.repeat_hand_lane_no_pitch
                            if locked and fast:
                                c += w.lock_density
                            if hand == tail_flick_hand:
                                c += w.tail_flick_recovery
                        elif since_q / 4 + dbeat < cap - 1e-9:
                            c += w.double_gap_penalty
                    # 滑条尾轨越过另一手当前位置
                    for hand, lock in o.locks.items():
                        other = rpos if hand == HAND_L else lpos
                        if other >= 0 and ((hand == HAND_L and lock[1] > other)
                                           or (hand == HAND_R and lock[1] < other)):
                            c += w.slide_cross
                    nsince = 0 if o.is_double else min(cap_q, since_q + round(dbeat * 4))
                    nstate = (nl, nr, o.nlast if o.lanes else last_hand, nsince,
                              o.locks.get(HAND_L, l_lock),
                              o.locks.get(HAND_R, r_lock))
                    if nstate not in ndp or c < ndp[nstate]:
                        ndp[nstate] = c
                        nback[nstate] = (state, o)
                break   # 只用能打的最高 tier
        if beam and len(ndp) > beam:
            keep = sorted(ndp, key=ndp.get)[:beam]
            ndp = {s: ndp[s] for s in keep}
            nback = {s: nback[s] for s in keep}
        dp, prev_ev = ndp, ev
        # 上一事件实际种类取最优路径不可知，用 tier0 种类近似（种类由上游定，
        # 降级只发生在锁手/难度，粉键回收判断足够）
        prev_kinds = tiers[0][0].kinds if tiers[0] else ()
        back.append(nback)

    state = min(dp, key=dp.get)
    total = dp[state]
    out = []
    for i in range(len(events) - 1, -1, -1):
        prev_state, o = back[i][state]
        ev = events[i]
        out.append(Assigned(ev.time_ms, ev.beat, o.lanes, o.hands, o.demoted,
                            o.kinds, o.directions, o.ends, o.tier == 2))
        state = prev_state
    out.reverse()
    return out, total
