#!/usr/bin/env python3
"""ChartForge 双指可解性求解器（阶段 6 工作流 J，拆谱检查）。

规则来源：docs/阶段6-毒配置清单.md（P-01..P-15，三档 HARD/AVOID/
CAUTION，检查器规格 §4、验收 §6）。统一判据：双指至少该有一种解法
——每手一指、不交叉、绿条不换指、速度/间隔在人体工学内、不靠判定
漏洞（あんみつ/邻轨/绿条宽判定，P-14）。毒样本：绿条折返尾+最左
蓝键同拍双押同在左半边小跨度（P-05 AVOID+）。

两层检查（清单 §4）：
1. 局部预筛：P-01 三押、P-02 同侧小跨度双押、P-03(b) 双绿轨迹交叉、
   P-05 尾后紧接、P-06(c)(d) 方向冲突、P-07 纵连/邻轨交互、
   P-11 双绿轨距、P-12 跨屏绿条、P-14 近同时押。
2. 全谱 DP 分配：按按下时刻分组，状态 = 活跃绿条指派 + 两手位置/
   上次动作/粉键恢复时刻，枚举新元素手别（双押即分两手），绿条整条
   锁一手、尾拍占用该手。禁边/代价：交叉手、同侧小跨度、多指需求
   （overflow）、移动速度、连打间隔、粉键/方向键恢复与甩向。
   三档求解：strict（禁毒+禁硬违规，存在=clean_solvable）、
   physical（许交叉/同侧、禁多指/超速，存在=two_finger_solvable，
   毒定位取此档最小代价路径）、relaxed（全许重罚，physical 无解时
   继续定位而不是在第一处停）。路径再派生 P-03(a)/P-04/P-06(a)(b)/
   P-08/P-09/P-10/P-13/P-15。

分级与预算（清单 §2.3）：HARD 全难度零容忍；AVOID 默认零、EX≤2、
SP≤4 且占双押组 EX≤0.5%/SP≤1%（AVOID+ 零预算）；CAUTION 占 group
比例 E/N/H/EX/SP ≤2/4/8/15/20%。官方锚：同侧小跨度双押仅占双押组
约 1.2% 且集中魔王/整活谱（清单 §5）。

阈值校准说明（清单 §6.4：D 级起始值须官谱分布校准）：§2.3 的
dt_min/v_max 若直接作 HARD 线，官谱综合谱会大面积误报（见本脚本
官谱回归数字），故实现为：物理硬线（v>40 轨/秒且位移>2、同手间隔
<45ms、多指、三押、被迫交叉、span1 双押）= HARD；§2.3 分难度
dt_min/v_max 作 CAUTION/AVOID 线（P-08/P-09）。P-04 绿条同侧/外侧
散音定 AVOID 而非清单字面的 HARD：锁指手别可自由指派（如左手锁
lane4、右手打 lane6 不交叉），属「只有毒解」而非无解；真正无解
（双绿+散音等）由 overflow 判 HARD。毒定位是最小代价解法下的
代表性毒点，计数与段落可信、逐颗归因非唯一解。

输入：Bestdori 数组（官方/导出）或内部格式 {meta, notes}
（tap/flick/long/slide，time_ms；slide=方向键）。标准库 +
同目录 pattern_stats 解析。

用法：
    python scripts/two_finger_check.py data/official_charts
    python scripts/two_finger_check.py out/stage6/masquerade-ex-candidate.json
    python scripts/two_finger_check.py out/stage5/charts --format json -o out.json
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pattern_stats as ps  # noqa: E402

EPS = 1e-9
# 物理硬线（HARD）：拇指横移约 13mm/轨，40 轨/秒≈0.52m/s；
# 16 分交互 180BPM 每手 167ms 移 2-3 轨仅 12-18 轨/秒。
VMAX_SOFT = 18.0
VMAX_HARD = 40.0
MIN_INTERVAL_HARD = 0.045
FLICK_RECOVERY = 0.09
HOME = (1.5, 4.5)
IDLE_RESET_S = 2.0
BEAM = 96

DIFFICULTIES = ("EASY", "NORMAL", "HARD", "EXPERT", "SPECIAL")
# 清单 §2.3 分难度参数（dt_min/v_max 作 CAUTION/AVOID 线，见 docstring）
PARAMS = {
    "EASY":    {"dt_min": 0.30, "v_max": 6,  "avoid_max": 0,
                "avoid_share": 0.0,   "caution_share": 0.02},
    "NORMAL":  {"dt_min": 0.22, "v_max": 8,  "avoid_max": 0,
                "avoid_share": 0.0,   "caution_share": 0.04},
    "HARD":    {"dt_min": 0.16, "v_max": 10, "avoid_max": 0,
                "avoid_share": 0.0,   "caution_share": 0.08},
    "EXPERT":  {"dt_min": 0.11, "v_max": 14, "avoid_max": 2,
                "avoid_share": 0.005, "caution_share": 0.15},
    "SPECIAL": {"dt_min": 0.09, "v_max": 16, "avoid_max": 4,
                "avoid_share": 0.01,  "caution_share": 0.20},
}
SEV_RANK = {"CAUTION": 1, "AVOID": 2, "AVOID+": 3, "HARD": 4}
COST_POISON = 100.0
COST_CROSSING = 120.0     # 贵于同侧：路径优先选 AVOID 解而非交叉解
COST_OVERFLOW = 1000.0
COST_HARD = 500.0
ADVICE = {
    "P-01": "删到 2 颗（优先删填充层）或错拍",
    "P-02": "一颗移到对侧使 span≥3 跨中线，或降为单点",
    "P-03": "绿条改道不穿另一手区/双绿保持次序，散音换边",
    "P-04": "散音移到绿条对侧且轨距≥2，或绿条改轨让出同侧区",
    "P-05": "散音换对侧（尾+对侧是官方收束），或推迟到尾后≥1拍",
    "P-06": "粉键换边/改 tap，绿条头与粉键间隔留≥1拍",
    "P-07": "纵连改轨距≥2 交互，列换轨处断 run 留呼吸",
    "P-08": "双押列跳位保留一轨锚点，大位移前留≥1拍",
    "P-09": "连抗点改交替接手，双押降单点，粉键改 tap/错拍",
    "P-10": "交互列固定两轨，位移放列间，结尾标点放对侧",
    "P-11": "双绿轨距≥2 且次序不变，折返绿与静止绿分置两侧",
    "P-12": "绿条幅度收回≤3轨，跨屏绿条前后抽稀散音",
    "P-13": "中轨段内固定归属一手，方向键成组同向",
    "P-14": "写成真同时押（跨度合规）或拉开间隔≥0.25拍",
    "P-15": "压力错峰：粉键/大位移/锁手挪出峰值小节",
}


@dataclass
class Element:
    eid: int
    kind: str                 # tap / flick / dir / bar
    t0: float
    t1: float
    lane: float
    beat0: float | None = None
    beat1: float | None = None
    direction: int = 0
    width: float = 1.0
    points: list = field(default_factory=list)   # bar [(t,lane,beat,visible,flick)]
    tail_flick: bool = False

    def lane_at(self, t: float) -> float:
        pts = self.points
        if t <= pts[0][0]:
            return pts[0][1]
        if t >= pts[-1][0]:
            return pts[-1][1]
        for a, b in zip(pts, pts[1:]):
            if a[0] <= t <= b[0]:
                return a[1] if b[0] - a[0] < EPS else \
                    a[1] + (b[1] - a[1]) * (t - a[0]) / (b[0] - a[0])
        return pts[-1][1]

    @property
    def tail_lane(self) -> float:
        return self.points[-1][1] if self.points else self.lane

    def end_pos(self) -> float:
        if self.kind == "dir":
            return max(0.0, min(6.0, self.lane + self.direction * self.width))
        return self.tail_lane if self.kind == "bar" else self.lane


def parse_elements(chart) -> list[Element]:
    els: list[Element] = []
    if isinstance(chart, dict) and "notes" in chart:
        meta = chart.get("meta") or {}
        bpm = float(meta.get("bpm") or 180.0)
        offset = float(meta.get("offset_ms") or 0.0)

        def beat_of(ms):
            return (ms - offset) * bpm / 60000.0

        for n in chart["notes"]:
            t, lane, typ = float(n["time_ms"]) / 1000.0, float(n["lane"]), n["type"]
            if typ == "long":
                conns = n.get("connections") or []
                if len(conns) >= 2:
                    pts = [(float(c["time_ms"]) / 1000.0, float(c["lane"]),
                            beat_of(float(c["time_ms"])), not c.get("hidden", False),
                            bool(c.get("flick", False)))
                           for c in conns]
                else:
                    pts = [(t, lane, beat_of(n["time_ms"]), True, False),
                           (float(n["end_ms"]) / 1000.0,
                            float(n.get("end_lane", lane)),
                            beat_of(float(n["end_ms"])), True, False)]
                els.append(Element(len(els), "bar", pts[0][0], pts[-1][0],
                                   pts[0][1], pts[0][2], pts[-1][2],
                                   points=pts,
                                   tail_flick=bool(n.get("end_flick"))))
            elif typ == "slide":
                d = -1 if str(n.get("direction", "left")).lower().startswith("l") else 1
                els.append(Element(len(els), "dir", t, t, lane,
                                   beat_of(n["time_ms"]), beat_of(n["time_ms"]),
                                   direction=d))
            elif typ in ("tap", "flick"):
                els.append(Element(len(els), typ, t, t, lane,
                                   beat_of(n["time_ms"]), beat_of(n["time_ms"])))
            else:
                raise ValueError(f"内部格式未知 type {typ!r}")
        return els

    parsed = ps.parse_chart(chart)
    if not parsed["bpm_lines"]:
        raise ValueError("谱面缺少 BPM 线，无法换算秒")
    sec = lambda b: ps.beat_to_seconds(parsed["bpm_lines"], b)  # noqa: E731
    for el in parsed["singles"]:
        b = float(el["beat"])
        els.append(Element(len(els), "flick" if el.get("flick") else "tap",
                           sec(b), sec(b), float(el["lane"]), b, b))
    for el in parsed["directionals"]:
        b = float(el["beat"])
        d = -1 if str(el.get("direction", "Left")).lower().startswith("l") else 1
        els.append(Element(len(els), "dir", sec(b), sec(b), float(el["lane"]),
                           b, b, direction=d,
                           width=float(el.get("width") or 1)))
    for el in parsed["bars"]:
        conns = sorted(el["connections"], key=lambda c: float(c["beat"]))
        pts = [(sec(float(c["beat"])), float(c["lane"]), float(c["beat"]),
                not c.get("hidden"), bool(c.get("flick"))) for c in conns]
        els.append(Element(len(els), "bar", pts[0][0], pts[-1][0], pts[0][1],
                           pts[0][2], pts[-1][2], points=pts,
                           tail_flick=pts[-1][4]))
    return els


# ---------------------------------------------------------------- 分组
@dataclass
class Group:
    t: float
    beat: float | None
    singles: list
    starts: list
    ends: list
    continuing: list
    nodes: list          # [(bar, lane)] 本拍可见中间节点

    @property
    def press_count(self) -> int:
        return len(self.singles) + len(self.starts) + len(self.ends) \
            + len(self.nodes)

    @property
    def demand(self) -> int:
        """手指需求：散音 + 全部活跃绿条（含贯穿）。"""
        return len(self.singles) + len(self.starts) + len(self.ends) \
            + len(self.continuing)

    def press_targets(self) -> list:
        """[(lane, role, element)] 本拍 press（P-01/P-02 预筛用）。"""
        out = [(e.lane, e.kind, e) for e in self.singles]
        out += [(e.lane, "bar_head", e) for e in self.starts]
        out += [(e.tail_lane, "bar_tail_flick" if e.tail_flick else "bar_tail", e)
                for e in self.ends]
        out += [(lane, "bar_node", b) for b, lane in self.nodes]
        return out


def build_groups(els: list[Element]) -> list[Group]:
    bars = sorted((e for e in els if e.kind == "bar"), key=lambda e: e.t0)
    raw: dict[int, dict] = {}

    def slot(t):
        return raw.setdefault(round(t * 2000),
                              {"t": t, "singles": [], "starts": [], "ends": []})

    for e in els:
        if e.kind == "bar":
            slot(e.t0)["starts"].append(e)
            slot(e.t1)["ends"].append(e)
        else:
            slot(e.t0)["singles"].append(e)
    groups = []
    active: list[Element] = []
    bi = 0
    for key in sorted(raw):
        g = raw[key]
        t = g["t"]
        while bi < len(bars) and bars[bi].t0 <= t + 1e-6:
            active.append(bars[bi])
            bi += 1
        active = [b for b in active if b.t1 >= t - 1e-6]
        start_ids = {e.eid for e in g["starts"]}
        end_ids = {e.eid for e in g["ends"]}
        continuing = [b for b in active
                      if b.eid not in start_ids and b.eid not in end_ids
                      and b.t0 < t - 1e-6 and b.t1 > t + 1e-6]
        nodes = []
        for b in continuing:
            for pt, lane, _beat, visible, _fl in b.points[1:-1]:
                if visible and abs(pt - t) < 6e-4:
                    nodes.append((b, lane))
        beat = None
        for e in g["singles"] + g["starts"]:
            beat = e.beat0
            break
        if beat is None and g["ends"]:
            beat = g["ends"][0].beat1
        groups.append(Group(t, beat, g["singles"], g["starts"], g["ends"],
                            continuing, nodes))
    return groups


def _same_side(a: float, b: float) -> bool:
    return (a < 2.5 and b < 2.5) or (a > 3.5 and b > 3.5)


def _finding(rule, severity, t, beat, lanes, detail, family=None):
    return {"rule": rule, "severity": severity, "t_s": round(t, 3),
            "beat": round(beat, 3) if beat is not None else None,
            "lanes": [round(float(x), 2) for x in lanes],
            "detail": detail, "advice": ADVICE[rule],
            "_family": family or rule}


# ---------------------------------------------------------------- DP
@dataclass
class State:
    cost: float
    assign: tuple
    pos: tuple
    last: tuple
    last_press: tuple
    recover_until: tuple
    parent: int = -1
    choice: tuple = ()       # 本组 new_items 的手别
    events: tuple = ()       # 本组 (kind, lanes, roles)


def _bar_soft_cost(bar: Element) -> float:
    cost, prev_sign = 0.0, 0
    for a, b in zip(bar.points, bar.points[1:]):
        dl, dt = b[1] - a[1], b[0] - a[0]
        if dt > EPS and abs(dl) > EPS:
            rate = abs(dl) / dt
            if rate > 35.0:      # 轨迹速率只软罚（判定宽容，官谱 p99>120）
                cost += min(3.0, (rate - 35.0) * 0.02)
            sign = 1 if dl > 0 else -1
            if prev_sign and sign != prev_sign and abs(dl) >= 1.0:
                cost += 0.3      # 折返
            prev_sign = sign
    return cost


def _solve(groups, mode):
    forbid_poison = mode == "strict"
    forbid_hard = mode in ("strict", "physical")
    init = State(0.0, (), HOME, (-math.inf,) * 2, (-math.inf,) * 2,
                 (-math.inf,) * 2)
    layers = [[init]]
    cur = [init]
    for g in groups:
        new_items = g.singles + g.starts
        end_ids = {b.eid for b in g.ends}
        fixed_template = [(b, "bar_tail" if b.eid in end_ids else "bar_hold",
                           b.lane_at(g.t)) for b in g.continuing + g.ends]
        nxt = []
        for si, st in enumerate(cur):
            assign_map = dict(st.assign)
            fixed = {0: [], 1: []}
            ok = True
            for b, role, lane in fixed_template:
                hand = assign_map.get(b.eid)
                if hand is None:
                    ok = False
                    break
                fixed[hand].append((lane, b, role))
            if not ok:
                continue
            for mask in range(1 << len(new_items)):
                targets = {0: list(fixed[0]), 1: list(fixed[1])}
                choice = []
                for i, e in enumerate(new_items):
                    hand = (mask >> i) & 1
                    choice.append(hand)
                    targets[hand].append(
                        (e.lane, e, "bar_head" if e.kind == "bar" else e.kind))
                cost, events, bad = st.cost, [], False
                new_pos, new_last = list(st.pos), list(st.last)
                new_press, new_recover = list(st.last_press), list(st.recover_until)
                engaged = {}
                for hand in (0, 1):
                    tg = targets[hand]
                    if not tg:
                        continue
                    engaged[hand] = tg[0][0]
                    if len(tg) > 1:
                        if forbid_hard:
                            bad = True
                            break
                        cost += COST_OVERFLOW * (len(tg) - 1)
                        events.append(("overflow", [x[0] for x in tg],
                                       [x[2] for x in tg]))
                    press_tg = [x for x in tg if x[2] != "bar_hold"]
                    lane, el, role = press_tg[0] if press_tg else tg[0]
                    holding = any(x[2] in ("bar_hold", "bar_head") for x in tg)
                    if role == "bar_hold":
                        new_pos[hand] = lane
                    else:
                        idle = g.t - st.last[hand]
                        if idle <= IDLE_RESET_S and math.isfinite(st.last[hand]):
                            dist = abs(lane - st.pos[hand])
                            v = dist / max(idle, 1e-3)
                            if dist > 2.0 and v > VMAX_HARD:
                                if forbid_hard:
                                    bad = True
                                    break
                                cost += COST_HARD + (v - VMAX_HARD)
                                events.append(("speed_hard", [lane], [role]))
                            elif v > VMAX_SOFT:
                                cost += (v - VMAX_SOFT) ** 2 * 0.01
                            cost += dist * 0.02
                        if role in ("tap", "flick", "dir", "bar_head"):
                            if g.t - st.last_press[hand] < MIN_INTERVAL_HARD:
                                if forbid_hard:
                                    bad = True
                                    break
                                cost += COST_HARD
                                events.append(("interval_hard", [lane], [role]))
                            if g.t < st.recover_until[hand]:
                                cost += (st.recover_until[hand] - g.t) * 30.0
                            new_press[hand] = g.t
                        new_pos[hand] = lane if holding else el.end_pos()
                        if el.kind == "bar" and role == "bar_head":
                            cost += _bar_soft_cost(el)
                        if el.kind in ("flick", "dir") or \
                                (role == "bar_tail" and el.tail_flick):
                            new_recover[hand] = g.t + FLICK_RECOVERY
                        if el.kind == "dir" and ((el.lane < 3 and el.direction > 0)
                                                 or (el.lane > 3 and el.direction < 0)):
                            cost += 2.0
                        new_last[hand] = g.t
                    if hand == 0 and lane > 3:
                        cost += (lane - 3) * 0.5
                    if hand == 1 and lane < 3:
                        cost += (3 - lane) * 0.5
                if bad:
                    continue
                if len(engaged) == 2:
                    ll, lr = engaged[0], engaged[1]
                    roles = [targets[0][0][2], targets[1][0][2]]
                    same_side = _same_side(ll, lr) and abs(ll - lr) <= 2.0 + EPS
                    crossing = ll > lr + 0.5
                    if same_side or crossing:
                        if forbid_poison:
                            continue
                        if crossing and not same_side:
                            cost += COST_CROSSING
                            kind = "crossing"
                        else:
                            cost += COST_POISON
                            kind = "same_side"
                        events.append((kind, [ll, lr], roles))
                    sep = abs(ll - lr)
                    if sep < 1.5:
                        cost += (1.5 - sep) * 5.0
                new_assign = {eid: h for eid, h in assign_map.items()
                              if eid not in end_ids}
                for i, e in enumerate(g.starts):
                    new_assign[e.eid] = choice[len(g.singles) + i]
                nxt.append(State(cost, tuple(sorted(new_assign.items())),
                                 tuple(new_pos), tuple(new_last),
                                 tuple(new_press), tuple(new_recover),
                                 parent=si, choice=tuple(choice),
                                 events=tuple(events)))
        if not nxt:
            return None, layers
        buckets = defaultdict(list)
        for s in nxt:
            key = (s.assign, round(s.pos[0] * 2), round(s.pos[1] * 2))
            buckets[key].append(s)
        pruned = []
        for states in buckets.values():
            states.sort(key=lambda s: s.cost)
            pruned.extend(states[:3])
        cur = sorted(pruned, key=lambda s: s.cost)[:BEAM]
        layers.append(cur)
    return (min(cur, key=lambda s: s.cost) if cur else None), layers


def _reconstruct(final, layers, groups):
    """回溯最优路径 -> (events [(group, kind, lanes, roles)], hand_of_eid)"""
    path = []
    idx = layers[-1].index(final)
    for li in range(len(layers) - 1, 0, -1):
        st = layers[li][idx]
        path.append((groups[li - 1], st))
        idx = st.parent
    path.reverse()
    events, hand_of = [], {}
    for g, st in path:
        for kind, lanes, roles in st.events:
            events.append((g, kind, lanes, roles))
        for e, hand in zip(g.singles + g.starts, st.choice):
            hand_of[e.eid] = hand
    return events, hand_of


# ---------------------------------------------------------------- 局部预筛
def _static_findings(els, groups):
    out = []
    bars = [e for e in els if e.kind == "bar"]
    singles = sorted((e for e in els if e.kind != "bar"), key=lambda e: e.t0)
    for g in groups:
        targets = g.press_targets()
        if g.press_count >= 3:
            out.append(_finding("P-01", "HARD", g.t, g.beat,
                                [x[0] for x in targets],
                                f"同拍 {g.press_count} press（含绿条头/节点/尾）",
                                family="demand"))
        elif g.demand > 2:
            out.append(_finding("P-04", "HARD", g.t, g.beat,
                                [x[0] for x in targets],
                                "双绿锁定+散音，手指需求 3", family="demand"))
        if len(targets) == 2:
            (la, ra, ea), (lb, rb, eb) = targets
            span = abs(la - lb)
            if span < 1.5:
                # 校准：含 bar_node 的 span1 降 AVOID（锁指已在轨迹上，
                # 官谱综合谱 306 有 dir+node span1 一处）；两颗散音/
                # 头/尾 span1 仍 HARD（清单 P-02）。
                has_node = "bar_node" in (ra, rb)
                out.append(_finding(
                    "P-02", "AVOID" if has_node else "HARD", g.t, g.beat,
                    [la, lb], f"span{span:g} 双押（{ra}+{rb}）",
                    family="same_side"))
            elif span <= 2.0 + EPS and _same_side(la, lb):
                plus = any(r in ("bar_tail", "bar_tail_flick", "flick", "dir")
                           for r in (ra, rb))
                rule = "P-05" if any(r.startswith("bar_tail")
                                     for r in (ra, rb)) else "P-02"
                out.append(_finding(
                    rule, "AVOID+" if plus else "AVOID", g.t, g.beat,
                    [la, lb], f"同侧小跨度双押 span{span:g}（{ra}+{rb}）",
                    family="same_side"))
        # P-06(c) 双方向键相向
        dirs = [e for e in g.singles if e.kind == "dir"]
        if len(dirs) == 2:
            a, b = sorted(dirs, key=lambda e: e.lane)
            if a.direction > 0 and b.direction < 0:
                span = b.lane - a.lane
                if span <= 3:
                    out.append(_finding(
                        "P-06", "HARD" if span <= 2 else "AVOID", g.t, g.beat,
                        [a.lane, b.lane], f"双方向键相向甩 span{span:g}"))
        # P-06(d) 方向键甩向 2 轨内有另一 press/锁指
        for e in dirs:
            for lane, role, _el in targets:
                if lane == e.lane and role == "dir":
                    continue
                if 0 < (lane - e.lane) * e.direction <= 2:
                    out.append(_finding(
                        "P-06", "AVOID", g.t, g.beat, [e.lane, lane],
                        "方向键甩向内有另一颗/锁指"))
                    break
            else:
                for b in g.continuing:
                    if 0 < (b.lane_at(g.t) - e.lane) * e.direction <= 2:
                        out.append(_finding(
                            "P-06", "AVOID", g.t, g.beat,
                            [e.lane, b.lane_at(g.t)], "方向键甩向被锁绿条"))
                        break
    # P-05 尾后紧接：校准后只保留尾粉版。清单字面「尾后≤0.5拍同侧
    # 紧接=AVOID」在官谱 EX 中位 31 处/谱（§6 期望 AVOID 中位 0-2），
    # 同手释放后接同侧散音是自然延续而非毒解；尾粉甩动回收期内
    # 同侧紧接才是真冲突（阶段5 §9.1）。
    for b in bars:
        if not b.tail_flick:
            continue
        for e in singles:
            if e.t0 <= b.t1 + EPS:
                continue
            if e.t0 - b.t1 > 0.25:
                break
            dbeat = (e.beat0 - b.beat1) if None not in (e.beat0, b.beat1) else None
            if dbeat is not None and not (0 < dbeat <= 0.25):
                continue
            if _same_side(b.tail_lane, e.lane) and abs(e.lane - b.tail_lane) <= 2:
                out.append(_finding(
                    "P-05", "AVOID+", e.t0, e.beat0,
                    [b.tail_lane, e.lane],
                    "尾粉后 ≤0.25 拍同侧紧接（甩尾回收不够）",
                    family="tail_follow"))
    # P-03(b)/P-11 双绿重叠
    bars_sorted = sorted(bars, key=lambda e: e.t0)
    for i, a in enumerate(bars_sorted):
        for b in bars_sorted[i + 1:]:
            if b.t0 > a.t1 + EPS:
                break
            lo, hi = max(a.t0, b.t0), min(a.t1, b.t1)
            if hi - lo < 1e-6:
                continue
            sample_ts = {lo, hi}
            for bar in (a, b):
                sample_ts.update(p[0] for p in bar.points if lo <= p[0] <= hi)
            dists = [abs(a.lane_at(t) - b.lane_at(t)) for t in sample_ts]
            min_dist = min(dists)
            head_order = a.lane_at(lo) - b.lane_at(lo)
            tail_order = a.lane_at(hi) - b.lane_at(hi)
            if head_order * tail_order < -EPS:
                # 交叉时刻附近有散音 -> HARD
                cross_t = min(sample_ts,
                              key=lambda t: abs(a.lane_at(t) - b.lane_at(t)))
                near = any(abs(e.t0 - cross_t) <= 0.2 for e in singles)
                out.append(_finding(
                    "P-03", "HARD" if near else "AVOID", cross_t,
                    a.beat0, [a.lane_at(cross_t), b.lane_at(cross_t)],
                    "双绿轨迹交叉" + ("且交叉点附近有散音" if near else ""),
                    family="green_cross"))
            elif min_dist <= 1.0 + EPS:
                out.append(_finding(
                    "P-11", "HARD" if min_dist < EPS else "AVOID", lo,
                    a.beat0, [a.lane_at(lo), b.lane_at(lo)],
                    f"双绿重叠最小轨距 {min_dist:g}", family="green_close"))
    # P-12 跨屏绿条
    for b in bars:
        disp = abs(b.tail_lane - b.lane)
        if disp >= 5:
            out.append(_finding("P-12", "AVOID", b.t0, b.beat0,
                                [b.lane, b.tail_lane], f"绿条横移 {disp:g} 轨"))
        elif disp >= 4:
            out.append(_finding("P-12", "CAUTION", b.t0, b.beat0,
                                [b.lane, b.tail_lane], f"绿条横移 {disp:g} 轨"))
    # P-14 近同时押同侧（间隔 (0,0.125] 拍靠あんみつ糊）
    for a, b in zip(singles, singles[1:]):
        if a.beat0 is None or b.beat0 is None:
            continue
        db = b.beat0 - a.beat0
        if 0 < db <= 0.125 + EPS and _same_side(a.lane, b.lane) \
                and abs(a.lane - b.lane) <= 2:
            out.append(_finding("P-14", "AVOID", b.t0, b.beat0,
                                [a.lane, b.lane],
                                f"近同时押间隔 {db:g} 拍同侧，靠糊押才可解"))
    # P-07 纵连 run / 邻轨交互（散音序列）
    press = [(e.t0, e.beat0, e.lane, e) for e in singles]
    by_lane = defaultdict(list)
    for item in press:
        by_lane[round(item[2])].append(item)
    for lane, items in by_lane.items():
        run = [items[0]]
        for prev, cur in zip(items, items[1:]):
            db = (cur[1] - prev[1]) if None not in (cur[1], prev[1]) else 9
            if db <= 0.5 + EPS:
                run.append(cur)
            else:
                if len(run) >= 4:
                    gaps = [y[1] - x[1] for x, y in zip(run, run[1:])]
                    if max(gaps) <= 0.25 + EPS:
                        out.append(_finding(
                            "P-07", "AVOID", run[0][0], run[0][1], [lane],
                            f"16分纵连 {len(run)} 连"))
                run = [cur]
        if len(run) >= 4:
            gaps = [y[1] - x[1] for x, y in zip(run, run[1:])]
            if max(gaps) <= 0.25 + EPS:
                out.append(_finding("P-07", "AVOID", run[0][0], run[0][1],
                                    [lane], f"16分纵连 {len(run)} 连"))
    run = [press[0]] if press else []
    for prev, cur in zip(press, press[1:]):
        db = (cur[1] - prev[1]) if None not in (cur[1], prev[1]) else 9
        if db <= 0.25 + EPS and abs(cur[2] - prev[2]) == 1:
            run.append(cur)
        else:
            if len(run) >= 4:
                out.append(_finding("P-07", "AVOID", run[0][0], run[0][1],
                                    [run[0][2], run[1][2]],
                                    f"邻轨快速交互 {len(run)} 颗"))
            run = [cur]
    if len(run) >= 4:
        out.append(_finding("P-07", "AVOID", run[0][0], run[0][1],
                            [run[0][2], run[1][2]], f"邻轨快速交互 {len(run)} 颗"))
    return out


# ---------------------------------------------------------------- 路径派生
def _path_findings(els, groups, events, hand_of, difficulty):
    out = []
    param = PARAMS[difficulty]
    for g, kind, lanes, roles in events:
        if kind == "crossing":
            out.append(_finding("P-03", "HARD", g.t, g.beat, lanes,
                                f"被迫交叉手（{roles}）", family="crossing"))
        elif kind == "same_side":
            if any(r.startswith("bar_tail") for r in roles):
                rule, sev = "P-05", "AVOID+"
            elif any(r.startswith("bar") for r in roles):
                rule, sev = "P-04", "AVOID"
            else:
                rule, sev = "P-02", "AVOID"
            out.append(_finding(rule, sev, g.t, g.beat, lanes,
                                f"同侧小跨度（{roles}）", family="same_side"))
        elif kind == "overflow":
            out.append(_finding("P-04", "HARD", g.t, g.beat, lanes,
                                f"多指需求（{roles}）", family="demand"))
        elif kind == "speed_hard":
            out.append(_finding("P-08", "HARD", g.t, g.beat, lanes,
                                "单手移动超物理速度线", family="speed"))
        elif kind == "interval_hard":
            out.append(_finding("P-09", "HARD", g.t, g.beat, lanes,
                                "同手间隔超物理线", family="interval"))
    # 手部动作序列（散音+绿条头/尾）
    actions = {0: [], 1: []}
    for e in els:
        hand = hand_of.get(e.eid)
        if hand is None:
            continue
        if e.kind == "bar":
            actions[hand].append((e.t0, e.beat0, e.lane, "bar_head", e))
            actions[hand].append((e.t1, e.beat1,
                                  e.tail_lane, "bar_tail", e))
        else:
            actions[hand].append((e.t0, e.beat0, e.lane, e.kind, e))
    for hand in (0, 1):
        seq = sorted(actions[hand])
        # P-09 连抗链 / P-08 大位移 / P-06(b) 粉键接绿条头
        chain = 1
        for (ta, ba, la, ka, _ea), (tb, bb, lb, kb, _eb) in zip(seq, seq[1:]):
            dt = tb - ta
            db = (bb - ba) if None not in (ba, bb) else None
            if db is not None and db <= 0.25 + EPS and ka != "bar_tail":
                chain += 1
                if ka in ("flick", "dir"):
                    out.append(_finding(
                        "P-06", "AVOID", tb, bb, [la, lb],
                        "粉键/方向键后同手 ≤0.25 拍连抗（回收不够）",
                        family="flick_chain"))
            else:
                if chain >= 3:
                    out.append(_finding("P-09", "AVOID", ta, ba, [la],
                                        f"单手连抗链 {chain} 颗",
                                        family="chain"))
                chain = 1
            if ka == "flick" and kb == "bar_head" and db is not None \
                    and db <= 0.5 + EPS and abs(lb - la) <= 2:
                out.append(_finding(
                    "P-06", "AVOID+" if db <= 0.25 + EPS else "AVOID",
                    tb, bb, [la, lb], "粉键紧接同侧绿条头",
                    family="flick_green_head"))
            if db is not None and 0 < db <= 0.5 + EPS and ka != "bar_tail":
                disp = abs(lb - la)
                if disp >= 4:
                    out.append(_finding("P-08", "AVOID", tb, bb, [la, lb],
                                        f"≤0.5拍单手位移 {disp:g} 轨",
                                        family="disp"))
                elif disp >= 3:
                    out.append(_finding("P-08", "CAUTION", tb, bb, [la, lb],
                                        f"≤0.5拍单手位移 {disp:g} 轨",
                                        family="disp"))
            if 0 < dt < param["dt_min"] and ka in ("tap", "flick", "dir") \
                    and kb in ("tap", "flick", "dir", "bar_head"):
                out.append(_finding(
                    "P-09", "CAUTION", tb, bb, [la, lb],
                    f"同手间隔 {dt:.3f}s < dt_min {param['dt_min']}s",
                    family="dt_min"))
        if chain >= 3 and seq:
            out.append(_finding("P-09", "AVOID", seq[-1][0], seq[-1][1],
                                [seq[-1][2]], f"单手连抗链 {chain} 颗",
                                family="chain"))
        # P-13 中线往返
        crossings = []
        for (ta, ba, la, _ka, _), (tb, bb, lb, _kb, _) in zip(seq, seq[1:]):
            if (la - 3) * (lb - 3) < 0 and ba is not None and bb is not None:
                crossings.append(bb)
        for i in range(len(crossings) - 1):
            if crossings[i + 1] - crossings[i] <= 2.0:
                out.append(_finding("P-13", "CAUTION", 0, crossings[i], [3],
                                    "同手 2 拍内跨中线往返", family="center"))
                break
    # P-10 交互列
    singles = sorted((e for e in els if e.kind in ("tap", "flick")),
                     key=lambda e: e.t0)
    run = []
    for e in singles:
        if run and e.beat0 is not None and run[-1].beat0 is not None \
                and 0 < e.beat0 - run[-1].beat0 <= 0.25 + EPS \
                and hand_of.get(e.eid) != hand_of.get(run[-1].eid):
            run.append(e)
        else:
            if len(run) >= 6:
                out.append(_interaction_finding(run, hand_of))
            run = [e]
    if len(run) >= 6:
        out.append(_interaction_finding(run, hand_of))
    out = [f for f in out if f is not None]
    # P-15 压力叠加窗（2 拍窗，锚定 group beat）
    out.extend(_pressure_windows(els, groups, out))
    return out


def _interaction_finding(run, hand_of):
    disps = []
    for hand in (0, 1):
        lanes = [e.lane for e in run if hand_of.get(e.eid) == hand]
        disps += [abs(b - a) for a, b in zip(lanes, lanes[1:])]
    if disps and max(disps) >= 3:
        return _finding("P-10", "AVOID", run[0].t0, run[0].beat0,
                        [run[0].lane], f"交互列 {len(run)} 颗内单手位移≥3轨",
                        family="interaction")
    if sum(1 for d in disps if d >= 2) >= 2:
        return _finding("P-10", "CAUTION", run[0].t0, run[0].beat0,
                        [run[0].lane], f"交互列 {len(run)} 颗内位移不规则",
                        family="interaction")
    return None


def _pressure_windows(els, groups, existing):
    """2 拍窗压力类计数：密度/锁手/粉键方向键/大跨度代理/窗内已有毒。
    合并重叠窗只报峰值段，避免逐窗刷屏。"""
    import bisect
    beats = [g for g in groups if g.beat is not None]
    if not beats:
        return []
    beat_vals = [g.beat for g in beats]
    press_pref = [0]
    flick_pref = [0]
    lock_pref = [0]
    for g in beats:
        press_pref.append(press_pref[-1] + g.press_count)
        flick_pref.append(flick_pref[-1] + any(
            e.kind in ("flick", "dir") for e in g.singles))
        lock_pref.append(lock_pref[-1] + bool(
            g.starts or g.ends or g.continuing))
    poison_beats = sorted(f["beat"] for f in existing
                           if f["beat"] is not None
                           and f["severity"] in ("AVOID", "AVOID+", "HARD"))
    windows = []
    for i, g in enumerate(beats):
        lo, hi = g.beat, g.beat + 2.0
        j = bisect.bisect_left(beat_vals, hi)
        classes = 0
        if press_pref[j] - press_pref[i] >= 12:
            classes += 1                      # 高密度（2拍≥12 press）
        if lock_pref[j] - lock_pref[i]:
            classes += 1                      # 锁手
        if flick_pref[j] - flick_pref[i]:
            classes += 1                      # 粉键/方向键
        lanes = [lane for x in beats[i:j]
                 for lane, _r, _e in x.press_targets()]
        if lanes and max(lanes) - min(lanes) >= 5:
            classes += 1                      # 大跨度/位移代理
        k = bisect.bisect_left(poison_beats, lo)
        if k < len(poison_beats) and poison_beats[k] < hi:
            classes += 1                      # 窗内已有毒
        if classes >= 3:
            windows.append((lo, classes, g.t))
    out, i = [], 0
    while i < len(windows):
        j = i
        peak = windows[i]
        while j + 1 < len(windows) and windows[j + 1][0] - windows[j][0] <= 2.0:
            j += 1
            peak = max(peak, windows[j], key=lambda w: w[1])
        sev = "AVOID" if peak[1] >= 4 else "CAUTION"
        out.append(_finding("P-15", sev, peak[2], peak[0], [],
                            f"2拍窗叠加 {peak[1]} 类压力", family="pressure"))
        i = j + 1
    return out


def _dedup(findings):
    """同 family 同拍（±0.01s）只留最高严重度一条，防静态+路径重复计数。"""
    best = {}
    for f in findings:
        key = (f["_family"], round(f["t_s"] * 50))
        if key not in best or SEV_RANK[f["severity"]] > \
                SEV_RANK[best[key]["severity"]]:
            best[key] = f
    out = sorted(best.values(), key=lambda f: (f["t_s"], -SEV_RANK[f["severity"]]))
    for f in out:
        f.pop("_family", None)
    return out


def check_chart(chart, difficulty: str | None = None) -> dict:
    if difficulty is None and isinstance(chart, dict):
        difficulty = str((chart.get("meta") or {}).get("difficulty")
                         or "EXPERT").upper()
    difficulty = (difficulty or "EXPERT").upper()
    if difficulty not in PARAMS:
        difficulty = "EXPERT"
    els = parse_elements(chart)
    groups = build_groups(els)
    strict, _ = _solve(groups, "strict")
    physical, phys_layers = _solve(groups, "physical")
    if physical is not None:
        final, layers, basis = physical, phys_layers, "physical"
    else:
        final, layers = _solve(groups, "relaxed")
        basis = "relaxed"
    events, hand_of = _reconstruct(final, layers, groups) if final else ([], {})
    findings = _dedup(_static_findings(els, groups)
                      + _path_findings(els, groups, events, hand_of, difficulty))
    counts = Counter(f["severity"] for f in findings)
    rule_counts = Counter(f["rule"] for f in findings
                          if f["severity"] != "CAUTION")
    doubles = sum(1 for g in groups if g.press_count == 2)
    avoid = counts.get("AVOID", 0) + counts.get("AVOID+", 0)
    param = PARAMS[difficulty]
    avoid_share = avoid / doubles if doubles else 0.0
    caution_share = counts.get("CAUTION", 0) / len(groups) if groups else 0.0
    reasons = []
    if counts.get("HARD", 0):
        reasons.append(f"HARD {counts['HARD']} 处（零容忍）")
    if counts.get("AVOID+", 0):
        reasons.append(f"AVOID+ {counts['AVOID+']} 处（零预算）")
    if avoid > param["avoid_max"]:
        reasons.append(f"AVOID {avoid} > 预算 {param['avoid_max']}")
    if avoid_share > param["avoid_share"]:
        reasons.append(f"AVOID 占双押组 {avoid_share:.2%} > {param['avoid_share']:.2%}")
    if caution_share > param["caution_share"]:
        reasons.append(f"CAUTION 占比 {caution_share:.1%} > {param['caution_share']:.0%}")
    # 毒段合并（1 秒内毒事件并段）
    segments = []
    for f in findings:
        if f["severity"] == "CAUTION":
            continue
        if segments and f["t_s"] - segments[-1]["end_s"] <= 1.0:
            segments[-1]["end_s"] = f["t_s"]
            segments[-1]["events"] += 1
            if f["rule"] not in segments[-1]["rules"]:
                segments[-1]["rules"].append(f["rule"])
        else:
            segments.append({"start_s": f["t_s"], "end_s": f["t_s"],
                             "beat": f["beat"], "events": 1,
                             "rules": [f["rule"]]})
    return {
        "difficulty": difficulty,
        "verdict": "PASS" if not reasons else "FAIL",
        "fail_reasons": reasons,
        "clean_solvable": strict is not None,
        "two_finger_solvable": physical is not None,
        "basis": basis,
        "cost": round(final.cost, 2) if final else None,
        "groups": len(groups),
        "double_groups": doubles,
        "press_events": sum(g.press_count for g in groups),
        "hard_count": counts.get("HARD", 0),
        "avoid_count": avoid,
        "avoid_plus_count": counts.get("AVOID+", 0),
        "caution_count": counts.get("CAUTION", 0),
        "avoid_share_of_doubles": round(avoid_share, 5),
        "caution_share_of_groups": round(caution_share, 5),
        "poison_total": counts.get("HARD", 0) + avoid,
        "poison_per_100_groups": round(
            100.0 * (counts.get("HARD", 0) + avoid) / len(groups), 3)
        if groups else None,
        "rule_counts": dict(sorted(rule_counts.items())),
        "segments": segments,
        "findings": findings,
    }


# ---------------------------------------------------------------- 批量 / CLI
def collect(path: Path, recursive: bool = True):
    if path.is_file():
        files = [path]
    elif path.is_dir():
        files = sorted(path.rglob("*.json") if recursive else path.glob("*.json"))
    else:
        raise FileNotFoundError(f"路径不存在：{path}")
    records, skipped = [], []
    for f in files:
        if f.name == "manifest.json":
            continue
        try:
            chart = json.loads(f.read_text(encoding="utf-8"))
            diff = ps.infer_difficulty(f)
            result = check_chart(chart, None if diff == "UNKNOWN" else diff)
        except (ValueError, KeyError, TypeError, json.JSONDecodeError,
                UnicodeDecodeError) as e:
            skipped.append({"file": str(f), "reason": str(e)})
            continue
        records.append({"file": str(f), **result})
    return records, skipped


def summarize(records):
    by_diff = defaultdict(list)
    for r in records:
        by_diff[r["difficulty"]].append(r)
    out = {}
    for diff in sorted(by_diff, key=lambda d: DIFFICULTIES.index(d)
                       if d in DIFFICULTIES else 99):
        recs = by_diff[diff]
        avoids = sorted(r["avoid_count"] for r in recs)
        hards = sorted(r["hard_count"] for r in recs)
        rules = Counter()
        for r in recs:
            rules.update(r["rule_counts"])
        out[diff] = {
            "charts": len(recs),
            "pass_charts": sum(r["verdict"] == "PASS" for r in recs),
            "clean_solvable_charts": sum(r["clean_solvable"] for r in recs),
            "two_finger_solvable_charts":
                sum(r["two_finger_solvable"] for r in recs),
            "hard_total": sum(hards),
            "hard_median": hards[len(hards) // 2],
            "charts_with_hard": sum(1 for h in hards if h),
            "avoid_total": sum(avoids),
            "avoid_median": avoids[len(avoids) // 2],
            "avoid_max": avoids[-1],
            "caution_share_median": sorted(
                r["caution_share_of_groups"] for r in recs)[len(recs) // 2],
            "rule_counts": dict(sorted(rules.items())),
        }
    return out


def render_md(records, summary, max_findings):
    lines = ["# 双指可解性检查（毒配置清单 P-01..P-15）", "",
             "| 难度 | 谱数 | PASS | 干净可解 | 双指可解 | HARD总/中位/有HARD谱 | AVOID总/中位/最大 |",
             "|---|---:|---:|---:|---:|---|---|"]
    for diff, s in summary.items():
        lines.append(
            f"| {diff} | {s['charts']} | {s['pass_charts']} | "
            f"{s['clean_solvable_charts']} | {s['two_finger_solvable_charts']} | "
            f"{s['hard_total']}/{s['hard_median']}/{s['charts_with_hard']} | "
            f"{s['avoid_total']}/{s['avoid_median']}/{s['avoid_max']} |")
    lines.append("")
    for r in records:
        lines.append(f"## {r['file']}（{r['difficulty']}）{r['verdict']}")
        lines.append(f"- clean={r['clean_solvable']} two_finger="
                     f"{r['two_finger_solvable']} HARD={r['hard_count']} "
                     f"AVOID={r['avoid_count']}（+{r['avoid_plus_count']}）"
                     f" CAUTION={r['caution_count']} "
                     f"rules={r['rule_counts']}")
        if r["fail_reasons"]:
            lines.append(f"- FAIL: {'；'.join(r['fail_reasons'])}")
        shown = [f for f in r["findings"] if f["severity"] != "CAUTION"]
        for f in shown[:max_findings]:
            lines.append(f"  - [{f['severity']}] {f['rule']} beat={f['beat']} "
                         f"t={f['t_s']}s lanes={f['lanes']} {f['detail']}"
                         f" → {f['advice']}")
        if len(shown) > max_findings:
            lines.append(f"  - …另 {len(shown) - max_findings} 处毒")
        lines.append("")
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="双指可解性求解器（毒配置检查）")
    ap.add_argument("path", help="谱面 JSON 文件或目录")
    ap.add_argument("--format", choices=("md", "json"), default="md")
    ap.add_argument("--recursive", action=argparse.BooleanOptionalAction,
                    default=True)
    ap.add_argument("--difficulty", choices=DIFFICULTIES, default=None,
                    help="统一指定难度（预算口径）")
    ap.add_argument("--max-findings", type=int, default=20)
    ap.add_argument("-o", "--output", default=None)
    args = ap.parse_args(argv)
    try:
        if args.difficulty and Path(args.path).is_file():
            chart = json.loads(Path(args.path).read_text(encoding="utf-8"))
            records = [{"file": args.path,
                        **check_chart(chart, args.difficulty)}]
            skipped = []
        else:
            records, skipped = collect(Path(args.path), recursive=args.recursive)
    except FileNotFoundError as e:
        print(str(e), file=sys.stderr)
        return 2
    if not records:
        print(f"没有可检查的谱面（跳过 {len(skipped)} 个）", file=sys.stderr)
        for s in skipped:
            print(f"  跳过 {s['file']}：{s['reason']}", file=sys.stderr)
        return 2
    summary = summarize(records)
    if args.format == "json":
        text = json.dumps({"summary": summary, "charts": records,
                           "skipped": skipped}, ensure_ascii=False, indent=2)
    else:
        text = render_md(records, summary, args.max_findings)
        if skipped:
            text += "\n跳过：\n" + "\n".join(
                f"- `{s['file']}`：{s['reason']}" for s in skipped) + "\n"
    if args.output:
        Path(args.output).write_text(text + "\n", encoding="utf-8")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
