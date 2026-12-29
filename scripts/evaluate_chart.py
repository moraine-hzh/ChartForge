#!/usr/bin/env python3
"""ChartForge 谱面评估脚本骨架。

输入：
  1. 生成谱 JSON（ChartForge 内部格式）：
     {"meta": {"title": "", "bpm": 180, "offset_ms": 0, "difficulty": "EXPERT"},
      "notes": [{"time_ms": 1234, "lane": 3, "type": "tap"},
                {"time_ms": 2000, "lane": 2, "type": "long",
                 "end_ms": 2600, "end_lane": 4, "end_flick": true},
                {"time_ms": 3000, "lane": 5, "type": "slide", "direction": "left"},
                {"time_ms": 4000, "lane": 3, "type": "flick"}]}
     lane 0-6（左到右）。也接受 Bestdori 格式数组（BPM/Single/Slide/Long/
     Directional，beat 换算成 ms，offset 需另行给出）。
  2. 官方谱参照，二选一：
     a. 官方谱 JSON（同上两种格式均可）——做完整的命中率/F1/分布对比；
     b. 官方谱统计 JSON：{"note_count": 871, "duration_s": 106.3,
        "difficulty": "EXPERT", "bpm": 148,
        "lane_hist": [..7 个数..], "type_ratio": {"tap": .7, ...}}（后两项可选）
        ——只能做密度/分布对比，命中率跳过。

输出：文本报告（命中率、P/R/F1、密度、轨道分布、类型占比、可玩性违规清单）。

计数口径（裁决 b，全项目统一）：
  主口径只数**按下事件**——tap/flick/方向滑键/长按头/非 hidden 节点/尾粉键；
  长按尾（松手）不计。另报一行**严格口径**（官方物量：长按头尾/节点各计 1），
  与官方音符数、NPS 目标带、密度比 0.9–1.1 合格线可比的是严格口径。

密度/NPS 口径（阶段 4 修尺子，与关卡 3 新口径统一，见
《关卡3校准验收报告》§1/§6 第 7–9 项）：
  生成侧 NPS = 严格事件数 ÷ 首末严格事件跨度 span_s（秒，不含首音前/
  末音后静默）；按下 NPS 同分母。官方侧 NPS = (官方音符数 − 6) ÷ 文档
  时长（−6 为每谱固定技能音符，生成器不生成；ref_notes 按官方谱对待，
  同样 −6、分母用其自身首末跨度）。density_ratio = 生成侧 ÷ 官方侧，
  合格线 0.9–1.1。NPS 目标带用上述新口径生成侧 NPS，锚点区间取
  density_model.NPS_ANCHOR_INTERVAL（与 note_select 参数表同步）。
  旧口径（两侧同用官方 cut 时长、官方未 −6，退化为总音符数之比）只保留
  为显式字段 density_ratio_legacy 供追溯旧数字，**不推荐引用**，更不能
  当关卡 3/阶段 4 结论。
  峰值密度：2 秒滑窗峰值 NPS（按下/严格各报）。峰值尺与生成侧统一
  （阶段 6 修复 G）：上限 = density_model.peak_cap_nps(难度, 均值)
  = min(分难度绝对上限, 均值×分难度倍率)，单一来源在
  src/chartforge/density_model.py。均值基数双报：主判定用谱面 meta
  里生成时存的 budget.peak_cap_nps（目标均值基数，与生成侧同一把
  尺查合规；meta 无 budget 时退到实际严格均值基数并标注），实际
  均值基数的上限与 peak/mean 比作形状诊断另报——实际均值低于目标
  （供给封顶）时后者会把密度不足重复惩罚，不作主判定。阶段 3 旧尺
  min(10, 均值×1.8) 只保留 peak_cap_legacy 字段追溯（它曾让阶段 5
  的 60 张谱 46 张「超上限」而生成尺下 0 张，EX/SP 顶格 10.0 是
  旧尺的绝对上限在饱和），不推荐引用。
  预测等级：唯一实现在 src/chartforge/difficulty_predict.predict_level，
  本模块只做薄封装（空谱/未知档位返回 None 的旧接口约定），不再复制
  四特征映射实现，免两份漂移（关卡 3 §6 第 8 项）。单向口径官方 ≥ 预测
  （预测 25 实际 25–26；报高或偏差 ≥2 级进差距清单）。

除 predict_level 需 src 的 difficulty_predict（依赖 numpy）外只依赖
标准库；density_model 顶层亦纯标准库（numpy 在其 song_features 内
惰性 import，本脚本不算特征）。用法：
  python evaluate_chart.py generated.json official.json [--tol-ms 50] [--md]
  python evaluate_chart.py generated.json "calibration:OUTSIDER RODEO:EXPERT"
  python evaluate_chart.py --selftest
"""
from __future__ import annotations

import argparse
import bisect
import json
import math
import sys
from collections import Counter
from pathlib import Path

# src 布局：difficulty_predict 在 src/chartforge/ 下。仿 gate3_report.py
# 把 src/ 塞进 sys.path（惰性 import 见 predict_level，本行只加路径不加载）。
_SRC = Path(__file__).resolve().parents[1] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

SKILL_NOTES = 6  # 每谱固定技能音符数，官方侧 NPS 先扣掉（生成器不生成）
DENSITY_PASS_LO, DENSITY_PASS_HI = 0.9, 1.1  # 密度比合格线（含端点）

# 各难度建议 NPS 目标（严格口径）与峰值尺：单一来源
# chartforge.density_model（锚点与 note_select.DIFFICULTIES 的
# nps_lo/nps_hi 同值，含阶段 5 EASY 0.8–1.5；旧表停在阶段 4 的
# EASY (0.7, 1.4) 已漂移，阶段 6 修复 G 收拢到 density_model）。
from chartforge.density_model import (  # noqa: E402
    NPS_ANCHOR_INTERVAL as NPS_TARGET,
    PEAK_ABS_CAP,
    PEAK_MEAN_MULT,
    PEAK_WINDOW_S,
    peak_cap_legacy,
    peak_cap_nps,
)
NOTE_TYPES = ("tap", "long", "slide", "flick")


# ---------------------------------------------------------------- 读谱
def _clamp_lane(lane) -> int:
    """lane 取整并钳到 0-6（半轨位置四舍五入，越界不让分布统计失真）。"""
    return max(0, min(6, int(round(float(lane)))))


def _bestdori_to_notes(chart: list, offset_ms: float = 0.0) -> list[dict]:
    """Bestdori 数组 -> 内部 notes。beat 按 BPM 线分段换算成 ms。"""
    bpm_lines = sorted((e["beat"], e["bpm"]) for e in chart if e.get("type") == "BPM")
    if not bpm_lines:
        raise ValueError("Bestdori 谱面缺少 BPM 线")
    if any(bpm == 0 for _, bpm in bpm_lines):
        raise ValueError("Bestdori 谱面 BPM 线含 0，无法换算时间")

    def beat_to_ms(beat: float) -> float:
        # 第一条 BPM 线的 beat 处 = offset_ms；之前的 beat 按首段 BPM 外推
        ms, prev_beat, prev_bpm = offset_ms, bpm_lines[0][0], bpm_lines[0][1]
        for b, bpm in bpm_lines[1:]:
            if beat <= b:
                break
            ms += (b - prev_beat) * 60000.0 / prev_bpm
            prev_beat, prev_bpm = b, bpm
        return ms + (beat - prev_beat) * 60000.0 / prev_bpm

    notes = []
    for e in chart:
        t = e.get("type")
        if t == "Single":
            notes.append({"time_ms": beat_to_ms(e["beat"]), "lane": _clamp_lane(e["lane"]),
                          "type": "flick" if e.get("flick") else "tap"})
        elif t == "Directional":
            direction = str(e.get("direction", "Left")).lower()
            notes.append({"time_ms": beat_to_ms(e["beat"]), "lane": _clamp_lane(e["lane"]),
                          "type": "slide",
                          "direction": direction if direction in ("left", "right") else "left",
                          "width": e.get("width", 1)})
        elif t in ("Slide", "Long"):
            conns = sorted(e.get("connections", []), key=lambda c: c["beat"])
            if len(conns) == 1:  # 退化成单节点：按 tap/flick 处理，不静默丢弃
                c = conns[0]
                notes.append({"time_ms": beat_to_ms(c["beat"]), "lane": _clamp_lane(c["lane"]),
                              "type": "flick" if c.get("flick") else "tap"})
            elif len(conns) >= 2:
                end_flick = bool(conns[-1].get("flick"))
                notes.append({"time_ms": beat_to_ms(conns[0]["beat"]),
                              "lane": _clamp_lane(conns[0]["lane"]), "type": "long",
                              "end_ms": beat_to_ms(conns[-1]["beat"]),
                              "end_lane": _clamp_lane(conns[-1]["lane"]),
                              "end_flick": end_flick, "tail_flick": end_flick,
                              # 保留全部节点：非 hidden 中间节点是判定点，
                              # note_events 会展开计数（与官方音符数口径一致）
                              "connections": [
                                  {"time_ms": beat_to_ms(c["beat"]),
                                   "lane": _clamp_lane(c["lane"]),
                                   "hidden": bool(c.get("hidden")),
                                   "flick": bool(c.get("flick"))}
                                  for c in conns]})
    return sorted(notes, key=lambda n: n["time_ms"])


def load_chart(path: str, offset_ms: float = 0.0) -> tuple[dict, list[dict]]:
    """返回 (meta, notes)。自动识别内部格式 / Bestdori 数组。"""
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, list):
        notes = _bestdori_to_notes(data, offset_ms)
        first_bpm = next((e["bpm"] for e in sorted(
            (x for x in data if x.get("type") == "BPM"), key=lambda x: x["beat"])), None)
        return ({"bpm": first_bpm} if first_bpm else {}), notes
    if not isinstance(data, dict) or "notes" not in data:
        raise ValueError("无法识别的谱面格式：既不是 Bestdori 数组，也没有 notes 字段")
    notes = sorted(data["notes"], key=lambda n: n["time_ms"])
    return data.get("meta", {}), notes


def note_events(notes: list[dict]) -> list[dict]:
    """展开成判定事件：长按拆头/尾，非 hidden 中间节点也算判定事件
    （官方音符数口径含尾判和节点）。"""
    events = []
    for n in notes:
        events.append({"time_ms": n["time_ms"], "lane": n["lane"], "type": n["type"]})
        if n["type"] == "long" and "end_ms" in n:
            for c in n.get("connections", [])[1:-1]:
                if not c.get("hidden"):
                    events.append({"time_ms": c["time_ms"], "lane": c["lane"],
                                   "type": "long_node"})
            tail_flick = n.get("end_flick", n.get("tail_flick"))
            events.append({"time_ms": n["end_ms"], "lane": n.get("end_lane", n["lane"]),
                           "type": "flick" if tail_flick else "long_tail"})
    return sorted(events, key=lambda e: e["time_ms"])


def press_events(notes: list[dict]) -> list[dict]:
    """按下事件（主口径，裁决 b）：note_events 去掉长按尾（松手不是按键）。

    尾带 flick 的尾事件 type 是 flick（滑动动作），保留；非 hidden 中间
    节点是判定点，保留。严格口径 = note_events 全量，另行报告。
    """
    return [e for e in note_events(notes) if e["type"] != "long_tail"]


def peak_nps(events: list[dict], window_s: float = 2.0) -> tuple[float, float]:
    """峰值密度：window_s 秒滑窗 [t, t+window) 内事件数峰值 / window_s。

    返回 (峰值 NPS, 峰值窗起始时刻 ms)；空谱返回 (0.0, 0.0)。
    上限判定走统一峰值尺 density_model.peak_cap_nps（分难度绝对
    上限/倍率），报告里对严格口径判定，均值基数双报见模块 docstring。
    """
    times = sorted(e["time_ms"] for e in events)
    if not times:
        return 0.0, 0.0
    window_ms = window_s * 1000.0
    best, best_t, j = 0, times[0], 0
    for i, t in enumerate(times):
        j = max(j, i)
        while j < len(times) and times[j] < t + window_ms:
            j += 1
        if j - i > best:
            best, best_t = j - i, t
    return best / window_s, best_t


# ---------------------------------------------------------------- 预测等级（单向口径）
# 唯一实现：src/chartforge/difficulty_predict.predict_level（四特征线性
# 映射、保守偏置、档位锚点都在那里）。阶段 4 前本模块复制了一份实现，
# 两份有漂移风险（关卡 3 §6 第 8 项），现删除复制、只留薄封装：
# 保留旧接口约定——空谱/未知档位返回 None（src 版抛 ValueError），
# 其余原样透传 src 的返回 dict。import 惰性化：difficulty_predict 依赖
# numpy，不调预测的评估路径（如只算密度）不必加载它。
_PREDICT_DIFFICULTIES = ("EASY", "NORMAL", "HARD", "EXPERT", "SPECIAL")


def predict_level(notes: list[dict], difficulty: str) -> dict | None:
    """从谱面本身预测小难度等级（单向口径：官方 ≥ 预测）。空谱/未知档位返回 None。

    实现委托 chartforge.difficulty_predict.predict_level，特征/系数以
    那边为准。返回含 predicted_level 与特征，供报告与校准验收用；
    与官方等级比对时 diff=官方-预测：0 精确、1 合格单向浮动、<0 报高、≥2 差距。
    """
    difficulty = str(difficulty or "").upper()
    if not notes or difficulty not in _PREDICT_DIFFICULTIES:
        return None
    from chartforge.difficulty_predict import predict_level as _predict_level
    return _predict_level(notes, difficulty)


# ---------------------------------------------------------------- 命中率 / F1
def match_events(gen: list[dict], ref: list[dict], tol_ms: float,
                 require_lane: bool = False) -> int:
    """一对一匹配，返回最大命中数。

    按时间升序处理生成事件，每个事件取容差窗口内最早的未用参照事件
    （区间点匹配的经典最优贪心）。注意不能取「最近」的参照：最近贪心会
    抢占后面事件唯一能匹配的参照，导致命中数偏少。require_lane 时按轨
    分组独立匹配。输入无需预排序。
    """
    if tol_ms < 0:
        raise ValueError("tol_ms 不能为负")
    def group(events):
        groups: dict = {}
        for e in events:
            groups.setdefault(e["lane"] if require_lane else None, []).append(e["time_ms"])
        for v in groups.values():
            v.sort()
        return groups
    gen_groups, ref_groups = group(gen), group(ref)
    hits = 0
    for key, gen_times in gen_groups.items():
        ref_times = ref_groups.get(key, [])
        # j 指向第一个还没过期（>= 当前窗口左界）的参照事件
        j = 0
        for gt in gen_times:
            while j < len(ref_times) and ref_times[j] < gt - tol_ms:
                j += 1
            if j < len(ref_times) and ref_times[j] <= gt + tol_ms:
                hits += 1
                j += 1  # 该参照已被占用
    return hits


def prf(hits: int, n_gen: int, n_ref: int) -> tuple[float, float, float]:
    if n_gen == 0 and n_ref == 0:
        return 1.0, 1.0, 1.0  # 两边都空 = 完全一致
    p = hits / n_gen if n_gen else 0.0
    r = hits / n_ref if n_ref else 0.0
    f1 = 2 * p * r / (p + r) if (p + r) else 0.0
    return p, r, f1


# ---------------------------------------------------------------- 分布指标
def lane_hist(events: list[dict]) -> list[float]:
    c = Counter(e["lane"] for e in events)
    total = sum(c.values()) or 1
    return [c.get(i, 0) / total for i in range(7)]


def js_divergence(p: list[float], q: list[float]) -> float:
    """Jensen-Shannon 散度（以 2 为底，0=完全相同，1=完全不同）。"""
    def kl(a, b):
        return sum(x * math.log2(x / y) for x, y in zip(a, b) if x > 0 and y > 0)
    m = [(x + y) / 2 for x, y in zip(p, q)]
    return 0.5 * kl(p, m) + 0.5 * kl(q, m)


def density_curve(events: list[dict], duration_s: float, bin_s: float = 2.0) -> list[float]:
    n_bins = max(1, math.ceil(duration_s / bin_s))
    bins = [0] * n_bins
    for e in events:
        idx = max(0, min(n_bins - 1, int(e["time_ms"] / 1000.0 / bin_s)))
        bins[idx] += 1
    return [b / bin_s for b in bins]  # 每 bin 的 NPS


def pearson(a: list[float], b: list[float]) -> float:
    n = min(len(a), len(b))
    if n < 2:
        return float("nan")
    a, b = a[:n], b[:n]
    ma, mb = sum(a) / n, sum(b) / n
    num = sum((x - ma) * (y - mb) for x, y in zip(a, b))
    den = math.sqrt(sum((x - ma) ** 2 for x in a) * sum((y - mb) ** 2 for y in b))
    return num / den if den else float("nan")


def type_ratio(notes: list[dict]) -> dict[str, float]:
    c = Counter(n["type"] for n in notes)
    total = sum(c.values()) or 1
    return {t: c.get(t, 0) / total for t in NOTE_TYPES}


# ---------------------------------------------------------------- 可玩性检查
def playability_checks(notes: list[dict], bpm: float, difficulty: str) -> list[str]:
    """自动检测违规配置，返回问题清单（空 = 通过）。规则来自《官方写谱配置规律.md》。"""
    issues = []
    beat_ms = 60000.0 / bpm if bpm else 500.0
    eighth, sixteenth = beat_ms / 2, beat_ms / 4
    events = note_events(notes)

    # 同时音符 >2（两指打不了）；只数要按下去的事件——长按尾是松手不是按键，
    # 长按尾与另一只手的打点同时是官方谱的常见配置（尾带 flick 仍算动作）
    by_time: dict[int, list[dict]] = {}
    for e in events:
        if e["type"] == "long_tail":
            continue
        by_time.setdefault(round(e["time_ms"]), []).append(e)
    for t, group in by_time.items():
        if len(group) > 2:
            issues.append(f"{t}ms 同时 {len(group)} 个音符（>2，两指不可打）")
        elif len(group) == 2:
            lanes = sorted(g["lane"] for g in group)
            if lanes[0] == lanes[1]:
                issues.append(f"{t}ms 同轨{lanes[0]+1} 同时两个音符（不可打）")
            elif lanes[1] - lanes[0] <= 1:
                issues.append(f"{t}ms 双押相邻轨 {lanes}（官方谱双押至少隔 1 轨）")

    # 同轨连打间隔 < 8 分（纵连）；16 分同轨连打超过 3 连
    # 只数要按下去的事件：长按尾是松手，"绿条尾接同轨单点"是官方谱的常见配置，不算纵连
    last_on_lane: dict[int, float] = {}
    run_on_lane: dict[int, int] = {}
    for e in events:
        if e["type"] == "long_tail":
            continue
        lane, t = e["lane"], e["time_ms"]
        if lane in last_on_lane:
            gap = t - last_on_lane[lane]
            if 0 < gap < eighth - 1:
                run_on_lane[lane] = run_on_lane.get(lane, 1) + 1
                if difficulty in ("EASY", "NORMAL", "HARD"):
                    issues.append(f"{round(t)}ms 轨{lane+1} 同轨间隔 {gap:.0f}ms < 8分"
                                  f"（{difficulty} 不应有纵连）")
                elif gap < sixteenth - 1:
                    issues.append(f"{round(t)}ms 轨{lane+1} 同轨间隔 {gap:.0f}ms < 16分")
                elif run_on_lane[lane] > 3:
                    issues.append(f"{round(t)}ms 轨{lane+1} 16分同轨连打超过 3 连")
            else:
                run_on_lane[lane] = 1
        last_on_lane[lane] = t

    # flick 后间隔 < 8 分（滑动回收时间不足）；同轨连续 flick
    note_times = sorted(n["time_ms"] for n in notes)
    for i, n in enumerate(notes):
        if n["type"] == "long" and n.get("end_flick", n.get("tail_flick")) \
                and difficulty == "EASY":
            issues.append(f"{round(n.get('end_ms', n['time_ms']))}ms EASY 长按尾带 flick"
                          f"（官方基本没有）")
        if n["type"] != "flick":
            continue
        if difficulty == "EASY":
            issues.append(f"{round(n['time_ms'])}ms EASY 出现 flick（官方基本没有）")
        j = bisect.bisect_right(note_times, n["time_ms"])
        if j < len(note_times) and note_times[j] - n["time_ms"] < eighth - 1:
            issues.append(f"{round(n['time_ms'])}ms flick 后 {note_times[j]-n['time_ms']:.0f}ms"
                          f" 就有下一音符（<8分，回收时间不足）")

    # EASY 轨道范围（中间 5 轨 = lane 1..5）
    if difficulty == "EASY":
        edge = [n for n in notes if n["lane"] in (0, 6)]
        if len(edge) > max(2, len(notes) * 0.02):
            issues.append(f"EASY 边轨（1/7轨）音符 {len(edge)} 个过多（官方整曲一两次）")

    # 方向滑键只在 SPECIAL，且左半区左滑、右半区右滑
    for n in notes:
        if n["type"] == "slide":
            if difficulty != "SPECIAL":
                issues.append(f"{round(n['time_ms'])}ms {difficulty} 出现方向滑键（SP 特有）")
            # 配置规律：1-3 轨左滑、5-7 轨右滑，中间轨（lane 3）两种都行
            d = n.get("direction")
            if d == "left" and n["lane"] >= 4:
                issues.append(f"{round(n['time_ms'])}ms 右半区轨{n['lane']+1} 左滑"
                              f"（官方 1-3 轨左滑）")
            if d == "right" and n["lane"] <= 2:
                issues.append(f"{round(n['time_ms'])}ms 左半区轨{n['lane']+1} 右滑"
                              f"（官方 5-7 轨右滑）")

    # 长按重叠：同一轨长按未结束又来音符；双长按期间密度
    longs = [n for n in notes if n["type"] == "long" and "end_ms" in n]
    lane_times: dict[int, list[float]] = {}
    for n in notes:
        lane_times.setdefault(n["lane"], []).append(n["time_ms"])
    for v in lane_times.values():
        v.sort()
    for lg in longs:
        times = lane_times.get(lg["lane"], [])
        lo = bisect.bisect_right(times, lg["time_ms"])
        hi = bisect.bisect_left(times, lg["end_ms"])
        for t in times[lo:hi]:
            issues.append(f"{round(t)}ms 轨{lg['lane']+1} 长按未结束又出现音符")
    return issues


# ---------------------------------------------------------------- 校准歌参照
# 五首校准歌官方统计（音符数/时长/官方等级均出自《官方谱密度统计.md》
# ~/workspace/your_files/chartforge/官方谱密度统计.md，Bestdori/萌娘百科公开数据）。
# levels 是官方小难度等级，与 counts 同键集合：四首无官方 SPECIAL，
# 只有キズナミュージック♪有官方 SPECIAL（26 级），故可比档位共 21 个
# （4 首×4 档 + 1 首×5 档）。无官方参照的档位不编造等级/音符数。
CALIBRATION_SONGS = {
    "エガクミライ": {"bpm": 88, "duration_s": 117.3,
        "counts": {"EASY": 88, "NORMAL": 164, "HARD": 357, "EXPERT": 470},
        "levels": {"EASY": 6, "NORMAL": 12, "HARD": 18, "EXPERT": 24}},
    "OUTSIDER RODEO": {"bpm": 148, "duration_s": 106.3,
        "counts": {"EASY": 138, "NORMAL": 330, "HARD": 505, "EXPERT": 871},
        "levels": {"EASY": 7, "NORMAL": 15, "HARD": 22, "EXPERT": 27}},
    "Requiem for Fate": {"bpm": 154, "duration_s": 113.8,
        "counts": {"EASY": 130, "NORMAL": 272, "HARD": 554, "EXPERT": 1000},
        "levels": {"EASY": 9, "NORMAL": 14, "HARD": 23, "EXPERT": 27}},
    "キズナミュージック♪": {"bpm": 189, "duration_s": 92.1,
        "counts": {"EASY": 156, "NORMAL": 254, "HARD": 413,
                   "EXPERT": 529, "SPECIAL": 673},
        "levels": {"EASY": 9, "NORMAL": 14, "HARD": 20,
                   "EXPERT": 24, "SPECIAL": 26}},
    "Masquerade Rhapsody Request": {"bpm": 190, "duration_s": 111.0,
        "counts": {"EASY": 116, "NORMAL": 236, "HARD": 454, "EXPERT": 822},
        "levels": {"EASY": 8, "NORMAL": 14, "HARD": 22, "EXPERT": 27}},
}


def calibration_ref_stats(title: str, difficulty: str) -> dict:
    """校准歌某难度的官方统计参照（可直接传给 evaluate 的 ref_stats）。

    返回含 note_count/duration_s/difficulty/bpm/title，该档有官方等级时
    另带 level（来源《官方谱密度统计.md》）。
    例：evaluate(meta, notes, ref_stats=calibration_ref_stats("OUTSIDER RODEO", "EXPERT"))
    CLI：python evaluate_chart.py gen.json "calibration:OUTSIDER RODEO:EXPERT"
    """
    song = CALIBRATION_SONGS.get(title)
    if song is None:
        raise ValueError(f"未知校准歌 {title!r}，可选：{list(CALIBRATION_SONGS)}")
    difficulty = difficulty.upper()
    if difficulty not in song["counts"]:
        raise ValueError(f"{title} 没有 {difficulty} 难度数据，可选：{list(song['counts'])}")
    stats = {"note_count": song["counts"][difficulty],
             "duration_s": song["duration_s"],
             "difficulty": difficulty, "bpm": song["bpm"], "title": title}
    # 官方等级（《官方谱密度统计.md》）：该档有等级时带 level，
    # evaluate() 据此做预测等级单向比对；无等级则不带，不编造。
    level = song.get("levels", {}).get(difficulty)
    if level is not None:
        stats["level"] = level
    return stats


# ---------------------------------------------------------------- 密度口径
def event_span_s(events: list[dict]) -> float | None:
    """首末事件跨度（秒）；事件 <2 个或跨度为 0 返回 None（不编造分母）。"""
    if len(events) < 2:
        return None
    span = (max(e["time_ms"] for e in events)
            - min(e["time_ms"] for e in events)) / 1000.0
    return span if span > 0 else None


def density_metrics(gen_notes: list[dict],
                    ref_notes: list[dict] | None = None,
                    ref_stats: dict | None = None,
                    difficulty: str | None = None) -> dict:
    """关卡 3 新口径密度指标（结构化版，evaluate 文本报告与 stage4 共用）。

    生成侧：gen_nps_new = 严格事件数 ÷ 首末严格事件跨度 span_s；
    press_nps 同分母。官方侧：official_nps_new = (官方音符数 − 6) ÷
    文档时长（ref_stats 给 note_count/duration_s）；给 ref_notes 时按
    官方谱对待，音符数 = 其严格事件数、时长 = 其自身首末跨度，同样 −6。
    density_ratio = gen_nps_new ÷ official_nps_new，合格线 0.9–1.1。
    density_ratio_legacy = 旧口径（两侧同分母退化为严格事件总数之比、
    官方未 −6），仅供追溯旧数字，不推荐引用。无官方参照/跨度不可算时
    相关字段为 None。
    峰值字段（统一峰值尺，阶段 6 修复 G）：peak_strict_nps /
    peak_press_nps 为 2 秒窗峰值；peak_cap_nps 为实际严格均值基数
    的上限 peak_cap_nps(难度, gen_nps_new)（形状诊断口径），
    peak_pass 为峰值是否在该上限内，peak_mean_ratio = 峰值/实际
    均值；peak_cap_legacy_nps / peak_pass_legacy 为阶段 3 旧尺
    min(10, 均值×1.8) 追溯。难度取 difficulty 参数、其次
    ref_stats["difficulty"]；未知/缺失时 cap 类字段为 None（不猜
    档位套尺）。生成合规的主判定（budget 目标均值基数）在
    evaluate() 里用 meta.budget 做，本函数不读 meta。
    """
    gen_strict = note_events(gen_notes)
    gen_press = press_events(gen_notes)
    span_s = event_span_s(gen_strict)
    gen_nps = len(gen_strict) / span_s if span_s else None
    press_nps = len(gen_press) / span_s if span_s else None

    official_count = official_duration_s = None
    if ref_stats and ref_stats.get("note_count") and ref_stats.get("duration_s"):
        official_count = ref_stats["note_count"]
        official_duration_s = ref_stats["duration_s"]
    elif ref_notes is not None:
        ref_strict = note_events(ref_notes)
        official_count = len(ref_strict)
        official_duration_s = event_span_s(ref_strict)
    official_nps = None
    if official_count is not None and official_duration_s:
        official_nps = (official_count - SKILL_NOTES) / official_duration_s
    ratio = gen_nps / official_nps if (gen_nps is not None and official_nps) else None
    legacy = (len(gen_strict) / official_count
              if official_count else None)
    peak_strict = peak_nps(gen_strict, PEAK_WINDOW_S)[0] if gen_strict else None
    peak_press = peak_nps(gen_press, PEAK_WINDOW_S)[0] if gen_press else None
    diff = str(difficulty or (ref_stats or {}).get("difficulty") or "").upper()
    cap_actual = cap_legacy = None
    if gen_nps is not None:
        cap_legacy = peak_cap_legacy(gen_nps)
        if diff in PEAK_ABS_CAP:
            cap_actual = peak_cap_nps(diff, gen_nps)
    return {
        "strict_events": len(gen_strict),
        "press_events": len(gen_press),
        "span_s": span_s,
        "gen_nps_new": gen_nps,
        "press_nps": press_nps,
        "official_note_count": official_count,
        "official_duration_s": official_duration_s,
        "official_nps_new": official_nps,
        "density_ratio": ratio,
        "density_pass": (DENSITY_PASS_LO - 1e-12 <= ratio <= DENSITY_PASS_HI + 1e-12)
                        if ratio is not None else None,
        "density_ratio_legacy": legacy,
        "peak_strict_nps": peak_strict,
        "peak_press_nps": peak_press,
        "peak_cap_nps": cap_actual,
        "peak_pass": (peak_strict <= cap_actual + 1e-9)
                     if (peak_strict is not None and cap_actual is not None)
                     else None,
        "peak_mean_ratio": (peak_strict / gen_nps)
                           if (peak_strict is not None and gen_nps) else None,
        "peak_cap_legacy_nps": cap_legacy,
        "peak_pass_legacy": (peak_strict <= cap_legacy + 1e-9)
                            if (peak_strict is not None
                                and cap_legacy is not None) else None,
    }


# ---------------------------------------------------------------- 报告
def evaluate(gen_meta: dict, gen_notes: list[dict],
             ref_notes: list[dict] | None = None,
             ref_stats: dict | None = None,
             tol_ms: float = 50.0, fmt: str = "text") -> str:
    """评估报告。fmt="text" 纯文本；fmt="md" Markdown 表格（可贴进调参记录）。"""
    difficulty = (gen_meta.get("difficulty") or
                  (ref_stats or {}).get("difficulty") or "EXPERT").upper()
    bpm = gen_meta.get("bpm") or (ref_stats or {}).get("bpm") or 180
    title = gen_meta.get("title") or (ref_stats or {}).get("title") or ""
    # 主口径只数按下事件（裁决 b）；严格口径（官方物量）另报并与官方数可比
    gen_events = press_events(gen_notes)
    gen_strict = note_events(gen_notes)
    ref_events = press_events(ref_notes) if ref_notes is not None else None
    ref_strict = note_events(ref_notes) if ref_notes is not None else None
    last_ms = max((e["time_ms"] for e in gen_strict), default=0)
    if ref_strict is not None:
        last_ms = max(last_ms, max((e["time_ms"] for e in ref_strict), default=0))
    # duration_s 只用于密度曲线分箱对齐，不再作 NPS/密度比分母（旧口径
    # 两侧同用此分母退化为总数比，见模块 docstring 与 density_metrics）
    duration_s = (ref_stats or {}).get("duration_s") or (last_ms / 1000.0)
    rows: list[tuple[str, str]] = []  # (指标, 值)

    dens = density_metrics(gen_notes, ref_notes=ref_notes, ref_stats=ref_stats,
                           difficulty=difficulty)
    span_s = dens["span_s"]
    gen_nps = dens["press_nps"] or 0.0
    gen_nps_strict = dens["gen_nps_new"] or 0.0
    lo, hi = NPS_TARGET.get(difficulty, (0, 99))
    rows.append(("生成谱按下事件数",
                 f"{len(gen_events)}（音符 {len(gen_notes)}，长按尾松手不计）"))
    rows.append(("严格口径事件数",
                 f"{len(gen_strict)}（官方物量：长按头尾/节点各计 1）"))
    rows.append(("首末严格事件跨度 span_s",
                 f"{span_s:.2f}s（生成侧 NPS 分母，不含首末静默）"
                 if span_s else "不可算（严格事件 <2 或跨度为 0）"))
    rows.append(("NPS（按下）", f"{gen_nps:.2f}（按下事件数÷span_s）"))
    rows.append(("NPS（严格）", f"{gen_nps_strict:.2f}（严格事件数÷span_s，"
                                f"{difficulty} 目标 {lo}–{hi}）"
                                f"{' ✓' if span_s and lo <= gen_nps_strict <= hi else ' ✗ 超出'}"))
    # 峰值密度：2 秒滑窗，统一峰值尺（density_model.peak_cap_nps）。
    # 主判定基数：meta.budget.peak_cap_nps（生成时目标均值基数，
    # 与生成侧同一把尺）；无 budget 时退到实际严格均值基数并标注。
    # 实际均值基数上限 + peak/mean 比 + 旧尺另行双报作形状诊断。
    peak_press, peak_press_t = peak_nps(gen_events)
    peak_strict, peak_strict_t = peak_nps(gen_strict)
    budget_cap = (gen_meta.get("budget") or {}).get("peak_cap_nps")
    if budget_cap is not None:
        peak_cap, cap_basis = float(budget_cap), "budget 目标均值基数"
    elif dens["peak_cap_nps"] is not None:
        peak_cap, cap_basis = dens["peak_cap_nps"], "实际均值基数（meta 无 budget）"
    else:
        peak_cap, cap_basis = None, "不可算（跨度/档位缺失）"
    rows.append(("峰值密度（按下，2s窗）",
                 f"{peak_press:.2f} NPS @ {peak_press_t / 1000.0:.1f}s"))
    rows.append(("峰值密度（严格，2s窗）",
                 f"{peak_strict:.2f} NPS @ {peak_strict_t / 1000.0:.1f}s"
                 + (f"（统一峰值尺上限 min({PEAK_ABS_CAP.get(difficulty, 10.0):g}, "
                    f"均值×{PEAK_MEAN_MULT.get(difficulty, 1.8):g})={peak_cap:.2f}，"
                    f"{cap_basis}）"
                    f"{' ✓' if peak_strict <= peak_cap + 1e-9 else ' ✗ 超上限'}"
                    if peak_cap is not None else f"（上限{cap_basis}）")))
    if dens["peak_cap_nps"] is not None:
        rows.append(("峰值形状诊断（实际均值基数）",
                     f"peak/mean={dens['peak_mean_ratio']:.2f}，实际均值基数"
                     f"上限={dens['peak_cap_nps']:.2f}"
                     f"{' ✓' if dens['peak_pass'] else ' ✗ 超（均值低于目标时此口径重复惩罚密度不足，只作诊断）'}"
                     f"；旧尺 min(10, 均值×1.8)={dens['peak_cap_legacy_nps']:.2f}"
                     f"（legacy，不推荐引用）"))
    if ref_strict is not None:
        ref_peak, ref_peak_t = peak_nps(ref_strict)
        rows.append(("峰值密度 官方（严格，2s窗）",
                     f"{ref_peak:.2f} NPS @ {ref_peak_t / 1000.0:.1f}s"))
    # 预测等级（单向口径：官方 ≥ 预测）；官方等级只在 ref_stats 带 level 时比对，
    # 校准表 CALIBRATION_SONGS 已带官方等级（levels），calibration_ref_stats 会带入
    pred = predict_level(gen_notes, difficulty)
    if pred is not None:
        f = pred["features"]
        rows.append(("预测等级（单向）",
                     f"{pred['predicted_level']} 级（官方应为 "
                     f"{pred['predicted_level']}–{pred['predicted_level'] + 1}；"
                     f"典型落点 {pred['typical_range'][0]}–{pred['typical_range'][1]}；"
                     f"等效细分 p95 {f['equiv_speed_p95']:.1f}、峰值 {f['peak_nps_2s']:.1f}、"
                     f"特殊键 {f['special_ratio']:.2f}、平均位移 {f['mean_displacement']:.2f}；"
                     f"系数推测待校准）"))
        official_level = (ref_stats or {}).get("level")
        if official_level is not None:
            diff = int(official_level) - pred["predicted_level"]
            verdict = ("精确 ✓" if diff == 0 else
                       "单向浮动 +1 ✓" if diff == 1 else
                       "报高 ✗ 进差距清单" if diff < 0 else
                       f"低估 {diff} 级 ✗ 进差距清单")
            rows.append(("官方等级比对",
                         f"官方 {int(official_level)} − 预测 {pred['predicted_level']}"
                         f" = {diff:+d}（{verdict}）"))
    if dens["official_nps_new"] is not None:
        ref_nps = dens["official_nps_new"]
        rows.append(("官方谱音符数",
                     f"{dens['official_note_count']}（官方 NPS "
                     f"({dens['official_note_count']}−{SKILL_NOTES})÷"
                     f"{dens['official_duration_s']:.1f}s = {ref_nps:.2f}，"
                     f"−{SKILL_NOTES} 为技能音符）"))
        ratio = dens["density_ratio"]
        rows.append(("密度比 生成/官方 density_ratio",
                     f"{ratio:.2f}（关卡3新口径：生成严格÷span_s ÷ "
                     f"官方(音符−{SKILL_NOTES})÷文档时长，合格 0.9–1.1）"
                     f"{' ✓' if dens['density_pass'] else ' ✗'}"
                     if ratio is not None else "不可算（生成跨度不可算）"))
        ratio_press = gen_nps / ref_nps if ref_nps else 0
        rows.append(("密度比（按下/官方严格）",
                     f"{ratio_press:.2f}（仅供参考，合格线按严格口径）"))
        rows.append(("density_ratio_legacy（旧口径，不推荐引用）",
                     f"{dens['density_ratio_legacy']:.2f}（两侧同分母退化为"
                     f"严格事件总数之比、官方未 −{SKILL_NOTES}；仅追溯旧数字）"))

    ref_hist = None
    if ref_notes is not None:
        for label, req_lane in (("时间命中（只看时间，按下）", False),
                                ("精确命中（时间+轨道，按下）", True)):
            hits = match_events(gen_events, ref_events, tol_ms, req_lane)
            p, r, f1 = prf(hits, len(gen_events), len(ref_events))
            rows.append((label, f"命中 {hits}，P {p:.3f}，R {r:.3f}，F1 {f1:.3f}"))
        hits = match_events(gen_events, ref_events, tol_ms * 2)
        _, _, f1 = prf(hits, len(gen_events), len(ref_events))
        rows.append((f"时间命中（±{tol_ms*2:.0f}ms 宽容差，按下）", f"F1 {f1:.3f}"))
        hits = match_events(gen_strict, ref_strict, tol_ms)
        p, r, f1 = prf(hits, len(gen_strict), len(ref_strict))
        rows.append(("时间命中（严格口径另报）",
                     f"命中 {hits}，P {p:.3f}，R {r:.3f}，F1 {f1:.3f}"))
        gen_curve = density_curve(gen_events, duration_s)
        ref_curve = density_curve(ref_events, duration_s)
        rows.append(("密度曲线相关（2s bin，按下）",
                     f"{pearson(gen_curve, ref_curve):.3f}"))
        ref_hist = lane_hist(ref_events)
    elif ref_stats and ref_stats.get("lane_hist"):
        ref_hist = [x / sum(ref_stats["lane_hist"]) for x in ref_stats["lane_hist"]]

    gen_hist = lane_hist(gen_events)
    rows.append(("轨道分布 生成", " ".join(f"{x:.2f}" for x in gen_hist)))
    if ref_hist:
        rows.append(("轨道分布 官方", " ".join(f"{x:.2f}" for x in ref_hist)))
        rows.append(("轨道分布 JS 散度",
                     f"{js_divergence(gen_hist, ref_hist):.3f}"
                     f"（0=相同，<0.05 接近，>0.15 明显偏）"))

    gen_types = type_ratio(gen_notes)
    rows.append(("类型占比 生成",
                 " ".join(f"{t} {gen_types[t]:.2f}" for t in NOTE_TYPES)))
    ref_types = None
    if ref_notes is not None:
        ref_types = type_ratio(ref_notes)
    elif ref_stats and ref_stats.get("type_ratio"):
        ref_types = ref_stats["type_ratio"]
    if ref_types:
        rows.append(("类型占比 官方",
                     " ".join(f"{t} {ref_types.get(t, 0):.2f}" for t in NOTE_TYPES)))

    issues = playability_checks(gen_notes, bpm, difficulty)
    head = f"ChartForge 评估报告{('：' + title) if title else ''}" \
           f"（{difficulty}, BPM {bpm}, 容差 ±{tol_ms:.0f}ms）"
    if fmt == "md":
        out = [f"## {head}", "", "| 指标 | 值 |", "|---|---|"]
        out += [f"| {k} | {v} |" for k, v in rows]
        out += ["", f"**可玩性检查**：{'通过 ✓' if not issues else f'{len(issues)} 处违规'}"]
        out += [f"- {s}" for s in issues[:20]]
        if len(issues) > 20:
            out.append(f"- …另有 {len(issues) - 20} 处")
        return "\n".join(out)
    lines = [f"=== {head} ==="] + [f"{k}: {v}" for k, v in rows]
    lines.append(f"可玩性检查: {'通过 ✓' if not issues else f'{len(issues)} 处违规'}")
    lines += [f"  - {s}" for s in issues[:20]]
    if len(issues) > 20:
        lines.append(f"  …另有 {len(issues) - 20} 处")
    return "\n".join(lines)


# ---------------------------------------------------------------- 自测
def selftest() -> int:
    """合成数据自测：官方谱 = 规则网格；生成谱 = 官方谱加抖动/删增/错轨。"""
    import random
    random.seed(42)
    bpm, duration_s = 180, 60.0
    beat_ms = 60000.0 / bpm
    # 合成"官方谱"：8 分骨架、副歌段加密、含双押/长按/flick
    ref = []
    t, i = 0.0, 0
    while t < duration_s * 1000:
        chorus = 20000 <= t < 40000
        lane = [1, 3, 5, 3, 2, 4, 3, 5][i % 8]
        if i % 16 == 15:
            ref.append({"time_ms": t, "lane": lane, "type": "flick"})
        elif i % 24 == 8:
            ref.append({"time_ms": t, "lane": lane, "type": "long",
                        "end_ms": t + beat_ms * 2, "end_lane": lane,
                        "end_flick": True})
        else:
            ref.append({"time_ms": t, "lane": lane, "type": "tap"})
            if chorus and i % 4 == 0:  # 副歌双押（隔轨）
                ref.append({"time_ms": t, "lane": lane + 3 if lane <= 3 else lane - 3,
                            "type": "tap"})
        t += beat_ms / 2 if chorus else beat_ms
        i += 1
    # 合成"生成谱"：时间抖动 ±15ms、删 15%、加 10% 假音符、10% 错轨
    gen = []
    for n in ref:
        if random.random() < 0.15:
            continue
        m = dict(n)
        m["time_ms"] = n["time_ms"] + random.uniform(-15, 15)
        if "end_ms" in m:
            m["end_ms"] = n["end_ms"] + random.uniform(-15, 15)
        if random.random() < 0.10:
            m["lane"] = (m["lane"] + random.choice([-1, 1])) % 7
        gen.append(m)
    for _ in range(int(len(ref) * 0.10)):
        gen.append({"time_ms": random.uniform(0, duration_s * 1000),
                    "lane": random.randrange(7), "type": "tap"})
    gen.sort(key=lambda n: n["time_ms"])

    meta = {"bpm": bpm, "difficulty": "EXPERT", "title": "selftest"}
    print(evaluate(meta, gen, ref_notes=ref, tol_ms=50))
    print()
    # 只给统计数据的路径
    stats = {"note_count": len(note_events(ref)), "duration_s": duration_s,
             "difficulty": "EXPERT", "bpm": bpm,
             "lane_hist": lane_hist(note_events(ref)),
             "type_ratio": type_ratio(ref)}
    print(evaluate(meta, gen, ref_stats=stats, tol_ms=50))
    print()
    # 可玩性违规检出自测：故意塞相邻双押 + 三押 + EASY flick
    bad = [{"time_ms": 0, "lane": 3, "type": "tap"},
           {"time_ms": 0, "lane": 4, "type": "tap"},
           {"time_ms": 1000, "lane": 1, "type": "tap"},
           {"time_ms": 1000, "lane": 3, "type": "tap"},
           {"time_ms": 1000, "lane": 5, "type": "tap"},
           {"time_ms": 2000, "lane": 0, "type": "flick"}]
    issues = playability_checks(bad, bpm, "EASY")
    print(f"违规检出自测: {len(issues)} 处")
    for s in issues:
        print(f"  - {s}")
    # 相邻双押 + 三押 + EASY flick 共 3 处（边轨只有 1 个未超
    # max(2, 2%) 门槛，不计；旧断言 >=4 与现行规则对不上，阶段 6 修复 G 订正）
    assert len(issues) == 3, f"违规检出应为 3 处，实际 {issues}"
    # 完美谱 F1 应为 1
    hits = match_events(note_events(ref), note_events(ref), 50, require_lane=True)
    _, _, f1 = prf(hits, len(note_events(ref)), len(note_events(ref)))
    assert f1 == 1.0, f"完美谱 F1 应为 1，实际 {f1}"
    # 匹配最优性：最近贪心会抢占的反例（gen 45 取最近的 85，90 就没得配）
    g = [{"time_ms": t, "lane": 3, "type": "tap"} for t in (90, 45)]  # 故意乱序
    r = [{"time_ms": t, "lane": 3, "type": "tap"} for t in (85, 0)]
    assert match_events(g, r, 50) == 2, "匹配应取最大命中数"
    assert match_events(g, r, 50, require_lane=True) == 2
    g_lane = [{"time_ms": 0, "lane": 1, "type": "tap"},
              {"time_ms": 0, "lane": 5, "type": "tap"}]
    r_lane = [{"time_ms": 0, "lane": 5, "type": "tap"}]
    assert match_events(g_lane, r_lane, 50) == 1
    assert match_events(g_lane, r_lane, 50, require_lane=True) == 1
    assert prf(0, 0, 0) == (1.0, 1.0, 1.0), "双空谱 F1 应为 1"
    # Bestdori 解析：变速 BPM + Slide 节点展开 + 尾 flick + 单节点退化
    chart = [
        {"type": "BPM", "bpm": 120, "beat": 0},          # 500ms/拍
        {"type": "Single", "beat": 2, "lane": 3},        # 1000ms
        {"type": "BPM", "bpm": 240, "beat": 4},          # 2000ms 起 250ms/拍
        {"type": "Single", "beat": 6, "lane": 2, "flick": True},  # 2500ms
        {"type": "Slide", "connections": [
            {"beat": 8, "lane": 1},                      # 3000ms
            {"beat": 9, "lane": 3},                      # 3250ms 判定节点
            {"beat": 10, "lane": 5, "hidden": True},     # 隐藏，不判定
            {"beat": 12, "lane": 5, "flick": True}]},    # 4000ms 尾 flick
        {"type": "Directional", "beat": 14, "lane": 5,
         "direction": "Right", "width": 2},              # 4500ms
        {"type": "Long", "connections": [{"beat": 16, "lane": 9}]},  # 单节点+越界轨
    ]
    notes = _bestdori_to_notes(chart)
    times = [n["time_ms"] for n in notes]
    assert times == [1000, 2500, 3000, 4500, 5000], times
    assert notes[1]["type"] == "flick"
    assert notes[2]["end_flick"] and notes[2]["end_ms"] == 4000
    assert notes[3]["type"] == "slide" and notes[3]["direction"] == "right"
    assert notes[4]["type"] == "tap" and notes[4]["lane"] == 6  # 越界钳制
    ev = note_events(notes)
    # 事件：tap + flick + 长按(头+节点+尾flick) + 方向键 + tap = 7，隐藏节点不计
    assert len(ev) == 7, [(e["time_ms"], e["type"]) for e in ev]
    assert [e["type"] for e in ev].count("long_node") == 1
    # 内部格式 end_flick 尾事件应为 flick
    ev2 = note_events([{"time_ms": 0, "lane": 3, "type": "long",
                        "end_ms": 500, "end_lane": 3, "end_flick": True}])
    assert ev2[-1]["type"] == "flick"
    # Markdown 报告 + 校准歌参照：造一张与 OUTSIDER RODEO EXPERT 同总数的谱。
    # 新口径：生成 871÷(870/871×106.3) ÷ 官方 (871−6)÷106.3 ≈ 1.01；
    # 旧口径 density_ratio_legacy 退化为总数比 = 1.00（不推荐引用）。
    stats = calibration_ref_stats("OUTSIDER RODEO", "EXPERT")
    assert stats["note_count"] == 871 and stats["bpm"] == 148
    fake = [{"time_ms": i * stats["duration_s"] * 1000 / 871,
             "lane": i % 7, "type": "tap"} for i in range(871)]
    dm = density_metrics(fake, ref_stats=stats)
    assert abs(dm["density_ratio"] - (871 / (870 / 871 * 106.3))
               / ((871 - SKILL_NOTES) / 106.3)) < 1e-9, dm
    assert dm["density_ratio_legacy"] == 1.0 and dm["density_pass"]
    md = evaluate({"difficulty": "EXPERT", "bpm": 148}, fake,
                  ref_stats=stats, fmt="md")
    assert md.startswith("## ChartForge 评估报告") \
        and "| 密度比 生成/官方 density_ratio | 1.01" in md, md
    assert "density_ratio_legacy（旧口径，不推荐引用） | 1.00" in md, md
    print(md)
    print()
    try:
        calibration_ref_stats("OUTSIDER RODEO", "SPECIAL")
        raise AssertionError("无 SPECIAL 数据应报错")
    except ValueError:
        pass
    # 按下 vs 严格口径（裁决 b）：长按尾松手不计按下，尾粉键计，节点计
    mixed = [{"time_ms": 0, "lane": 3, "type": "tap"},
             {"time_ms": 1000, "lane": 2, "type": "long", "end_ms": 2000,
              "end_lane": 2},                                   # 尾松手
             {"time_ms": 3000, "lane": 4, "type": "long", "end_ms": 4000,
              "end_lane": 5, "end_flick": True},                # 尾粉键
             {"time_ms": 5000, "lane": 1, "type": "flick"}]
    assert len(note_events(mixed)) == 6      # 严格：1+2+2+1，头尾各计
    assert len(press_events(mixed)) == 5     # 按下：少一个松手尾
    assert [e["type"] for e in press_events(mixed)].count("long_tail") == 0
    # 峰值密度：2 秒窗滑窗（[t, t+2000) 半开）
    burst = [{"time_ms": t, "lane": 3, "type": "tap"}
             for t in (0, 100, 200, 300, 2000, 10000)]
    pk, pk_t = peak_nps(note_events(burst))
    assert pk == 2.0 and pk_t == 0, (pk, pk_t)  # 窗内 4 个 / 2s
    assert peak_nps([]) == (0.0, 0.0)
    # 预测等级单向口径：密谱预测高于疏谱；同档钳在官方等级带内；空谱 None
    dense = [{"time_ms": i * 125, "lane": i % 7, "type": "tap"} for i in range(400)]
    sparse = [{"time_ms": i * 1000, "lane": 3, "type": "tap"} for i in range(60)]
    pd_, ps_ = predict_level(dense, "EXPERT"), predict_level(sparse, "EXPERT")
    assert pd_["predicted_level"] > ps_["predicted_level"], (pd_, ps_)
    assert 21 <= ps_["predicted_level"] <= 29
    assert predict_level([], "EXPERT") is None
    assert predict_level(dense, "NOPE") is None
    # 报告含双口径/峰值/预测行；官方等级单向比对（报高进差距清单）
    rep = evaluate({"difficulty": "EXPERT", "bpm": 180}, mixed,
                   ref_stats={"note_count": 7, "duration_s": 6.0,
                              "level": 1})
    for needle in ("生成谱按下事件数: 5", "严格口径事件数: 6",
                   "峰值密度（严格，2s窗）", "预测等级（单向）",
                   "报高 ✗ 进差距清单"):
        assert needle in rep, needle
    print("按下/严格口径、峰值密度、预测等级用例通过 ✓")
    print("Markdown 报告/校准歌参照用例通过 ✓")
    print("匹配/Bestdori 解析/空谱用例通过 ✓")
    print("\n自测全部通过 ✓")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="ChartForge 谱面评估")
    ap.add_argument("generated", nargs="?", help="生成谱 JSON（内部格式或 Bestdori）")
    ap.add_argument("reference", nargs="?",
                    help="官方谱 JSON，或官方谱统计 JSON（含 note_count 字段）")
    ap.add_argument("--tol-ms", type=float, default=50.0, help="命中容差，默认 50ms")
    ap.add_argument("--offset-ms", type=float, default=0.0,
                    help="Bestdori 谱面换算时加的 offset（生成/参照共用）")
    ap.add_argument("--gen-offset-ms", type=float, default=None,
                    help="只给生成谱的 offset（覆盖 --offset-ms）")
    ap.add_argument("--ref-offset-ms", type=float, default=None,
                    help="只给参照谱的 offset（覆盖 --offset-ms）")
    ap.add_argument("--difficulty", default=None,
                    help="覆盖难度（Bestdori 数组不带难度信息时用）")
    ap.add_argument("--official-level", type=int, default=None,
                    help="官方等级（小难度数字）：给则按单向口径比对预测等级")
    ap.add_argument("--md", action="store_true", help="输出 Markdown 报告")
    ap.add_argument("--selftest", action="store_true", help="合成数据自测")
    args = ap.parse_args()
    if args.selftest:
        return selftest()
    if not args.generated or not args.reference:
        ap.error("需要 generated 和 reference 两个文件，或用 --selftest")
    gen_offset = args.offset_ms if args.gen_offset_ms is None else args.gen_offset_ms
    ref_offset = args.offset_ms if args.ref_offset_ms is None else args.ref_offset_ms
    gen_meta, gen_notes = load_chart(args.generated, gen_offset)
    if args.difficulty:
        gen_meta = {**gen_meta, "difficulty": args.difficulty}
    fmt = "md" if args.md else "text"
    if args.reference.startswith("calibration:"):
        # calibration:<歌名>:<难度>，用五首校准歌的官方统计作参照
        _, title, diff = args.reference.split(":", 2)
        stats = calibration_ref_stats(title, diff)
        if args.official_level is not None:
            stats = {**stats, "level": args.official_level}
        print(evaluate(gen_meta, gen_notes, ref_stats=stats,
                       tol_ms=args.tol_ms, fmt=fmt))
        return 0
    with open(args.reference, encoding="utf-8") as f:
        ref_data = json.load(f)
    if isinstance(ref_data, dict) and "note_count" in ref_data:
        if args.official_level is not None:
            ref_data = {**ref_data, "level": args.official_level}
        print(evaluate(gen_meta, gen_notes, ref_stats=ref_data,
                       tol_ms=args.tol_ms, fmt=fmt))
    else:
        _, ref_notes = load_chart(args.reference, ref_offset)
        stats = {"level": args.official_level} if args.official_level is not None else None
        print(evaluate(gen_meta, gen_notes, ref_notes=ref_notes, ref_stats=stats,
                       tol_ms=args.tol_ms, fmt=fmt))
    return 0


if __name__ == "__main__":
    sys.exit(main())
