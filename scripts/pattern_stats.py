#!/usr/bin/env python3
"""ChartForge 写法统计指标（阶段 5 工作流 B）。

输入 Bestdori JSON 数组（官方谱或本项目导出，同格式），输出指标 dict；
CLI 对目录批量统计、按难度聚合（中位数 / p25 / p75），输出 JSON 或
Markdown 表。只依赖标准库。

按下事件口径（本模块统一，任务书定义）：
    Single + Directional + Long/Slide 的非 hidden connections。
即绿条头、非 hidden 中间节点、尾都各算一个按下事件，与官方音符数
（物量）口径一致。注意这与 scripts/evaluate_chart.py 的主口径不同：
那边长按尾松手不计（press_events 去 long_tail）。两边数字不可直接
混比，引用时注明口径。hidden 中间点不算按下事件，但计入绿条轨迹
（跨轨幅度 / 方向变化 / 路径长度），因为 SPECIAL 的 SP 绿条轨迹
正是由 hidden 点描出来的。

手别口径：lane 0-2 = 左手，lane 3 = 中轨（中立），lane 4-6 = 右手。
中轨在真实游玩中任一手可打，本模块不强行指派：负载里单列中轨占比，
左右比只算左右两边；窗口空闲 / 独占、交替段只看左右手事件，中轨
事件不算任一手的活动、也不打断交替段（双侧同拍组打断）。同手位移
例外：纯侧区（0-2 / 4-6）内位移最大 2 轨，>=3 轨大跳恒为 0、无
信息量，故位移主口径把中轨双计入左右手序列（左手序列 lane 0-3、
右手序列 lane 3-6，中轨事件在两边各出现一次），另报 side_only
纯侧区对照。
lane 为半轨（如 2.5）时按四舍五入（.5 进位）归入整数轨定手别与
轨道分布，跨度/位移/幅度等距离量用原始 lane 值计算，分布分箱时
再四舍五入到最近整数。

占比字段一律是 0-1 分数（*_share / *_ratio 中的 ratio 除外），
只有 lane_distribution_pct 是 0-100 的百分数。分母为 0 的占比/均值
为 None（不编造 0），计数恒为整数。分布分箱固定全集（缺失箱为 0
计数），方便批量聚合时同一指标跨谱可比；分母为 0 时分布占比各箱
为 None。

用法：
    # 单文件 / 目录（递归），Markdown 聚合表
    python scripts/pattern_stats.py data/official_charts_sample
    # JSON（含每谱明细 + 按难度聚合），写到文件
    python scripts/pattern_stats.py data/official_charts --format json -o out.json
    # 生成谱文件名不带难度时统一指定
    python scripts/pattern_stats.py out/gen --difficulty EXPERT
难度从文件名/父目录名中的 easy|normal|hard|expert|special 推断
（取文件名中最后一个难度词），推断不出记 UNKNOWN；非谱面 JSON
（如 songs_all.7.json 歌曲列表）跳过并在结果里列出 skipped。
"""
from __future__ import annotations

import argparse
import bisect
import json
import math
import re
import sys
from collections import Counter
from pathlib import Path

EPS = 1e-9
DIFFICULTIES = ("EASY", "NORMAL", "HARD", "EXPERT", "SPECIAL")
WINDOW_BEATS = (4.0, 8.0)
# 分布固定分箱（字符串键，JSON 友好；聚合时跨谱同键可比）
SPAN_BINS = tuple(str(i) for i in range(0, 7))        # 双押跨度 0..6（0=同轨异常）
AMP_BINS = tuple(str(i) for i in range(0, 7))         # 绿条跨轨幅度 0..6
DISP_BINS = tuple(str(i) for i in range(0, 7))        # 同手位移 0..6
RUN_BINS = ("2", "3", "4", "5+")                      # 纵连 run 长度
TYPE_KEYS = ("Single", "flick", "Directional", "Long", "Slide")


# ---------------------------------------------------------------- 基础工具
def _is_num(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) \
        and math.isfinite(float(x))


def _lane_bucket(lane: float) -> int:
    """lane -> 整数轨 0-6（.5 进位，越界钳制；调用前已校验 0..6）。"""
    return max(0, min(6, int(math.floor(float(lane) + 0.5))))


def _hand(lane: float) -> str:
    """手别：'L'（0-2）/ 'C'（3 中轨中立）/ 'R'（4-6），按整数轨判定。"""
    b = _lane_bucket(lane)
    return "L" if b <= 2 else ("C" if b == 3 else "R")


def _share(num: float, den: float) -> float | None:
    return num / den if den else None


def _mean(xs) -> float | None:
    xs = list(xs)
    return sum(xs) / len(xs) if xs else None


def _dist(values, bins) -> dict:
    """固定分箱分布：{counts, shares, n}。values 应已映射到 bins 中的键。"""
    c = Counter(values)
    n = sum(c.values())
    return {
        "n": n,
        "counts": {b: int(c.get(b, 0)) for b in bins},
        "shares": {b: _share(c.get(b, 0), n) for b in bins},
    }


def _nearest_bin(x: float, hi: int = 6) -> str:
    return str(max(0, min(hi, int(math.floor(float(x) + 0.5)))))


def _beat_key(beat: float) -> float:
    """同拍分组键：四舍五入到 1e-6 拍，吸收导出浮点尾巴。"""
    return round(float(beat), 6)


# ---------------------------------------------------------------- 读谱 / 事件
def _check_lane_beat(el: dict, where: str,
                     hidden: bool = False) -> tuple[float, float]:
    lane, beat = el.get("lane"), el.get("beat")
    # hidden 轨迹点允许过冲到轨外（官方 SP 实测 -0.5..6.5），
    # 放宽到 [-1, 7]；可见点严格 0..6
    lo, hi = (-1.0, 7.0) if hidden else (0.0, 6.0)
    if not _is_num(lane) or not lo <= float(lane) <= hi:
        raise ValueError(f"{where}: lane 非法 {lane!r}（应为 {lo:g}..{hi:g}）")
    if not _is_num(beat):
        raise ValueError(f"{where}: beat 非法 {beat!r}")
    return float(beat), float(lane)


def parse_chart(chart) -> dict:
    """校验并拆解 Bestdori 数组 -> {bpm_lines, singles, directionals,
    bars(Long/Slide 元素), ignored}。格式不对抛 ValueError 并指出下标。"""
    if not isinstance(chart, list):
        raise ValueError("谱面应为 Bestdori JSON 数组")
    bpm_lines: list[tuple[float, float]] = []
    singles, directionals, bars = [], [], []
    ignored = 0
    for i, el in enumerate(chart):
        if not isinstance(el, dict) or "type" not in el:
            raise ValueError(f"元素[{i}] 不是带 type 的对象：{el!r:.80}")
        t = el["type"]
        if t == "BPM":
            if not _is_num(el.get("beat")) or not _is_num(el.get("bpm")) \
                    or float(el["bpm"]) <= 0:
                raise ValueError(f"BPM[{i}] 非法：beat={el.get('beat')!r} "
                                 f"bpm={el.get('bpm')!r}")
            bpm_lines.append((float(el["beat"]), float(el["bpm"])))
        elif t == "System":
            ignored += 1
        elif t == "Single":
            _check_lane_beat(el, f"Single[{i}]")
            singles.append(el)
        elif t == "Directional":
            _check_lane_beat(el, f"Directional[{i}]")
            directionals.append(el)
        elif t in ("Long", "Slide"):
            conns = el.get("connections")
            if not isinstance(conns, list) or not conns:
                raise ValueError(f"{t}[{i}] connections 为空或非数组")
            for j, c in enumerate(conns):
                if not isinstance(c, dict):
                    raise ValueError(f"{t}[{i}].connections[{j}] 非对象")
                _check_lane_beat(c, f"{t}[{i}].connections[{j}]",
                                 hidden=bool(c.get("hidden")))
            bars.append(el)
        else:
            raise ValueError(f"元素[{i}] 未知 type {t!r}")
    # BPM 线按 beat 排序，同拍多条取最后一条
    bpm_lines.sort(key=lambda x: x[0])
    dedup: list[tuple[float, float]] = []
    for beat, bpm in bpm_lines:
        if dedup and dedup[-1][0] == beat:
            dedup[-1] = (beat, bpm)
        else:
            dedup.append((beat, bpm))
    return {"bpm_lines": dedup, "singles": singles,
            "directionals": directionals, "bars": bars, "ignored": ignored}


def press_events(chart) -> list[dict]:
    """按下事件列表（口径见模块 docstring），按 (beat, lane) 排序。

    每项 {beat, lane, hand, source, flick}；source 为 Single /
    Directional / Long / Slide（绿条事件来自非 hidden connections，
    另带 connection_index / is_head / is_tail）。chart 可传原始数组
    或 parse_chart 的结果。
    """
    parsed = chart if isinstance(chart, dict) and "bars" in chart \
        else parse_chart(chart)
    events: list[dict] = []
    for el in parsed["singles"]:
        events.append({"beat": float(el["beat"]), "lane": float(el["lane"]),
                       "source": "Single", "flick": bool(el.get("flick"))})
    for el in parsed["directionals"]:
        events.append({"beat": float(el["beat"]), "lane": float(el["lane"]),
                       "source": "Directional", "flick": False})
    for el in parsed["bars"]:
        conns = el["connections"]
        for j, c in enumerate(conns):
            if c.get("hidden"):
                continue
            events.append({"beat": float(c["beat"]), "lane": float(c["lane"]),
                           "source": el["type"], "flick": bool(c.get("flick")),
                           "connection_index": j,
                           "is_head": j == 0, "is_tail": j == len(conns) - 1})
    for e in events:
        e["hand"] = _hand(e["lane"])
    events.sort(key=lambda e: (e["beat"], e["lane"]))
    return events


def beat_to_seconds(bpm_lines: list[tuple[float, float]], beat: float) -> float:
    """拍 -> 秒（相对第一条 BPM 线的 beat 处为 0 秒；之前的拍按首段
    BPM 外推）。无 BPM 线抛 ValueError。"""
    if not bpm_lines:
        raise ValueError("谱面缺少 BPM 线，无法换算秒")
    sec, prev_beat, prev_bpm = 0.0, bpm_lines[0][0], bpm_lines[0][1]
    for b, bpm in bpm_lines[1:]:
        if beat <= b:
            break
        sec += (b - prev_beat) * 60.0 / prev_bpm
        prev_beat, prev_bpm = b, bpm
    return sec + (beat - prev_beat) * 60.0 / prev_bpm


# ---------------------------------------------------------------- 分组指标
def _beat_groups(events: list[dict]) -> list[tuple[float, list[dict]]]:
    groups: dict[float, list[dict]] = {}
    for e in events:
        groups.setdefault(_beat_key(e["beat"]), []).append(e)
    return sorted(groups.items())


def _window_stats(events: list[dict], first: float, last: float,
                  width: float) -> dict:
    """事件锚定滑窗 [t, t+width)：t 取每个不同的按下拍，且窗口须完整
    落在活跃段 [first, last] 内（t+width<=last），尾部半截窗不计，
    免得结尾静默灌水独占/空闲占比。活跃段短于窗宽 -> 窗口数 0、
    占比 None。

    exclusive_share 分母为含至少一个左右手事件的窗口（纯中轨窗不算
    独占也不进分母），另报 exclusive_share_of_all_windows。
    max_*_idle_beats_in_window：窗内该手无事件的最长子区间（窗边
    到首/末该手事件、相邻该手事件间隔，取最大），再对所有窗取最大。
    """
    starts = sorted({ _beat_key(e["beat"]) for e in events
                      if _beat_key(e["beat"]) + width <= last + EPS })
    hand_times = {h: sorted(e["beat"] for e in events if e["hand"] == h)
                  for h in ("L", "R")}
    n_side = n_excl = n_left_only = n_right_only = 0
    n_left_idle = n_right_idle = n_either_idle = 0
    max_idle = {"L": 0.0, "R": 0.0}
    for t in starts:
        end = t + width
        counts = {}
        for h in ("L", "R"):
            times = hand_times[h]
            lo = bisect.bisect_left(times, t - EPS)
            hi = bisect.bisect_left(times, end - EPS)
            counts[h] = hi - lo
            if counts[h] == 0:
                idle = width
            else:
                inside = times[lo:hi]
                idle = max(inside[0] - t, end - inside[-1],
                           max((b - a for a, b in zip(inside, inside[1:])),
                               default=0.0))
            max_idle[h] = max(max_idle[h], idle)
        if counts["L"] == 0:
            n_left_idle += 1
        if counts["R"] == 0:
            n_right_idle += 1
        if counts["L"] == 0 or counts["R"] == 0:
            n_either_idle += 1
        if counts["L"] or counts["R"]:
            n_side += 1
            if counts["L"] and not counts["R"]:
                n_excl += 1
                n_left_only += 1
            elif counts["R"] and not counts["L"]:
                n_excl += 1
                n_right_only += 1
    n = len(starts)
    return {
        "width_beats": width,
        "window_count": n,
        "side_window_count": n_side,
        "exclusive_share": _share(n_excl, n_side),
        "exclusive_share_of_all_windows": _share(n_excl, n),
        "left_only_share": _share(n_left_only, n_side),
        "right_only_share": _share(n_right_only, n_side),
        "left_idle_window_share": _share(n_left_idle, n),
        "right_idle_window_share": _share(n_right_idle, n),
        "either_hand_idle_window_share": _share(n_either_idle, n),
        "max_left_idle_beats_in_window": max_idle["L"] if n else None,
        "max_right_idle_beats_in_window": max_idle["R"] if n else None,
        "max_either_hand_idle_beats_in_window":
            max(max_idle.values()) if n else None,
    }


def _hand_idle(events: list[dict], first: float, last: float) -> dict:
    """活跃段内单手最长空闲拍数：该手相邻事件间隔与首/末段
    （first->该手首事件、该手末事件->last）取最大；该手全程无事件
    则为整个活跃段长。中轨事件不算任一手活动。"""
    out = {}
    for h, name in (("L", "left"), ("R", "right")):
        times = sorted(e["beat"] for e in events if e["hand"] == h)
        if not times:
            out[f"{name}_longest_idle_beats"] = last - first
        else:
            gaps = [times[0] - first, last - times[-1]]
            gaps += [b - a for a, b in zip(times, times[1:])]
            out[f"{name}_longest_idle_beats"] = max(gaps)
    out["max_longest_idle_beats"] = max(out.values())
    return out


def _jack_stats(events: list[dict]) -> dict:
    """纵连：同整数轨相邻按下间隔。pair_share_* 分母为全部同轨相邻对
    （条件占比：同轨重复时有多快），*_per_press 分母为按下事件数
    （绝对密度）。run = 同轨连续间隔均 <=0.5 拍的极大段（长度>=2）。"""
    by_lane: dict[int, list[float]] = {}
    for e in events:
        by_lane.setdefault(_lane_bucket(e["lane"]), []).append(e["beat"])
    gaps: list[float] = []
    runs: list[int] = []
    for times in by_lane.values():
        times.sort()
        run = 1
        for a, b in zip(times, times[1:]):
            gap = b - a
            gaps.append(gap)
            if gap <= 0.5 + EPS:
                run += 1
            else:
                if run >= 2:
                    runs.append(run)
                run = 1
        if run >= 2:
            runs.append(run)
    n_pairs = len(gaps)
    le05 = sum(1 for g in gaps if g <= 0.5 + EPS)
    le025 = sum(1 for g in gaps if g <= 0.25 + EPS)
    run_bins = [r if r < 5 else "5+" for r in runs]
    run_bins = [str(r) if r != "5+" else r for r in run_bins]
    in_long_runs = sum(r for r in runs if r >= 3)
    return {
        "same_lane_pairs": n_pairs,
        "pair_share_le_0_5": _share(le05, n_pairs),
        "pair_share_le_0_25": _share(le025, n_pairs),
        "le_0_5_pairs_per_press": _share(le05, len(events)),
        "le_0_25_pairs_per_press": _share(le025, len(events)),
        "run_count": len(runs),
        "run_length_distribution": _dist(run_bins, RUN_BINS),
        "max_run_length": max(runs) if runs else 0,
        "mean_run_length": _mean(runs),
        "press_share_in_runs_ge3": _share(in_long_runs, len(events)),
    }


def _double_stats(groups: list[tuple[float, list[dict]]],
                  n_press: int) -> dict:
    """双押/多押：同拍组。span = 组内 lane max-min（原始值），分布
    按最近整数分箱 0..6（0=同轨同拍异常）；span 分布与大跨度占比
    分母为多押组（>=2），另报恰好双押组的跨度分布。"""
    multi = [g for _, g in groups if len(g) >= 2]
    doubles = [g for _, g in groups if len(g) == 2]
    spans = [max(e["lane"] for e in g) - min(e["lane"] for e in g)
             for g in multi]
    double_spans = [abs(g[0]["lane"] - g[1]["lane"]) for g in doubles]
    return {
        "beat_groups": len(groups),
        "multi_beat_groups": len(multi),
        "multi_beat_share": _share(len(multi), len(groups)),
        "double_beat_groups": len(doubles),
        "double_beat_share": _share(len(doubles), len(groups)),
        "triple_plus_groups": sum(1 for _, g in groups if len(g) >= 3),
        "press_share_in_multi": _share(sum(len(g) for g in multi), n_press),
        "span_distribution": _dist([_nearest_bin(s) for s in spans],
                                   SPAN_BINS),
        "double_span_distribution": _dist(
            [_nearest_bin(s) for s in double_spans], SPAN_BINS),
        "mean_span": _mean(spans),
        "large_span_ge4_share": _share(
            sum(1 for s in spans if s >= 4 - EPS), len(spans)),
        "adjacent_span1_share": _share(
            sum(1 for s in spans if abs(s - 1) <= EPS), len(spans)),
    }


def _bar_stats(bars: list[dict]) -> dict:
    """绿条（Long/Slide）轨迹统计，含 hidden 点：幅度 = 全部
    connections lane 的 max-min；方向变化 = 相邻节点 lane 差分
    去零后符号翻转次数（SP 弧线上去再下来 = 1）；路径长度 =
    |差分| 之和。另报只看非 hidden 点的幅度/方向变化作对照。"""
    def one(el: dict) -> dict:
        conns = sorted(el["connections"], key=lambda c: float(c["beat"]))
        lanes = [float(c["lane"]) for c in conns]
        visible = [float(c["lane"]) for c in conns if not c.get("hidden")]

        def dir_changes(seq: list[float]) -> int:
            signs = [1 if d > EPS else -1 for d in
                     (b - a for a, b in zip(seq, seq[1:])) if abs(d) > EPS]
            return sum(1 for a, b in zip(signs, signs[1:]) if a != b)

        return {
            "amplitude": max(lanes) - min(lanes),
            "visible_amplitude": (max(visible) - min(visible)) if visible else 0.0,
            "direction_changes": dir_changes(lanes),
            "visible_direction_changes": dir_changes(visible),
            "path_length": sum(abs(b - a) for a, b in zip(lanes, lanes[1:])),
            "start_end_displacement": abs(lanes[-1] - lanes[0]),
            "duration_beats": float(conns[-1]["beat"]) - float(conns[0]["beat"]),
            "connections": len(conns),
            "visible_connections": len(visible),
            "hidden_connections": len(conns) - len(visible),
            "tail_flick": bool(conns[-1].get("flick")),
            "any_flick": any(c.get("flick") and not c.get("hidden")
                             for c in conns),
        }

    def summarize(items: list[dict]) -> dict:
        amps = [x["amplitude"] for x in items]
        return {
            "count": len(items),
            "amplitude_distribution": _dist(
                [_nearest_bin(a) for a in amps], AMP_BINS),
            "mean_amplitude": _mean(amps),
            "mean_visible_amplitude": _mean(
                x["visible_amplitude"] for x in items),
            "amplitude_ge2_share": _share(
                sum(1 for a in amps if a >= 2 - EPS), len(amps)),
            "amplitude_ge1_share": _share(
                sum(1 for a in amps if a >= 1 - EPS), len(amps)),
            "mean_direction_changes": _mean(
                x["direction_changes"] for x in items),
            "direction_change_ge1_share": _share(
                sum(1 for x in items if x["direction_changes"] >= 1),
                len(items)),
            "mean_visible_direction_changes": _mean(
                x["visible_direction_changes"] for x in items),
            "mean_path_length": _mean(x["path_length"] for x in items),
            "mean_start_end_displacement": _mean(
                x["start_end_displacement"] for x in items),
            "mean_duration_beats": _mean(
                x["duration_beats"] for x in items),
            "mean_connections": _mean(x["connections"] for x in items),
            "mean_visible_connections": _mean(
                x["visible_connections"] for x in items),
            "hidden_connection_share": _share(
                sum(x["hidden_connections"] for x in items),
                sum(x["connections"] for x in items)),
            "tail_flick_share": _share(
                sum(1 for x in items if x["tail_flick"]), len(items)),
            "any_flick_share": _share(
                sum(1 for x in items if x["any_flick"]), len(items)),
        }

    longs = [one(el) for el in bars if el["type"] == "Long"]
    slides = [one(el) for el in bars if el["type"] == "Slide"]
    return {"combined": summarize(longs + slides),
            "Long": summarize(longs), "Slide": summarize(slides)}


def _alternation_stats(groups: list[tuple[float, list[dict]]],
                       n_press: int) -> dict:
    """左右手交替段：以同拍组为单位分类——仅左/仅右（含中轨陪同）
    为单侧组，左右都有为双侧组（打断交替段），纯中轨组中立跳过
    （不打断）。交替 run = 单侧组序列中手别逐组交替的极大段，
    长度以组数计（单侧组通常 1 个按下事件，中轨陪同时多 1）。
    long = 长度 >=6 的段；segment_share 分母为全部极大交替段
    （含长度 1 的孤段），press_share 分母为全部按下事件。"""
    sides: list[str | None] = []       # 'L'/'R'/None(双侧,分隔)
    group_sizes: list[int] = []
    for _, g in groups:
        hands = {e["hand"] for e in g}
        if "L" in hands and "R" in hands:
            sides.append(None)
            group_sizes.append(len(g))
        elif "L" in hands:
            sides.append("L")
            group_sizes.append(len(g))
        elif "R" in hands:
            sides.append("R")
            group_sizes.append(len(g))
        # 纯中轨组：跳过，不进序列也不打断
    runs: list[tuple[int, int]] = []   # (组数, 按下事件数)
    transitions = alternations = 0
    cur_len = cur_press = 0
    prev: str | None = None
    for side, size in zip(sides, group_sizes):
        if side is None:
            if cur_len:
                runs.append((cur_len, cur_press))
            cur_len = cur_press = 0
            prev = None
            continue
        if prev is not None:
            transitions += 1
            if side != prev:
                alternations += 1
        if prev is not None and side != prev:
            cur_len += 1
            cur_press += size
        else:
            if cur_len:
                runs.append((cur_len, cur_press))
            cur_len, cur_press = 1, size
        prev = side
    if cur_len:
        runs.append((cur_len, cur_press))
    lengths = [r[0] for r in runs]
    long_runs = [r for r in runs if r[0] >= 6]
    return {
        "side_groups": sum(1 for s in sides if s is not None),
        "both_side_groups": sum(1 for s in sides if s is None),
        "alternation_transition_share": _share(alternations, transitions),
        "run_count": len(runs),
        "mean_run_length": _mean(lengths),
        "max_run_length": max(lengths) if lengths else 0,
        "long_run_count_ge6": len(long_runs),
        "long_run_segment_share": _share(len(long_runs), len(runs)),
        "mean_long_run_length": _mean(r[0] for r in long_runs),
        "press_share_in_long_runs": _share(
            sum(r[1] for r in long_runs), n_press),
    }


def _displacement_stats(events: list[dict]) -> dict:
    """同手位移：左右手各自的按下序列相邻对 |lane 差|（原始 lane），
    同拍同手多押对不算位移（那是和弦不是移动，跳过该对；其后一对
    从该组最后一个事件起算）。

    主口径中轨双计：左手序列含 lane 0-3、右手序列含 lane 3-6
    （中轨任一手可打；纯侧区位移最大 2 轨，>=3 大跳无从谈起）。
    side_only 为纯侧区（0-2 / 4-6，中轨不进序列）对照摘要。"""
    def seq_dists(hands: tuple[str, ...]) -> list[float]:
        seq = [e for e in events if e["hand"] in hands]
        return [abs(b["lane"] - a["lane"]) for a, b in zip(seq, seq[1:])
                if _beat_key(b["beat"]) != _beat_key(a["beat"])]

    def summarize(ds: list[float]) -> dict:
        return {
            "pairs": len(ds),
            "mean": _mean(ds),
            "ge3_share": _share(sum(1 for d in ds if d >= 3 - EPS), len(ds)),
            "ge2_share": _share(sum(1 for d in ds if d >= 2 - EPS), len(ds)),
            "zero_share": _share(sum(1 for d in ds if d <= EPS), len(ds)),
        }

    left_ds = seq_dists(("L", "C"))
    right_ds = seq_dists(("R", "C"))
    dists = left_ds + right_ds
    side_ds = seq_dists(("L",)) + seq_dists(("R",))
    return {
        **summarize(dists),
        "distribution": _dist([_nearest_bin(d) for d in dists], DISP_BINS),
        "left": summarize(left_ds),
        "right": summarize(right_ds),
        "side_only": summarize(side_ds),
    }


# ---------------------------------------------------------------- 主入口
def pattern_stats(chart) -> dict:
    """Bestdori 数组 -> 写法指标 dict（结构见模块 docstring 与各
    _*_stats 的定义注释）。空谱（无按下事件）计数为 0、占比 None。"""
    parsed = parse_chart(chart)
    events = press_events(parsed)
    n = len(events)
    groups = _beat_groups(events)
    first = events[0]["beat"] if events else None
    last = events[-1]["beat"] if events else None
    span_beats = (last - first) if n >= 2 else (0.0 if n == 1 else None)

    # 轨道分布（按下事件，整数轨）与双手负载
    lane_counts = Counter(_lane_bucket(e["lane"]) for e in events)
    hand_counts = Counter(e["hand"] for e in events)
    left, center, right = (hand_counts.get(h, 0) for h in ("L", "C", "R"))

    # 类型占比：元素级（Single 非粉 / Single 粉=flick / Directional /
    # Long / Slide，分母为音符元素数）与按下事件级（绿条非 hidden
    # 节点按来源计，带 flick 的节点计 flick，分母为按下事件数）
    el_counts = Counter()
    for el in parsed["singles"]:
        el_counts["flick" if el.get("flick") else "Single"] += 1
    el_counts["Directional"] += len(parsed["directionals"])
    for el in parsed["bars"]:
        el_counts[el["type"]] += 1
    n_elements = sum(el_counts.values())
    press_type_counts = Counter()
    for e in events:
        press_type_counts["flick" if e["flick"] else e["source"]] += 1

    # 密度：NPS 用谱内 BPM 元素分段换算，活跃段首末按下跨度为分母
    bpm_lines = parsed["bpm_lines"]
    span_s = None
    if bpm_lines and n >= 2 and span_beats > 0:
        span_s = (beat_to_seconds(bpm_lines, last)
                  - beat_to_seconds(bpm_lines, first))

    return {
        "press_count": n,
        "note_elements": n_elements,
        "ignored_elements": parsed["ignored"],
        "first_beat": first,
        "last_beat": last,
        "span_beats": span_beats,
        "span_s": span_s,
        "bpm_segments": [{"beat": b, "bpm": bpm} for b, bpm in bpm_lines],
        "initial_bpm": bpm_lines[0][1] if bpm_lines else None,
        "mean_bpm": (span_beats / span_s * 60.0) if span_s else None,
        "density": {
            "notes_per_beat": _share(n, span_beats) if span_beats else None,
            "nps": _share(n, span_s) if span_s else None,
        },
        "lane_counts": [int(lane_counts.get(i, 0)) for i in range(7)],
        "lane_distribution_pct": [
            (100.0 * lane_counts.get(i, 0) / n) if n else None
            for i in range(7)],
        "hand_load": {
            "left_count": left, "center_count": center, "right_count": right,
            "left_share": _share(left, n),
            "center_share": _share(center, n),
            "right_share": _share(right, n),
            "left_right_ratio": _share(left, right),
        },
        "hand_idle": _hand_idle(events, first, last) if n else {
            "left_longest_idle_beats": None,
            "right_longest_idle_beats": None,
            "max_longest_idle_beats": None},
        "windows": {str(int(w)): (_window_stats(events, first, last, w)
                                  if n else {
                                      "width_beats": w, "window_count": 0,
                                      "side_window_count": 0,
                                      "exclusive_share": None,
                                      "exclusive_share_of_all_windows": None,
                                      "left_only_share": None,
                                      "right_only_share": None,
                                      "left_idle_window_share": None,
                                      "right_idle_window_share": None,
                                      "either_hand_idle_window_share": None,
                                      "max_left_idle_beats_in_window": None,
                                      "max_right_idle_beats_in_window": None,
                                      "max_either_hand_idle_beats_in_window":
                                          None})
                    for w in WINDOW_BEATS},
        "jacks": _jack_stats(events),
        "doubles": _double_stats(groups, n),
        "bars": _bar_stats(parsed["bars"]),
        "alternation": _alternation_stats(groups, n),
        "displacement": _displacement_stats(events),
        "type_counts_elements": {k: int(el_counts.get(k, 0))
                                 for k in TYPE_KEYS},
        "type_ratio_elements": {k: _share(el_counts.get(k, 0), n_elements)
                                for k in TYPE_KEYS},
        "type_counts_press": {k: int(press_type_counts.get(k, 0))
                              for k in TYPE_KEYS},
        "type_ratio_press": {k: _share(press_type_counts.get(k, 0), n)
                             for k in TYPE_KEYS},
    }


# ---------------------------------------------------------------- 批量聚合
def infer_difficulty(path: Path) -> str:
    """从文件名（取最后一个难度词）或最近的父目录名推断难度。"""
    def find(text: str) -> str | None:
        tokens = re.split(r"[^A-Za-z]+", text.lower())
        hits = [t.upper() for t in tokens if t.upper() in DIFFICULTIES]
        return hits[-1] if hits else None

    hit = find(path.stem)
    if hit:
        return hit
    for parent in path.parents:
        hit = find(parent.name)
        if hit:
            return hit
    return "UNKNOWN"


def flatten_stats(stats: dict, prefix: str = "") -> dict[str, float]:
    """指标 dict -> {点分路径: 数值}，供聚合。跳过 bpm_segments
    （变长结构）与 None/布尔。列表按下标展开（lane_distribution_pct.0）。"""
    out: dict[str, float] = {}
    for key, value in stats.items():
        if key == "bpm_segments":
            continue
        path = f"{prefix}.{key}" if prefix else key
        if isinstance(value, dict):
            out.update(flatten_stats(value, path))
        elif isinstance(value, list):
            for i, item in enumerate(value):
                if _is_num(item):
                    out[f"{path}.{i}"] = float(item)
        elif _is_num(value):
            out[path] = float(value)
    return out


def percentile(sorted_values: list[float], p: float) -> float:
    """线性插值分位数（与 numpy 默认一致），p in [0,1]，输入已排序非空。"""
    if len(sorted_values) == 1:
        return sorted_values[0]
    rank = p * (len(sorted_values) - 1)
    lo = int(math.floor(rank))
    hi = min(lo + 1, len(sorted_values) - 1)
    return sorted_values[lo] + (sorted_values[hi] - sorted_values[lo]) \
        * (rank - lo)


def weighted_percentile(values: list[float], weights: list[float],
                        p: float) -> float:
    """加权分位数（累积权重位置线性插值），p in [0,1]。

    权重先归一化到均值 1（尺度不变：全体权重乘常数结果不变），
    按值排序后第 i 点位置 = (cum_before + (w_i-1)/2) / (n-1)
    （钳制到 [0,1]），在 (位置, 值) 间线性插值。等权时位置退化为
    i/(n-1)，与 percentile 完全一致，不产生方法伪差。权重 <=0 的
    点不参与（如社区权重 0 的对照谱）；无正权重抛 ValueError。"""
    pairs = sorted((float(v), float(w)) for v, w in zip(values, weights)
                   if w > 0)
    if not pairs:
        raise ValueError("weighted_percentile 无正权重样本")
    if len(pairs) == 1:
        return pairs[0][0]
    n = len(pairs)
    scale = n / sum(w for _, w in pairs)
    positions, cum = [], 0.0
    for _, w in pairs:
        w *= scale
        pos = (cum + (w - 1.0) / 2.0) / (n - 1)
        positions.append(max(0.0, min(1.0, pos)))
        cum += w
    if p <= positions[0]:
        return pairs[0][0]
    if p >= positions[-1]:
        return pairs[-1][0]
    i = bisect.bisect_right(positions, p) - 1
    while positions[i + 1] <= positions[i]:   # 钳制造成的重合位置
        i += 1
    frac = (p - positions[i]) / (positions[i + 1] - positions[i])
    return pairs[i][0] + (pairs[i + 1][0] - pairs[i][0]) * frac


def aggregate_records(records: list[dict],
                      use_weights: bool = False) -> dict:
    """records: [{file, difficulty, stats}] -> 按难度聚合
    {难度: {n_charts, metrics: {路径: {n, median, p25, p75}}}}。
    某指标在某谱为 None 时该谱不进该指标的样本（n 单独报）。

    use_weights=True 时读每条 record 的 weight（缺省 1.0，须 >=0），
    每指标另报 weighted_median/p25/p75、weight_sum（该指标样本的
    权重和）、n_positive_weight；难度层另报 weight_sum 与
    effective_sample_size = (Σw)^2/Σw^2。权重 0 的谱仍计入未加权
    统计，只从加权统计中排除。"""
    by_diff: dict[str, list[dict]] = {}
    for r in records:
        by_diff.setdefault(r["difficulty"], []).append(r)
    order = {d: i for i, d in enumerate(DIFFICULTIES)}
    result = {}
    for diff in sorted(by_diff, key=lambda d: (order.get(d, 99), d)):
        recs = by_diff[diff]
        values: dict[str, list[float]] = {}
        weights: dict[str, list[float]] = {}
        for r in recs:
            w = float(r.get("weight", 1.0)) if use_weights else 1.0
            if w < 0:
                raise ValueError(f"权重不能为负：{r.get('file')} w={w}")
            for path, v in flatten_stats(r["stats"]).items():
                values.setdefault(path, []).append(v)
                weights.setdefault(path, []).append(w)
        metrics = {}
        for path in sorted(values):
            vs = sorted(values[path])
            entry = {"n": len(vs), "median": percentile(vs, 0.5),
                     "p25": percentile(vs, 0.25),
                     "p75": percentile(vs, 0.75)}
            if use_weights:
                ws = weights[path]
                entry["weight_sum"] = sum(ws)
                entry["n_positive_weight"] = sum(1 for w in ws if w > 0)
                if entry["n_positive_weight"]:
                    entry["weighted_median"] = weighted_percentile(
                        values[path], ws, 0.5)
                    entry["weighted_p25"] = weighted_percentile(
                        values[path], ws, 0.25)
                    entry["weighted_p75"] = weighted_percentile(
                        values[path], ws, 0.75)
                else:
                    entry["weighted_median"] = entry["weighted_p25"] = \
                        entry["weighted_p75"] = None
            metrics[path] = entry
        agg = {"n_charts": len(recs), "metrics": metrics}
        if use_weights:
            ws_all = [float(r.get("weight", 1.0)) for r in recs]
            agg["weight_sum"] = sum(ws_all)
            agg["n_positive_weight"] = sum(1 for w in ws_all if w > 0)
            agg["effective_sample_size"] = (
                sum(ws_all) ** 2 / sum(w * w for w in ws_all)
                if any(ws_all) else None)
        result[diff] = agg
    return result


def collect_charts(path: Path, recursive: bool = True,
                   difficulty: str | None = None) -> tuple[list[dict], list[dict]]:
    """单文件或目录 -> (records, skipped)。非谱面 JSON 跳过并记录原因，
    不让一张坏谱拖垮整批；文件不存在抛 FileNotFoundError。"""
    if path.is_file():
        files = [path]
    elif path.is_dir():
        files = sorted(path.rglob("*.json") if recursive
                       else path.glob("*.json"))
    else:
        raise FileNotFoundError(f"路径不存在：{path}")
    records, skipped = [], []
    for f in files:
        try:
            chart = json.loads(f.read_text(encoding="utf-8"))
            stats = pattern_stats(chart)
        except (ValueError, json.JSONDecodeError, UnicodeDecodeError) as e:
            skipped.append({"file": str(f), "reason": str(e)})
            continue
        records.append({
            "file": str(f),
            "difficulty": (difficulty.upper() if difficulty
                           else infer_difficulty(f)),
            "stats": stats,
        })
    return records, skipped


def _fmt_num(v) -> str:
    if v is None:
        return "—"
    if abs(v) >= 100:
        return f"{v:.1f}"
    if abs(v) >= 10:
        return f"{v:.2f}"
    return f"{v:.3f}"


def render_markdown(aggregate: dict, skipped: list[dict]) -> str:
    lines = ["# ChartForge 写法统计（按难度聚合）", ""]
    for diff, agg in aggregate.items():
        lines += [f"## {diff}（{agg['n_charts']} 张）", "",
                  "| 指标 | 中位数 | p25 | p75 | n |",
                  "|---|---:|---:|---:|---:|"]
        for path, m in agg["metrics"].items():
            lines.append(f"| {path} | {_fmt_num(m['median'])} | "
                         f"{_fmt_num(m['p25'])} | {_fmt_num(m['p75'])} | "
                         f"{m['n']} |")
        lines.append("")
    if skipped:
        lines += ["## 跳过的文件", ""]
        lines += [f"- `{s['file']}`：{s['reason']}" for s in skipped]
        lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="ChartForge 写法统计：目录批量按难度聚合"
                    "（中位数/p25/p75）")
    ap.add_argument("path", help="谱面 JSON 文件或目录")
    ap.add_argument("--format", choices=("md", "json"), default="md",
                    help="输出格式，默认 md")
    ap.add_argument("--recursive", action=argparse.BooleanOptionalAction,
                    default=True, help="目录递归查找（默认开，--no-recursive 关）")
    ap.add_argument("--difficulty", choices=DIFFICULTIES, default=None,
                    help="统一指定难度（覆盖文件名推断）")
    ap.add_argument("--per-chart", action=argparse.BooleanOptionalAction,
                    default=True,
                    help="JSON 输出含每谱明细（默认开，--no-per-chart 关）")
    ap.add_argument("-o", "--output", default=None, help="写到文件而非 stdout")
    args = ap.parse_args(argv)

    try:
        records, skipped = collect_charts(
            Path(args.path), recursive=args.recursive,
            difficulty=args.difficulty)
    except FileNotFoundError as e:
        print(str(e), file=sys.stderr)
        return 2
    if not records:
        print(f"没有可统计的谱面（跳过 {len(skipped)} 个文件）",
              file=sys.stderr)
        for s in skipped:
            print(f"  跳过 {s['file']}：{s['reason']}", file=sys.stderr)
        return 2
    aggregate = aggregate_records(records)
    if args.format == "json":
        payload: dict = {"by_difficulty": aggregate, "skipped": skipped}
        if args.per_chart:
            payload["charts"] = records
        text = json.dumps(payload, ensure_ascii=False, indent=2)
    else:
        text = render_markdown(aggregate, skipped)
    if args.output:
        Path(args.output).write_text(text + "\n", encoding="utf-8")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
