"""谱面导出：内部 JSON 与 Bestdori 风格 JSON 数组（统一入口 export_bestdori）。

内部格式（ChartForge 自己的格式，评估器 / 预览器直接读）：
    {
      "meta":  {"title", "difficulty", "bpm", "offset_ms", "bar_start_mod", "duration_ms", ...统计},
      "notes": [{"time_ms", "lane", "type": "tap|long|flick|slide",
                 "end_ms", "end_lane", "end_flick", "direction", "hand"}]
    }
    **time_ms / end_ms 是绝对音频时间**（相对音频起点 t=0 的毫秒）；
    offset_ms 只是节拍网格第一拍的时刻（拍相位），不加到音符时间上。
    meta 可选 "tempo_map": [[起始拍, BPM], ...]（拍数以第一拍为 0）表达变速；
    long 可选 "connections"/"path" 节点数组（含头尾，中间节点可带 hidden/flick）。

Bestdori 格式（社区事实标准，由 Bestdori 前端读取逻辑核实）：
- 裸 JSON 数组，每个元素带 "type"。
- "BPM": {"type": "BPM", "beat": 0, "bpm": 180}，拍数按前一条 BPM 线的 bpm 累计成时间。
- "Single": {"type": "Single", "beat": 2.5, "lane": 3}，粉键加 "flick": true。
- "Directional": {"type": "Directional", "beat", "lane", "direction": "Left"|"Right", "width"}（方向滑键）。
- "Long" / "Slide": {"type": ..., "connections": [{"beat", "lane", "hidden"?, "flick"?}, ...]}，
  第一个节点是头、最后一个节点是尾；中间节点带 "hidden": true 表示不判定。
- lane 0 起算（0 最左，6 最右，允许 .5 半轨）；布尔字段只在为 true 时出现。
- **没有 offset 字段**，offset 怎么编码两种模式都保留（与 AAO Editor / Sonolus
  的实际约定未经实测，待用户实测后定默认）：
    offset_mode="bpm_line"（默认）：第一条 BPM 线放在 beat = offset 换算的拍数处，
      音符 beat 为绝对拍数。预览器（beat 0 = 0 ms 锚定）直接读出绝对时间；
      评估器 bestdori_to_chart / _bestdori_to_notes 解析时须传
      offset_ms=meta.offset_ms（它把第一条 BPM 线锚在 offset_ms 处）。
    offset_mode="zero"：BPM 线在 beat 0，音符 beat 以第一拍为 0（小节线落在
      整数拍，编辑器里好看），绝对时间整体少 offset，播放端需另行给 offset
      （Sonolus bestdoriToLevelData 的外部 offset 参数就是这个用途）；
      评估器同样传 offset_ms=meta.offset_ms 即可复原绝对时间。
- 音符数（官方/严格口径）= Single + Directional + Long/Slide 的非 hidden 节点数：
  长按头尾各算 1。评估侧主口径只数按下事件（长按尾松手不计），见
  scripts/evaluate_chart.py 的 press_events。

内部分类（与 scripts/evaluate_chart.py 一致）：
    tap                       单键
    flick                     粉键（无 end）
    long                      长按 / 变轨滑条：end_ms 必填，end_lane ≠ lane 表示变轨，end_flick 尾带粉
    slide                     方向滑键（SPECIAL 特有）：direction "left"/"right"，无 end

内部分类 → Bestdori：
    tap                       → Single
    flick                     → Single + flick: true
    long（全程同轨）            → Long，connections 节点数组
    long（变轨滑条）            → Slide，connections 节点数组；尾带 flick 时尾节点 flick: true
    slide（方向滑键）           → Directional

旧入口 to_bestdori(chart, beat_origin="audio"|"first_beat") 保留兼容、已弃用：
"audio" = BPM 线在 beat 0 + 音符绝对拍（阶段 2 旧默认，generate.py 在用）；
"first_beat" 等价于 offset_mode="zero"。新代码用 export_bestdori。
"""

from __future__ import annotations

import json
import math

from .chart import Chart, ChartNote

__all__ = [
    "to_internal_dict",
    "to_internal_json",
    "export_bestdori",
    "wrap_community",
    "roundtrip_check",
    "to_bestdori",
    "to_bestdori_json",
    "bestdori_to_chart",
    "validate_chart",
]

NOTE_TYPES = ("tap", "long", "slide", "flick")
# 量化吸附网格（拍）：整拍/8分/16分/32分 + 三连系。生成器音符本已量化，
# ms 浮点往返会带出 7.9997 这类尾巴，吸附回格点让谱面干净。
_SNAP_GRIDS = (1.0, 0.5, 0.25, 1 / 3, 1 / 6, 0.125)
_SNAP_TOL = 0.02  # 拍


# ---------------------------------------------------------------- 校验


def validate_chart(chart: Chart) -> list[str]:
    """返回问题清单（空 = 合法）：轨道范围、时间单调、长按尾在头之后、类型取值。"""
    issues = []
    seen: set[tuple[float, int]] = set()
    for n in chart.notes:
        if not 0 <= n.lane <= 6:
            issues.append(f"{n.time_ms:.0f}ms lane {n.lane} 越界")
        if n.type not in NOTE_TYPES:
            issues.append(f"{n.time_ms:.0f}ms 未知类型 {n.type!r}")
        if n.type == "long":
            if n.end_ms is None:
                issues.append(f"{n.time_ms:.0f}ms long 缺 end_ms")
            elif n.end_ms <= n.time_ms:
                issues.append(f"{n.time_ms:.0f}ms long 尾 {n.end_ms:.0f}ms 不在头之后")
        if n.type == "slide" and n.direction not in ("left", "right"):
            issues.append(f"{n.time_ms:.0f}ms 方向滑键缺 direction")
        if n.end_lane is not None and not 0 <= n.end_lane <= 6:
            issues.append(f"{n.time_ms:.0f}ms end_lane {n.end_lane} 越界")
        if n.connections is not None:
            if n.type != "long":
                issues.append(f"{n.time_ms:.0f}ms {n.type} 不应带 connections")
            elif len(n.connections) < 2:
                issues.append(f"{n.time_ms:.0f}ms connections 至少 2 个节点")
            else:
                prev = None
                for c in n.connections:
                    if not 0.0 <= float(c["lane"]) <= 6.0:
                        issues.append(
                            f"{n.time_ms:.0f}ms connections lane 越界 {c['lane']}")
                    if prev is not None and float(c["time_ms"]) <= prev:
                        issues.append(
                            f"{n.time_ms:.0f}ms connections 时间未严格递增")
                    prev = float(c["time_ms"])
                if abs(float(n.connections[0]["time_ms"]) - n.time_ms) > 1.0:
                    issues.append(f"{n.time_ms:.0f}ms connections 首节点与头不一致")
        key = (round(n.time_ms, 3), n.lane)
        if key in seen:
            issues.append(f"{n.time_ms:.0f}ms lane {n.lane} 重复音符")
        seen.add(key)
    return issues


# ---------------------------------------------------------------- 内部 JSON


def to_internal_dict(chart: Chart) -> dict:
    return chart.to_dict()


def to_internal_json(chart: Chart, indent: int | None = 1) -> str:
    return json.dumps(chart.to_dict(), ensure_ascii=False, indent=indent)


# ---------------------------------------------------------------- Bestdori 统一入口


def _snap_beat(beat: float, tol: float = _SNAP_TOL) -> float:
    """吸附到最近的细分格（容差内才吸，吸不动原样保留）。"""
    best, best_err = beat, tol
    for grid in _SNAP_GRIDS:
        cand = round(beat / grid) * grid
        err = abs(cand - beat)
        if err < best_err:
            best, best_err = cand, err
    return round(best, 6)


class _TempoMap:
    """拍数（第一拍为 0）<-> 毫秒（相对 offset）分段换算。"""

    def __init__(self, tempo_map, default_bpm: float):
        if tempo_map:
            segs = sorted((float(b), float(bpm)) for b, bpm in tempo_map)
        else:
            segs = [(0.0, float(default_bpm))]
        if segs[0][0] != 0.0:
            segs.insert(0, (0.0, segs[0][1]))
        # 同拍多条取最后一条
        dedup: list[tuple[float, float]] = []
        for beat, bpm in segs:
            if bpm <= 0 or not math.isfinite(bpm):
                raise ValueError(f"tempo_map BPM 非正或非有限: {bpm}")
            if dedup and dedup[-1][0] == beat:
                dedup[-1] = (beat, bpm)
            else:
                dedup.append((beat, bpm))
        self.segs = dedup
        # 每段起始的相对毫秒
        self.seg_ms = [0.0]
        for i in range(1, len(dedup)):
            self.seg_ms.append(self.seg_ms[-1]
                               + (dedup[i][0] - dedup[i - 1][0])
                               * 60000.0 / dedup[i - 1][1])

    def ms_to_beat(self, rel_ms: float) -> float:
        """相对 offset 的毫秒 -> 拍数（负值按首段外推，弱起音符）。"""
        i = 0
        for j in range(1, len(self.segs)):
            if rel_ms >= self.seg_ms[j]:
                i = j
            else:
                break
        return self.segs[i][0] + (rel_ms - self.seg_ms[i]) * self.segs[i][1] / 60000.0


def _check_lane(lane, where: str):
    lane = float(lane)
    if not math.isfinite(lane) or not 0.0 <= lane <= 6.0:
        raise ValueError(f"{where}: lane 越界或非有限: {lane}")
    return int(lane) if lane == int(lane) else lane


def _num(x: float):
    return int(x) if float(x) == int(x) else x


def _export_dict(chart: dict, *, shift: float, bpm_line_shift: float,
                 snap: bool) -> tuple[list, list[str]]:
    """内部 dict -> Bestdori 数组。shift 平移全部音符拍数，bpm_line_shift 平移 BPM 线。

    bpm_line 模式 shift=bpm_line_shift=offset_beats；zero 模式两者为 0；
    旧 beat_origin="audio" 是 shift=offset_beats、bpm_line_shift=0。
    坏音符（类型未知、lane 越界、长按尾<=头、方向非法）直接抛 ValueError
    并指出下标——导出层不静默修谱，问题应回生成层修。
    """
    meta = chart.get("meta", {})
    bpm = float(meta.get("bpm", 180))
    if bpm <= 0 or not math.isfinite(bpm):
        raise ValueError(f"meta.bpm 非正或非有限: {bpm}")
    offset_ms = float(meta.get("offset_ms", 0.0))
    tempo = _TempoMap(meta.get("tempo_map"), bpm)
    warnings: list[str] = []

    def to_beat(time_ms: float) -> float:
        # 先在相对拍域吸附（细分格以第一拍为原点），再平移 offset，
        # 否则 offset 的小数部分会把三连/16 分位带偏出格
        rel = tempo.ms_to_beat(float(time_ms) - offset_ms)
        if snap:
            rel = _snap_beat(rel)
        return round(rel + shift, 6)

    elements: list[dict] = [
        {"type": "BPM", "bpm": _num(b), "beat": round(bpm_line_shift + beat, 6)}
        for beat, b in tempo.segs
    ]

    for idx, n in enumerate(chart.get("notes", [])):
        where = f"notes[{idx}]"
        ntype = n.get("type")
        if ntype not in NOTE_TYPES:
            raise ValueError(f"{where}: 未知 type: {ntype!r}")
        time_ms = float(n["time_ms"])
        if not math.isfinite(time_ms) or time_ms < 0:
            raise ValueError(f"{where}: time_ms 非法: {time_ms}")
        lane = _check_lane(n["lane"], where)
        beat = to_beat(time_ms)

        if ntype in ("tap", "flick"):
            el = {"type": "Single", "beat": beat, "lane": lane}
            if ntype == "flick":
                el["flick"] = True
            elements.append(el)

        elif ntype == "slide":  # 方向滑键
            direction = str(n.get("direction", "")).lower()
            if direction not in ("left", "right"):
                raise ValueError(f"{where}: slide direction 非法: {n.get('direction')!r}")
            width = int(round(float(n.get("width", 1))))
            if width < 1:
                raise ValueError(f"{where}: width 非法: {n.get('width')!r}")
            if lane + width - 1 > 6:
                warnings.append(f"{where}: 方向键 lane {lane} + width {width} "
                                f"超出右界，width 钳到 {7 - int(lane)}")
                width = 7 - int(lane)
            elements.append({"type": "Directional", "beat": beat, "lane": lane,
                             "direction": direction.capitalize(), "width": width})

        else:  # long
            conns = _long_connections(n, where, to_beat)
            straight = all(c["lane"] == conns[0]["lane"] for c in conns)
            elements.append({"type": "Long" if straight else "Slide",
                             "connections": conns})

    # 按 beat 排序；同 beat 时 BPM 线在前，其余保持生成顺序（双押不拆散）
    def sort_key(item):
        i, el = item
        beat = el["beat"] if "beat" in el else el["connections"][0]["beat"]
        return (beat, 0 if el["type"] == "BPM" else 1, i)

    elements = [el for _, el in sorted(enumerate(elements), key=sort_key)]
    return elements, warnings


def _long_connections(n: dict, where: str, to_beat) -> list[dict]:
    """内部 long -> connections 节点数组（含 hidden 中间节点、尾粉键）。"""
    raw = n.get("connections") or n.get("path")
    if raw:
        nodes = sorted(raw, key=lambda c: float(c["time_ms"]))
        if len(nodes) < 2:
            raise ValueError(f"{where}: long connections 至少 2 个节点")
        conns = []
        for c in nodes:
            node = {"beat": to_beat(float(c["time_ms"])),
                    "lane": _check_lane(c["lane"], where)}
            if c.get("hidden"):
                node["hidden"] = True
            if c.get("flick"):
                node["flick"] = True
            conns.append(node)
        # 头尾与外层字段对齐校验（不一致以 connections 为准并报错提示）
        if abs(float(nodes[0]["time_ms"]) - float(n["time_ms"])) > 1.0:
            raise ValueError(f"{where}: connections 首节点与 time_ms 不一致")
    else:
        if "end_ms" not in n:
            raise ValueError(f"{where}: long 缺 end_ms")
        end_lane = _check_lane(n.get("end_lane", n["lane"]), where)
        conns = [{"beat": to_beat(float(n["time_ms"])),
                  "lane": _check_lane(n["lane"], where)},
                 {"beat": to_beat(float(n["end_ms"])), "lane": end_lane}]
    if conns[-1]["beat"] <= conns[0]["beat"]:
        raise ValueError(f"{where}: long 尾拍 <= 头拍")
    for a, b in zip(conns, conns[1:]):
        if b["beat"] <= a["beat"]:
            raise ValueError(f"{where}: connections 节点拍数未严格递增")
    # end_flick（兼容旧名 tail_flick）写尾节点；首尾节点不许 hidden
    if n.get("end_flick", n.get("tail_flick")):
        conns[-1]["flick"] = True
    conns[0].pop("hidden", None)
    conns[-1].pop("hidden", None)
    return conns


def export_bestdori(chart: Chart | dict, *, offset_mode: str = "bpm_line",
                    snap: bool = True) -> tuple[list, list[str]]:
    """统一导出入口：Chart 或内部格式 dict -> (Bestdori 数组, 警告列表)。

    offset_mode="bpm_line"（默认）/ "zero"，语义见模块 docstring。
    Chart 输入先过 validate_chart，有问题整谱拒绝导出。
    """
    if offset_mode not in ("bpm_line", "zero"):
        raise ValueError(f"offset_mode 只能是 bpm_line/zero: {offset_mode!r}")
    if isinstance(chart, Chart):
        issues = validate_chart(chart)
        if issues:
            raise ValueError("谱面不合法，拒绝导出：\n  " + "\n  ".join(issues[:20]))
        data = chart.to_dict()
    else:
        data = chart
    meta = data.get("meta", {})
    bpm = float(meta.get("bpm", 180))
    if bpm <= 0 or not math.isfinite(bpm):
        raise ValueError(f"meta.bpm 非正或非有限: {bpm}")
    offset_ms = float(meta.get("offset_ms", 0.0))
    tempo = _TempoMap(meta.get("tempo_map"), bpm)
    shift = offset_ms * tempo.segs[0][1] / 60000.0 if offset_mode == "bpm_line" else 0.0
    return _export_dict(data, shift=shift, bpm_line_shift=shift, snap=snap)


def wrap_community(chart: Chart | dict, elements: list) -> dict:
    """包成 Bestdori 社区帖形态 {title, difficulty, chart}。"""
    if isinstance(chart, Chart):
        meta = {"title": chart.title, "difficulty": chart.difficulty}
    else:
        meta = chart.get("meta", {})
    return {"title": meta.get("title", ""),
            "difficulty": meta.get("difficulty", ""),
            "chart": elements}


def roundtrip_check(chart: Chart | dict, *, offset_mode: str = "bpm_line",
                    snap: bool = True) -> list[str]:
    """往返校验：导出 Bestdori 再用 bestdori_to_chart 读回，逐音符对表。

    返回问题清单（空 = 往返一致）。两种 offset_mode 读回时都传
    offset_ms=meta.offset_ms（第一条 BPM 线锚在 offset 处）。
    时间容差：吸附容差 0.02 拍换算成毫秒再加 1 ms 浮点余量。
    长按 connections 节点级对表（节点数、hidden、lane、时间容差）。
    """
    elements, _warnings = export_bestdori(chart, offset_mode=offset_mode, snap=snap)
    if isinstance(chart, Chart):
        meta, notes = chart.to_dict()["meta"], chart.to_dict()["notes"]
    else:
        meta, notes = chart.get("meta", {}), chart.get("notes", [])
    offset_ms = float(meta.get("offset_ms", 0.0))
    bpm = float(meta.get("bpm", 180))
    back = bestdori_to_chart(elements, offset_ms=offset_ms,
                             title=str(meta.get("title", "")),
                             difficulty=str(meta.get("difficulty", "")))
    tol_ms = (_SNAP_TOL * 60000.0 / bpm + 1.0) if snap else 1.0

    def key_notes(ns):
        return sorted(
            (float(n["time_ms"]), int(round(float(n["lane"]))), n["type"],
             None if n.get("end_ms") is None else float(n["end_ms"]),
             # long 的 end_lane 缺省 = 头轨（内部格式省略字段），对表前补齐
             (int(round(float(n["lane"]))) if n["type"] == "long" and n.get("end_lane") is None
              else None if n.get("end_lane") is None
              else int(round(float(n["end_lane"])))),
             bool(n.get("end_flick", n.get("tail_flick"))),
             n.get("direction") if n["type"] == "slide" else None)
            for n in ns)

    want = key_notes(notes)
    got = key_notes([{"time_ms": n.time_ms, "lane": n.lane, "type": n.type,
                      "end_ms": n.end_ms, "end_lane": n.end_lane,
                      "end_flick": n.end_flick, "direction": n.direction}
                     for n in back.notes])
    issues: list[str] = []
    # connections 节点级对表：原谱无 connections 的长按读回带
    # 头尾两节点，属等价展开，不算不一致；原谱有 connections
    # 的逐条按头时刻匹配读回节点逐个比
    want_conns = [
        (float(n["time_ms"]),
         [(float(c["time_ms"]), float(c["lane"]), bool(c.get("hidden")))
          for c in n["connections"]])
        for n in notes if n.get("connections")]
    got_pool = [
        (n.time_ms,
         [(float(c["time_ms"]), float(c["lane"]), bool(c.get("hidden")))
          for c in n.connections])
        for n in back.notes if n.connections]
    for wt, wc in want_conns:
        match = min(got_pool, key=lambda g: abs(g[0] - wt), default=None)
        if match is None or abs(match[0] - wt) > tol_ms:
            issues.append(f"往返 connections 丢失（头 {wt:.0f}ms）")
            continue
        got_pool.remove(match)
        gc = match[1]
        if len(wc) != len(gc):
            issues.append(
                f"往返 connections 节点数不一致：原 {len(wc)}，"
                f"读回 {len(gc)}（头 {wt:.0f}ms）")
            continue
        for (w_ms, w_lane, w_hid), (g_ms, g_lane, g_hid) in zip(wc, gc):
            if abs(w_ms - g_ms) > tol_ms or abs(w_lane - g_lane) > 1e-6 \
                    or w_hid != g_hid:
                issues.append(
                    f"往返 connections 节点不一致：原 "
                    f"{(w_ms, w_lane, w_hid)}，读回 {(g_ms, g_lane, g_hid)}")
    if len(want) != len(got):
        issues.append(f"往返音符数不一致：原 {len(want)}，读回 {len(got)}")
        return issues
    for w, g in zip(want, got):
        if abs(w[0] - g[0]) > tol_ms:
            issues.append(f"往返时间偏差 {g[0] - w[0]:+.1f}ms（原 {w[0]:.0f}ms lane {w[1]} {w[2]}）")
        if w[1] != g[1] or w[2] != g[2] or w[4] != g[4] or w[5] != g[5] or w[6] != g[6]:
            issues.append(f"往返字段不一致：原 {w}，读回 {g}")
        if (w[3] is None) != (g[3] is None) or (w[3] is not None and abs(w[3] - g[3]) > tol_ms):
            issues.append(f"往返长按尾偏差：原 end {w[3]}，读回 {g[3]}（头 {w[0]:.0f}ms）")
    return issues


# ---------------------------------------------------------------- 旧入口（弃用，保留兼容）


def to_bestdori(chart: Chart, beat_origin: str = "audio") -> list[dict]:
    """【已弃用】旧导出入口，保留兼容；新代码用 export_bestdori(offset_mode=...)。

    beat_origin="audio"（旧默认）：BPM 线在 beat 0、音符为绝对拍；
    beat_origin="first_beat"：等价于 export_bestdori(offset_mode="zero")。
    不做细分格吸附，保持阶段 2 的逐拍精确换算。
    """
    if beat_origin not in ("audio", "first_beat"):
        raise ValueError(f"beat_origin 须为 'audio' 或 'first_beat'，收到 {beat_origin!r}")
    issues = validate_chart(chart)
    if issues:
        raise ValueError("谱面不合法，拒绝导出：\n  " + "\n  ".join(issues[:20]))
    data = chart.to_dict()
    offset_beats = chart.offset_ms * chart.bpm / 60000.0
    shift = offset_beats if beat_origin == "audio" else 0.0
    elements, _warnings = _export_dict(data, shift=shift, bpm_line_shift=0.0, snap=False)
    return elements


def to_bestdori_json(chart: Chart, beat_origin: str = "audio", indent: int | None = None,
                     *, offset_mode: str | None = None, snap: bool = True) -> str:
    """Bestdori JSON 字符串。给 offset_mode 时走统一入口，否则旧 beat_origin 行为。"""
    if offset_mode is not None:
        elements, _warnings = export_bestdori(chart, offset_mode=offset_mode, snap=snap)
    else:
        elements = to_bestdori(chart, beat_origin)
    return json.dumps(elements, ensure_ascii=False, indent=indent)


def bestdori_to_chart(data: list, offset_ms: float = 0.0, title: str = "", difficulty: str = "") -> Chart:
    """Bestdori 数组 → Chart（export_bestdori 的逆；用于往返校验与读外部谱面）。

    offset_ms：第一条 BPM 线所在拍对应的音频时间。我们自己的两种导出
    （bpm_line / zero）都传 meta.offset_ms；旧 beat_origin="audio" 传 0。
    只支持恒速谱面（多条 BPM 线时按分段累计换算时间，Chart 里记第一条 BPM）。
    长按 connections 全节点保留进 ChartNote.connections
    （hidden/小数轨/节点 flick 都保留），头/尾另填 end_ms/end_lane。
    """
    bpm_lines = sorted((float(e["beat"]), float(e["bpm"])) for e in data if e.get("type") == "BPM")
    if not bpm_lines:
        raise ValueError("Bestdori 谱面缺少 BPM 线")

    def beat_to_ms(beat: float) -> float:
        ms, prev_beat, prev_bpm = offset_ms, bpm_lines[0][0], bpm_lines[0][1]
        for b, bpm in bpm_lines[1:]:
            if beat <= b:
                break
            ms += (b - prev_beat) * 60000.0 / prev_bpm
            prev_beat, prev_bpm = b, bpm
        return ms + (beat - prev_beat) * 60000.0 / prev_bpm

    notes: list[ChartNote] = []
    for e in data:
        t = e.get("type")
        if t == "Single":
            notes.append(ChartNote(beat_to_ms(float(e["beat"])), int(round(float(e["lane"]))),
                                   "flick" if e.get("flick") else "tap"))
        elif t == "Directional":
            d = str(e.get("direction", "Left")).lower()
            notes.append(ChartNote(beat_to_ms(float(e["beat"])), int(round(float(e["lane"]))), "slide",
                                   direction=d if d in ("left", "right") else "left"))
        elif t in ("Long", "Slide"):
            conns = sorted(e.get("connections", []), key=lambda c: float(c["beat"]))
            if len(conns) == 1:
                c = conns[0]
                notes.append(ChartNote(beat_to_ms(float(c["beat"])), int(round(float(c["lane"]))),
                                       "flick" if c.get("flick") else "tap"))
            elif len(conns) >= 2:
                head, tail = conns[0], conns[-1]
                connections = []
                for c in conns:
                    node = {"time_ms": beat_to_ms(float(c["beat"])),
                            "lane": float(c["lane"])}
                    if c.get("hidden"):
                        node["hidden"] = True
                    if c.get("flick"):
                        node["flick"] = True
                    connections.append(node)
                connections[0].pop("hidden", None)
                connections[-1].pop("hidden", None)
                notes.append(ChartNote(
                    beat_to_ms(float(head["beat"])), int(round(float(head["lane"]))), "long",
                    end_ms=beat_to_ms(float(tail["beat"])), end_lane=int(round(float(tail["lane"]))),
                    end_flick=bool(tail.get("flick")),
                    connections=connections,
                ))
    bpm = bpm_lines[0][1]
    notes.sort(key=lambda n: (n.time_ms, n.lane))
    end_ms = max((n.end_ms for n in notes if n.end_ms is not None), default=0.0)
    chart = Chart(title=title, difficulty=difficulty, bpm=bpm, offset_ms=float(offset_ms),
                  bar_start_mod=0, duration_ms=max(end_ms, max((n.time_ms for n in notes), default=0.0)),
                  notes=notes)
    chart.meta["stats"] = chart.stats()
    return chart
