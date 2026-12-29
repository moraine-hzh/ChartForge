"""模块间结构翻译层：只做结构翻译 / 单位统一 / 实现开关。

规矩（关卡 2 集成约定）：
- 不藏阈值：密度、占比、代价、拉平幅度等裁决都在调用方（chart.py）
  或各模块自己的参数表里；本层收到的数值原样搬运，只做单位换算
  （秒 <-> 毫秒、拍平移）和字段对齐。
- 不填默认值：源结构缺字段、字段长度对不齐、数值非有限、种类/
  方向非法时直接抛 ValueError / TypeError，不猜、不补、不钳制。
  目标 dataclass 自身的字段缺省（如 Section.repeat_group_id=None）
  只有在调用方显式传参说明"无此信息"时才落位，见各函数签名。
- 开关只做分发：onset_impl 选哪个检测器实现，kwargs 原样透传，
  未知实现名抛错，未知 kwargs 由实现自己抛 TypeError。

本层不 import chart / export / generator_skeleton（它们反过来
依赖生成层，顶层 import 会循环）；需要构造骨架 Section 时在函数
内延迟 import。chart.py 是主要调用方。
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from . import onset as _onset_glm
from . import onset_band as _onset_band
from . import onset_superflux as _onset_superflux
from .lane_assign import Event as LaneEvent
from .note_select import Candidate as NoteSelectCandidate
from .note_select import NoteEvent

__all__ = [
    "ONSET_IMPLS",
    "OnsetTrack",
    "detect_onsets",
    "onset_track",
    "require_flux_evidence",
    "grid_class",
    "to_note_select_candidates",
    "shift_note_events",
    "to_lane_events",
    "assigned_to_note_dicts",
    "sections_to_skeleton",
    "chart_dict_for_predict",
]

ONSET_IMPLS = ("glm", "band", "superflux")

_NOTE_KINDS = ("tap", "flick", "long", "slide")


def _finite_float(value, where: str) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{where}: 不是数值: {value!r}") from exc
    if not math.isfinite(out):
        raise ValueError(f"{where}: 非有限数值: {value!r}")
    return out


def _finite_array(values, where: str) -> np.ndarray:
    arr = np.asarray(values, dtype=float)
    if arr.ndim != 1:
        raise ValueError(f"{where}: 须为一维数组，收到 shape={arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{where}: 含非有限数值")
    return arr


# ---------------------------------------------------------------- onset 开关


@dataclass
class OnsetTrack:
    """三套 onset 实现的统一出口（单位：秒）。

    flux / flux_low / fps / hop_length 只有 glm 实现产出（tempo 与
    fusion 的证据曲线）；band / superflux 没有这两条曲线，对应字段
    为 None——不拿 band_strengths 之类冒充，调用方需要证据曲线时
    用 require_flux_evidence 显式取、缺了抛错。
    sources / band_strengths 只有 band / superflux 产出（频带来源
    标注 low/mid/high），glm 为 None。
    """

    impl: str
    times: np.ndarray
    strengths: np.ndarray
    sources: np.ndarray | None = None
    band_strengths: np.ndarray | None = None
    flux: np.ndarray | None = None
    flux_low: np.ndarray | None = None
    fps: float | None = None
    hop_length: int | None = None


def onset_track(result, impl: str) -> OnsetTrack:
    """单个实现的结果对象 -> OnsetTrack。impl 与结果类型对不上抛错。"""
    if impl not in ONSET_IMPLS:
        raise ValueError(f"未知 onset_impl {impl!r}，可选 {ONSET_IMPLS}")
    if impl == "glm":
        if not isinstance(result, _onset_glm.OnsetResult):
            raise TypeError(
                f"onset_impl='glm' 需要 onset.OnsetResult，收到 {type(result).__name__}")
        times = _finite_array(result.times, "onset.times")
        strengths = _finite_array(result.strengths, "onset.strengths")
        if len(times) != len(strengths):
            raise ValueError(
                f"onset times/strengths 长度不一致: {len(times)} vs {len(strengths)}")
        if result.flux is None or result.flux_low is None:
            raise ValueError("glm onset 结果缺 flux/flux_low 证据曲线")
        return OnsetTrack(
            impl=impl, times=times, strengths=strengths,
            flux=_finite_array(result.flux, "onset.flux"),
            flux_low=_finite_array(result.flux_low, "onset.flux_low"),
            fps=_finite_float(result.fps, "onset.fps"),
            hop_length=int(result.hop_length),
        )
    # band / superflux 共用 onset_band.OnsetResult
    if not isinstance(result, _onset_band.OnsetResult):
        raise TypeError(
            f"onset_impl={impl!r} 需要 onset_band.OnsetResult，收到 {type(result).__name__}")
    times = _finite_array(result.times, "onset.times")
    strengths = _finite_array(result.strengths, "onset.strengths")
    sources = np.asarray(result.sources, dtype=object)
    band_strengths = np.asarray(result.band_strengths, dtype=float)
    if not (len(times) == len(strengths) == len(sources) == len(band_strengths)):
        raise ValueError(
            "onset times/strengths/sources/band_strengths 长度不一致: "
            f"{len(times)}/{len(strengths)}/{len(sources)}/{len(band_strengths)}")
    if band_strengths.ndim != 2 or (len(band_strengths) and band_strengths.shape[1] != 3):
        raise ValueError(
            f"onset.band_strengths 须为 (N, 3)，收到 shape={band_strengths.shape}")
    if not np.all(np.isfinite(band_strengths)):
        raise ValueError("onset.band_strengths 含非有限数值")
    bad = [s for s in sources if s not in ("low", "mid", "high")]
    if bad:
        raise ValueError(f"onset.sources 含未知频带标注: {bad[:3]!r}")
    return OnsetTrack(impl=impl, times=times, strengths=strengths,
                      sources=sources, band_strengths=band_strengths)


def detect_onsets(y: np.ndarray, sr: int, impl: str, onset_kw: dict | None = None) -> OnsetTrack:
    """onset 实现开关：impl 分发到三套检测器，onset_kw 原样透传。

    三套实现的 kwargs 语义不通用（如 k 在 band/superflux 含义不同、
    glm 的 delta/ratio 在另两套不存在），传错由实现自己抛 TypeError，
    本层不翻译、不吞参数。
    """
    if impl not in ONSET_IMPLS:
        raise ValueError(f"未知 onset_impl {impl!r}，可选 {ONSET_IMPLS}")
    kw = dict(onset_kw or {})
    if impl == "glm":
        result = _onset_glm.detect_onsets(y, sr, **kw)
    elif impl == "band":
        result = _onset_band.detect_onsets(y, sr, **kw)
    else:
        result = _onset_superflux.detect_onsets(y, sr, **kw)
    return onset_track(result, impl)


def require_flux_evidence(track: OnsetTrack) -> tuple[np.ndarray, np.ndarray, float, int]:
    """取 tempo/fusion 证据曲线 (flux, flux_low, fps, hop_length)。

    band / superflux 不产这两条曲线：缺了抛 ValueError，调用方
    （chart.analyze）须显式另跑 glm 取证据并在诊断里标注，
    不许在本层拿别的东西顶替。
    """
    if track.flux is None or track.flux_low is None or track.fps is None \
            or track.hop_length is None:
        raise ValueError(
            f"onset_impl={track.impl!r} 不产 flux/flux_low 证据曲线，"
            "tempo/fusion 证据须显式另行取得")
    return track.flux, track.flux_low, track.fps, track.hop_length


# ---------------------------------------------------------------- 拍位类别


def grid_class(beat: float, bar_start_mod: int, beats_per_bar: int) -> str:
    """拍位类别 bar/beat/8th/16th/triplet/other（小节头按 bar_start_mod 对齐）。

    纯结构判定：beat 是相对网格第一拍的拍数（可为负 = 弱起）。
    与 select._grid_class 同口径；note_select 内部的 _grid_class
    把小节头写死在 beat % 4 == 0，调用方靠拍平移对齐（见 chart.py）。
    """
    beat = _finite_float(beat, "beat")
    if int(beats_per_bar) != beats_per_bar or beats_per_bar < 1:
        raise ValueError(f"beats_per_bar 须为正整数，收到 {beats_per_bar!r}")
    if int(bar_start_mod) != bar_start_mod or not 0 <= bar_start_mod < beats_per_bar:
        raise ValueError(
            f"bar_start_mod 须在 [0, {beats_per_bar}) 内，收到 {bar_start_mod!r}")
    frac = beat - math.floor(beat)
    for name, step in (("beat", 1.0), ("8th", 0.5), ("16th", 0.25)):
        if abs(frac / step - round(frac / step)) < 1e-6:
            if name != "beat":
                return name
            return "bar" if (int(round(beat)) - int(bar_start_mod)) % int(beats_per_bar) == 0 \
                else "beat"
    if abs(frac * 3 - round(frac * 3)) < 1e-6:
        return "triplet"
    return "other"


# ---------------------------------------------------------------- 候选池翻译


def to_note_select_candidates(candidates, *, beat_shift: float,
                              strength_offsets=None,
                              section_mults=None) -> list[NoteSelectCandidate]:
    """分析层候选（select.Candidate 字段口径）-> note_select.Candidate。

    beat_shift 是调用方算好的拍平移（小节桶对齐用，见 chart.py），
    本层只做 beat + beat_shift。strength_offsets / section_mults 是
    调用方逐候选算好的显式覆盖（rival 拉平、段落倍率归一），
    给了就逐个替换并校验长度；不给就原样搬运。本层不钳制强度
    （note_select 打分时自己 clip），但非有限/负 sustain/非正
    section_mult 直接抛错。
    """
    cands = list(candidates)
    shift = _finite_float(beat_shift, "beat_shift")
    offsets = None
    if strength_offsets is not None:
        offsets = [_finite_float(v, f"strength_offsets[{i}]")
                   for i, v in enumerate(strength_offsets)]
        if len(offsets) != len(cands):
            raise ValueError(
                f"strength_offsets 长度 {len(offsets)} != 候选数 {len(cands)}")
    mults = None
    if section_mults is not None:
        mults = [_finite_float(v, f"section_mults[{i}]")
                 for i, v in enumerate(section_mults)]
        if len(mults) != len(cands):
            raise ValueError(
                f"section_mults 长度 {len(mults)} != 候选数 {len(cands)}")
    out = []
    for i, c in enumerate(cands):
        where = f"candidates[{i}]"
        beat = _finite_float(c.beat, f"{where}.beat")
        strength = _finite_float(c.strength, f"{where}.strength")
        if offsets is not None:
            strength += offsets[i]
        pitch = None if c.pitch is None else _finite_float(c.pitch, f"{where}.pitch")
        sustain = _finite_float(c.sustain_beats, f"{where}.sustain_beats")
        if sustain < 0:
            raise ValueError(f"{where}.sustain_beats 为负: {sustain}")
        centroid = _finite_float(c.centroid, f"{where}.centroid")
        mult = mults[i] if mults is not None else _finite_float(
            c.section_mult, f"{where}.section_mult")
        if mult <= 0:
            raise ValueError(f"{where}.section_mult 须为正: {mult}")
        out.append(NoteSelectCandidate(
            beat=beat + shift, strength=strength, pitch=pitch,
            sustain_beats=sustain, centroid=centroid, section_mult=mult))
    return out


def _plan_fields(ev, where: str):
    """阶段 5 计划字段（double_span/trajectories）校验 + 深拷贝。

    double_span 为 None 或 2..6 整数；trajectories 元素为 None 或
    dict。计划内容（shape/excursion 等）的语义校验归
    note_select/reshape，本层只保证不丢字段、不共享可变 dict。
    """
    span = getattr(ev, "double_span", None)
    if span is not None and (int(span) != span or not 2 <= span <= 6):
        raise ValueError(f"{where}.double_span 非法: {span!r}")
    trajs = getattr(ev, "trajectories", ()) or ()
    # note_select 的计划只写第一颗（长按在 kinds[0]），长度可
    # 短于 n_notes；补 None 到等长，不丢已有计划
    if len(trajs) > int(ev.n_notes):
        raise ValueError(
            f"{where}.trajectories 长度 {len(trajs)} > n_notes {ev.n_notes}")
    copied = []
    for j, t in enumerate(trajs):
        if t is None:
            copied.append(None)
        elif isinstance(t, dict):
            copied.append(dict(t))
        else:
            raise ValueError(f"{where}.trajectories[{j}] 须为 dict/None: {t!r}")
    copied.extend([None] * (int(ev.n_notes) - len(copied)))
    return (None if span is None else int(span)), tuple(copied)


def shift_note_events(events, *, beat_shift: float, offset_ms: float,
                      bpm: float) -> list[NoteEvent]:
    """note_select.NoteEvent 列表整体拍平移（返回新列表，不改输入）。

    time_ms 按 offset_ms + beat * 60000/bpm 重算（单位统一：
    拍 -> 毫秒），长按尾拍同步平移；其余字段原样搬运并校验
    kinds/ends/directions/end_flicks 与 n_notes 等长。
    """
    shift = _finite_float(beat_shift, "beat_shift")
    offset_ms = _finite_float(offset_ms, "offset_ms")
    bpm = _finite_float(bpm, "bpm")
    if bpm <= 0:
        raise ValueError(f"bpm 须为正，收到 {bpm}")
    beat_ms = 60000.0 / bpm
    out = []
    for i, ev in enumerate(events):
        where = f"events[{i}]"
        _check_event_fields(ev, where)
        beat = _finite_float(ev.beat, f"{where}.beat") + shift
        ends = tuple(
            None if end is None else (
                _finite_float(end[0], f"{where}.ends") + shift, end[1])
            for end in ev.ends)
        span, trajs = _plan_fields(ev, where)
        out.append(NoteEvent(
            time_ms=offset_ms + beat * beat_ms, beat=beat,
            n_notes=int(ev.n_notes), pitches=tuple(ev.pitches),
            strength=_finite_float(ev.strength, f"{where}.strength"),
            kinds=tuple(ev.kinds), ends=ends,
            directions=tuple(ev.directions),
            end_flicks=tuple(bool(v) for v in ev.end_flicks),
            synthetic=bool(getattr(ev, 'synthetic', False)),
            double_span=span, trajectories=trajs))
    return out


def _check_event_fields(ev, where: str) -> None:
    """NoteEvent/Event 共通字段校验：等长、种类/方向合法、长按尾在头之后。"""
    n = ev.n_notes
    if int(n) != n or n not in (1, 2):
        raise ValueError(f"{where}.n_notes 须为 1 或 2，收到 {n!r}")
    for field in ("pitches", "kinds", "ends", "directions", "end_flicks"):
        seq = getattr(ev, field)
        if len(seq) != n:
            raise ValueError(f"{where}.{field} 长度 {len(seq)} != n_notes {n}")
    beat = _finite_float(ev.beat, f"{where}.beat")
    for j, kind in enumerate(ev.kinds):
        if kind not in _NOTE_KINDS:
            raise ValueError(f"{where}.kinds[{j}] 未知种类 {kind!r}")
        if kind == "long":
            end = ev.ends[j]
            if end is None:
                raise ValueError(f"{where}.kinds[{j}] 是 long 但 ends 为 None")
            end_beat = _finite_float(end[0], f"{where}.ends[{j}]")
            if end_beat <= beat:
                raise ValueError(
                    f"{where} 长按尾拍 {end_beat} 不在头拍 {beat} 之后")
            if end[1] is not None and (int(end[1]) != end[1] or not 0 <= end[1] <= 6):
                raise ValueError(f"{where}.ends[{j}] 尾轨非法: {end[1]!r}")
        elif ev.ends[j] is not None:
            raise ValueError(f"{where}.kinds[{j}]={kind} 不应带 ends")
        if kind == "slide":
            if ev.directions[j] not in ("left", "right"):
                raise ValueError(
                    f"{where} slide 方向须为 left/right，收到 {ev.directions[j]!r}")
        elif ev.directions[j] is not None:
            raise ValueError(f"{where}.kinds[{j}]={kind} 不应带 direction")
        if ev.end_flicks[j] and kind != "long":
            raise ValueError(f"{where}.kinds[{j}]={kind} 不应带 end_flick")
        pitch = ev.pitches[j]
        if pitch is not None:
            _finite_float(pitch, f"{where}.pitches[{j}]")


def to_lane_events(events) -> list[LaneEvent]:
    """note_select.NoteEvent -> lane_assign.Event（字段一一对应）。

    校验后原样搬运：种类名两边同口径（slide 即方向滑键），
    本层不做降级/补位——难度开关的降级是 lane_assign 的事。
    """
    out = []
    for i, ev in enumerate(events):
        _check_event_fields(ev, f"events[{i}]")
        span, trajs = _plan_fields(ev, f"events[{i}]")
        out.append(LaneEvent(
            time_ms=_finite_float(ev.time_ms, f"events[{i}].time_ms"),
            beat=_finite_float(ev.beat, f"events[{i}].beat"),
            n_notes=int(ev.n_notes), pitches=tuple(ev.pitches),
            strength=_finite_float(ev.strength, f"events[{i}].strength"),
            kinds=tuple(ev.kinds), ends=tuple(ev.ends),
            directions=tuple(ev.directions),
            end_flicks=tuple(bool(v) for v in ev.end_flicks),
            double_span=span, trajectories=trajs))
    return out


# ---------------------------------------------------------------- 分配结果翻译


def assigned_to_note_dicts(assigned, *, offset_ms: float, bpm: float) -> list[dict]:
    """lane_assign.Assigned 列表 -> 内部音符 dict 列表（chart 构造 ChartNote 用）。

    单位统一：拍 -> 毫秒（time_ms/end_ms = offset_ms + beat*60000/bpm）。
    dropped 事件跳过（调用方自己计数）；其余字段原样搬运：
    type 即 kinds（tap/flick/long/slide），direction 只在 slide 时
    出现，end_lane 只在长按尾轨与头轨不同时出现（内部格式约定，
    缺省即同轨），end_flick 只在为 True 时出现。阶段 5 reshape
    的 Assigned.trajectories 落位轨迹写成内部 connections
    （time_ms/lane，hidden 中间节点与小数轨保留）。轨道/手/种类
    非法直接抛错，不钳制。
    """
    offset_ms = _finite_float(offset_ms, "offset_ms")
    bpm = _finite_float(bpm, "bpm")
    if bpm <= 0:
        raise ValueError(f"bpm 须为正，收到 {bpm}")
    beat_ms = 60000.0 / bpm
    out = []
    for i, a in enumerate(assigned):
        where = f"assigned[{i}]"
        if a.dropped:
            if a.lanes:
                raise ValueError(f"{where} dropped 却带 lanes {a.lanes!r}")
            continue
        n = len(a.lanes)
        if n not in (1, 2):
            raise ValueError(f"{where}.lanes 长度须为 1 或 2，收到 {a.lanes!r}")
        for field in ("hands", "kinds", "directions", "ends", "end_flicks"):
            if len(getattr(a, field)) != n:
                raise ValueError(
                    f"{where}.{field} 长度 {len(getattr(a, field))} != lanes {n}")
        beat = _finite_float(a.beat, f"{where}.beat")
        for j in range(n):
            lane, hand, kind = a.lanes[j], a.hands[j], a.kinds[j]
            if int(lane) != lane or not 0 <= lane <= 6:
                raise ValueError(f"{where}.lanes[{j}] 非法: {lane!r}")
            if hand not in (0, 1):
                raise ValueError(f"{where}.hands[{j}] 须为 0/1，收到 {hand!r}")
            if kind not in _NOTE_KINDS:
                raise ValueError(f"{where}.kinds[{j}] 未知种类 {kind!r}")
            note = {"time_ms": offset_ms + beat * beat_ms,
                    "lane": int(lane), "type": kind, "hand": int(hand)}
            if kind == "long":
                end = a.ends[j]
                if end is None:
                    raise ValueError(f"{where} long 缺 ends[{j}]")
                end_beat = _finite_float(end[0], f"{where}.ends[{j}]")
                if end_beat <= beat:
                    raise ValueError(f"{where} 长按尾拍不在头拍之后")
                note["end_ms"] = offset_ms + end_beat * beat_ms
                if end[1] is not None:
                    if int(end[1]) != end[1] or not 0 <= end[1] <= 6:
                        raise ValueError(f"{where}.ends[{j}] 尾轨非法: {end[1]!r}")
                    if int(end[1]) != int(lane):
                        note["end_lane"] = int(end[1])
                if a.end_flicks[j]:
                    note["end_flick"] = True
                # 阶段 5 reshape 轨迹 -> 内部 connections（含
                # hidden 中间节点与小数轨；直条也写，与 Bestdori
                # 导出对齐）。只有带 nodes 的落位轨迹才写，
                # note_select 的计划 dict（无 nodes）不冒充落位。
                trajs = getattr(a, "trajectories", ()) or ()
                traj = trajs[j] if j < len(trajs) else None
                if traj is not None:
                    if not isinstance(traj, dict) or not traj.get("nodes"):
                        raise ValueError(
                            f"{where}.trajectories[{j}] 不是落位轨迹"
                            f"（缺 nodes）: {traj!r:.80}")
                    conns = []
                    prev_beat = None
                    for node in traj["nodes"]:
                        n_beat = _finite_float(
                            node[0], f"{where}.trajectories[{j}].nodes")
                        n_lane = _finite_float(
                            node[1], f"{where}.trajectories[{j}].nodes")
                        if not 0.0 <= n_lane <= 6.0:
                            raise ValueError(
                                f"{where} 轨迹节点 lane 越界: {n_lane}")
                        if prev_beat is not None and n_beat <= prev_beat:
                            raise ValueError(
                                f"{where} 轨迹节点拍数未严格递增")
                        prev_beat = n_beat
                        conn = {"time_ms": offset_ms + n_beat * beat_ms,
                                "lane": float(n_lane)}
                        if len(node) > 2 and node[2]:
                            conn["hidden"] = True
                        conns.append(conn)
                    if len(conns) < 2:
                        raise ValueError(f"{where} 轨迹节点至少 2 个")
                    if abs(conns[0]["time_ms"] - note["time_ms"]) > 1.0 \
                            or abs(conns[-1]["time_ms"]
                                   - note["end_ms"]) > 1.0:
                        raise ValueError(
                            f"{where} 轨迹首尾与头/尾时刻不一致")
                    conns[0].pop("hidden", None)
                    conns[-1].pop("hidden", None)
                    note["connections"] = conns
            elif a.ends[j] is not None or a.end_flicks[j]:
                raise ValueError(f"{where}.kinds[{j}]={kind} 不应带 ends/end_flick")
            if kind == "slide":
                if a.directions[j] not in ("left", "right"):
                    raise ValueError(
                        f"{where} slide 方向非法: {a.directions[j]!r}")
                note["direction"] = a.directions[j]
            elif a.directions[j] is not None:
                raise ValueError(f"{where}.kinds[{j}]={kind} 不应带 direction")
            out.append(note)
    return out


# ---------------------------------------------------------------- 段落 / 预测输入


def sections_to_skeleton(sections) -> list:
    """段落 dict 列表（section/section_detect 输出）-> generator_skeleton.Section。

    start_s/end_s/density_multiplier 三个字段必须齐全（缺了抛错，
    不填 1.0）；repeat_group_id / vocal 检测器目前不产，dict 里
    没有就落 Section 的"无此信息"缺省（None/False），有就透传并
    校验类型。段落须按时间升序、end>start。
    """
    from .generator_skeleton import Section  # 延迟 import 防循环

    out = []
    prev_start = None
    for i, s in enumerate(sections):
        where = f"sections[{i}]"
        for key in ("start_s", "end_s", "density_multiplier"):
            if key not in s:
                raise ValueError(f"{where} 缺字段 {key!r}，不填默认值")
        start = _finite_float(s["start_s"], f"{where}.start_s")
        end = _finite_float(s["end_s"], f"{where}.end_s")
        mult = _finite_float(s["density_multiplier"], f"{where}.density_multiplier")
        if end <= start:
            raise ValueError(f"{where} end_s {end} 不在 start_s {start} 之后")
        if mult <= 0:
            raise ValueError(f"{where}.density_multiplier 须为正: {mult}")
        if prev_start is not None and start < prev_start:
            raise ValueError(f"{where} 段落未按 start_s 升序")
        prev_start = start
        repeat = s.get("repeat_group_id")
        if repeat is not None and int(repeat) != repeat:
            raise ValueError(f"{where}.repeat_group_id 须为整数或 None: {repeat!r}")
        vocal = s.get("vocal", False)
        if not isinstance(vocal, bool):
            raise ValueError(f"{where}.vocal 须为 bool: {vocal!r}")
        out.append(Section(start_s=start, end_s=end, density_multiplier=mult,
                           repeat_group_id=None if repeat is None else int(repeat),
                           vocal=vocal))
    return out


def chart_dict_for_predict(chart: dict) -> dict:
    """内部格式 dict -> difficulty_predict.predict_level 的输入。

    只校验结构（meta.difficulty 在五档内、notes 非空、每颗音符
    time_ms/lane/type 合法、long 带 end_ms、slide 带 direction），
    校验通过原样返回（不复制、不改字段）；等级映射的系数与
    保守偏置都在 difficulty_predict 里，本层不碰。
    """
    if not isinstance(chart, dict):
        raise TypeError(f"chart 须为内部格式 dict，收到 {type(chart).__name__}")
    meta = chart.get("meta")
    if not isinstance(meta, dict) or "difficulty" not in meta:
        raise ValueError("chart.meta.difficulty 缺失，预测等级需要大难度档位")
    difficulty = str(meta["difficulty"]).upper()
    if difficulty not in ("EASY", "NORMAL", "HARD", "EXPERT", "SPECIAL"):
        raise ValueError(f"未知大难度档位: {meta['difficulty']!r}")
    notes = chart.get("notes")
    if not notes:
        raise ValueError("chart.notes 为空，无法预测等级")
    for i, n in enumerate(notes):
        where = f"notes[{i}]"
        for key in ("time_ms", "lane", "type"):
            if key not in n:
                raise ValueError(f"{where} 缺字段 {key!r}")
        _finite_float(n["time_ms"], f"{where}.time_ms")
        lane = _finite_float(n["lane"], f"{where}.lane")
        if not 0 <= lane <= 6:
            raise ValueError(f"{where}.lane 越界: {lane}")
        if n["type"] not in _NOTE_KINDS:
            raise ValueError(f"{where}.type 未知种类 {n['type']!r}")
        if n["type"] == "long" and "end_ms" not in n:
            raise ValueError(f"{where} long 缺 end_ms")
        if n["type"] == "slide" and n.get("direction") not in ("left", "right"):
            raise ValueError(f"{where} slide direction 非法: {n.get('direction')!r}")
    return chart
