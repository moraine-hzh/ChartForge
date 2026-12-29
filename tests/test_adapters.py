"""adapters.py 测试：只做结构翻译/单位统一/开关，不藏阈值不填默认值，转换失败抛错。

全部用手工构造的小结构 + 合成 click 信号，不依赖真实歌曲。
"""

from __future__ import annotations

import numpy as np
import pytest

from chartforge import adapters
from chartforge.lane_assign import Assigned
from chartforge.note_select import NoteEvent
from chartforge.select import Candidate

from tests.synth import click_train

SR = 22050


# ---------------------------------------------------------------- onset 开关


def test_onset_dispatch_glm_has_evidence():
    y, _ = click_train(120.0, 6.0, SR, start=0.5)
    track = adapters.detect_onsets(y, SR, "glm")
    assert track.impl == "glm" and len(track.times) >= 8
    assert track.sources is None and track.band_strengths is None
    flux, flux_low, fps, hop = adapters.require_flux_evidence(track)
    assert len(flux) == len(flux_low) and fps > 0 and hop > 0


@pytest.mark.parametrize("impl", ["band", "superflux"])
def test_onset_dispatch_band_superflux_no_evidence(impl):
    y, _ = click_train(120.0, 6.0, SR, start=0.5)
    track = adapters.detect_onsets(y, SR, impl)
    assert track.impl == impl and len(track.times) >= 4
    assert set(track.sources.tolist()) <= {"low", "mid", "high"}
    assert track.band_strengths.shape == (len(track.times), 3)
    # 没有证据曲线就是没有：不冒充，取证据显式抛错
    assert track.flux is None and track.flux_low is None
    with pytest.raises(ValueError, match="证据曲线"):
        adapters.require_flux_evidence(track)


def test_onset_dispatch_errors():
    y, _ = click_train(120.0, 4.0, SR, start=0.5)
    with pytest.raises(ValueError):
        adapters.detect_onsets(y, SR, "nope")
    # kwargs 不跨实现翻译：glm 的 delta 传给 band 由实现自己抛 TypeError
    with pytest.raises(TypeError):
        adapters.detect_onsets(y, SR, "band", {"delta": 0.05})
    # 结果类型与 impl 对不上抛错
    from chartforge.onset import detect_onsets as glm_detect

    with pytest.raises(TypeError):
        adapters.onset_track(glm_detect(y, SR), "band")
    with pytest.raises(ValueError):
        adapters.onset_track(glm_detect(y, SR), "nope")


# ---------------------------------------------------------------- 拍位类别


def test_grid_class_bar_start_mod():
    assert adapters.grid_class(5.0, bar_start_mod=1, beats_per_bar=4) == "bar"
    assert adapters.grid_class(4.0, bar_start_mod=1, beats_per_bar=4) == "beat"
    assert adapters.grid_class(-3.0, bar_start_mod=1, beats_per_bar=4) == "bar"  # 弱起
    assert adapters.grid_class(0.5, 0, 4) == "8th"
    assert adapters.grid_class(0.25, 0, 4) == "16th"
    assert adapters.grid_class(1 / 3, 0, 4) == "triplet"
    assert adapters.grid_class(0.1, 0, 4) == "other"
    with pytest.raises(ValueError):
        adapters.grid_class(0.0, bar_start_mod=4, beats_per_bar=4)
    with pytest.raises(ValueError):
        adapters.grid_class(float("nan"), 0, 4)


# ---------------------------------------------------------------- 候选翻译


def _cand(**kw):
    base = dict(beat=2.0, strength=0.8, pitch=69.0, sustain_beats=1.5,
                centroid=0.4, section_mult=0.75)
    return Candidate(**{**base, **kw})


def test_to_note_select_candidates_shift_and_overrides():
    out = adapters.to_note_select_candidates(
        [_cand(), _cand(beat=3.5, pitch=None)], beat_shift=-2.0,
        strength_offsets=[-0.24, 0.1], section_mults=[0.6, 1.15])
    assert [c.beat for c in out] == [0.0, 1.5]
    assert out[0].strength == pytest.approx(0.56)
    assert out[1].strength == pytest.approx(0.9)
    assert out[0].section_mult == 0.6 and out[1].pitch is None
    # 不给覆盖就原样搬运（不填默认值、不钳制）
    out = adapters.to_note_select_candidates([_cand(strength=1.4)], beat_shift=0.0)
    assert out[0].strength == 1.4 and out[0].section_mult == 0.75


def test_to_note_select_candidates_errors():
    with pytest.raises(ValueError):   # 覆盖长度对不齐
        adapters.to_note_select_candidates([_cand()], beat_shift=0.0,
                                           strength_offsets=[0.0, 0.0])
    with pytest.raises(ValueError):   # 负 sustain
        adapters.to_note_select_candidates([_cand(sustain_beats=-1.0)], beat_shift=0.0)
    with pytest.raises(ValueError):   # 非正 section_mult
        adapters.to_note_select_candidates([_cand(section_mult=0.0)], beat_shift=0.0)
    with pytest.raises(ValueError):   # 非有限 pitch
        adapters.to_note_select_candidates([_cand(pitch=float("inf"))], beat_shift=0.0)


# ---------------------------------------------------------------- 事件翻译


def _event(**kw):
    base = dict(time_ms=1000.0, beat=2.0, n_notes=1, pitches=(69.0,),
                strength=0.9, kinds=("tap",), ends=(None,),
                directions=(None,), end_flicks=(False,))
    return NoteEvent(**{**base, **kw})


def test_shift_note_events_units_and_no_mutation():
    ev = _event(kinds=("long",), ends=((4.0, None),), end_flicks=(True,))
    out = adapters.shift_note_events([ev], beat_shift=-2.0, offset_ms=500.0, bpm=120.0)
    assert out[0].beat == 0.0 and out[0].time_ms == 500.0     # 拍 -> 毫秒
    assert out[0].ends == ((2.0, None),) and out[0].end_flicks == (True,)
    assert ev.beat == 2.0 and ev.time_ms == 1000.0            # 输入不被改


def test_to_lane_events_and_errors():
    double = _event(n_notes=2, pitches=(69.0, None), kinds=("tap", "flick"),
                    ends=(None, None), directions=(None, None),
                    end_flicks=(False, False))
    out = adapters.to_lane_events([double])
    assert out[0].n_notes == 2 and out[0].kinds == ("tap", "flick")
    bad_cases = [
        _event(kinds=("hold",)),                                   # 未知种类
        _event(kinds=("long",), ends=(None,)),                     # long 缺尾
        _event(kinds=("long",), ends=((1.0, None),)),              # 尾在头之前
        _event(kinds=("slide",), directions=(None,)),              # slide 缺方向
        _event(kinds=("tap",), directions=("left",)),              # tap 带方向
        _event(n_notes=2),                                         # 字段长度对不齐
        _event(end_flicks=(True,)),                                # tap 带尾粉
    ]
    for bad in bad_cases:
        with pytest.raises(ValueError):
            adapters.to_lane_events([bad])


def test_assigned_to_note_dicts():
    assigned = [
        Assigned(time_ms=0, beat=2.0, lanes=(1, 5), hands=(0, 1),
                 kinds=("long", "flick"), directions=(None, None),
                 ends=((4.0, 2), None), end_flicks=(True, False)),
        Assigned(time_ms=0, beat=6.0, lanes=(0,), hands=(0,),
                 kinds=("slide",), directions=("left",), ends=(None,),
                 end_flicks=(False,)),
        Assigned(time_ms=0, beat=8.0, lanes=(), hands=(), dropped=True),
    ]
    notes = adapters.assigned_to_note_dicts(assigned, offset_ms=500.0, bpm=120.0)
    assert len(notes) == 3                     # dropped 跳过
    assert notes[0] == {"time_ms": 1500.0, "lane": 1, "type": "long", "hand": 0,
                        "end_ms": 2500.0, "end_lane": 2, "end_flick": True}
    assert notes[1] == {"time_ms": 1500.0, "lane": 5, "type": "flick", "hand": 1}
    assert notes[2]["direction"] == "left" and notes[2]["time_ms"] == 3500.0
    # 同轨长按不写 end_lane（内部格式约定，缺省即同轨）
    same = [Assigned(time_ms=0, beat=0.0, lanes=(3,), hands=(1,),
                     kinds=("long",), directions=(None,), ends=((2.0, 3),),
                     end_flicks=(False,))]
    assert "end_lane" not in adapters.assigned_to_note_dicts(
        same, offset_ms=0.0, bpm=120.0)[0]
    with pytest.raises(ValueError):   # lane 越界不钳制
        adapters.assigned_to_note_dicts(
            [Assigned(time_ms=0, beat=0.0, lanes=(7,), hands=(0,),
                      kinds=("tap",), directions=(None,), ends=(None,),
                      end_flicks=(False,))], offset_ms=0.0, bpm=120.0)


# ---------------------------------------------------------------- 段落 / 预测输入


def test_sections_to_skeleton():
    secs = adapters.sections_to_skeleton([
        {"start_s": 0.0, "end_s": 30.0, "density_multiplier": 0.75},
        {"start_s": 30.0, "end_s": 60.0, "density_multiplier": 1.15,
         "repeat_group_id": 2, "vocal": True},
    ])
    assert secs[0].density_multiplier == 0.75
    assert secs[0].repeat_group_id is None and secs[0].vocal is False
    assert secs[1].repeat_group_id == 2 and secs[1].vocal is True
    with pytest.raises(ValueError, match="不填默认值"):   # 缺 density_multiplier
        adapters.sections_to_skeleton([{"start_s": 0.0, "end_s": 30.0}])
    with pytest.raises(ValueError):                       # end <= start
        adapters.sections_to_skeleton(
            [{"start_s": 30.0, "end_s": 30.0, "density_multiplier": 1.0}])
    with pytest.raises(ValueError):                       # 未升序
        adapters.sections_to_skeleton([
            {"start_s": 30.0, "end_s": 60.0, "density_multiplier": 1.0},
            {"start_s": 0.0, "end_s": 30.0, "density_multiplier": 1.0}])


def test_chart_dict_for_predict():
    chart = {"meta": {"difficulty": "HARD"},
             "notes": [{"time_ms": 0.0, "lane": 3, "type": "tap"},
                       {"time_ms": 500.0, "lane": 1, "type": "long", "end_ms": 1000.0}]}
    assert adapters.chart_dict_for_predict(chart) is chart   # 校验后原样返回
    for bad in [
        {"meta": {}, "notes": chart["notes"]},                       # 缺 difficulty
        {"meta": {"difficulty": "INSANE"}, "notes": chart["notes"]},
        {"meta": {"difficulty": "HARD"}, "notes": []},               # 空谱
        {"meta": {"difficulty": "HARD"},
         "notes": [{"time_ms": 0.0, "lane": 7, "type": "tap"}]},     # lane 越界
        {"meta": {"difficulty": "SPECIAL"},
         "notes": [{"time_ms": 0.0, "lane": 1, "type": "slide"}]},   # slide 缺方向
    ]:
        with pytest.raises(ValueError):
            adapters.chart_dict_for_predict(bad)


def test_stage5_plan_fields_not_dropped():
    """阶段5 整合：double_span/trajectories 经 shift 与 to_lane
    不丢字段（计划 dict 深拷贝，改副本不污染原事件）。"""
    plan = {"shape": "slide", "excursion": 2, "end_delta": 2,
            "direction": 1}
    ev = _event(n_notes=2, pitches=(60.0, 72.0), kinds=("long", "tap"),
                ends=((4.0, None), None), directions=(None, None),
                end_flicks=(False, False), double_span=5,
                trajectories=(plan,))
    shifted = adapters.shift_note_events([ev], beat_shift=-1.0,
                                         offset_ms=0.0, bpm=120.0)
    assert shifted[0].double_span == 5
    assert shifted[0].trajectories[0] == plan
    assert shifted[0].trajectories[1] is None      # 补齐到 n_notes
    shifted[0].trajectories[0]["excursion"] = 9
    assert plan["excursion"] == 2                  # 深拷贝
    lane_ev = adapters.to_lane_events([ev])[0]
    assert lane_ev.double_span == 5
    assert lane_ev.trajectories[0] == plan
    with pytest.raises(ValueError):                # 跨度非法不钳制
        adapters.to_lane_events([_event(double_span=9)])


def test_assigned_trajectory_to_connections():
    """reshape 落位轨迹 -> 内部 connections：hidden 中间节点与
    小数轨保留，首尾 hidden 被去掉。"""
    assigned = [Assigned(
        time_ms=0, beat=0.0, lanes=(2,), hands=(0,), kinds=("long",),
        directions=(None,), ends=((2.0, 4),), end_flicks=(False,),
        trajectories=({"shape": "hidden_arc", "nodes": [
            (0.0, 2.0, True), (0.5, 2.5, True), (1.0, 3.5, True),
            (2.0, 4.0, True)]},))]
    notes = adapters.assigned_to_note_dicts(
        assigned, offset_ms=100.0, bpm=120.0)
    assert notes[0]["connections"] == [
        {"time_ms": 100.0, "lane": 2.0},
        {"time_ms": 350.0, "lane": 2.5, "hidden": True},
        {"time_ms": 600.0, "lane": 3.5, "hidden": True},
        {"time_ms": 1100.0, "lane": 4.0}]
    assert notes[0]["end_lane"] == 4
    # 计划 dict（无 nodes）不是落位轨迹，抛错不冒充
    bad = [Assigned(
        time_ms=0, beat=0.0, lanes=(2,), hands=(0,), kinds=("long",),
        directions=(None,), ends=((2.0, None),), end_flicks=(False,),
        trajectories=({"shape": "slide", "excursion": 2},))]
    with pytest.raises(ValueError, match="落位轨迹"):
        adapters.assigned_to_note_dicts(bad, offset_ms=0.0, bpm=120.0)
