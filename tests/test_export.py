"""export.py 统一入口测试 + 评估口径测试。

前半：bestdori_export_prototype 的测试并入（往返一致性 + 边界），
改走 chartforge.export.export_bestdori / scripts/evaluate_chart。
后半：统一入口新增用例（Chart 输入、offset 语义、旧入口兼容、往返校验）
与评估器扩展（按下/严格双口径、峰值密度、预测等级单向）。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from chartforge.chart import Chart, ChartNote
from chartforge.export import (
    bestdori_to_chart,
    export_bestdori,
    roundtrip_check,
    to_bestdori,
    to_bestdori_json,
    validate_chart,
    wrap_community,
)

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))
import evaluate_chart as ev  # noqa: E402

OFFSET = 347.1
BPM = 180.0
SPB = 60000.0 / BPM  # 每拍毫秒


def at(beat, **kw):
    """相对第一拍 beat 处的音符 dict（time_ms 为绝对音频时间）。"""
    return {"time_ms": OFFSET + beat * SPB, **kw}


def sample_chart():
    return {"meta": {"title": "test", "bpm": BPM, "offset_ms": OFFSET,
                     "difficulty": "SPECIAL"},
            "notes": [
                at(0, lane=3, type="tap"),
                at(1, lane=2, type="tap"),
                at(2, lane=4, type="tap"),          # 双押
                at(2, lane=1, type="tap"),
                at(3, lane=3, type="flick"),        # 粉键
                at(4, lane=1, type="long", end_ms=OFFSET + 6 * SPB,
                   end_lane=1),                     # 直长条 -> Long
                at(8, lane=5, type="long", end_ms=OFFSET + 10 * SPB,
                   end_lane=1, end_flick=True,     # 变轨+粉尾 -> Slide
                   connections=[
                       {"time_ms": OFFSET + 8 * SPB, "lane": 5},
                       {"time_ms": OFFSET + 9 * SPB, "lane": 3,
                        "hidden": True},
                       {"time_ms": OFFSET + 10 * SPB, "lane": 1}]),
                at(12, lane=1, type="slide", direction="left", width=1),
                at(13, lane=5, type="slide", direction="right", width=2),
                at(14.25, lane=3, type="tap"),      # 16 分位
                at(14 + 1 / 3, lane=4, type="tap"),  # 三连位
            ]}


def events_of(notes):
    return sorted((round(e["time_ms"], 3), e["lane"], e["type"])
                  for e in ev.note_events(notes))


# ---------------------------------------------------------------- 原型并入


def test_roundtrip_bpm_line_mode():
    chart = sample_chart()
    elements, warnings = export_bestdori(chart)
    assert not warnings
    back = ev._bestdori_to_notes(elements, offset_ms=OFFSET)
    assert events_of(back) == events_of(chart["notes"])


def test_roundtrip_zero_mode_shifts_by_offset():
    chart = sample_chart()
    elements, _ = export_bestdori(chart, offset_mode="zero")
    assert elements[0] == {"type": "BPM", "bpm": 180, "beat": 0}
    back = ev._bestdori_to_notes(elements, offset_ms=OFFSET)
    assert events_of(back) == events_of(chart["notes"])
    # 不给 offset 解析则整体早 OFFSET（播放端须另行给 offset，文档已注明）
    back0 = ev._bestdori_to_notes(elements)
    assert abs(back0[0]["time_ms"] - (OFFSET - OFFSET)) < 1e-6


def test_element_shapes():
    elements, _ = export_bestdori(sample_chart())
    types = [e["type"] for e in elements]
    assert types[0] == "BPM"
    assert types.count("Single") == 7  # 5 tap + 双押多 1 + 1 flick
    assert types.count("Long") == 1 and types.count("Slide") == 1
    assert types.count("Directional") == 2
    flick = next(e for e in elements if e.get("flick"))
    assert flick["type"] == "Single"
    slide = next(e for e in elements if e["type"] == "Slide")
    assert slide["connections"][1].get("hidden") is True
    assert slide["connections"][-1].get("flick") is True  # end_flick 粉尾
    dirs = [e for e in elements if e["type"] == "Directional"]
    assert dirs[0]["direction"] == "Left" and dirs[1]["width"] == 2
    # 按 beat 排序
    beats = [e["beat"] if "beat" in e else e["connections"][0]["beat"]
             for e in elements]
    assert beats == sorted(beats)


def test_tempo_map_roundtrip():
    chart = {"meta": {"bpm": 120, "offset_ms": 100.0,
                      "tempo_map": [[0, 120], [8, 240]]},
             "notes": [{"time_ms": 100 + 4 * 500, "lane": 3, "type": "tap"},
                       {"time_ms": 100 + 8 * 500 + 2 * 250, "lane": 4,
                        "type": "tap"}]}  # 变速后第 10 拍
    elements, _ = export_bestdori(chart)
    bpm_lines = [e for e in elements if e["type"] == "BPM"]
    assert [e["bpm"] for e in bpm_lines] == [120, 240]
    back = ev._bestdori_to_notes(elements, offset_ms=100.0)
    assert events_of(back) == events_of(chart["notes"])


def test_snap_cleans_float_tail():
    chart = sample_chart()
    chart["notes"][0]["time_ms"] += 0.4  # ms 浮点尾巴
    elements, _ = export_bestdori(chart)
    first = next(e for e in elements if e["type"] == "Single")
    assert abs(first["beat"] - OFFSET / SPB) < 0.02


def test_width_clamp_warns():
    chart = {"meta": {"bpm": 180, "offset_ms": 0},
             "notes": [{"time_ms": 0, "lane": 5, "type": "slide",
                        "direction": "right", "width": 3}]}
    elements, warnings = export_bestdori(chart)
    assert warnings and elements[-1]["width"] == 2


def test_bad_notes_raise():
    base = {"meta": {"bpm": 180, "offset_ms": 0}, "notes": []}
    for bad in ({"time_ms": 0, "lane": 7, "type": "tap"},
                {"time_ms": 0, "lane": 3, "type": "weird"},
                {"time_ms": 1000, "lane": 3, "type": "long", "end_ms": 500},
                {"time_ms": 0, "lane": 3, "type": "slide",
                 "direction": "up"}):
        chart = {**base, "notes": [bad]}
        with pytest.raises(ValueError):
            export_bestdori(chart)


def test_wrap_community():
    chart = sample_chart()
    elements, _ = export_bestdori(chart)
    wrapped = wrap_community(chart, elements)
    assert wrapped["title"] == "test" and wrapped["chart"] is elements


# ---------------------------------------------------------------- 统一入口新增


def _full_chart() -> Chart:
    notes = [
        ChartNote(1000.0, 3, "tap"),
        ChartNote(1500.0, 0, "flick", direction="up"),
        ChartNote(2000.0, 2, "long", end_ms=2600.0),  # end_lane 缺省=头轨
        ChartNote(3000.0, 5, "long", end_ms=3800.0, end_lane=6, end_flick=True),
        ChartNote(4000.0, 1, "slide", direction="left"),
        ChartNote(4000.0, 4, "tap"),
    ]
    return Chart("t", "SPECIAL", 120.0, 500.0, 2, 5000.0, notes, {})


def test_chart_input_both_modes_roundtrip():
    ch = _full_chart()
    for mode in ("bpm_line", "zero"):
        assert roundtrip_check(ch, offset_mode=mode) == []
        elements, warnings = export_bestdori(ch, offset_mode=mode)
        assert not warnings
        back = bestdori_to_chart(elements, offset_ms=ch.offset_ms)
        assert [round(n.time_ms, 1) for n in back.sorted_notes()] == \
               [round(n.time_ms, 1) for n in ch.sorted_notes()]
    assert roundtrip_check(sample_chart()) == []
    assert roundtrip_check(sample_chart(), offset_mode="zero") == []


def test_bpm_line_offset_semantics_absolute_time():
    """裁决：内部 time_ms 绝对时间。bpm_line 下音符 beat=绝对拍，
    预览器 beat 0=0ms 锚定直接读出绝对时间，不再加 meta.offset_ms。"""
    ch = _full_chart()  # bpm 120，offset 500ms = 1 拍
    elements, _ = export_bestdori(ch)  # 默认 bpm_line
    bpm_line = next(e for e in elements if e["type"] == "BPM")
    assert bpm_line["beat"] == pytest.approx(1.0)
    first = next(e for e in elements if e["type"] == "Single")
    assert first["beat"] == pytest.approx(2.0)  # 1000ms 绝对拍，不是相对拍 1.0
    assert first["beat"] * 500.0 == pytest.approx(1000.0)  # 预览器锚定读回


def test_zero_mode_relative_beats():
    ch = _full_chart()
    elements, _ = export_bestdori(ch, offset_mode="zero")
    assert elements[0] == {"type": "BPM", "bpm": 120, "beat": 0}
    first = next(e for e in elements if e["type"] == "Single")
    assert first["beat"] == pytest.approx(1.0)  # 相对第一拍


def test_legacy_to_bestdori_compat():
    """旧入口保留兼容：audio=BPM 在 0+绝对拍；first_beat 等价 zero（无吸附）。"""
    ch = _full_chart()
    a = to_bestdori(ch)  # 旧默认 audio
    assert a[0] == {"type": "BPM", "beat": 0, "bpm": 120}
    singles = [e for e in a if e["type"] == "Single"]
    assert singles[0]["beat"] == 2.0 and "flick" not in singles[0]
    assert singles[1]["beat"] == 3.0 and singles[1]["flick"] is True
    b = to_bestdori(ch, beat_origin="first_beat")
    z, _ = export_bestdori(ch, offset_mode="zero", snap=False)
    assert b == z
    with pytest.raises(ValueError):
        to_bestdori(ch, beat_origin="nope")
    with pytest.raises(ValueError):
        export_bestdori(ch, offset_mode="nope")
    assert json.loads(to_bestdori_json(ch))[0]["type"] == "BPM"
    assert json.loads(to_bestdori_json(ch, offset_mode="bpm_line"))[0]["beat"] == 1.0


def test_chart_validation_rejects_export():
    bad = Chart("t", "HARD", 120.0, 0.0, 0, 5000.0, [
        ChartNote(0.0, 7), ChartNote(100.0, 1, "long"),
        ChartNote(200.0, 1, "long", end_ms=100.0),
        ChartNote(300.0, 2, "hold"), ChartNote(300.0, 2),
    ])
    assert len(validate_chart(bad)) >= 5
    with pytest.raises(ValueError):
        export_bestdori(bad)
    with pytest.raises(ValueError):
        bestdori_to_chart([{"type": "Single", "beat": 0, "lane": 0}])


def test_half_lane_and_hidden_head_tail_stripped():
    chart = {"meta": {"bpm": 120, "offset_ms": 0},
             "notes": [
                 {"time_ms": 0, "lane": 2.5, "type": "tap"},
                 {"time_ms": 1000, "lane": 1, "type": "long", "end_ms": 2000,
                  "connections": [
                      {"time_ms": 1000, "lane": 1, "hidden": True},
                      {"time_ms": 1500, "lane": 3, "hidden": True},
                      {"time_ms": 2000, "lane": 5, "hidden": True}]}]}
    elements, _ = export_bestdori(chart)
    assert next(e for e in elements if e["type"] == "Single")["lane"] == 2.5
    slide = next(e for e in elements if e["type"] == "Slide")
    assert "hidden" not in slide["connections"][0]
    assert slide["connections"][1].get("hidden") is True
    assert "hidden" not in slide["connections"][-1]


def test_connections_must_increase():
    chart = {"meta": {"bpm": 120, "offset_ms": 0},
             "notes": [{"time_ms": 1000, "lane": 1, "type": "long",
                        "end_ms": 1000,
                        "connections": [{"time_ms": 1000, "lane": 1},
                                        {"time_ms": 1000, "lane": 2}]}]}
    with pytest.raises(ValueError):
        export_bestdori(chart)


# ---------------------------------------------------------------- 评估口径扩展


def test_press_vs_strict_counts():
    notes = [{"time_ms": 0, "lane": 3, "type": "tap"},
             {"time_ms": 1000, "lane": 2, "type": "long", "end_ms": 2000,
              "end_lane": 2},                                # 尾松手
             {"time_ms": 3000, "lane": 4, "type": "long", "end_ms": 4000,
              "end_lane": 5, "end_flick": True},             # 尾粉键
             {"time_ms": 5000, "lane": 1, "type": "flick"}]
    assert len(ev.note_events(notes)) == 6     # 严格：头尾各计
    press = ev.press_events(notes)
    assert len(press) == 5                     # 按下：松手尾不计
    assert all(e["type"] != "long_tail" for e in press)
    assert [e["type"] for e in press].count("flick") == 2  # 尾粉键+粉键


def test_peak_nps_sliding_window():
    burst = [{"time_ms": t, "lane": 3, "type": "tap"}
             for t in (0, 100, 200, 300, 2000, 10000)]
    peak, peak_t = ev.peak_nps(ev.note_events(burst))
    assert peak == 2.0 and peak_t == 0  # [0,2000) 内 4 个
    assert ev.peak_nps([]) == (0.0, 0.0)


def test_predict_level_one_directional():
    dense = [{"time_ms": i * 125, "lane": i % 7, "type": "tap"} for i in range(400)]
    sparse = [{"time_ms": i * 1000, "lane": 3, "type": "tap"} for i in range(60)]
    pd_ = ev.predict_level(dense, "EXPERT")
    ps_ = ev.predict_level(sparse, "EXPERT")
    assert pd_["predicted_level"] > ps_["predicted_level"]
    assert 21 <= ps_["predicted_level"] <= 29  # 钳在 EXPERT 官方等级带
    assert ev.predict_level([], "EXPERT") is None
    assert ev.predict_level(dense, "NOPE") is None


def test_evaluate_report_dual_caliber():
    notes = [{"time_ms": i * 250, "lane": i % 7, "type": "tap"} for i in range(80)]
    notes.append({"time_ms": 0, "lane": 3, "type": "long", "end_ms": 1000,
                  "end_lane": 3})
    report = ev.evaluate({"difficulty": "HARD", "bpm": 120}, notes,
                         ref_stats={"note_count": 82, "duration_s": 20.0,
                                    "level": 1})
    for needle in ("生成谱按下事件数", "严格口径事件数",
                   "NPS（按下）", "NPS（严格）",
                   "峰值密度（按下，2s窗）", "峰值密度（严格，2s窗）",
                   "预测等级（单向）", "密度比 生成/官方",
                   "密度比（按下/官方严格）", "报高 ✗ 进差距清单"):
        assert needle in report, needle
    # 校准表保留（五首；官方等级关卡3 已按《官方谱密度统计.md》补入）
    assert len(ev.CALIBRATION_SONGS) == 5
    stats = ev.calibration_ref_stats("OUTSIDER RODEO", "EXPERT")
    assert stats["note_count"] == 871 and stats["level"] == 27
