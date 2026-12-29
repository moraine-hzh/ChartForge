"""chart.py 管线合成信号测试 + export.py 往返测试（可 pytest，也可直接运行）。

合成信号：150 BPM 的 click 序列（强弱拍循环），中段插入一段 4 秒的 440 Hz 持续音
（只在起点有一击），之后 click 恢复。真值：拍长 0.4 s、第一拍 0.5 s、持续音 20.1~24.1 s。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

from chartforge import export
from chartforge.beat import BeatGrid
from chartforge.chart import (
    Chart,
    ChartConfig,
    ChartNote,
    analyze,
    generate_chart,
    generate_chart_from_audio,
)
from chartforge.select import _grid_class, select_notes
from chartforge.select import Candidate

from tests.synth import click_train, sine

SR = 22050
BPM = 150.0
BEAT = 60.0 / BPM
START = 0.5
TONE_START, TONE_END = 20.1, 24.1  # 20.1 = 第 49 拍

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))
from evaluate_chart import _bestdori_to_notes, playability_checks  # noqa: E402


def _signal() -> tuple[np.ndarray, np.ndarray]:
    """click 序列（强/弱/中/弱，每拍一击）+ 持续音段 + 8 分 click 段。返回 (y, click 真值时间)。"""
    y1, t1 = click_train(BPM, TONE_START, SR, start=START, accents=(1.0, 0.3, 0.6, 0.3))
    y2, t2 = click_train(2 * BPM, 40.0 - TONE_END, SR, start=0.0,
                         accents=(1.0, 0.3, 0.6, 0.3, 0.8, 0.3, 0.6, 0.3))  # 8 分音符，强拍在正拍
    n = int(40.0 * SR)
    y = np.zeros(n)
    y[: len(y1)] += y1
    y2 = y2[: n - int(TONE_END * SR)]
    y[int(TONE_END * SR) : int(TONE_END * SR) + len(y2)] += y2
    times = np.concatenate([t1, t2 + TONE_END])
    # 持续音：10 ms 淡入淡出，起点与最后一击对齐
    tone = sine(440.0, TONE_END - TONE_START, SR, amp=0.3)
    fade = int(0.01 * SR)
    tone[:fade] *= np.linspace(0, 1, fade)
    tone[-fade:] *= np.linspace(1, 0, fade)
    s = int(TONE_START * SR)
    y[s : s + len(tone)] += tone
    return y, np.sort(times)


@pytest.fixture(scope="module")
def analysis():
    y, _ = _signal()
    # 管线结构测试用已知 BPM（四拍重音 (1,.3,.6,.3) 的 click 在自相关里 2 拍周期强于 1 拍，
    # "150 带 2 拍重音" 与 "75 的 8 分音符" 本质歧义；真实歌曲的 BPM 估计见 test_tempo / 校准）
    # pitch_backend 默认 pyin、本机无 librosa 显式报错不 fallback，测试显式用 yin
    return analyze(y, SR, ChartConfig(bpm=BPM, pitch_backend="yin",
                                      pitch_kw=dict(fmin=150.0, fmax=1600.0, pre_emphasis=0.97)))


def test_bpm_estimation_equal_clicks():
    y, _ = click_train(BPM, 30.0, SR, start=START)
    a = analyze(y, SR, ChartConfig(pitch_kw=None))
    assert abs(a.bpm - BPM) < 1.0, a.bpm
    assert abs(((a.grid.offset - START + BEAT / 2) % BEAT) - BEAT / 2) < 0.03


def test_analysis_bpm_and_grid(analysis):
    assert abs(analysis.bpm - BPM) < 1.0, analysis.bpm
    off = analysis.grid.offset
    # 第一拍相位：与真值 0.5 s 同余（拍长 0.4 s），误差 < 30 ms
    phase_err = ((off - START + BEAT / 2) % BEAT) - BEAT / 2
    assert abs(phase_err) < 0.03, (off, phase_err)
    assert analysis.duration_s == pytest.approx(40.0)
    assert analysis.candidates and analysis.candidates == sorted(analysis.candidates, key=lambda c: c.beat)
    # 候选拍数都在 1/12 格上，且吸附误差在容差内
    for c in analysis.candidates:
        assert abs(c.beat * 12 - round(c.beat * 12)) < 1e-6, c.beat
    errs = np.abs(np.asarray(analysis.onset_times) - (analysis.grid.offset + np.asarray(analysis.beats) * BEAT)) * 1000
    assert np.nanmax(errs) <= 60.0 + 1e-6
    d = analysis.diagnostics
    assert d["n_onsets"] >= d["n_candidates"] > 120
    # 纯 click 不该被判成持续音：持续音候选只有持续音起点那一个
    assert d["n_sustain"] == 1 and d["n_sustain_pitch"] == 1, d
    # 段落：响段等级高于弱段（click 强弱循环 + 持续音段），等级不全相同
    levels = [s["energy_level"] for s in d["sections"]]
    assert len(set(levels)) >= 2, levels


def test_build_candidates_negative_beats():
    """弱起（第一拍之前的 onset）：拍数为负，候选保留且段落倍率 / 持续音逻辑不崩。"""
    from chartforge.chart import _build_candidates
    grid = BeatGrid(bpm=150.0, offset=0.3, bar_start_mod=2)
    times = np.array([0.1, 0.3, 0.7, 1.5, 1.7])           # 0.1 s = 拍 −0.5（弱起）
    strengths = np.array([0.9, 0.5, 0.5, 0.8, 0.4])
    beats = grid.beat_of_time(times)
    energy_t = np.arange(0, 40, 256 / SR)
    energy = np.full(len(energy_t), 0.1)
    cands, info = _build_candidates(
        times, strengths, beats, ["8th", "quarter", "quarter", "quarter", "8th"], grid,
        energy_t, energy, np.zeros(len(energy_t)), None, [], [{"start_s": 0.0, "end_s": 40.0, "density_multiplier": 0.75}],
        ChartConfig(),
    )
    assert [c.beat for c in cands] == [-0.5, 0.0, 1.0, 3.0, 3.5]
    assert cands[0].strength == 0.9 and cands[0].section_mult == 0.75
    assert info["n_candidates"] == 5 and info["n_pitched"] == 0


def test_sustain_on_tone(analysis):
    seg = [c for c in analysis.candidates if abs(analysis.grid.offset + c.beat * BEAT - TONE_START) < 0.06]
    assert len(seg) == 1, [(c.beat, c.sustain_beats) for c in analysis.candidates if c.sustain_beats > 0]
    c = seg[0]
    assert c.sustain_beats >= 8.0 - 1e-6  # 10 拍的持续音，封顶 max_long_beats=8
    assert c.pitch is not None and abs(c.pitch - 69.0) < 0.5  # 440 Hz = A4


@pytest.mark.parametrize("difficulty", ["EASY", "NORMAL", "HARD"])
def test_generated_charts(analysis, difficulty):
    ch = generate_chart(analysis, difficulty)
    st = ch.meta["stats"]
    notes = ch.sorted_notes()
    assert notes, "一个音符都没有"
    beat_ms = BEAT * 1000
    # 1) 全部落在细分格上：NORMAL/EASY 8 分、HARD 16 分
    step = 0.25 if difficulty == "HARD" else 0.5
    for n in notes:
        pos = (n.time_ms - ch.offset_ms) / beat_ms / step
        assert abs(pos - round(pos)) < 0.02, (n.time_ms, pos)
    # 2) 密度：EASY < NORMAL < HARD，且都在官方 NPS 区间（按 sqrt(BPM) 缩放）附近
    scale = np.sqrt(BPM / 160.0)
    lo, hi = {"EASY": (1.0, 1.7), "NORMAL": (2.0, 3.0), "HARD": (4.0, 5.0)}[difficulty]
    assert lo * scale * 0.5 <= st["nps"] <= hi * scale * 1.1, st["nps"]
    # 音符类型按难度表默认开：EASY/NORMAL 无粉键，HARD 起有粉键（双押仍是 tap 计数）
    assert st["types"].keys() <= ({"tap", "long", "flick"} if difficulty == "HARD"
                                  else {"tap", "long"}), st["types"]
    # 3) 可玩性检查（官方写谱规则）通过
    issues = playability_checks([{"time_ms": n.time_ms, "lane": n.lane, "type": n.type,
                                  "end_ms": n.end_ms, "end_lane": n.end_lane} for n in notes], ch.bpm, difficulty)
    assert issues == [], issues[:5]
    # 4) 持续音段有长按（时间 = 离持续音起点最近的格点）
    grid_ms = ch.offset_ms + round((TONE_START * 1000 - ch.offset_ms) / beat_ms) * beat_ms
    longs = [n for n in notes if n.type == "long" and abs(n.time_ms - grid_ms) < 1.0]
    assert longs, [(n.time_ms, n.type) for n in notes if 19_000 < n.time_ms < 25_000]
    assert all(n.end_ms > n.time_ms for n in longs)
    if difficulty == "EASY":
        assert all(1 <= n.lane <= 5 for n in notes)
    print(f"\n[chart {difficulty}] 音符 {st['notes']}（长按 {st['types'].get('long', 0)}）NPS {st['nps']:.2f} "
          f"轨道% {[round(x / sum(st['lanes']) * 100) for x in st['lanes']]} 密度/10s {st['density']}")


def test_density_order_and_reuse(analysis):
    nps = {d: generate_chart(analysis, d).meta["stats"]["nps"] for d in ("EASY", "NORMAL", "HARD")}
    assert nps["EASY"] < nps["NORMAL"] < nps["HARD"], nps
    # 多难度复用同一次分析：候选池不被取舍修改
    before = [(c.beat, c.strength, c.sustain_beats) for c in analysis.candidates]
    generate_chart(analysis, "HARD")
    assert before == [(c.beat, c.strength, c.sustain_beats) for c in analysis.candidates]


def test_no_pitch_still_finds_sustain():
    y, _ = _signal()
    a = analyze(y, SR, ChartConfig(pitch_kw=None))
    assert a.pitch is None and a.diagnostics["n_sustain_pitch"] == 0
    assert a.diagnostics["n_sustain_energy"] >= 1
    ch = generate_chart(a, "NORMAL")
    grid_ms = a.grid.offset * 1000 + round((TONE_START * 1000 - a.grid.offset * 1000) / (BEAT * 1000)) * BEAT * 1000
    assert any(n.type == "long" and abs(n.time_ms - grid_ms) < 1.0 for n in ch.notes)


def test_rival_flattening_and_errors(analysis):
    cfg = ChartConfig(rival_degrade=0.0)  # 阈值 0 → 任何 rival_ratio 都触发拉平
    ch = generate_chart(analysis, "NORMAL", cfg)
    assert ch.meta["pos_weights_flattened"] is True
    cfg = ChartConfig(rival_degrade=1.1)
    ch = generate_chart(analysis, "NORMAL", cfg)
    assert ch.meta["pos_weights_flattened"] is False
    with pytest.raises(ValueError):
        generate_chart(analysis, "INSANE")
    with pytest.raises(ValueError):
        analyze(np.zeros(100), SR)
    # 关掉质心兜底也能生成，类型仍按难度表（HARD 有粉键）
    ch = generate_chart(analysis, "HARD", ChartConfig(centroid_fallback=False))
    assert ch.meta["n_pseudo_pitch"] == 0 and set(ch.meta["stats"]["types"]) <= {"tap", "long", "flick"}


def test_chart_dict_roundtrip(analysis):
    ch = generate_chart(analysis, "NORMAL", ChartConfig())
    data = json.loads(json.dumps(ch.to_dict()))
    back = Chart.from_dict(data)
    assert back.to_dict() == ch.to_dict()
    assert back.difficulty == "NORMAL" and back.bpm == pytest.approx(ch.bpm)
    assert len(back.notes) == len(ch.notes)
    # 一站式入口
    y, _ = _signal()
    ch2 = generate_chart_from_audio(y[: SR * 12], SR, "NORMAL", ChartConfig(pitch_kw=None))
    assert ch2.notes and ch2.duration_ms == pytest.approx(12_000)


# ---------------------------------------------------------------- select 小节相位修复

def test_select_bar_phase_fix():
    assert _grid_class(4.0, bar_start_mod=1) == "beat"
    assert _grid_class(5.0, bar_start_mod=1) == "bar"
    assert _grid_class(-3.0, bar_start_mod=1) == "bar"   # 弱起小节头（负拍）
    assert _grid_class(0.5, bar_start_mod=1) == "8th"
    # 弱起 + 小节相位 1：候选从拍 −1 开始，不应因 int(beat // 4) = −1 落到最后一小节
    cands = [Candidate(beat=b, strength=0.5 + 0.5 * ((b - 1) % 4 == 0), section_mult=1.0) for b in range(-1, 63)]
    ev = select_notes(cands, 150.0, 16.0, difficulty="NORMAL", bar_start_mod=1)
    assert ev and len(ev) >= 20
    beats = [e.beat for e in ev]
    assert beats == sorted(beats) and beats[0] == -1  # 弱起那拍是强拍（小节头），必须被选中
    # 段落配额：弱起小节只有 1 个候选，配额不能是 NaN/负数
    assert all(np.isfinite(e.time_ms) for e in ev)


# ---------------------------------------------------------------- export 往返

def _full_chart() -> Chart:
    notes = [
        ChartNote(1000.0, 3, "tap"),
        ChartNote(1500.0, 0, "flick"),
        ChartNote(2000.0, 2, "long", end_ms=2600.0, end_lane=2),
        ChartNote(3000.0, 5, "long", end_ms=3800.0, end_lane=6, end_flick=True),  # 变轨滑条
        ChartNote(4000.0, 1, "slide", direction="left"),                          # 方向滑键
        ChartNote(4000.0, 4, "tap"),
    ]
    return Chart("t", "SPECIAL", 120.0, 500.0, 2, 5000.0, notes, {"stats": {}})


def test_bestdori_roundtrip():
    ch = _full_chart()
    data = export.to_bestdori(ch)
    assert isinstance(data, list) and data[0] == {"type": "BPM", "beat": 0, "bpm": 120.0}
    types = sorted(e["type"] for e in data[1:])
    assert types == ["Directional", "Long", "Single", "Single", "Single", "Slide"]
    singles = [e for e in data if e["type"] == "Single"]
    assert singles[0]["beat"] == 2.0 and singles[0]["lane"] == 3 and "flick" not in singles[0]
    assert singles[1]["beat"] == 3.0 and singles[1]["flick"] is True  # 布尔只在为 true 时出现
    long = next(e for e in data if e["type"] == "Long")
    assert long["connections"] == [{"beat": 4.0, "lane": 2}, {"beat": 5.2, "lane": 2}]
    slide = next(e for e in data if e["type"] == "Slide")
    assert slide["connections"][1] == {"beat": 7.6, "lane": 6, "flick": True}
    directional = next(e for e in data if e["type"] == "Directional")
    assert directional == {"type": "Directional", "beat": 8.0, "lane": 1, "direction": "Left", "width": 1}
    back = export.bestdori_to_chart(data)
    got = sorted((round(n.time_ms, 3), n.lane, n.type, n.end_ms, n.end_lane, n.end_flick, n.direction) for n in back.notes)
    want = sorted((round(n.time_ms, 3), n.lane, n.type, n.end_ms, n.end_lane, n.end_flick, n.direction) for n in ch.notes)
    assert len(got) == len(want)
    for g, w in zip(got, want):
        assert abs(g[0] - w[0]) < 0.5 and g[1:] == w[1:], (g, w)
    assert back.bpm == 120.0
    # 与用户的评估器读法一致
    ref = _bestdori_to_notes(data, offset_ms=0.0)
    assert [(round(r["time_ms"]), r["lane"], r["type"]) for r in ref] == [(round(n.time_ms), n.lane, n.type) for n in ch.sorted_notes()]


def test_bestdori_beat_origin():
    ch = _full_chart()
    a = export.to_bestdori(ch, beat_origin="audio")
    b = export.to_bestdori(ch, beat_origin="first_beat")
    shift = ch.offset_ms * ch.bpm / 60000.0  # 0.5 s = 1 拍
    assert b[1]["beat"] == pytest.approx(a[1]["beat"] - shift)
    # 读回时把第一条 BPM 线放在 offset 处，时间复原
    back = export.bestdori_to_chart(b, offset_ms=ch.offset_ms)
    assert [round(n.time_ms, 1) for n in back.sorted_notes()] == [round(n.time_ms, 1) for n in ch.sorted_notes()]
    with pytest.raises(ValueError):
        export.to_bestdori(ch, beat_origin="nope")


def test_validate_and_reject():
    assert export.validate_chart(_full_chart()) == []
    bad = Chart("t", "HARD", 120.0, 0.0, 0, 5000.0, [
        ChartNote(0.0, 7), ChartNote(100.0, 1, "long"), ChartNote(200.0, 1, "long", end_ms=100.0),
        ChartNote(300.0, 2, "hold"), ChartNote(300.0, 2),
    ])
    issues = export.validate_chart(bad)
    assert len(issues) >= 5, issues
    with pytest.raises(ValueError):
        export.to_bestdori(bad)
    with pytest.raises(ValueError):
        export.bestdori_to_chart([{"type": "Single", "beat": 0, "lane": 0}])
    assert json.loads(export.to_bestdori_json(_full_chart()))[0]["type"] == "BPM"



# ---------------------------------------------------------------- 关卡 2 集成：合成信号端到端
# 以下全部是合成信号（构造真值已知），不代表真实歌曲校准结论。

def _rich_signal() -> np.ndarray:
    """合成富信号：160 BPM、48 s。16 分 click（16 步重音循环）+
    每 2 拍一个 1.8 拍旋律正弦（音高轮换）+ 每 16 拍一段 2 拍持续音。
    候选供给足够五档都达到各自 NPS 区间（旧 _signal 供给只够到 HARD）。"""
    bpm, dur, beat = 160.0, 48.0, 60.0 / 160.0
    accents = [1, .35, .6, .35, .8, .35, .6, .35, .9, .35, .6, .35, .8, .35, .6, .4]
    y, _ = click_train(4 * bpm, dur, SR, start=0.5, accents=accents)

    def add_tone(t0, freq, dur_s, amp):
        tone = sine(freq, dur_s, SR, amp=amp)
        fade = int(0.01 * SR)
        tone[:fade] *= np.linspace(0, 1, fade)
        tone[-fade:] *= np.linspace(1, 0, fade)
        s0 = int(t0 * SR)
        seg = y[s0:s0 + len(tone)]
        seg += tone[:len(seg)]

    scale = [392, 440, 523.25, 587.33, 659.25, 783.99, 659.25, 587.33]
    for j in range(60):
        add_tone(0.5 + j * 2 * beat, scale[j % 8], 1.8 * beat, 0.16)
    for i, freq in enumerate([440, 523.25, 587.33, 659.25, 783.99, 659.25]):
        add_tone(0.5 + (8 + i * 16) * beat, freq, 2 * beat, 0.25)
    return y


@pytest.fixture(scope="module")
def rich_analysis():
    # 给定 BPM 入口 + 显式 yin（默认 pyin 本机无 librosa 会报错）
    return analyze(_rich_signal(), SR, ChartConfig(
        bpm=160.0, pitch_backend="yin",
        pitch_kw=dict(fmin=150.0, fmax=1600.0, pre_emphasis=0.97)))


def test_five_difficulties_synthetic_e2e(rich_analysis):
    """合成信号端到端：五档生成 + 导出往返 + 预测等级。"""
    from chartforge.difficulty_predict import TIER_ANCHORS, predict_level

    assert rich_analysis.bpm_source == "given"
    assert rich_analysis.diagnostics["bpm_source"] == "given"
    assert rich_analysis.onset_impl == "glm" and rich_analysis.pitch_backend == "yin"
    nps, levels = {}, {}
    for diff in ("EASY", "NORMAL", "HARD", "EXPERT", "SPECIAL"):
        ch = generate_chart(rich_analysis, diff, title="synthetic")
        st = ch.meta["stats"]
        nps[diff], levels[diff] = st["nps"], ch.meta["predicted_level"]
        assert ch.notes and ch.meta["bpm_source"] == "given"
        lo, hi = ch.meta["budget"]["nps_interval"]
        assert lo <= st["nps"] <= hi, (diff, st["nps"], lo, hi)
        assert ch.meta["peak_nps_2s"] <= ch.meta["budget"]["peak_cap_nps"] + 0.51
        # 类型按难度表：EASY/NORMAL 无粉键、方向滑键仅 SPECIAL
        types = st["types"]
        if diff in ("EASY", "NORMAL"):
            assert "flick" not in types and "slide" not in types, (diff, types)
        if diff in ("HARD", "EXPERT"):
            assert types.get("flick", 0) > 0 and "slide" not in types, (diff, types)
        if diff == "SPECIAL":
            assert types.get("slide", 0) > 0 and types.get("flick", 0) > 0, types
        assert types.get("long", 0) > 0, (diff, types)
        # 双押：五档皆有（官方 EASY 双押组占比 18.4%，§16.2 校准）
        times = [round(n.time_ms) for n in ch.notes]
        doubles = len(times) - len(set(times))
        assert doubles > 0, (diff, doubles)
        if diff == "EASY":
            assert all(1 <= n.lane <= 5 for n in ch.notes)
        # 可玩性 + 滑条验收
        issues = playability_checks(
            [{"time_ms": n.time_ms, "lane": n.lane, "type": n.type,
              "end_ms": n.end_ms, "end_lane": n.end_lane,
              "end_flick": n.end_flick, "direction": n.direction}
             for n in ch.sorted_notes()], ch.bpm, diff)
        assert issues == [], (diff, issues[:3])
        assert ch.meta["slider"]["violations"] == [], (diff, ch.meta["slider"])
        # 导出往返：export_bestdori 默认 bpm_line
        elements, warnings = export.export_bestdori(ch)
        assert warnings == []
        assert elements[0]["type"] == "BPM"
        assert elements[0]["beat"] == pytest.approx(ch.offset_ms * ch.bpm / 60000.0, abs=1e-6)
        assert export.roundtrip_check(ch) == []
        back = export.bestdori_to_chart(elements, offset_ms=ch.offset_ms)
        assert len(back.notes) == len(ch.notes)
        assert sorted(n.type for n in back.notes) == sorted(n.type for n in ch.notes)
        # 预测等级：meta 与直接调用一致，落在该档官方等级带内
        pred = predict_level(ch.to_dict())
        assert pred["predicted_level"] == levels[diff]
        anchor = TIER_ANCHORS[diff]
        assert anchor.level_lo <= levels[diff] <= anchor.level_hi
        print(f"\n[synthetic {diff}] NPS {st['nps']:.2f} 区间 [{lo:.2f},{hi:.2f}] "
              f"类型 {types} 预测等级 {levels[diff]}")
    order = ["EASY", "NORMAL", "HARD", "EXPERT", "SPECIAL"]
    assert all(nps[a] < nps[b] for a, b in zip(order, order[1:])), nps
    assert all(levels[a] <= levels[b] for a, b in zip(order, order[1:])), levels


def test_allow_switches_and_table_cap(rich_analysis):
    # 显式关：SPECIAL 也不出粉键/双押/方向滑键
    ch = generate_chart(rich_analysis, "SPECIAL", ChartConfig(
        allow_flick=False, allow_double=False, allow_directional=False))
    assert set(ch.meta["stats"]["types"]) <= {"tap", "long"}
    times = [round(n.time_ms) for n in ch.notes]
    assert len(times) == len(set(times))  # 无双押
    assert ch.meta["config"]["allow_flick"] is False
    # 显式开不突破难度表上限：EASY 仍无粉键/方向滑键（双押官方有）
    ch = generate_chart(rich_analysis, "EASY", ChartConfig(
        allow_flick=True, allow_double=True, allow_directional=True))
    assert set(ch.meta["stats"]["types"]) <= {"tap", "long"}
    assert ch.meta["config"] == {**ch.meta["config"], "allow_flick": False,
                                  "allow_double": True, "allow_directional": False}
    with pytest.raises(ValueError):
        generate_chart(rich_analysis, "HARD", ChartConfig(allow_flick="yes"))


def test_pitch_backend_default_pyin_explicit_error():
    """默认 pyin：无 librosa 显式 ImportError 不 fallback；有 librosa 则正常跑。"""
    import importlib.util

    assert ChartConfig().pitch_backend == "pyin"
    assert ChartConfig().onset_impl == "glm"
    y, _ = click_train(BPM, 8.0, SR, start=START)
    if importlib.util.find_spec("librosa") is None:
        with pytest.raises(ImportError, match="不 fallback"):
            analyze(y, SR, ChartConfig(bpm=BPM))
    else:  # pragma: no cover - 本机无 librosa
        assert analyze(y, SR, ChartConfig(bpm=BPM)).pitch_backend == "pyin"
    with pytest.raises(ValueError):
        analyze(y, SR, ChartConfig(bpm=BPM, pitch_backend="crepe"))
    with pytest.raises(ValueError):
        analyze(y, SR, ChartConfig(bpm=BPM, onset_impl="nope", pitch_kw=None))
    with pytest.raises(ValueError):
        analyze(y, SR, ChartConfig(bpm=-88.0, pitch_kw=None))


@pytest.mark.parametrize("impl", ["band", "superflux"])
def test_onset_impl_switch_synthetic(impl):
    """合成信号：band/superflux 候选来自所选实现，证据曲线显式另跑 glm。"""
    y = _rich_signal()[:SR * 16]
    a = analyze(y, SR, ChartConfig(bpm=160.0, onset_impl=impl, pitch_backend="yin"))
    assert a.onset_impl == impl
    assert a.diagnostics["evidence_impl"] == "glm"
    assert a.onset_sources is not None and len(a.onset_sources) == len(a.onset_times)
    assert set(a.onset_sources.tolist()) <= {"low", "mid", "high"}
    assert a.candidates
    ch = generate_chart(a, "HARD")
    assert ch.notes and ch.meta["onset_impl"] == impl


def test_bpm_source_estimated_and_given_slow():
    # 估计来源标注
    y, _ = click_train(BPM, 30.0, SR, start=START)
    a = analyze(y, SR, ChartConfig(pitch_kw=None))
    assert a.bpm_source == "estimated" and abs(a.bpm - BPM) < 1.0
    # 慢歌给定 BPM 入口（合成 88 BPM click，类エガクミライ）：不估计、不翻倍
    y, _ = click_train(88.0, 30.0, SR, start=START, accents=(1.0, 0.3, 0.6, 0.3))
    a = analyze(y, SR, ChartConfig(bpm=88.0, pitch_backend="yin"))
    assert a.bpm_source == "given" and a.bpm == pytest.approx(88.0)
    ch = generate_chart(a, "EXPERT")
    assert ch.meta["bpm_source"] == "given" and ch.bpm == pytest.approx(88.0)
    # 慢歌密度目标随 BPM 下浮（88 BPM 区间低于 160 BPM 基准）
    assert ch.meta["budget"]["nps_interval"][1] < 8.5


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for test in tests:
        if test.__code__.co_argcount:
            fixture = analyze.__wrapped__()  # type: ignore[attr-defined]
            params = [fixture] * test.__code__.co_argcount
            if "parametrize" in getattr(test, "pytestmark", []):
                continue
            test(*params)
        else:
            test()
        print(f"PASS {test.__name__}")
    print(f"{len(tests)} passed")


def test_stage5_reshape_wired_in_main_pipeline(analysis):
    """阶段5 整合：主流水线 assign_lanes 后 reshape 生效——
    双押大跨、绿条跨轨 connections 进内部 dict 与 Bestdori
    导出，meta 带 reshape 报告，往返一致。"""
    for diff in ("HARD", "EXPERT", "SPECIAL"):
        ch = generate_chart(analysis, diff, ChartConfig())
        rep = ch.meta["reshape"]
        assert rep["doubles"]["n"] > 0, diff
        # 阶段4 双押跨度>=4 约 13%，reshape 后应到官方量级
        # （合成 click 密段有降级，SPECIAL 约 0.42）
        assert rep["doubles"]["big_ge4"] >= 0.40, (diff, rep["doubles"])
        assert rep["doubles"]["mean"] >= 3.3, (diff, rep["doubles"])
        assert rep["trajectory_collisions"] == 0, diff
        longs = [n for n in ch.notes if n.type == "long"]
        assert longs and all(n.connections for n in longs), diff
        # 合成信号只有 1 条长按，HARD/EX 绿条配额落直条合法；
        # 跨轨落位由 SPECIAL hidden_arc 与真实生成对比验证
        assert rep["greens"] == len(longs), diff
        # 内部 dict / JSON 往返带 connections
        data = json.loads(json.dumps(ch.to_dict()))
        back = Chart.from_dict(data)
        assert back.to_dict() == ch.to_dict(), diff
        # Bestdori 导出带 connections 节点级往返
        assert export.roundtrip_check(ch) == [], diff
        elements, _warn = export.export_bestdori(ch)
        bars = [e for e in elements if e["type"] in ("Long", "Slide")]
        assert bars and all(e["connections"] for e in bars), diff
    # SPECIAL 应有 hidden 小数轨节点
    ch = generate_chart(analysis, "SPECIAL", ChartConfig())
    hidden = [c for n in ch.notes if n.connections
              for c in n.connections if c.get("hidden")]
    assert hidden, "SPECIAL 无 hidden_arc 节点"
    elements, _warn = export.export_bestdori(ch)
    assert any(c.get("hidden") for e in elements
               if e["type"] == "Slide" for c in e["connections"])
    # EASY/NORMAL 官方无 Slide 绿条：轨迹全直条
    for diff in ("EASY", "NORMAL"):
        ch = generate_chart(analysis, diff, ChartConfig())
        assert ch.meta["reshape"]["green_shapes"].get("slide", 0) == 0
        assert all(
            max(c["lane"] for c in n.connections)
            == min(c["lane"] for c in n.connections)
            for n in ch.notes if n.connections), diff
