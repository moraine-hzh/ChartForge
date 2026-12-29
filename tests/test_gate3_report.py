"""关卡 3 新口径评估测试：官方等级表完整性 + gate3_report 公式/装配。

口径定义见 scripts/gate3_report.py 模块 docstring；这里用合成内部谱面
fixture 逐项钉住：首末跨度、官方侧 −6、密度比、等级分类、占比分母、
无官方 SPECIAL 时 null、stem 按 meta.title 匹配不上显式报错。
报告数值保留 6 位小数，相关 approx 断言容差放宽到 rel=1e-4。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))
import evaluate_chart as ev  # noqa: E402
import gate3_report as g3  # noqa: E402


def sample_chart(predicted=26):
    """合成内部谱面：严格 9 事件 / 按下 8 事件，首末跨度恰 10 秒。

    构成：双押一对、带尾粉键长按、粉键、方向滑键、无尾粉长按、收尾 tap。
    """
    return {
        "meta": {"title": "OUTSIDER RODEO", "difficulty": "EXPERT",
                 "bpm": 148, "offset_ms": 120.0,
                 "predicted_level": predicted, "peak_nps_2s": 1.5,
                 "peak_removed": 3},
        "notes": [
            {"time_ms": 0, "lane": 1, "type": "tap"},
            {"time_ms": 0, "lane": 4, "type": "tap"},          # 双押
            {"time_ms": 1000, "lane": 2, "type": "long",
             "end_ms": 3000, "end_lane": 2, "end_flick": True},  # 尾粉键
            {"time_ms": 4000, "lane": 3, "type": "flick"},
            {"time_ms": 5000, "lane": 5, "type": "slide", "direction": "right"},
            {"time_ms": 6000, "lane": 1, "type": "long",
             "end_ms": 7000, "end_lane": 1},                   # 尾松手
            {"time_ms": 10000, "lane": 3, "type": "tap"},
        ],
    }


# ---------------------------------------------------------------- 官方等级表
def test_calibration_levels_complete_21_comparable():
    total = 0
    for title, song in ev.CALIBRATION_SONGS.items():
        assert set(song["levels"]) == set(song["counts"]), title
        total += len(song["levels"])
    assert total == 21  # 4 首×4 档 + キズナミュージック♪ 5 档
    # 逐首等级（《官方谱密度统计.md》），只有キズナ有官方 SPECIAL
    assert ev.CALIBRATION_SONGS["エガクミライ"]["levels"] == {
        "EASY": 6, "NORMAL": 12, "HARD": 18, "EXPERT": 24}
    assert ev.CALIBRATION_SONGS["OUTSIDER RODEO"]["levels"]["EXPERT"] == 27
    assert ev.CALIBRATION_SONGS["Requiem for Fate"]["levels"] == {
        "EASY": 9, "NORMAL": 14, "HARD": 23, "EXPERT": 27}
    assert ev.CALIBRATION_SONGS["キズナミュージック♪"]["levels"]["SPECIAL"] == 26
    assert ev.CALIBRATION_SONGS["Masquerade Rhapsody Request"]["levels"] == {
        "EASY": 8, "NORMAL": 14, "HARD": 22, "EXPERT": 27}
    for title, song in ev.CALIBRATION_SONGS.items():
        if title != "キズナミュージック♪":
            assert "SPECIAL" not in song["counts"]
            assert "SPECIAL" not in song["levels"]


def test_calibration_ref_stats_carries_level_and_evaluate_compares():
    stats = ev.calibration_ref_stats("OUTSIDER RODEO", "EXPERT")
    assert stats["level"] == 27 and stats["note_count"] == 871
    notes = sample_chart()["notes"]
    rep = ev.evaluate({"difficulty": "EXPERT", "bpm": 148}, notes,
                      ref_stats=stats)
    assert "官方等级比对" in rep and "官方 27" in rep
    with pytest.raises(ValueError):
        ev.calibration_ref_stats("OUTSIDER RODEO", "SPECIAL")


# ---------------------------------------------------------------- 公式
def test_official_nps_new_subtracts_skill_notes():
    # (871-6)/106.3，-6 是技能音符
    assert g3.official_nps_new(871, 106.3) == pytest.approx(865 / 106.3, rel=1e-4)
    ref = g3.official_ref("OUTSIDER RODEO", "EXPERT")
    assert ref == {"note_count": 871, "duration_s": 106.3, "level": 27}


def test_classify_level_categories():
    assert g3.classify_level(27, 27) == (0, "exact")
    assert g3.classify_level(27, 26) == (1, "float_plus1")
    assert g3.classify_level(27, 28) == (-1, "over")
    assert g3.classify_level(27, 25) == (2, "under_ge2")
    assert g3.classify_level(27, 20) == (7, "under_ge2")
    assert g3.classify_level(None, 27) == (None, None)
    assert g3.classify_level(27, None) == (None, None)


def test_chart_metrics_new_caliber():
    m = g3.chart_metrics(sample_chart(), "OUTSIDER RODEO", "EXPERT")
    # 严格/按下：尾粉键两边都计，无尾粉长按尾只进严格
    assert m["strict_events"] == 9
    assert m["press_events"] == 8
    assert m["n_notes"] == 7
    # 跨度 = 首末严格事件差 = 10s；NPS新同跨度分母
    assert m["span_s"] == pytest.approx(10.0)
    assert m["gen_nps_new"] == pytest.approx(0.9)
    assert m["press_nps"] == pytest.approx(0.8)
    # 官方侧 -6 与密度比
    assert m["official_nps_new"] == pytest.approx(865 / 106.3, rel=1e-4)
    assert m["density_ratio"] == pytest.approx(0.9 / (865 / 106.3), rel=1e-4)
    assert m["density_pass"] is False
    # 预测优先 meta，官方 27 - 预测 26 = +1 单向浮动
    assert m["predicted_level"] == 26
    assert m["predicted_level_source"] == "meta"
    assert m["official_level"] == 27
    assert m["level_diff"] == 1 and m["level_category"] == "float_plus1"
    # 峰值严格 2s 窗 = 3 个/2s，上限 min(10, 0.9*1.8) 用新口径均值
    assert m["peak_nps_2s_strict"] == pytest.approx(1.5)
    assert m["peak_cap"] == pytest.approx(min(10.0, 0.9 * 1.8))
    assert m["peak_pass"] is True
    assert m["meta_peak_nps_2s"] == pytest.approx(1.5)
    assert m["peak_removed"] == 3
    # 占比分母 = 按下事件数 8；flick 含尾粉键（1 粉键 + 1 尾粉键）
    assert m["ratio_denominator"] == "press_events"
    assert m["ratio_denominator_count"] == 8
    assert m["counts"] == {"long": 2, "flick_incl_tail": 2, "slide": 1,
                           "double_moments": 1, "double_press_events": 2}
    assert m["ratios"]["long"] == pytest.approx(2 / 8)
    assert m["ratios"]["flick"] == pytest.approx(2 / 8)
    assert m["ratios"]["slide"] == pytest.approx(1 / 8)
    assert m["ratios"]["double"] == pytest.approx(2 / 8)
    # 轨道分布按按下事件（尾粉键 end_lane 计入，无尾粉尾不计）
    assert m["lane_counts_press"] == [0, 2, 2, 2, 1, 1, 0]
    assert m["lane_pct_press"] == pytest.approx([0, 25, 25, 25, 12.5, 12.5, 0])
    # EXPERT 出现方向滑键 = 1 处违规；Bestdori 往返无差
    assert m["playability_violations"] == 1
    assert m["roundtrip"]["ok"] is True
    assert m["roundtrip"]["offset_mode"] == "bpm_line"


def test_span_uses_strict_first_last_including_long_tail():
    chart = {"meta": {"title": "x", "difficulty": "HARD", "bpm": 120},
             "notes": [{"time_ms": 0, "lane": 3, "type": "tap"},
                       {"time_ms": 1000, "lane": 2, "type": "long",
                        "end_ms": 11000, "end_lane": 2}]}
    m = g3.chart_metrics(chart, "x", "HARD")
    assert m["strict_events"] == 3 and m["press_events"] == 2
    assert m["span_s"] == pytest.approx(11.0)  # 末事件是长按尾
    assert m["gen_nps_new"] == pytest.approx(3 / 11, rel=1e-4)
    assert m["press_nps"] == pytest.approx(2 / 11, rel=1e-4)


def test_no_official_special_is_null_not_fabricated():
    m = g3.chart_metrics(sample_chart(), "OUTSIDER RODEO", "SPECIAL")
    assert m["official_note_count"] is None
    assert m["official_nps_new"] is None
    assert m["density_ratio"] is None and m["density_pass"] is None
    assert m["official_level"] is None
    assert m["level_diff"] is None and m["level_category"] is None
    assert g3.official_ref("OUTSIDER RODEO", "SPECIAL") is None
    # 唯一有官方 SPECIAL 的キズナ：673 音 / 92.1s / 26 级
    ref = g3.official_ref("キズナミュージック♪", "SPECIAL")
    assert ref == {"note_count": 673, "duration_s": 92.1, "level": 26}
    m2 = g3.chart_metrics(sample_chart(), "キズナミュージック♪", "SPECIAL")
    assert m2["official_nps_new"] == pytest.approx((673 - 6) / 92.1, rel=1e-4)
    assert m2["official_level"] == 26


def test_predicted_level_fallback_recomputed():
    chart = sample_chart()
    del chart["meta"]["predicted_level"]
    m = g3.chart_metrics(chart, "OUTSIDER RODEO", "EXPERT")
    assert m["predicted_level_source"] == "recomputed"
    assert isinstance(m["predicted_level"], int)


def test_empty_chart_nulls():
    chart = {"meta": {"title": "x", "difficulty": "EASY", "bpm": 120},
             "notes": []}
    m = g3.chart_metrics(chart, "x", "EASY")
    assert m["span_s"] is None and m["gen_nps_new"] is None
    assert m["density_ratio"] is None and m["peak_cap"] is None
    assert m["ratios"] == {"long": None, "flick": None,
                           "slide": None, "double": None}


# ---------------------------------------------------------------- 装配/匹配
def _write_chart(out_dir: Path, stem: str, diff: str, chart: dict):
    d = out_dir / stem
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{diff}.json").write_text(json.dumps(chart, ensure_ascii=False),
                                    encoding="utf-8")
    (d / f"{diff}.bestdori.json").write_text("[]", encoding="utf-8")


def test_build_report_matching_flags_and_summary(tmp_path):
    out = tmp_path / "out"
    _write_chart(out, "outsider_stem", "EXPERT", sample_chart())
    egaku = sample_chart(predicted=24)
    egaku["meta"].update(title="エガクミライ", bpm=88, offset_ms=50.0)
    _write_chart(out, "egaku_stem", "EXPERT", egaku)
    entries = [
        {"title": "OUTSIDER RODEO", "bpm_official": 148, "bpm_est": 148.1,
         "bpm_source": "estimated", "duration_s": 200.0,
         "diagnostics": {"rival_ratio": 0.99, "n_onsets": 1234},
         "sections": [{"start_s": 0, "energy_level": 2},
                      {"start_s": 60, "energy_level": 5}],
         "charts": {"EXPERT": {}}, "checks": {}},
        {"title": "エガクミライ", "bpm_official": 88, "bpm_est": 88.0,
         "bpm_source": "given", "duration_s": 210.0,
         "diagnostics": {"rival_ratio": 0.5, "n_onsets": 800},
         "sections": [{"start_s": 0, "energy_level": 3}],
         "charts": {"EXPERT": {}}, "checks": {}},
    ]
    pitch = {"OUTSIDER RODEO": {"voiced_pyin": 0.01, "voiced_yin": 0.2}}
    errors, warnings = [], []
    index = g3.scan_out_dir(str(out), errors, warnings)
    report = g3.build_report(entries, index, pitch, errors, warnings)
    assert errors == []
    outsider, egaku_song = report["songs"]
    assert outsider["stem"] == "outsider_stem"  # 靠 meta.title 匹配 stem
    assert outsider["half_beat_pending"] is True
    assert outsider["given"] is False
    assert outsider["offset_ms"] == pytest.approx(120.0)
    assert outsider["rival_ratio"] == 0.99 and outsider["n_onsets"] == 1234
    assert outsider["section_levels"] == [2, 5]
    assert outsider["pitch_absent"] is True       # pyin 0.01 < 0.05
    assert outsider["pitch_absent_yin"] is False
    assert egaku_song["given"] is True
    assert egaku_song["counts_toward_blind_test"] is False
    assert egaku_song["half_beat_pending"] is False
    assert egaku_song["pitch_status"] == "unverified"  # pitch 缺此首
    assert egaku_song["pitch_absent"] is None
    s = report["summary"]
    assert s["density_comparable"] == 2 and s["density_pass"] == 0
    assert s["level_comparable"] == 2
    assert s["level_float_plus1"] == 1 and s["level_exact"] == 1  # 26/27、24/24
    assert s["level_over"] == 0 and s["level_under_ge2"] == 0
    assert s["roundtrip_checked"] == 2 and s["roundtrip_fail"] == 0
    assert "OUTSIDER RODEO" in g3.format_summary(report)


def test_unmatched_title_is_explicit_error(tmp_path):
    out = tmp_path / "out"
    _write_chart(out, "some_stem", "EXPERT", sample_chart())
    entries = [{"title": "Requiem for Fate", "bpm_official": 154,
                "bpm_est": 154.0, "bpm_source": "estimated",
                "diagnostics": {}, "sections": [],
                "charts": {"EXPERT": {}}}]
    errors, warnings = [], []
    index = g3.scan_out_dir(str(out), errors, warnings)
    report = g3.build_report(entries, index, {}, errors, warnings)
    assert report["songs"][0]["stem"] is None
    assert any("Requiem for Fate" in e and "匹配失败" in e for e in errors)
    assert any("OUTSIDER RODEO" in e for e in errors)  # out 里多出的歌也报


def test_missing_difficulty_file_is_error_not_skip(tmp_path):
    out = tmp_path / "out"
    _write_chart(out, "outsider_stem", "EXPERT", sample_chart())
    entries = [{"title": "OUTSIDER RODEO", "bpm_official": 148,
                "bpm_est": 148.0, "bpm_source": "estimated",
                "diagnostics": {}, "sections": [],
                "charts": {"EXPERT": {}, "SPECIAL": {}}}]
    errors, warnings = [], []
    index = g3.scan_out_dir(str(out), errors, warnings)
    report = g3.build_report(entries, index, {}, errors, warnings)
    assert report["songs"][0]["charts"]["SPECIAL"]["error"]
    assert report["summary"]["n_missing_charts"] == 1
    assert any("SPECIAL" in e and "缺失" in e for e in errors)


def test_load_pitch_formats(tmp_path):
    warnings = []
    p1 = tmp_path / "p1.json"
    p1.write_text(json.dumps({"results": [
        {"title": "A", "voiced_pyin": 0.3, "voiced_yin": 0.4}]}),
        encoding="utf-8")
    assert g3.load_pitch(str(p1), warnings)["A"]["voiced_pyin"] == 0.3
    p2 = tmp_path / "p2.json"
    p2.write_text(json.dumps({"B": {"voiced_pyin": 0.1, "voiced_yin": 0.2}}),
                  encoding="utf-8")
    assert g3.load_pitch(str(p2), warnings)["B"]["voiced_yin"] == 0.2
    assert g3.load_pitch(str(tmp_path / "nope.json"), warnings) == {}
    assert warnings  # 缺失有警告，不静默


def test_cli_end_to_end(tmp_path, capsys):
    out = tmp_path / "out"
    _write_chart(out, "outsider_stem", "EXPERT", sample_chart())
    gen = tmp_path / "generate_rest.json"
    gen.write_text(json.dumps([{
        "title": "OUTSIDER RODEO", "bpm_official": 148, "bpm_est": 148.0,
        "bpm_source": "estimated", "duration_s": 200.0,
        "diagnostics": {"rival_ratio": 0.99, "n_onsets": 100},
        "sections": [], "charts": {"EXPERT": {}}, "checks": {}}]),
        encoding="utf-8")
    pitch = tmp_path / "pitch_voiced.json"
    pitch.write_text(json.dumps({"results": [
        {"title": "OUTSIDER RODEO", "voiced_pyin": 0.2, "voiced_yin": 0.3}]}),
        encoding="utf-8")
    report_path = tmp_path / "gate3_report.json"
    rc = g3.main(["--generate-json", str(gen), "--pitch-json", str(pitch),
                  "--out-dir", str(out), "--json", str(report_path)])
    assert rc == 0
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["summary"]["level_comparable"] == 1
    assert report["songs"][0]["charts"]["EXPERT"]["density_ratio"] is not None
    assert "密度比" in capsys.readouterr().out
    # 匹配不上时退出码 2（报告仍写）
    gen2 = tmp_path / "generate_bad.json"
    gen2.write_text(json.dumps([{"title": "不存在的歌", "charts": {}}]),
                    encoding="utf-8")
    rc = g3.main(["--generate-json", str(gen2), "--out-dir", str(out),
                  "--json", str(report_path)])
    assert rc == 2
