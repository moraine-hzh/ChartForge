"""pattern_stats 写法统计测试（阶段 5 工作流 B）。

全部用合成谱面钉口径：按下事件 = Single + Directional + 非 hidden
connections；中轨中立（位移主口径双计）；滑窗事件锚定 [t, t+W)；
纵连/双押/绿条/交替/位移各指标的定义见 scripts/pattern_stats.py。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))
import pattern_stats as ps  # noqa: E402


def single(beat, lane, **kw):
    return {"type": "Single", "beat": beat, "lane": lane, **kw}


def bpm(beat=0, value=180):
    return {"type": "BPM", "beat": beat, "bpm": value}


# ---------------------------------------------------------------- 按下口径/类型/密度
def test_press_events_hidden_excluded_and_types():
    chart = [
        bpm(0, 120), bpm(4, 240),
        single(0, 0),
        single(2, 6, flick=True),
        {"type": "Directional", "beat": 4, "lane": 5,
         "direction": "Right", "width": 2},
        {"type": "Slide", "connections": [
            {"beat": 4, "lane": 1},
            {"beat": 5, "lane": 2, "hidden": True},   # 不算按下
            {"beat": 6, "lane": 4, "flick": True}]},  # 尾粉键算按下
        {"type": "Long", "connections": [
            {"beat": 8, "lane": 3}, {"beat": 10, "lane": 3}]},
        {"type": "System", "beat": 0, "data": "bgm.wav"},
    ]
    events = ps.press_events(chart)
    assert len(events) == 7  # 2 Single + 1 Directional + Slide 2 + Long 2
    assert [e["hand"] for e in events] == ["L", "R", "L", "R", "R", "C", "C"]

    s = ps.pattern_stats(chart)
    assert s["press_count"] == 7 and s["note_elements"] == 5
    assert s["lane_counts"] == [1, 1, 0, 2, 1, 1, 1]
    assert s["lane_distribution_pct"][3] == pytest.approx(200 / 7)
    assert sum(s["lane_distribution_pct"]) == pytest.approx(100.0)
    hl = s["hand_load"]
    assert (hl["left_count"], hl["center_count"], hl["right_count"]) == (2, 2, 3)
    assert hl["left_right_ratio"] == pytest.approx(2 / 3)
    # 元素级类型占比：五类各 1 个元素
    assert s["type_ratio_elements"] == {k: pytest.approx(0.2)
                                        for k in ps.TYPE_KEYS}
    # 按下级：Single 1 / flick 2（单点粉+滑条尾粉）/ Directional 1 /
    # Long 2（头尾）/ Slide 1（头；尾粉归 flick）
    assert s["type_counts_press"] == {"Single": 1, "flick": 2,
                                      "Directional": 1, "Long": 2, "Slide": 1}
    # 变速换算：0-4 拍 @120 = 2s，4-10 拍 @240 = 1.5s，跨度 3.5s
    assert s["span_beats"] == 10 and s["span_s"] == pytest.approx(3.5)
    assert s["density"]["nps"] == pytest.approx(2.0)
    assert s["density"]["notes_per_beat"] == pytest.approx(0.7)
    assert s["mean_bpm"] == pytest.approx(10 / 3.5 * 60)


def test_half_lane_bucket_and_beat_grouping_tolerance():
    chart = [bpm(), single(1.0, 2.5), single(1.0000001, 3.5)]
    s = ps.pattern_stats(chart)
    # 2.5 -> 轨 3（中），3.5 -> 轨 4（右）；beat 差 1e-7 视为同拍双押
    assert s["lane_counts"] == [0, 0, 0, 1, 1, 0, 0]
    assert s["hand_load"]["center_count"] == 1
    assert s["hand_load"]["right_count"] == 1
    assert s["doubles"]["double_beat_groups"] == 1
    assert s["doubles"]["mean_span"] == pytest.approx(1.0)


def test_empty_and_no_bpm_and_invalid():
    s = ps.pattern_stats([bpm()])
    assert s["press_count"] == 0
    assert s["lane_distribution_pct"] == [None] * 7
    assert s["hand_load"]["left_share"] is None
    assert s["density"]["nps"] is None
    assert s["windows"]["4"]["window_count"] == 0
    assert s["windows"]["4"]["exclusive_share"] is None
    assert s["jacks"]["pair_share_le_0_5"] is None
    assert s["bars"]["combined"]["count"] == 0
    assert s["bars"]["combined"]["mean_amplitude"] is None
    assert s["bars"]["combined"]["amplitude_distribution"]["shares"]["0"] is None

    s = ps.pattern_stats([single(0, 0), single(2, 6)])  # 无 BPM 线
    assert s["press_count"] == 2 and s["density"]["nps"] is None
    assert s["density"]["notes_per_beat"] == pytest.approx(1.0)
    assert s["initial_bpm"] is None

    with pytest.raises(ValueError):
        ps.pattern_stats({"notes": []})               # 非数组
    with pytest.raises(ValueError):
        ps.pattern_stats([{"type": "Nope", "beat": 0, "lane": 0}])
    with pytest.raises(ValueError):
        ps.pattern_stats([single(0, 7)])              # lane 越界
    with pytest.raises(ValueError):
        ps.pattern_stats([bpm(0, 0), single(0, 0)])   # BPM 非正
    with pytest.raises(ValueError):
        ps.pattern_stats([{"type": "Long", "connections": []}])

    # hidden 轨迹过冲到轨外合法（官方 SP 实测 -0.5..6.5），
    # 可见点越界仍报错
    chart = [bpm(), {"type": "Slide", "connections": [
        {"beat": 0, "lane": 0},
        {"beat": 0.5, "lane": -0.5, "hidden": True},
        {"beat": 1, "lane": 0}]}]
    s = ps.pattern_stats(chart)
    assert s["press_count"] == 2
    assert s["bars"]["Slide"]["mean_amplitude"] == pytest.approx(0.5)
    with pytest.raises(ValueError):
        ps.pattern_stats([{"type": "Slide", "connections": [
            {"beat": 0, "lane": -0.5}, {"beat": 1, "lane": 0}]}])


# ---------------------------------------------------------------- 窗口/空闲
def test_windows_and_hand_idle():
    chart = [bpm()] + [single(b, 0) for b in (0, 1, 2, 3)] \
        + [single(b, 6) for b in (8, 9, 10, 11)]
    s = ps.pattern_stats(chart)
    assert s["hand_idle"]["left_longest_idle_beats"] == 8   # 3 -> 11
    assert s["hand_idle"]["right_longest_idle_beats"] == 8  # 0 -> 8
    w4 = s["windows"]["4"]
    # 窗口起点 0..3（8 起的窗超出活跃段尾 11，不计），全为左手独占
    assert w4["window_count"] == 4
    assert w4["exclusive_share"] == 1.0 and w4["left_only_share"] == 1.0
    assert w4["right_idle_window_share"] == 1.0
    assert w4["left_idle_window_share"] == 0.0
    assert w4["max_right_idle_beats_in_window"] == 4
    # 窗 [3,7) 左手只在窗头出现，窗内空闲段 = 7-3 = 4
    assert w4["max_left_idle_beats_in_window"] == 4
    w8 = s["windows"]["8"]
    # 起点 0..3：[0,8) 仅左（8 拍右手事件在窗外），其余三窗双手都有
    assert w8["window_count"] == 4
    assert w8["exclusive_share"] == pytest.approx(0.25)
    assert w8["right_idle_window_share"] == pytest.approx(0.25)
    assert w8["either_hand_idle_window_share"] == pytest.approx(0.25)
    assert w8["max_either_hand_idle_beats_in_window"] == 8


def test_window_center_only_not_exclusive():
    chart = [bpm(), single(0, 0), single(4, 3), single(8, 6), single(12, 0)]
    w4 = ps.pattern_stats(chart)["windows"]["4"]
    # 窗 [0,4) 左、[4,8) 纯中轨、[8,12) 右：独占分母只算含左右手的 2 窗
    assert w4["window_count"] == 3 and w4["side_window_count"] == 2
    assert w4["exclusive_share"] == 1.0
    assert w4["exclusive_share_of_all_windows"] == pytest.approx(2 / 3)
    assert w4["left_idle_window_share"] == pytest.approx(2 / 3)
    assert w4["right_idle_window_share"] == pytest.approx(2 / 3)


# ---------------------------------------------------------------- 纵连
def test_jacks_runs_and_thresholds():
    chart = [bpm()] \
        + [single(b, 1) for b in (0, 0.25, 0.5, 1.0)] \
        + [single(b, 5) for b in (0, 2, 2.25, 4)]
    j = ps.pattern_stats(chart)["jacks"]
    # 同轨相邻对 6：间隔 .25/.25/.5（轨1）+ 2/.25/1.75（轨5）
    assert j["same_lane_pairs"] == 6
    assert j["pair_share_le_0_5"] == pytest.approx(4 / 6)
    assert j["pair_share_le_0_25"] == pytest.approx(3 / 6)
    assert j["le_0_5_pairs_per_press"] == pytest.approx(4 / 8)
    assert j["le_0_25_pairs_per_press"] == pytest.approx(3 / 8)
    # run：轨1 四连（间隔均 <=0.5），轨5 两连
    assert j["run_count"] == 2 and j["max_run_length"] == 4
    assert j["mean_run_length"] == pytest.approx(3.0)
    dist = j["run_length_distribution"]
    assert dist["counts"] == {"2": 1, "3": 0, "4": 1, "5+": 0}
    assert dist["shares"]["4"] == pytest.approx(0.5)
    assert j["press_share_in_runs_ge3"] == pytest.approx(4 / 8)


# ---------------------------------------------------------------- 双押
def test_doubles_span_distribution():
    chart = [bpm(),
             single(0, 0), single(0, 6),          # 跨度 6
             single(1, 1), single(1, 3),          # 跨度 2
             single(2, 3),                        # 单押
             single(3, 0), single(3, 2), single(3, 5),  # 三押跨度 5
             single(4, 2), single(4, 3)]          # 跨度 1
    d = ps.pattern_stats(chart)["doubles"]
    assert d["beat_groups"] == 5 and d["multi_beat_groups"] == 4
    assert d["multi_beat_share"] == pytest.approx(0.8)
    assert d["double_beat_groups"] == 3 and d["triple_plus_groups"] == 1
    assert d["press_share_in_multi"] == pytest.approx(9 / 10)
    assert d["mean_span"] == pytest.approx(3.5)          # (6+2+5+1)/4
    assert d["large_span_ge4_share"] == pytest.approx(0.5)
    assert d["adjacent_span1_share"] == pytest.approx(0.25)
    assert d["span_distribution"]["counts"] == {
        "0": 0, "1": 1, "2": 1, "3": 0, "4": 0, "5": 1, "6": 1}
    # 恰好双押跨度 [6,2,1]
    assert d["double_span_distribution"]["shares"]["6"] == pytest.approx(1 / 3)


# ---------------------------------------------------------------- 绿条
def test_bars_hidden_trajectory_and_direction_changes():
    chart = [bpm(),
             # SP 弧线：hidden 点描出 1->3->1，幅度 2、方向变化 1，
             # 只看非 hidden 端点则幅度 0
             {"type": "Slide", "connections": [
                 {"beat": 0, "lane": 1},
                 {"beat": 0.5, "lane": 2, "hidden": True},
                 {"beat": 1, "lane": 3, "hidden": True},
                 {"beat": 1.5, "lane": 2, "hidden": True},
                 {"beat": 2, "lane": 1}]},
             {"type": "Long", "connections": [
                 {"beat": 4, "lane": 4}, {"beat": 6, "lane": 4}]},
             # 可见折线 0->2->0，尾粉键
             {"type": "Slide", "connections": [
                 {"beat": 8, "lane": 0}, {"beat": 9, "lane": 2},
                 {"beat": 10, "lane": 0, "flick": True}]}]
    bars = ps.pattern_stats(chart)["bars"]
    comb, slide, long_ = bars["combined"], bars["Slide"], bars["Long"]
    assert comb["count"] == 3 and slide["count"] == 2 and long_["count"] == 1
    assert comb["mean_amplitude"] == pytest.approx(4 / 3)   # 2,0,2
    assert comb["amplitude_ge2_share"] == pytest.approx(2 / 3)
    assert comb["amplitude_distribution"]["counts"]["2"] == 2
    assert comb["mean_direction_changes"] == pytest.approx(2 / 3)
    assert slide["mean_amplitude"] == pytest.approx(2.0)
    assert slide["mean_visible_amplitude"] == pytest.approx(1.0)  # 0 与 2
    assert slide["mean_visible_direction_changes"] == pytest.approx(0.5)
    assert slide["hidden_connection_share"] == pytest.approx(3 / 8)
    assert slide["tail_flick_share"] == pytest.approx(0.5)
    assert long_["mean_amplitude"] == 0.0
    assert comb["mean_path_length"] == pytest.approx(8 / 3)  # 4,0,4


# ---------------------------------------------------------------- 交替/位移
def test_alternation_runs_and_displacement():
    chart = [bpm(),
             single(0, 0), single(1, 6), single(2, 1), single(3, 5),
             single(4, 2), single(5, 4), single(6, 0), single(7, 6),
             single(8, 6),          # 同侧重复，打断交替段
             single(9, 3),          # 纯中轨，中立不打断
             single(10, 0),
             single(11, 0), single(11, 6),   # 双侧组，打断
             single(12, 0)]
    s = ps.pattern_stats(chart)
    alt = s["alternation"]
    # 交替段长度 8 / 2（拍8右+拍10左，中轨跳过）/ 1
    assert alt["run_count"] == 3 and alt["max_run_length"] == 8
    assert alt["mean_run_length"] == pytest.approx(11 / 3)
    assert alt["long_run_count_ge6"] == 1
    assert alt["long_run_segment_share"] == pytest.approx(1 / 3)
    assert alt["mean_long_run_length"] == pytest.approx(8.0)
    assert alt["press_share_in_long_runs"] == pytest.approx(8 / 14)
    assert alt["alternation_transition_share"] == pytest.approx(8 / 9)
    assert alt["both_side_groups"] == 1

    disp = s["displacement"]
    # 主口径中轨双计：左序列 0,1,2,0,3,0,0,0 差 1,1,2,3,3,0,0；
    # 右序列 6,5,4,6,6,3,6 差 1,1,2,0,3,3
    assert disp["pairs"] == 13
    assert disp["distribution"]["counts"] == {
        "0": 3, "1": 4, "2": 2, "3": 4, "4": 0, "5": 0, "6": 0}
    assert disp["mean"] == pytest.approx(20 / 13)
    assert disp["ge3_share"] == pytest.approx(4 / 13)
    assert disp["ge2_share"] == pytest.approx(6 / 13)
    assert disp["zero_share"] == pytest.approx(3 / 13)
    # 纯侧区对照：位移最大 2 轨，ge3 恒 0
    assert disp["side_only"]["pairs"] == 11
    assert disp["side_only"]["mean"] == pytest.approx(8 / 11)
    assert disp["side_only"]["ge3_share"] == 0.0


# ---------------------------------------------------------------- 聚合/CLI
def test_percentile_and_flatten():
    assert ps.percentile([0.0, 10.0], 0.25) == pytest.approx(2.5)
    assert ps.percentile([1.0, 2.0, 3.0, 4.0], 0.5) == pytest.approx(2.5)
    assert ps.percentile([1.0, 2.0, 3.0, 4.0], 0.25) == pytest.approx(1.75)
    assert ps.percentile([5.0], 0.75) == 5.0
    flat = ps.flatten_stats(ps.pattern_stats([bpm(), single(0, 0),
                                             single(1, 6)]))
    assert flat["press_count"] == 2
    assert flat["lane_distribution_pct.0"] == pytest.approx(50.0)
    assert not any(k.startswith("bpm_segments") for k in flat)


def test_weighted_percentile_and_aggregate():
    wp = ps.weighted_percentile
    # 等权与未加权 percentile 完全一致；单点/端点钳制
    assert wp([1.0, 2.0, 3.0, 4.0], [1, 1, 1, 1], 0.5) == pytest.approx(2.5)
    assert wp([1.0, 2.0, 3.0, 4.0], [1, 1, 1, 1], 0.25) == pytest.approx(1.75)
    assert wp([1.0, 2.0, 3.0, 4.0], [2, 2, 2, 2], 0.75) == \
        pytest.approx(ps.percentile([1.0, 2.0, 3.0, 4.0], 0.75))
    assert wp([5.0], [2.0], 0.75) == 5.0
    assert wp([0.0, 10.0], [1, 1], 0.0) == 0.0
    assert wp([0.0, 10.0], [1, 1], 1.0) == 10.0
    # 重权重把中位数拉向重的那端；权重 0 的点完全排除；尺度不变
    assert wp([0.0, 10.0], [9, 1], 0.5) == pytest.approx(10 / 6)
    assert wp([0.0, 10.0], [1, 9], 0.5) == pytest.approx(50 / 6)
    assert wp([0.0, 10.0], [0.9, 0.1], 0.5) == pytest.approx(10 / 6)
    assert wp([0.0, 10.0], [0, 1], 0.25) == 10.0
    with pytest.raises(ValueError):
        wp([1.0], [0.0], 0.5)

    def rec(press, weight):
        return {"file": f"{press}.json", "difficulty": "EXPERT",
                "weight": weight,
                "stats": {"press_count": press}}

    agg = ps.aggregate_records(
        [rec(10, 1.0), rec(20, 1.0), rec(100, 0.0)], use_weights=True)
    ex = agg["EXPERT"]
    assert ex["n_charts"] == 3 and ex["n_positive_weight"] == 2
    assert ex["weight_sum"] == pytest.approx(2.0)
    assert ex["effective_sample_size"] == pytest.approx(2.0)
    m = ex["metrics"]["press_count"]
    assert m["median"] == 20.0            # 未加权含权重 0 的谱
    assert m["weighted_median"] == pytest.approx(15.0)
    assert m["weight_sum"] == pytest.approx(2.0)
    # 不开 use_weights 时不带加权字段；负权重报错
    plain = ps.aggregate_records([rec(10, 0.5)])
    assert "weighted_median" not in plain["EXPERT"]["metrics"]["press_count"]
    with pytest.raises(ValueError):
        ps.aggregate_records([rec(10, -1.0)], use_weights=True)


def test_infer_difficulty():
    assert ps.infer_difficulty(Path("654_expert_Tempest.json")) == "EXPERT"
    assert ps.infer_difficulty(Path("158_special_KIZUNA.json")) == "SPECIAL"
    assert ps.infer_difficulty(Path("song_EXPERT.json")) == "EXPERT"
    assert ps.infer_difficulty(Path("expert/song.json")) == "EXPERT"
    assert ps.infer_difficulty(Path("song.json")) == "UNKNOWN"


def _write(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")


def test_collect_aggregate_and_cli(tmp_path, capsys):
    _write(tmp_path / "1_expert_a.json",
           [bpm(), single(0, 0), single(1, 6)])
    _write(tmp_path / "2_expert_b.json",
           [bpm(), single(0, 0), single(1, 6), single(2, 0), single(3, 6)])
    _write(tmp_path / "sub" / "3_special_c.json",
           [bpm(), single(0, 3)])
    _write(tmp_path / "songs_all.7.json", {"1": {"musicTitle": ["x"]}})
    (tmp_path / "README.md").write_text("not json", encoding="utf-8")

    records, skipped = ps.collect_charts(tmp_path)
    assert len(records) == 3 and len(skipped) == 1
    assert "songs_all" in skipped[0]["file"]
    agg = ps.aggregate_records(records)
    assert agg["EXPERT"]["n_charts"] == 2
    m = agg["EXPERT"]["metrics"]["press_count"]
    assert m == {"n": 2, "median": 3.0, "p25": 2.5, "p75": 3.5}
    assert agg["SPECIAL"]["n_charts"] == 1

    assert ps.main([str(tmp_path), "--format", "json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["by_difficulty"]["EXPERT"]["n_charts"] == 2
    assert len(payload["charts"]) == 3 and len(payload["skipped"]) == 1

    assert ps.main([str(tmp_path), "--no-per-chart",
                    "--format", "json"]) == 0
    assert "charts" not in json.loads(capsys.readouterr().out)

    assert ps.main([str(tmp_path)]) == 0
    md = capsys.readouterr().out
    assert "## EXPERT（2 张）" in md and "| press_count |" in md
    assert "跳过的文件" in md

    # 难度覆盖 + 单文件
    assert ps.main([str(tmp_path / "1_expert_a.json"),
                    "--difficulty", "HARD", "--format", "json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert list(payload["by_difficulty"]) == ["HARD"]

    # 无可统计谱面 / 路径不存在 -> 退出码 2
    empty = tmp_path / "empty"
    empty.mkdir()
    assert ps.main([str(empty)]) == 2
    assert ps.main([str(tmp_path / "nope")]) == 2
    capsys.readouterr()
