"""generator_skeleton 合成测试：可直接运行，也兼容 pytest。"""
import numpy as np

from chartforge.generator_skeleton import (GenCandidate, Section,
                                          density_budget, generate_all,
                                          mirror_assigned,
                                          normalize_section_mults, peak_nps)

BPM = 180.0
DURATION = 120.0


def make_input(bpm=BPM, duration=DURATION, seed=0):
    """16 分网格候选：鼓骨架+人声旋律双层，段落主歌/副歌/主歌/副歌。"""
    rng = np.random.default_rng(seed)
    total_beats = duration * bpm / 60.0
    cands = []
    for i in range(int(total_beats * 4)):
        beat = i * 0.25
        frac = beat % 1.0
        seg = int(beat // (total_beats / 4))
        chorus = seg % 2 == 1
        # 鼓层：正拍强、8 分中、16 分弱
        drum_s = {0.0: 0.95, 0.5: 0.65}.get(frac, 0.4)
        cands.append(GenCandidate(beat=beat, strength=drum_s,
                                  pitch=40.0, source="drum",
                                  vocal=not chorus))
        # 人声/旋律层：8 分为主，副歌更密
        if frac in (0.0, 0.5) or (chorus and rng.random() < 0.5):
            cands.append(GenCandidate(
                beat=beat, strength=float(rng.uniform(0.6, 1.0)),
                pitch=float(65 + 6 * np.sin(beat / 6.0)),
                sustain_beats=2.0 if beat % 8 == 4 else 0.0,
                source="vocal" if not chorus else "melody",
                vocal=not chorus))
    quarter = duration / 4
    sections = [
        Section(0, quarter, 0.7, repeat_group_id=1, vocal=True),
        Section(quarter, 2 * quarter, 1.15, repeat_group_id=2),
        Section(2 * quarter, 3 * quarter, 0.7, repeat_group_id=1, vocal=True),
        Section(3 * quarter, duration, 1.15, repeat_group_id=2),
    ]
    return cands, sections


def test_generate_all_five_difficulties():
    cands, sections = make_input()
    results = generate_all(cands, BPM, DURATION, sections)
    assert set(results) == {"EASY", "NORMAL", "HARD", "EXPERT", "SPECIAL"}
    nps = {}
    for name, r in results.items():
        rep = r["report"]
        nps[name] = rep["stats"]["nps"]
        lo, hi = rep["budget"]["nps_interval"]
        print(f"{name:8s} NPS={nps[name]:.2f} 区间{lo:.2f}-{hi:.2f} "
              f"峰值={rep['peak_nps_2s']:.2f}/{rep['budget']['peak_cap_nps']:.2f} "
              f"长按转化={rep['long_converted']} 峰删={rep['peak_removed']} "
              f"demoted={rep['demoted']} dropped={rep['dropped']} "
              f"导出元素={len(r['bestdori'])}")
        assert r["bestdori"][0]["type"] == "BPM"
        assert len(r["chart"]["notes"]) > 0
        assert rep["peak_nps_2s"] <= rep["budget"]["peak_cap_nps"] + 0.51
    order = ["EASY", "NORMAL", "HARD", "EXPERT", "SPECIAL"]
    assert all(nps[a] < nps[b] for a, b in zip(order, order[1:])), nps


def test_density_budget_scaling():
    slow = density_budget("EXPERT", 88.0, 117.0)
    fast = density_budget("EXPERT", 190.0, 111.0)
    long = density_budget("EXPERT", 180.0, 300.0)
    assert slow["mean_nps"] < fast["mean_nps"]
    assert fast["nps_interval"][1] <= 8.1 * 1.05 + 1e-9   # 阶段4：锚点上界8.1×缩放封顶1.05
    assert long["long_song_factor"] < 1.0
    assert long["mean_nps"] < density_budget("EXPERT", 180.0, 120.0)["mean_nps"]
    for b in (slow, fast, long):
        assert b["peak_cap_nps"] == min(11.5, b["mean_nps"] * 1.8)  # EXPERT 分难度峰值（反哺 O）


def test_density_budget_scale_and_section_floor():
    secs = [Section(0, 60, 0.6), Section(60, 120, 1.15)]
    base = density_budget("EXPERT", 154.0, 120.0, secs)
    up = density_budget("EXPERT", 154.0, 120.0, secs,
                        density_scale=1.03, section_mult_floor=0.85)
    assert abs(up["mean_nps"] / base["mean_nps"] - 1.03) < 1e-9
    assert up["peak_cap_nps"] <= 11.5  # 绝对峰值上限不随 scale 放宽
    assert up["section_mults"][0] == 0.85
    assert up["section_mults"][1] == base["section_mults"][1]
    assert base["section_mults"][0] < 0.85
    for kw in ({"density_scale": 0}, {"section_mult_floor": -1}):
        try:
            density_budget("EXPERT", 154.0, 120.0, secs, **kw)
        except ValueError:
            pass
        else:
            raise AssertionError(f"{kw} 应抛 ValueError")


def test_section_mult_normalize_and_cap():
    secs = [Section(0, 60, 0.5), Section(60, 120, 2.0)]
    mults = normalize_section_mults(secs, 120.0, max_mult=1.4)
    assert mults[1] <= 1.4 + 1e-9
    assert mults[0] < mults[1]


def test_mirror_interface():
    cands, sections = make_input()
    results = generate_all(cands, BPM, DURATION, sections, use_mirror=True)
    for name, r in results.items():
        assert r["report"]["mirrored_sections"] >= 1, name
    # 镜像函数本身：lane 翻转、方向翻转
    from chartforge.lane_assign import Assigned
    a = Assigned(time_ms=0, beat=4.0, lanes=(1,), hands=(0,),
                 kinds=("slide",), directions=("left",))
    m = mirror_assigned([a], 32.0)[0]
    assert m.beat == 36.0 and m.lanes == (5,) and m.directions == ("right",)


def test_long_floor_reported():
    cands, sections = make_input()
    results = generate_all(cands, BPM, DURATION, sections)
    for name in ("HARD", "EXPERT", "SPECIAL"):
        rep = results[name]["report"]
        assert rep["stats"]["long_ratio"] >= 0.04, (name, rep["stats"])
    assert results["EASY"]["report"]["long_converted"] == 0


def test_mirror_double_fields_follow_notes():
    # 双押镜像：kinds/hands/ends 必须跟着每颗音符重排
    from chartforge.lane_assign import Assigned
    a = Assigned(time_ms=0, beat=4.0, lanes=(0, 6), hands=(0, 1),
                 kinds=("long", "flick"), directions=(None, None),
                 ends=((8.0, 0), None), end_flicks=(True, False))
    m = mirror_assigned([a], 16.0)[0]
    assert m.lanes == (0, 6)
    # flick 原在 lane6 -> 镜像 lane0；long 原 lane0 -> lane6，尾轨同步
    assert m.kinds == ("flick", "long"), m
    assert m.hands == (0, 1), m          # flick 现左手、long 现右手
    assert m.ends == (None, (24.0, 6)), m
    assert m.end_flicks == (False, True), m


def test_partial_section_coverage_keeps_shape():
    # 单个高倍率段只覆盖 1/4 时长：归一后倍率仍 >1，形状不丢失
    mults = normalize_section_mults([Section(0, 30, 2.0)], 120.0,
                                    max_mult=10.0)
    assert mults[0] > 1.0, mults
    # section_detect 的 dict 输出可直接喂 generate_all
    cands, _ = make_input()
    dict_secs = [{"start_s": 0, "end_s": 60, "density_multiplier": 0.7},
                 {"start_s": 60, "end_s": 120, "density_multiplier": 1.3}]
    results = generate_all(cands, BPM, DURATION, dict_secs)
    assert results["EXPERT"]["report"]["chart_notes"] > 0



def test_peak_cap_removes_taps_after_selection():
    """峰值封顶是事后删音符：超峰删单 tap 直到达标，长按/双押不硬删。"""
    from chartforge.generator_skeleton import enforce_peak_cap
    from chartforge.note_select import NoteEvent
    evs = [NoteEvent(time_ms=i * 83.3, beat=i * 0.25, strength=0.5)
           for i in range(40)]
    assert peak_nps(evs, BPM) > 6.0
    kept, removed = enforce_peak_cap(evs, BPM, 6.0)
    assert removed > 0 and len(kept) == len(evs) - removed
    assert peak_nps(kept, BPM) <= 6.0 + 1e-9
    # 窗内无可删 tap（全长按）时不硬删，峰值原样报告
    longs = [NoteEvent(time_ms=i * 83.3, beat=i * 0.25, kinds=("long",),
                       ends=((i * 0.25 + 2.0, None),)) for i in range(40)]
    kept2, removed2 = enforce_peak_cap(longs, BPM, 6.0)
    assert removed2 == 0 and len(kept2) == len(longs)


def test_report_carries_slider_metrics():
    """生成报告带滑条第四节验收四项与峰值事后删计数。"""
    from chartforge.generator_skeleton import generate_one
    cands, sections = make_input()
    r = generate_one(cands, BPM, DURATION, "EXPERT", sections)
    rep = r["report"]
    assert rep["peak_removed"] >= 0
    slider = rep["slider"]
    assert set(slider) == {"n_longs", "min_node_gap_beats",
                           "max_slide_speed", "min_tail_gap_beats",
                           "max_visible_nodes", "violations"}
    assert slider["max_visible_nodes"] <= 8
    if slider["n_longs"]:
        assert slider["min_node_gap_beats"] >= 0.25 - 1e-9
    assert r["bestdori"][0]["type"] == "BPM"

if __name__ == "__main__":
    test_density_budget_scaling()
    test_section_mult_normalize_and_cap()
    test_generate_all_five_difficulties()
    test_mirror_interface()
    test_long_floor_reported()
    test_mirror_double_fields_follow_notes()
    test_partial_section_coverage_keeps_shape()
    print("all ok")


def _assigned(beat, lanes, hands=None, kinds=None, ends=None):
    from chartforge.lane_assign import Assigned
    n = len(lanes)
    return Assigned(time_ms=beat * 375.0, beat=beat, lanes=tuple(lanes),
                    hands=tuple(hands or range(n)),
                    kinds=tuple(kinds or ["tap"] * n),
                    directions=tuple([None] * n),
                    ends=tuple(ends or [None] * n),
                    end_flicks=tuple([False] * n))


def test_reshape_double_span_distribution_and_no_mutation():
    """阶段5 reshape：双押跨度配比落到官方量级（大跨过半），
    不改输入，零撞轨。"""
    from chartforge.generator_skeleton import reshape_doubles_and_greens
    assigned = []
    for i in range(40):
        beat = i * 4.0
        assigned.append(_assigned(beat, (2, 4)))          # 双押原跨度2
        assigned.append(_assigned(beat + 1, (3,), hands=(0,)))
        assigned.append(_assigned(beat + 2, (3,), hands=(1,)))
    out, rep = reshape_doubles_and_greens(assigned, "EXPERT", bpm=160.0)
    assert assigned[0].lanes == (2, 4)                    # 输入未改
    assert rep["doubles"]["n"] == 40
    assert rep["doubles"]["big_ge4"] >= 0.55, rep["doubles"]
    assert rep["doubles"]["mean"] >= 3.4, rep["doubles"]
    assert rep["double_target_met"] >= 36, rep
    assert rep["trajectory_collisions"] == 0
    # 大跨优先小节头：本构造双押全在小节头，大跨应全在小节头
    assert rep["double_big_on_bar"] == round(
        rep["doubles"]["big_ge4"] * 40)


def test_reshape_green_cross_and_collision_fallback():
    """绿条跨轨：空旷处 slide 范围>=2；另一手贴轨迹时翻向或
    降级，绝不撞轨。"""
    from chartforge.generator_skeleton import reshape_doubles_and_greens
    # 空旷长按 -> 跨轨 slide/fold
    assigned = [_assigned(0.0, (1,), hands=(0,), kinds=("long",),
                          ends=((2.0, None),)),
                _assigned(4.0, (5,), hands=(1,), kinds=("long",),
                          ends=((6.0, None),))]
    plans = [{"trajectories": ({"shape": "slide", "excursion": 2,
                                "end_delta": 2, "direction": 1},)},
             {"trajectories": ({"shape": "fold", "excursion": 2,
                                "end_delta": 0, "direction": -1},)}]
    out, rep = reshape_doubles_and_greens(
        assigned, "EXPERT", plans=plans, bpm=160.0, peak_cap_nps=10.0)
    assert rep["green_range_ge2"] == 2, rep
    assert rep["added_visible_mids"] == 1                 # fold 中点
    assert out[0].ends[0][1] == 3                         # 1->3 斜移
    assert rep["trajectory_collisions"] == 0
    # 另一手在轨迹必经轨位密集打点 -> 降级且零撞轨
    blocked = [_assigned(0.0, (3,), hands=(0,), kinds=("long",),
                         ends=((2.0, None),))]
    for beat, lane in ((0.5, 2), (1.0, 4), (1.5, 2)):
        blocked.append(_assigned(beat, (lane,), hands=(1,)))
    out2, rep2 = reshape_doubles_and_greens(
        blocked, "EXPERT", plans=plans[:1], bpm=160.0)
    assert rep2["trajectory_collisions"] == 0, rep2


def test_reshape_special_hidden_arc_and_export():
    """SP hidden 小数轨弧：节点 hidden+小数轨，导出 Slide
    connections 保留 hidden，峰值不超上限。"""
    from chartforge.generator_skeleton import (generate_one,
                                               reshape_doubles_and_greens)
    assigned = [_assigned(0.0, (4,), hands=(1,), kinds=("long",),
                          ends=((1.0, None),))]
    plans = [{"trajectories": ({"shape": "hidden_arc", "excursion": 2,
                                "end_delta": 0, "direction": 1},)}]
    out, rep = reshape_doubles_and_greens(
        assigned, "SPECIAL", plans=plans, bpm=189.0)
    traj = out[0].trajectories[0]
    assert traj["shape"] == "hidden_arc", rep
    hidden = [n for n in traj["nodes"] if n[2]]
    assert len(hidden) >= 8
    assert any(abs(lane - round(lane)) > 1e-6 for _, lane, _ in hidden)
    assert rep["added_visible_mids"] == 0                 # hidden 不计判定
    # 全流程 SP：导出含 hidden 节点，峰值守上限
    cands, sections = make_input()
    r = generate_one(cands, BPM, DURATION, "SPECIAL", sections)
    assert any(c.get("hidden") for e in r["bestdori"]
               if e["type"] in ("Long", "Slide")
               for c in e["connections"])
    assert r["report"]["reshape"]["trajectory_collisions"] == 0
    assert r["report"]["peak_nps_2s"] <= \
        r["report"]["budget"]["peak_cap_nps"] + 1e-9
    assert r["report"]["reshape"]["doubles"]["big_ge4"] >= 0.45


def test_reshape_fold_mid_peak_gate_and_mirror_trajectory():
    """fold 可见中点受峰值上限把关；镜像同步翻转轨迹。"""
    from chartforge.generator_skeleton import reshape_doubles_and_greens
    assigned = [_assigned(0.0, (1,), hands=(0,), kinds=("long",),
                          ends=((2.0, None),))]
    plans = [{"trajectories": ({"shape": "fold", "excursion": 2,
                                "end_delta": 0, "direction": 1},)}]
    # 峰值上限极低：中点不许加，退 slide/直条
    _out, rep = reshape_doubles_and_greens(
        assigned, "EXPERT", plans=plans, bpm=160.0, peak_cap_nps=0.6)
    assert rep["added_visible_mids"] == 0, rep
    out, rep = reshape_doubles_and_greens(
        assigned, "EXPERT", plans=plans, bpm=160.0, peak_cap_nps=10.0)
    assert rep["added_visible_mids"] == 1, rep
    m = mirror_assigned(out, 16.0)[0]
    nodes = m.trajectories[0]["nodes"]
    assert nodes[0][0] == 16.0 and nodes[0][1] == 5.0    # lane1->5
    assert max(l for _, l, _ in nodes) - min(l for _, l, _ in nodes) >= 2


def test_stage6e_reshape_promotion_to_slide_quota():
    """Slide 晋升补偿：计划全直条时 reshape 仍把 Slide 占比
    拉到配额附近（官方 EX 47.6%），零撞轨。"""
    from chartforge.generator_skeleton import reshape_doubles_and_greens
    assigned = []
    plans = []
    for i in range(20):
        assigned.append(_assigned(i * 4.0, (1 + i % 2,), hands=(0,),
                                  kinds=("long",),
                                  ends=((i * 4.0 + 2.0, None),)))
        plans.append({"trajectories": ({"shape": "straight",
                                        "excursion": 0,
                                        "end_delta": 0,
                                        "direction": 0},)})
    out, rep = reshape_doubles_and_greens(
        assigned, "EXPERT", plans=plans, bpm=160.0, peak_cap_nps=10.0)
    assert rep["green_promoted"] > 0, rep
    assert abs(rep["green_slide_frac"] - 0.476) <= 1.5 / 20, rep
    assert rep["trajectory_collisions"] == 0


def test_stage6e_new_green_shapes():
    """step/zigzag/relay 节点形态落位：可见中点计数与尾轨。"""
    from chartforge.generator_skeleton import reshape_doubles_and_greens
    assigned = [_assigned(0.0, (1,), hands=(0,), kinds=("long",),
                          ends=((2.0, None),)),
                _assigned(4.0, (1,), hands=(0,), kinds=("long",),
                          ends=((8.0, None),)),
                _assigned(12.0, (5,), hands=(1,), kinds=("long",),
                          ends=((15.0, None),))]
    plans = [{"trajectories": ({"shape": "step", "excursion": 2,
                                "end_delta": 2, "direction": 1},)},
             {"trajectories": ({"shape": "zigzag", "excursion": 2,
                                "end_delta": 2, "direction": 1},)},
             {"trajectories": ({"shape": "relay", "excursion": 0,
                                "end_delta": 0, "direction": 0},)}]
    out, rep = reshape_doubles_and_greens(
        assigned, "EXPERT", plans=plans, bpm=160.0, peak_cap_nps=10.0)
    shapes = [a.trajectories[0]["shape"] for a in out]
    assert shapes == ["step", "zigzag", "relay"], shapes
    assert rep["added_visible_mids"] == 1 + 2 + 1
    assert out[0].ends[0][1] == 3 and out[1].ends[0][1] == 3
    assert out[2].ends[0][1] == 5
    assert rep["trajectory_collisions"] == 0
    assert rep["green_visible_nodes_mean"] > 2.0


def test_stage6e_ensure_long_floor_skips_synthetic():
    """保底转化不碰合成事件（不借同拍 sustain 发明绿条头）。"""
    from chartforge.generator_skeleton import ensure_long_floor
    from chartforge.note_select import NoteEvent
    events = []
    sustain = {}
    for i in range(40):
        beat = i * 2.0
        events.append(NoteEvent(time_ms=beat * 375, beat=beat,
                                kinds=("tap",), synthetic=(i % 2 == 0)))
        sustain[round(beat, 6)] = 2.0
    converted = ensure_long_floor(events, sustain, "EXPERT")
    assert converted > 0
    assert all("long" not in e.kinds for e in events if e.synthetic)
