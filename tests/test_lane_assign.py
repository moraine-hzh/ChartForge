"""轨道分配优化器合成测试：旋律走向、16 分交互、双押、EASY 约束、
阶段 5 双手均衡/交互/纵连配额/位移（新权重 vs 全关的阶段 4 基线）。"""
from chartforge.lane_assign import Event, assign_lanes, HAND_L, HAND_R


def check_no_cross(assigned):
    lpos = rpos = -1
    for a in assigned:
        for lane, hand in zip(a.lanes, a.hands):
            if hand == HAND_L: lpos = lane
            else: rpos = lane
        assert lpos <= rpos or rpos < 0, f"交叉手 {a}"


def test_melody_contour():
    # 旋律上行再下行（8 分，180BPM）：轨道应大体跟随走向
    pitches = [60, 62, 64, 65, 67, 69, 71, 72, 71, 69, 67, 65, 64, 62, 60]
    evs = [Event(i * 166.7, i * 0.5, 1, (p,)) for i, p in enumerate(pitches)]
    out, _ = assign_lanes(evs, "EXPERT")
    lanes = [a.lanes[0] for a in out]
    assert lanes[7] >= lanes[0] + 2, lanes          # 最高音明显靠右
    assert lanes[-1] <= lanes[7] - 2, lanes         # 回落
    check_no_cross(out)


def test_16th_alternation():
    # 16 分连打（180BPM，间隔 83ms）：应左右手交替、无同轨过密
    evs = [Event(i * 83.3, i * 0.25, 1, (64 + (i % 3),)) for i in range(32)]
    out, _ = assign_lanes(evs, "EXPERT")
    hands = [a.hands[0] for a in out]
    alt = sum(1 for i in range(1, len(hands)) if hands[i] != hands[i-1])
    assert alt >= len(hands) - 3, hands            # 基本全程交替
    lanes = [a.lanes[0] for a in out]
    same_fast = sum(1 for i in range(1, len(lanes)) if lanes[i] == lanes[i-1])
    assert same_fast == 0, lanes                    # 无同轨 16 分连打
    check_no_cross(out)


def test_double_on_downbeat_and_8th():
    # 双押在正拍/8 分位保留（官方 EX 双押约 61% 正拍、32% 8 分位），
    # 双押不相邻轨
    evs = [Event(0, 0.0, 2, (55, 72)), Event(166.7, 0.5, 2, (57, 71)),
           Event(333.3, 1.0, 1, (64,)), Event(666.7, 2.0, 2, (53, 74))]
    out, _ = assign_lanes(evs, "EXPERT")
    assert len(out[0].lanes) == 2 and out[0].lanes[1] - out[0].lanes[0] >= 2
    assert len(out[1].lanes) == 2 and out[1].lanes[1] - out[1].lanes[0] >= 2
    assert len(out[3].lanes) == 2
    check_no_cross(out)


def test_easy_middle_lanes_with_double():
    # EASY 有双押（官方组占比 18.4%），只用 1/2/4/5 轨（中轨约 1%）
    pitches = [48, 55, 60, 67, 72, 79, 84]
    evs = [Event(i * 333.3, float(i), 2, (p, p + 7)) for i, p in enumerate(pitches)]
    out, _ = assign_lanes(evs, "EASY")
    for a in out:
        assert len(a.lanes) == 2
        assert all(1 <= lane <= 5 for lane in a.lanes)
        assert a.lanes[1] - a.lanes[0] >= 2
    check_no_cross(out)


def test_no_big_jumps_when_avoidable():
    # 平稳旋律不应出现大跳（相邻同手位移 <=3）
    evs = [Event(i * 166.7, i * 0.5, 1, (65,)) for i in range(16)]
    out, _ = assign_lanes(evs, "HARD")
    pos = {}
    for a in out:
        h = a.hands[0]
        if h in pos:
            assert abs(a.lanes[0] - pos[h]) <= 3, out
        pos[h] = a.lanes[0]


def test_long_locks_hand():
    # 长按锁一手 2 拍，期间单点只能另一手；期间双押降单键；到期后手释放
    evs = [Event(0, 0.0, 1, (55,), kinds=("long",), ends=((2.0, None),)),
           Event(166.7, 0.5, 1, (72,)),
           Event(333.3, 1.0, 2, (60, 72)),          # 锁定期内双押 -> 降单键
           Event(500.0, 1.5, 1, (72,)),
           Event(666.7, 2.0, 2, (55, 72))]          # 到期，双押恢复
    out, _ = assign_lanes(evs, "EXPERT")
    lock_hand = out[0].hands[0]
    assert out[1].hands[0] != lock_hand
    assert len(out[2].lanes) == 1 and out[2].demoted and out[2].hands[0] != lock_hand
    assert out[3].hands[0] != lock_hand
    assert len(out[4].lanes) == 2
    check_no_cross(out)


def test_double_with_long_same_moment():
    # 绿条+单点同刻；之后锁定期内只有另一手
    evs = [Event(0, 0.0, 2, (55, 72), kinds=("long", "tap"),
                 ends=((2.0, None), None)),
           Event(333.3, 1.0, 1, (72,)),
           Event(666.7, 2.0, 1, (60,))]
    out, _ = assign_lanes(evs, "EXPERT")
    assert len(out[0].lanes) == 2 and "long" in out[0].kinds
    long_hand = out[0].hands[out[0].kinds.index("long")]
    assert out[1].hands[0] != long_hand
    check_no_cross(out)


def test_double_long_drops_during_lock():
    # 双绿条锁双手，期间事件无法击打 -> dropped；到期恢复
    evs = [Event(0, 0.0, 2, (55, 72), kinds=("long", "long"),
                 ends=((2.0, None), (2.0, None))),
           Event(333.3, 1.0, 1, (64,)),
           Event(666.7, 2.0, 1, (64,))]
    out, _ = assign_lanes(evs, "EXPERT")
    assert len(out[0].lanes) == 2
    assert out[1].dropped and out[1].lanes == ()
    assert len(out[2].lanes) == 1 and not out[2].dropped


def test_no_pitch_spread():
    # 无音高退化：不塌缩同轨，有游走分布
    evs = [Event(i * 166.7, i * 0.5, 1) for i in range(24)]
    out, _ = assign_lanes(evs, "EXPERT")
    lanes = [a.lanes[0] for a in out]
    assert len(set(lanes)) >= 3, lanes
    assert sum(1 for i in range(1, len(lanes)) if lanes[i] == lanes[i-1]) <= 2, lanes
    check_no_cross(out)


def test_partial_pitch_none():
    # pitches 含 None 不丢弃另一颗的音高
    evs = [Event(0, 0.0, 2, (None, 79)), Event(333.3, 1.0, 1, (None,))]
    out, _ = assign_lanes(evs, "EXPERT")
    assert len(out[0].lanes) == 2 and out[0].lanes[1] >= 5   # 高音靠右


def test_directional_special_only():
    # SPECIAL 左滑 lane<=2、右滑 lane>=4；EXPERT 降级为 flick。
    # 输入兼容旧名 directional，输出 kinds 与内部格式统一为 slide。
    evs = [Event(0, 0.0, 1, (60,), kinds=("directional",), directions=("left",)),
           Event(666.7, 2.0, 1, (67,), kinds=("slide",), directions=("right",))]
    out, _ = assign_lanes(evs, "SPECIAL")
    assert out[0].lanes[0] <= 2 and out[0].kinds == ("slide",)
    assert out[1].kinds == ("slide",)
    assert out[1].lanes[0] >= 4
    out2, _ = assign_lanes(evs, "EXPERT")
    assert out2[0].kinds == ("flick",) and out2[0].demoted
    out3, _ = assign_lanes(evs, "EASY")
    assert out3[0].kinds == ("tap",) and out3[0].demoted


def test_flick_demoted_easy_normal():
    evs = [Event(0, 0.0, 1, (64,), kinds=("flick",))]
    assert assign_lanes(evs, "HARD")[0][0].kinds == ("flick",)
    assert assign_lanes(evs, "NORMAL")[0][0].kinds == ("tap",)
    assert assign_lanes(evs, "EASY")[0][0].kinds == ("tap",)


def test_perf_900_events():
    import random, time
    random.seed(1)
    evs, beat = [], 0.0
    for i in range(900):
        n = 2 if i % 16 == 0 else 1
        evs.append(Event(beat * 333.3, beat, n,
                         tuple(random.randint(55, 79) for _ in range(n))))
        beat += 0.25
    t = time.perf_counter()
    out, _ = assign_lanes(evs, "EXPERT")
    elapsed = time.perf_counter() - t
    assert len(out) == 900 and elapsed < 3.0, elapsed


def test_end_flicks_exported():
    # Assigned 导出 end_flicks，与 lanes 对应；双押降级丢长按时尾粉键不串位
    evs = [Event(0, 0.0, 2, (55, 72), kinds=("long", "tap"),
                 ends=((2.0, None), None), end_flicks=(True, False)),
           Event(333.3, 1.0, 1, (72,))]
    out, _ = assign_lanes(evs, "EXPERT")
    i = out[0].kinds.index("long")
    assert out[0].end_flicks[i] is True
    assert out[0].end_flicks[1 - i] is False
    assert out[1].end_flicks == (False,)


def test_locked_lane_not_hit():
    # 长按期间另一手不打长按头所在轨（与 evaluate 违规判定对齐），
    # 即使音高映射强烈偏好该轨；尾时刻同轨恢复可用
    evs = [Event(0, 0.0, 1, (55,), kinds=("long",), ends=((2.0, None),)),
           Event(166.7, 0.5, 1, (55,)),
           Event(333.3, 1.0, 1, (55,)),
           Event(500.0, 1.5, 1, (55,)),
           Event(666.7, 2.0, 1, (55,))]
    out, _ = assign_lanes(evs, "EXPERT")
    head_lane = out[0].lanes[0]
    for a in out[1:4]:
        assert a.lanes and a.lanes[0] != head_lane, out
    assert not any(a.dropped for a in out)
    check_no_cross(out)


def test_adaptive_pitch_high_register():
    # 全曲音域整体偏高（85-100，固定 55-79 映射会全挤 lane6）：
    # 自适应分位数映射后轨道应铺开、左右大致均衡
    pitches = [85, 88, 90, 92, 95, 97, 100, 97, 95, 92, 90, 88] * 2
    evs = [Event(i * 166.7, i * 0.5, 1, (p,)) for i, p in enumerate(pitches)]
    out, _ = assign_lanes(evs, "EXPERT")
    lanes = [a.lanes[0] for a in out]
    assert min(lanes) <= 1 and max(lanes) >= 5, lanes
    assert lanes.count(6) <= len(lanes) // 3, lanes
    # 整体偏低同理不全挤 lane0
    evs2 = [Event(i * 166.7, i * 0.5, 1, (p - 45,)) for i, p in enumerate(pitches)]
    lanes2 = [a.lanes[0] for a in assign_lanes(evs2, "EXPERT")[0]]
    assert max(lanes2) >= 5 and lanes2.count(0) <= len(lanes2) // 3, lanes2


def test_long_tail_adjacency():
    # 长按尾邻接：尾时刻同轨/相邻轨不放音符（evaluate 判同轨同时/
    # 双押相邻），尾后 16 分（83ms@180BPM）同轨不放（纵连）。
    # 长按高音 -> lane6；尾时刻音高偏好 lane5（相邻）、尾后偏好 lane6。
    evs = [Event(0, 0.0, 1, (79,), kinds=("long",), ends=((2.0, None),)),
           Event(666.7, 2.0, 1, (75,)),     # 尾时刻，偏好 lane5
           Event(750.0, 2.25, 1, (79,)),    # 尾后 16 分，偏好 lane6
           Event(833.3, 2.5, 1, (79,))]     # 尾后 8 分，恢复可用
    out, _ = assign_lanes(evs, "SPECIAL")
    tail_lane = out[0].lanes[0]     # DP 可能挪长按头，按实际尾轨查
    assert tail_lane >= 5, out      # 高音长按仍在右半区
    assert abs(out[1].lanes[0] - tail_lane) > 1, out  # 尾时刻避开尾轨±1
    assert out[2].lanes[0] != tail_lane, out          # 尾后 <8 分同轨禁止
    assert not any(a.dropped for a in out)
    check_no_cross(out)


def test_long_tail_adjacency_double_and_pre_tail():
    # 尾时刻双押两颗都避开尾轨±1 且仍是双押；尾前 16 分另一手
    # 不打滑条尾轨（尾判同轨纵连）。
    evs = [Event(0, 0.0, 1, (79,), kinds=("long",), ends=((2.0, None),)),
           Event(666.7, 2.0, 2, (55, 79))]
    out, _ = assign_lanes(evs, "SPECIAL")
    assert len(out[1].lanes) == 2, out
    tail_lane = out[0].lanes[0]     # DP 可能挪长按头给双押让路，按实际尾轨查
    assert all(abs(lane - tail_lane) > 1 for lane in out[1].lanes), out
    # 滑条头 lane0 滑到尾轨 6，尾前 16 分高音偏好 lane6 须避开
    evs2 = [Event(0, 0.0, 1, (55,), kinds=("long",), ends=((2.0, 6),)),
            Event(583.3, 1.75, 1, (79,)),
            Event(666.7, 2.0, 1, (55,))]
    out2, _ = assign_lanes(evs2, "HARD")
    assert out2[1].lanes[0] != 6, out2
    assert out2[2].lanes[0] <= 4, out2      # 尾时刻避开 5/6
    check_no_cross(out2)



def test_slider_params_table_sec4():
    """滑条判定第四节参数逐档落表。"""
    from chartforge.lane_assign import DIFFICULTIES
    assert DIFFICULTIES["EASY"].min_node_gap_beats == 1.0
    assert DIFFICULTIES["NORMAL"].min_node_gap_beats == 1.0
    assert DIFFICULTIES["HARD"].min_node_gap_beats == 0.5
    assert DIFFICULTIES["EXPERT"].min_node_gap_beats == 0.25
    assert DIFFICULTIES["SPECIAL"].min_node_gap_beats == 0.25
    assert DIFFICULTIES["HARD"].max_slide_speed == 2.0
    assert DIFFICULTIES["EXPERT"].max_slide_speed == 4.0
    assert DIFFICULTIES["SPECIAL"].max_slide_speed == 6.0
    for p in DIFFICULTIES.values():
        assert p.tail_slide_speed < p.max_slide_speed   # 尾段收一档
    assert DIFFICULTIES["HARD"].tail_gap_beats == 0.5
    assert DIFFICULTIES["EXPERT"].tail_gap_beats == 0.25
    assert DIFFICULTIES["EASY"].green_gap_beats == 0.5
    assert DIFFICULTIES["SPECIAL"].max_visible_nodes == 12


def test_slide_tail_speed_cap():
    """尾轨固定 lane6、头音高偏好 lane0 时，DP 挪头轨使尾段速度达标。"""
    from chartforge.lane_assign import DIFFICULTIES, slider_report
    evs = [Event(0, 0.0, 1, (55,), kinds=("long",), ends=((2.0, 6),)),
           Event(666.7, 2.0, 1, (55,))]
    out, _ = assign_lanes(evs, "HARD")
    rep = slider_report(out, "HARD")
    assert rep["max_slide_speed"] <= DIFFICULTIES["HARD"].tail_slide_speed + 1e-9, rep
    assert not any("横向速度" in v for v in rep["violations"]), rep


def test_tail_gap_same_hand_avoided():
    """HARD 尾后 16 分同手首音不足 8 分，DP 应换另一只手。"""
    from chartforge.lane_assign import slider_report
    evs = [Event(0, 0.0, 1, (79,)),
           Event(333.3, 1.0, 1, (55,), kinds=("long",), ends=((3.0, None),)),
           Event(1083.3, 3.25, 1, (55,))]
    out, _ = assign_lanes(evs, "HARD")
    long_hand = out[1].hands[0]
    assert out[2].hands[0] != long_hand, out
    assert slider_report(out, "HARD")["violations"] == []


def test_slider_report_violations():
    """slider_report 四项指标与违规清单（手工构造违规谱）。"""
    from chartforge.lane_assign import Assigned, slider_report
    assigned = [
        # EASY 长按 0.5 拍 < 节点间隔下限 1 拍，头 lane1->尾 lane5 速度超限
        Assigned(time_ms=0, beat=0.0, lanes=(1,), hands=(0,),
                 kinds=("long",), ends=((0.5, 5),), end_flicks=(True,)),
        # 尾后 16 分同手来音（尾带粉要求 0.5+0.25 拍）
        Assigned(time_ms=250, beat=0.75, lanes=(3,), hands=(0,),
                 kinds=("tap",), ends=(None,), end_flicks=(False,)),
    ]
    rep = slider_report(assigned, "EASY")
    assert rep["n_longs"] == 1 and rep["max_visible_nodes"] == 2
    assert rep["min_node_gap_beats"] == 0.5
    assert rep["max_slide_speed"] == (4 - 1) / 0.5
    assert rep["min_tail_gap_beats"] == 0.25
    assert len(rep["violations"]) == 3, rep
    # 无长按不编造指标
    empty = slider_report([], "EXPERT")
    assert empty["min_node_gap_beats"] is None
    assert empty["max_slide_speed"] is None
    assert empty["violations"] == []

def _press_violations(assigned, difficulty):
    """按 playability_checks 口径数同轨纵连违规（尾粉键算按下）。"""
    press = []
    for a in assigned:
        for i, lane in enumerate(a.lanes):
            press.append((a.beat, lane))
            if a.kinds[i] == "long" and a.end_flicks[i]:
                end_beat, end_lane = a.ends[i]
                press.append((end_beat, lane if end_lane is None else end_lane))
    press.sort()
    last, run, violations = {}, {}, 0
    for beat, lane in press:
        if lane in last:
            gap = beat - last[lane]
            if 0 < gap < 0.5 - 1e-9:
                run[lane] = run.get(lane, 1) + 1
                if difficulty in ("EASY", "NORMAL", "HARD"):
                    violations += 1
                elif gap < 0.25 - 1e-9 or run[lane] > 3:
                    violations += 1
            else:
                run[lane] = 1
        last[lane] = beat
    return violations


def _max_share(assigned):
    from collections import Counter
    counts = Counter(lane for a in assigned for lane in a.lanes)
    return max(counts.values()) / sum(counts.values()), counts


def test_hard_double_after_single_no_same_lane_fast():
    # 纵连诱发：正拍双押前 16 分单点与双押同偏好低轨（旧软惩罚不查
    # 双押、每处都违规）。硬禁后 0 违规且双押/事件数全保留。
    evs = []
    for i in range(12):
        evs.append(Event(i * 1000 + 750, i + 0.75, 1, (55,)))
        evs.append(Event((i + 1) * 1000, float(i + 1), 2, (55, 79)))
    out, _ = assign_lanes(evs, "HARD")
    assert _press_violations(out, "HARD") == 0, out
    assert sum(len(a.lanes) for a in out) == 36
    assert all(len(a.lanes) == 2 for a in out[1::2]), out
    check_no_cross(out)


def test_hard_dense_16th_no_same_lane_fast():
    # HARD 16 分同音高连打：同轨间隔必须 >=0.5 拍，事件数不丢
    evs = [Event(i * 125, i * 0.25, 1, (67,)) for i in range(128)]
    out, _ = assign_lanes(evs, "HARD")
    assert _press_violations(out, "HARD") == 0, out
    assert sum(len(a.lanes) for a in out) == 128
    assert not any(a.dropped for a in out)


def test_expert_16th_run_and_32nd_gap():
    # EXPERT 口径：16 分同轨连打 <=3 连、32 分同轨间隔 <0.25 拍禁止
    evs = [Event(i * 125, i * 0.25, 1, (67,)) for i in range(128)]
    out, _ = assign_lanes(evs, "EXPERT")
    assert _press_violations(out, "EXPERT") == 0, out
    assert sum(len(a.lanes) for a in out) == 128
    evs32 = [Event(i * 62.5, i * 0.125, 1, (67,)) for i in range(128)]
    out32, _ = assign_lanes(evs32, "EXPERT")
    assert _press_violations(out32, "EXPERT") == 0, out32
    assert sum(len(a.lanes) for a in out32) == 128


def test_special_slide_no_fast_repeat():
    # SPECIAL 左滑只能 lane0-2，16 分连滑仍须守纵连口径且不丢音
    evs = [Event(i * 125, i * 0.25, 1, (60,), kinds=("slide",),
                 directions=("left",)) for i in range(48)]
    out, _ = assign_lanes(evs, "SPECIAL")
    assert all(a.lanes[0] <= 2 for a in out), out
    assert _press_violations(out, "SPECIAL") == 0, out
    assert sum(len(a.lanes) for a in out) == 48


def test_long_tail_flick_counts_as_press():
    # 尾粉键是按下事件：尾前/尾后 16 分同轨来音都算纵连，须避开
    evs = [Event(0, 0.0, 1, (79,), kinds=("long",), ends=((2.0, None),),
                 end_flicks=(True,)),
           Event(583.3, 1.75, 1, (79,)),
           Event(750.0, 2.25, 1, (79,)),
           Event(833.3, 2.5, 1, (79,))]
    out, _ = assign_lanes(evs, "HARD")
    assert _press_violations(out, "HARD") == 0, out
    assert sum(len(a.lanes) for a in out) == 4


def test_infeasible_density_drops_instead_of_violating():
    # 64 分连打 0.5 拍内 8 颗挤 7 轨，数学上不可能全保留且零违规：
    # 宁可丢弃少数也不产违规（可行密度下不丢，见上几条）
    evs = [Event(i * 31.25, i * 0.0625, 1, (67,)) for i in range(64)]
    out, _ = assign_lanes(evs, "HARD")
    assert _press_violations(out, "HARD") == 0, out
    assert sum(len(a.lanes) for a in out) >= 48


def test_easy_distribution_concentrated_pitch():
    # EASY 窄高斯音高（旧版 lane3 约 71%）：分位数映射后单轨 <=35% 上限
    import random
    random.seed(0)
    evs = [Event(i * 333.3, i * 0.5, 1, (random.gauss(67, 2),))
           for i in range(300)]
    out, _ = assign_lanes(evs, "EASY")
    share, counts = _max_share(out)
    assert share <= 0.36, counts
    assert set(counts) <= {1, 2, 3, 4, 5}, counts   # 边轨仍为 0
    assert sum(len(a.lanes) for a in out) == 300
    assert _press_violations(out, "EASY") == 0


def test_easy_distribution_discrete_pitch_ties():
    # 同音高占七成（量化 MIDI）：逐音符排名展开，单轨仍不超上限
    pat = [67] * 7 + [60, 64, 72]
    evs = [Event(i * 333.3, i * 0.5, 1, (pat[i % 10],)) for i in range(400)]
    out, _ = assign_lanes(evs, "EASY")
    share, counts = _max_share(out)
    # 反哺 O：E/N 同轨 <=0.5 拍硬禁（官方纵连为 0）后，本
    # fixture 的 0.5 拍密排（非 EASY 真实密度）分布上限放宽
    # 到 0.38，纵连为零优先于分布
    assert share <= 0.38, counts
    lanes = [a.lanes[0] for a in out]
    assert all(x != y for x, y in zip(lanes, lanes[1:]))
    assert sum(len(a.lanes) for a in out) == 400


def test_easy_normal_distribution_no_pitch():
    # 音高全缺席：游走中心铺开，EASY 用 1/2/4/5 轨（官方中轨
    # 约 1%、0/6 轨不用）、NORMAL 边轨非零
    evs = [Event(i * 333.3, i * 0.5, 1, (None,)) for i in range(300)]
    out, _ = assign_lanes(evs, "EASY")
    share, counts = _max_share(out)
    assert share <= 0.36, counts
    assert {1, 2, 4, 5} <= set(counts) <= {1, 2, 3, 4, 5}, counts
    assert counts.get(3, 0) / 300 <= 0.05, counts   # 中轨目标约 1%
    out_n, _ = assign_lanes(evs, "NORMAL")
    share_n, counts_n = _max_share(out_n)
    assert share_n <= 0.36, counts_n
    assert counts_n[0] > 0 and counts_n[6] > 0, counts_n
    assert sum(len(a.lanes) for a in out_n) == 300


def test_normal_distribution_centroid_pseudo_pitch():
    # 质心伪音高（clip 到映射边界、边界堆积）：显式 pitch_reliability
    # 与自动识别两种告知方式下单轨都不超上限、边轨少用但非零
    import random
    from dataclasses import replace
    from chartforge.lane_assign import DIFFICULTIES
    random.seed(3)
    pitches = [min(72.0, max(60.0, random.gauss(66, 2))) for _ in range(400)]
    evs = [Event(i * 250, i * 0.5, 1, (p,)) for i, p in enumerate(pitches)]
    for reliability in (0.05, 1.0):   # 1.0 = 不告知，靠边界堆积识别
        params = replace(DIFFICULTIES["NORMAL"], adaptive_pitch=False,
                         pitch_midi_lo=60.0, pitch_midi_hi=72.0,
                         pitch_reliability=reliability)
        out, _ = assign_lanes(evs, params)
        share, counts = _max_share(out)
        assert share <= 0.36, (reliability, counts)
        assert counts[0] > 0 and counts[6] > 0, (reliability, counts)
        assert sum(len(a.lanes) for a in out) == 400


def _shares(assigned, lanes):
    from collections import Counter
    counts = Counter(lane for a in assigned for lane in a.lanes)
    total = sum(counts.values())
    return {lane: counts.get(lane, 0) / total for lane in lanes}, counts


def test_easy_normal_no_hole_bimodal_pseudo_pitch():
    # 阶段4 实测空洞复现：质心伪音高双峰（低/高两簇、clip 到映射
    # 边界堆积）+ 真实音高混合，EASY 稀疏（1 拍一音）。旧版音高
    # 代价按伪音高打折、弱于交替奖励，双手各守一轨交替。阶段 5
    # 整合后按官方 130 张目标分布：EASY 1/2/4/5 轨各约 25%、
    # 中轨约 1%；NORMAL 两侧各轨近均匀、中轨约 1%。两侧轨
    # 无空洞、单轨 <=35%
    import random
    from dataclasses import replace
    from chartforge.lane_assign import DIFFICULTIES
    rng = random.Random(42)
    pitches = []
    for _ in range(300):
        if rng.random() < 0.64:     # 伪音高：双峰 + 边界堆积
            z = rng.choice([0, 0, 0.05, 0.15, 0.85, 0.95, 1, 1])
            pitches.append(56.1 + z * (72.4 - 56.1))
        else:
            pitches.append(min(76.0, max(52.0, rng.gauss(64.25, 4))))
    evs = [Event(i * 680, float(i), 1, (p,)) for i, p in enumerate(pitches)]
    for diff, lanes in (("EASY", (1, 2, 3, 4, 5)),
                        ("NORMAL", (0, 1, 2, 3, 4, 5, 6))):
        params = replace(DIFFICULTIES[diff], adaptive_pitch=False,
                         pitch_midi_lo=56.1, pitch_midi_hi=72.4)
        out, _ = assign_lanes(evs, params)
        shares, counts = _shares(out, lanes)
        assert max(shares.values()) <= 0.35, (diff, counts)
        side = [v for lane, v in shares.items() if lane != 3]
        assert min(side) >= 0.08, (diff, counts)      # 两侧轨无空洞
        assert shares[3] <= 0.05, (diff, counts)      # 中轨目标约 1%
        assert sum(len(a.lanes) for a in out) == 300
        assert _press_violations(out, diff) == 0


def test_easy_normal_no_hole_reliable_bimodal_gap():
    # 真实音高双峰大间隔（59/73 两簇）：阶梯分位数映射按官方
    # 目标分布落轨，两侧轨无空洞、中轨压到目标约 1% 量级
    import random
    rng = random.Random(7)
    pitches = [rng.choice([rng.gauss(59, 1), rng.gauss(73, 1)])
               for _ in range(300)]
    evs = [Event(i * 500, float(i), 1, (p,)) for i, p in enumerate(pitches)]
    for diff, lanes in (("EASY", (1, 2, 3, 4, 5)),
                        ("NORMAL", (0, 1, 2, 3, 4, 5, 6))):
        out, _ = assign_lanes(evs, diff)
        shares, counts = _shares(out, lanes)
        assert max(shares.values()) <= 0.35, (diff, counts)
        side = [v for lane, v in shares.items() if lane != 3]
        assert min(side) >= 0.08, (diff, counts)
        assert shares[3] <= 0.05, (diff, counts)
        assert _press_violations(out, diff) == 0


def test_easy_concentrated_pitch_no_center_pile():
    # 音高集中（Requiem 型旧版 lane3 42%、lane5 5%）：单轨不超
    # 上限、两侧轨不塌成近空洞、中轨不堆积（官方 EASY 约 1%）
    import random
    rng = random.Random(0)
    evs = [Event(i * 390, i * 1.0, 1, (rng.gauss(68, 1.5),))
           for i in range(300)]
    out, _ = assign_lanes(evs, "EASY")
    shares, counts = _shares(out, (1, 2, 3, 4, 5))
    assert max(shares.values()) <= 0.35, counts
    assert min(shares[l] for l in (1, 2, 4, 5)) >= 0.15, counts
    assert shares[3] <= 0.05, counts
    assert _press_violations(out, "EASY") == 0


def test_easy_normal_partial_pitch_no_hole():
    # 音高半缺席：无音高音符走游走中心后备偏好，不被守家吸引子
    # 吸走造空洞
    import random
    rng = random.Random(11)
    pitches = [rng.gauss(66, 4) if i % 2 else None for i in range(300)]
    evs = [Event(i * 500, float(i), 1, (p,)) for i, p in enumerate(pitches)]
    for diff, lanes in (("EASY", (1, 2, 3, 4, 5)),
                        ("NORMAL", (0, 1, 2, 3, 4, 5, 6))):
        out, _ = assign_lanes(evs, diff)
        shares, counts = _shares(out, lanes)
        assert max(shares.values()) <= 0.35, (diff, counts)
        side = [v for lane, v in shares.items() if lane != 3]
        assert min(side) >= 0.06, (diff, counts)
        assert shares[3] <= 0.06, (diff, counts)
        assert sum(len(a.lanes) for a in out) == 300
        assert _press_violations(out, diff) == 0


# ---- 阶段 5：双手均衡 / 交互 / 纵连配额 / 位移 ----

_STAGE5_FIELDS = ("w_side_load", "w_alt_streak", "w_same_lane_quota",
                  "w_same_jump", "w_cross_disp", "w_side_switch",
                  "w_center_lane", "w_hand_side", "w_side_alt",
                  "w_same_hand_repeat", "w_same_hand_disp2")


def _stage4_weights():
    from chartforge.lane_assign import CostWeights
    # 反哺 O 改过的旧默认值一并还原，基线才是真阶段 4
    return CostWeights(w_pitch=1.0, w_move=0.35, w_jump=0.55,
                       alternation_bonus=0.8,
                       **{f: 0.0 for f in _STAGE5_FIELDS})


def _side_shares(assigned):
    from collections import Counter
    counts = Counter(lane for a in assigned for lane in a.lanes)
    n = sum(counts.values())
    return (sum(counts.get(i, 0) for i in range(3)) / n,
            counts.get(3, 0) / n,
            sum(counts.get(i, 0) for i in range(4, 7)) / n)


def _repeat_shares(assigned):
    """同轨 <0.5 拍 / 恰 0.5 拍重复占比（按下口径，含尾粉键）。"""
    press = []
    for a in assigned:
        for i, lane in enumerate(a.lanes):
            press.append((a.beat, lane))
            if a.kinds[i] == "long" and a.end_flicks[i]:
                press.append((a.ends[i][0], lane))
    press.sort()
    last, fast, gap05 = {}, 0, 0
    for beat, lane in press:
        if lane in last:
            gap = beat - last[lane]
            if 0 < gap < 0.5 - 1e-9:
                fast += 1
            elif abs(gap - 0.5) < 1e-9:
                gap05 += 1
        last[lane] = beat
    return fast / len(press), gap05 / len(press)


def test_stage5_right_bias_and_center_corrected():
    # 音高整体偏高（阶段 4 右三轨约 49%、中轨约 19%）：新权重下
    # 左右三轨接近均衡、中轨明显变少（官方 EX/SP 中轨 2%–6%）
    import random
    rng = random.Random(5)
    evs = [Event(i * 166.7, i * 0.5, 1, (rng.gauss(70, 4),))
           for i in range(400)]
    old, _ = assign_lanes(evs, "EXPERT", weights=_stage4_weights())
    new, _ = assign_lanes(evs, "EXPERT")
    l_old, c_old, r_old = _side_shares(old)
    l_new, c_new, r_new = _side_shares(new)
    assert abs(l_new - r_new) < abs(l_old - r_old), (l_old, r_old, l_new, r_new)
    assert abs(l_new - r_new) <= 0.16, (l_new, c_new, r_new)
    assert c_new < c_old and c_new <= 0.12, (c_old, c_new)
    assert sum(len(a.lanes) for a in new) == 400
    assert _press_violations(new, "EXPERT") == 0
    check_no_cross(new)


def test_stage5_same_lane_quota():
    # 同音高 8 分连打：阶段 4 大量恰 0.5 拍同轨重复（纵连感），
    # 软配额后占比大幅下降且不丢音、不违规
    evs = [Event(i * 166.7, i * 0.5, 1, (67,)) for i in range(240)]
    old, _ = assign_lanes(evs, "EXPERT", weights=_stage4_weights())
    new, _ = assign_lanes(evs, "EXPERT")
    _, gap05_old = _repeat_shares(old)
    fast_new, gap05_new = _repeat_shares(new)
    assert gap05_new < gap05_old * 0.6, (gap05_old, gap05_new)
    assert gap05_new <= 0.15, gap05_new
    assert fast_new <= 0.03, fast_new
    assert sum(len(a.lanes) for a in new) == 240
    assert _press_violations(new, "EXPERT") == 0


def test_stage5_interaction_side_switch():
    # 平稳音高 16 分：交互奖励后左右侧互换与平均位移明显上升
    # （官方侧互换 64%–74%、平均位移 2.8–3.1），交替保持高位
    import random
    rng = random.Random(9)
    evs = [Event(i * 83.3, i * 0.25, 1, (rng.gauss(67, 3),))
           for i in range(320)]
    def stats(assigned):
        seq = [(a.lanes[0], a.hands[0]) for a in assigned
               if len(a.lanes) == 1]
        pairs = list(zip(seq, seq[1:]))
        side = sum(1 for (l1, _), (l2, _) in pairs
                   if (l1 < 3 < l2) or (l2 < 3 < l1)) / len(pairs)
        disp = sum(abs(l2 - l1) for (l1, _), (l2, _) in pairs) / len(pairs)
        alt = sum(1 for (_, h1), (_, h2) in pairs if h1 != h2) / len(pairs)
        return side, disp, alt
    old, _ = assign_lanes(evs, "EXPERT", weights=_stage4_weights())
    new, _ = assign_lanes(evs, "EXPERT")
    side_old, disp_old, _ = stats(old)
    side_new, disp_new, alt_new = stats(new)
    assert side_new > side_old + 0.15, (side_old, side_new)
    assert disp_new > disp_old + 0.4, (disp_old, disp_new)
    assert alt_new >= 0.85, alt_new
    assert _press_violations(new, "EXPERT") == 0
    check_no_cross(new)


def test_stage5_same_hand_jump_graded():
    # 随机音高密段：同手位移 >=3 轨占比不升反降（大跳分级惩罚），
    # 跨手大位移由交互奖励承接
    import random
    rng = random.Random(1)
    evs, beat = [], 0.0
    for i in range(400):
        n = 2 if i % 16 == 0 else 1
        evs.append(Event(beat * 333.3, beat, n,
                         tuple(rng.randint(55, 79) for _ in range(n))))
        beat += 0.25
    def jump_share(assigned):
        last, jumps, total = {}, 0, 0
        for a in assigned:
            for lane, hand in zip(a.lanes, a.hands):
                if hand in last:
                    total += 1
                    jumps += abs(lane - last[hand]) >= 3
                last[hand] = lane
        return jumps / total
    old, _ = assign_lanes(evs, "EXPERT", weights=_stage4_weights())
    new, _ = assign_lanes(evs, "EXPERT")
    assert jump_share(new) <= jump_share(old) + 0.02, \
        (jump_share(old), jump_share(new))
    assert _press_violations(new, "EXPERT") == 0


def test_stage5_easy_normal_balance_and_alternation():
    # EASY/NORMAL 阶段 5 强度 0.6：均衡目标分布仍守（中轨约 1%），
    # 侧负载/交替项开启后左右交替不低于阶段 4 权重基线
    import random
    rng = random.Random(3)
    evs = [Event(i * 250, i * 0.5, 1, (rng.gauss(66, 5),))
           for i in range(200)]
    def alt_rate(out):
        sides = [0 if a.lanes[0] < 3 else 1 for a in out if a.lanes[0] != 3]
        return sum(1 for x, y in zip(sides, sides[1:]) if x != y) / max(1, len(sides) - 1)
    for diff in ("EASY", "NORMAL"):
        old, _ = assign_lanes(evs, diff, weights=_stage4_weights())
        new, _ = assign_lanes(evs, diff)
        shares, counts = _shares(new, (1, 2, 3, 4, 5) if diff == "EASY"
                                 else (0, 1, 2, 3, 4, 5, 6))
        assert shares[3] <= 0.05, (diff, counts)
        assert alt_rate(new) >= alt_rate(old) - 0.05, diff


def test_stage5_hard_no_drop_no_violation():
    # HARD 密段 + 双押：配额/均衡不丢音、不产纵连违规、双押保留
    evs = []
    for i in range(60):
        evs.append(Event(i * 500, i * 1.0, 2, (58, 74)))
        evs.append(Event(i * 500 + 125, i * 1.0 + 0.25, 1, (67,)))
        evs.append(Event(i * 500 + 250, i * 1.0 + 0.5, 1, (67,)))
        evs.append(Event(i * 500 + 375, i * 1.0 + 0.75, 1, (67,)))
    new, _ = assign_lanes(evs, "HARD")
    assert sum(len(a.lanes) for a in new) == 300
    assert all(len(a.lanes) == 2 for a in new[::4])
    assert _press_violations(new, "HARD") == 0
    _, gap05 = _repeat_shares(new)
    assert gap05 <= 0.15, gap05
    check_no_cross(new)


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn(); print(f"PASS {name}")
    print("all ok")


def test_stage5_lane_prior_calibrated_official_130():
    """阶段5 整合校准：EASY/NORMAL 目标分布中轨约 1%（EASY
    1/2/4/5 轨各约 25%），HARD 中轨代价高于 EX/SP（中轨目标
    低档约 1%、EX/SP 约 4.5%），lane0 补贴大于 lane6
    （补音高映射右偏的 lane0 偏低约 8.7%）。"""
    from chartforge.lane_assign import (_BALANCE_TARGETS,
                                        _CENTER_LANE_COST, _LANE_PRIOR)
    easy = _BALANCE_TARGETS["EASY"]          # lanes (1,2,3,4,5)
    assert abs(sum(easy) - 1.0) < 1e-9
    assert easy[2] <= 0.02                   # 中轨约 1%
    assert all(0.20 <= t <= 0.30
               for i, t in enumerate(easy) if i != 2)
    normal = _BALANCE_TARGETS["NORMAL"]
    assert abs(sum(normal) - 1.0) < 1e-9
    assert normal[3] <= 0.02
    assert _CENTER_LANE_COST["HARD"] > _CENTER_LANE_COST["EXPERT"]
    assert _LANE_PRIOR[0] > _LANE_PRIOR[6]  # 反哺 O：lane0 冲到 20%+、左右比过冲，左补贴回调至小于右
    assert _LANE_PRIOR[2] > _LANE_PRIOR[1]  # 内侧轨加价
    # 阶段6：H+ 先验与 E/N 分开（双押左端锚低轨+绿条锁左手，
    # lane0 实测 15.7-18.8% 高于官方约 14.5%，改加价；lane6 加补贴）
    from chartforge.lane_assign import _ALT_SCALE, _LANE_PRIOR_HARD
    assert _LANE_PRIOR_HARD[0] > 0 > _LANE_PRIOR_HARD[6]
    assert _LANE_PRIOR_HARD[2] > _LANE_PRIOR_HARD[1]
    # 交替分档：NORMAL 加强、H/EX/SP 收（官方交替率 N 0.81 最高、
    # H/EX/SP 0.73-0.75，生成曾 N 低 0.14 而 H/EX 过冲 0.04-0.05）
    assert _ALT_SCALE["NORMAL"] > _ALT_SCALE["EASY"] > _ALT_SCALE["HARD"]
    assert _ALT_SCALE["EXPERT"] < _ALT_SCALE["HARD"]


# ---- 阶段 6：尾压纵连配额 / 绿条侧别均衡 / 同手位移形态 ----

def test_stage6_tail_press_counts_in_jack_quota():
    # 非粉尾也是按下：尾后恰 0.5 拍同轨来音构成纵连对（旧版尾压
    # 不入账免费，实测尾->单纵连约官方 10 倍），DP 须避开尾轨
    evs = [Event(0, 0.0, 1, (79,), kinds=("long",), ends=((2.0, None),)),
           Event(833.3, 2.5, 1, (79,)),
           Event(1000.0, 3.0, 1, (79,)),
           Event(1166.7, 3.5, 1, (79,))]
    out, _ = assign_lanes(evs, "HARD")
    tail_lane = out[0].lanes[0]
    assert out[1].lanes[0] != tail_lane, out
    assert _press_violations(out, "HARD") == 0
    # 尾前恰 0.5 拍同轨来音同理（与尾压构成纵连对）
    evs2 = [Event(0, 0.0, 1, (55,), kinds=("long",), ends=((2.0, 6),)),
            Event(500.0, 1.5, 1, (79,)),
            Event(833.3, 2.5, 1, (55,))]
    out2, _ = assign_lanes(evs2, "HARD")
    assert out2[1].lanes[0] != 6, out2


def test_stage6_green_side_balance():
    # 双押绿条+单点、中音高：旧版绿条约 75% 锁左手（尾压不入
    # 侧负载账），尾压计入后绿条左右大致均衡（官方绿头左右近半）
    evs = [Event(i * 666.7, i * 2.0, 2, (64, 64), kinds=("long", "tap"),
                 ends=((i * 2.0 + 1.0, None), None)) for i in range(40)]
    out, _ = assign_lanes(evs, "EXPERT")
    longs = [a.lanes[a.kinds.index("long")] for a in out]
    left = sum(1 for lane in longs if lane < 3) / len(longs)
    assert 0.25 <= left <= 0.75, longs
    check_no_cross(out)


def test_stage6_same_hand_repeat_reduced():
    # 同音高 8 分流：同手回原轨罚后同手位移 0 占比明显低于
    # 阶段 4 权重基线（官方位移 0 占比 EX 约 16%，生成曾 29%）
    evs = [Event(i * 166.7, i * 0.5, 1, (67,)) for i in range(240)]
    def disp0_share(assigned):
        last, zero, total = {}, 0, 0
        for a in assigned:
            for lane, hand in zip(a.lanes, a.hands):
                if hand in last:
                    total += 1
                    zero += lane == last[hand]
                last[hand] = lane
        return zero / total
    old, _ = assign_lanes(evs, "EXPERT", weights=_stage4_weights())
    new, _ = assign_lanes(evs, "EXPERT")
    assert disp0_share(new) < disp0_share(old), \
        (disp0_share(old), disp0_share(new))
    assert _press_violations(new, "EXPERT") == 0


def test_stage6_near_simultaneous_events_not_adjacent():
    # 上游偶发两事件间隔 <1ms：evaluate 按同一时刻判双押相邻/
    # >2 押违规，轨道层须避开相邻轨且总押数 <=2（可降级）
    evs = [Event(1000.0, 2.0, 1, (72,)),
           Event(1000.2, 2.0005, 1, (72,)),
           Event(2000.0, 4.0, 2, (55, 79)),
           Event(2000.3, 4.0008, 2, (55, 79))]
    out, _ = assign_lanes(evs, "EXPERT")
    assert abs(out[0].lanes[0] - out[1].lanes[0]) >= 2, out
    assert len(out[2].lanes) + len(out[3].lanes) <= 2, out
    check_no_cross(out)
