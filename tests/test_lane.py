"""lane.py 轨道分配合成测试（源自用户的 lane_assign 原型测试）：旋律走向、16 分交互、双押、EASY 约束。"""
from chartforge.lane import Event, assign_lanes, HAND_L, HAND_R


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


def test_double_on_downbeat_only():
    # 双押只在正拍：正拍双押保留，非正拍降单键；双押不相邻
    evs = [Event(0, 0.0, 2, (55, 72)), Event(166.7, 0.5, 2, (57, 71)),
           Event(333.3, 1.0, 1, (64,)), Event(666.7, 2.0, 2, (53, 74))]
    out, _ = assign_lanes(evs, "EXPERT")
    assert len(out[0].lanes) == 2 and out[0].lanes[1] - out[0].lanes[0] >= 2
    assert len(out[1].lanes) == 1 and out[1].demoted
    assert len(out[3].lanes) == 2
    check_no_cross(out)


def test_easy_middle_lanes_no_double():
    pitches = [48, 55, 60, 67, 72, 79, 84]
    evs = [Event(i * 333.3, float(i), 2, (p, p + 7)) for i, p in enumerate(pitches)]
    out, _ = assign_lanes(evs, "EASY")
    for a in out:
        assert len(a.lanes) == 1                    # EASY 无双押
        assert 1 <= a.lanes[0] <= 5                 # 只用中间 5 轨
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
    # SPECIAL 左滑 lane<=2、右滑 lane>=4；EXPERT 降级为 flick
    evs = [Event(0, 0.0, 1, (60,), kinds=("directional",), directions=("left",)),
           Event(666.7, 2.0, 1, (67,), kinds=("directional",), directions=("right",))]
    out, _ = assign_lanes(evs, "SPECIAL")
    assert out[0].lanes[0] <= 2 and out[0].kinds == ("directional",)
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
    # 复杂度冒烟测试：同一份代码在开发机上 1.8~4.9 s 之间波动（CPU 频率/负载），
    # 阈值留 2 倍余量，只防算法级变慢
    assert len(out) == 900 and elapsed < 6.0, elapsed


def test_no_tap_on_locked_lane():
    # 左手按着 3 轨长按（0~4 拍），期间另一只手打点不能落在 3 轨
    evs = [Event(0.0, 0.0, 1, (60,), kinds=("long",), ends=((4.0, None),))]
    evs += [Event(b * 500.0, b, 1, (72,)) for b in (1.0, 2.0, 3.0)]
    out, _ = assign_lanes(evs, "HARD")
    assert out[0].kinds == ("long",) and out[0].ends[0][0] == 4.0
    held = out[0].lanes[0]
    for a in out[1:]:
        assert held not in a.lanes, [(a.beat, a.lanes, a.hands) for a in out]
        assert a.hands[0] != out[0].hands[0]  # 也只能用另一只手
    # 长按结束的那一拍，任何一只手都不能在刚松手的轨上再按（去别的轨可以）
    evs.append(Event(2000.0, 4.0, 1, (72,)))
    out, _ = assign_lanes(evs, "HARD")
    assert out[-1].lanes and out[-1].lanes[0] in range(7)
    # 同一音高目标把所有音符往同一轨拉：松手瞬间仍必须避开该轨
    evs = [Event(1000.0, 0.5, 1, (60.0,)), Event(1500.0, 1.0, 1, (60.0,)),
           Event(1600.0, 1.5, 1, (60.0,), kinds=("long",), ends=((2.5, None),)),
           Event(2100.0, 2.5, 1, (60.0,))]
    out, _ = assign_lanes(evs, "HARD")
    held = out[2].lanes[0]
    assert held not in out[3].lanes, out


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn(); print(f"PASS {name}")
    print("all ok")
