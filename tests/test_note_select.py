"""note_select 合成测试：可直接运行，也兼容 pytest。"""
import numpy as np

from chartforge.note_select import (DIFFICULTIES, Candidate, chart_stats,
                                   default_peak_cap_nps, detect_sustains,
                                   fill_grid_candidates, long_song_factor,
                                   scaled_nps_interval, select_notes,
                                   target_nps)

BPM = 160.0
DURATION = 110.0          # 秒，约 293 拍


def make_candidates(bpm=BPM, duration=DURATION, seed=0):
    """16 分网格候选：强度按拍位、段落倍率主歌/副歌交替、旋律音高、
    每约 16 拍一个 2 拍持续音。"""
    rng = np.random.default_rng(seed)
    total_beats = duration * bpm / 60.0
    cands = []
    for i in range(int(total_beats * 4)):
        beat = i * 0.25
        frac = beat % 1.0
        base = {0.0: 0.95, 0.5: 0.7}.get(frac, 0.45)
        if beat % 4 == 0:
            base = 1.0
        # 段落：32 拍一段，主歌 0.7 / 副歌 1.0 / 尾杀 1.15
        seg = int(beat // 32)
        mult = 1.15 if beat > total_beats - 32 else (0.7 if seg % 2 == 0 else 1.0)
        pitch = 62 + 7 * np.sin(beat / 8.0) + rng.normal(0, 1.5)
        sustain = 2.0 if (beat % 16 == 0 and beat > 0) else 0.0
        cands.append(Candidate(
            beat=beat,
            strength=float(np.clip(base * mult + rng.normal(0, 0.08), 0.05, 1.0)),
            pitch=float(pitch),
            sustain_beats=sustain,
            centroid=float(rng.uniform(0.2, 1.0)),
            section_mult=mult,
        ))
    return cands


def test_all_difficulties_nps_and_ratios():
    cands = make_candidates()
    for name, p in DIFFICULTIES.items():
        events = select_notes(cands, BPM, DURATION, name)
        st = chart_stats(events, DURATION)
        print(f"{name:8s} NPS={st['nps']:.2f} (目标 {target_nps(p, BPM):.2f}, "
              f"区间 {p.nps_lo}-{p.nps_hi}) 双押={st['double_ratio']:.2%} "
              f"粉键={st['flick_ratio']:.2%} 方向={st['slide_ratio']:.2%} "
              f"长按={st['long_ratio']:.2%} 尾粉={st['end_flicks']}")
        assert p.nps_lo <= st["nps"] <= p.nps_hi, (name, st)
        assert abs(st["double_ratio"] - p.double_ratio) <= 0.03, (name, st)
        assert abs(st["flick_ratio"] - p.flick_ratio) <= 0.025, (name, st)
        assert abs(st["slide_ratio"] - p.slide_ratio) <= 0.02, (name, st)
        assert st["long_ratio"] <= p.long_ratio_cap + 0.02, (name, st)


def test_constraints():
    cands = make_candidates()
    for name in DIFFICULTIES:
        events = select_notes(cands, BPM, DURATION, name)
        beats = [ev.beat for ev in events]
        assert beats == sorted(beats)
        # 最小间隔
        gaps = np.diff(beats)
        assert (gaps >= DIFFICULTIES[name].min_gap_beats - 1e-9).all(), name
        for ev in events:
            if ev.n_notes > 1:      # 双押只在正拍/8 分位
                assert abs(ev.beat * 2 - round(ev.beat * 2)) < 1e-6, (name, ev.beat)
            if name in ("EASY", "NORMAL"):
                assert "flick" not in ev.kinds and "slide" not in ev.kinds
            if name != "SPECIAL":
                assert "slide" not in ev.kinds
            if name == "EASY":
                # 4 分骨架 + 少量八分位（反哺 O，事件口径 <=5%）
                assert abs(ev.beat * 2 - round(ev.beat * 2)) < 1e-6
        # 粉键后间隔 >=8 分、方向键 >=16 分（反哺 O 放宽）、
        # 粉/方向间隔 >=0.5 拍（官方间隔 <1 拍占 27-33%）
        flick_beats = [ev.beat for ev in events
                       if "flick" in ev.kinds or "slide" in ev.kinds]
        for i, ev in enumerate(events):
            if i + 1 >= len(events):
                continue
            if "flick" in ev.kinds:
                assert events[i + 1].beat - ev.beat >= 0.5 - 1e-9
            if "slide" in ev.kinds:
                assert events[i + 1].beat - ev.beat >= 0.25 - 1e-9
        assert (np.diff(flick_beats) >= 0.5 - 1e-9).all() if len(flick_beats) > 1 else True
        # 长按异手重叠放行（反哺 O）：重叠 <=短条 50%、同时
        # <=2 条、头不同拍
        spans = [(ev.beat, ev.ends[j][0]) for ev in events
                 for j, k in enumerate(ev.kinds) if k == "long"]
        for a1, b1 in spans:
            over = [(a2, b2) for a2, b2 in spans
                    if (a2, b2) != (a1, b1) and a2 < b1 and a1 < b2]
            assert len(over) <= 1, (name, a1, b1, over)
            for a2, b2 in over:
                assert abs(a1 - a2) > 1e-9
                assert min(b1, b2) - max(a1, a2) <= \
                    0.5 * min(b1 - a1, b2 - a2) + 1e-9


def test_section_density_shape():
    """副歌段密度应明显高于主歌段（同难度内）。"""
    cands = make_candidates()
    events = select_notes(cands, BPM, DURATION, "EXPERT")
    verse = [ev for ev in events if ev.beat < 32]          # 主歌 0.7
    chorus = [ev for ev in events if 32 <= ev.beat < 64]   # 副歌 1.0
    print(f"主歌 {len(verse)} 事件/32拍, 副歌 {len(chorus)} 事件/32拍")
    assert len(chorus) > len(verse) * 1.15


def test_slow_song_nps_scales_down():
    """88 BPM 慢歌 EXPERT 目标下浮（官方样本 4.01）。"""
    p = DIFFICULTIES["EXPERT"]
    assert target_nps(p, 88) < target_nps(p, 160)
    cands = make_candidates(bpm=88.0, duration=117.0)
    events = select_notes(cands, 88.0, 117.0, "EXPERT")
    st = chart_stats(events, 117.0)
    print(f"88BPM EXPERT NPS={st['nps']:.2f} (目标 {target_nps(p, 88):.2f})")
    assert st["nps"] <= p.nps_hi
    assert abs(st["nps"] - target_nps(p, 88)) < 0.6


def test_detect_sustains():
    # 帧：0-8 拍每 0.25 拍一帧；beat2 处持续音到 beat5 能量保持、音高稳定
    fb = np.arange(0, 8.01, 0.25)
    energy = np.full_like(fb, 0.1)
    pitch = np.full_like(fb, np.nan)
    energy[(fb >= 2) & (fb <= 5)] = 0.9
    pitch[(fb >= 2) & (fb <= 5)] = 69.0
    energy[fb == 6] = 0.9
    pitch[fb == 6] = 72.0
    cands = [Candidate(beat=2.0, pitch=69.0), Candidate(beat=6.0, pitch=72.0)]
    detect_sustains(cands, fb, energy, pitch)
    print(f"sustain: beat2={cands[0].sustain_beats:.2f}拍, "
          f"beat6={cands[1].sustain_beats:.2f}拍")
    assert cands[0].sustain_beats >= 2.75
    assert cands[1].sustain_beats <= 0.25


def test_long_tail_snapped_and_gap():
    """E2E 问题 1：sustain 任意拍数时尾必须落 8 分格，且尾与
    尾邻接事件（尾前 0.25 拍内到尾后首个）间隔 >=16 分
    （缩短或取消长按）；绿条内部另一手事件是正常写法（反哺 O
    修正旧版拿下一事件当尾后事件误杀长按）。"""
    rng = np.random.default_rng(3)
    cands = []
    for i in range(int(64 * 4)):
        beat = i * 0.25
        # 每 4 拍一个持续音，持续长度带任意小数（能量帧产物）
        sustain = float(rng.uniform(0.6, 3.7)) if beat % 4 == 0 else 0.0
        cands.append(Candidate(beat=beat, strength=0.9, pitch=65.0,
                               sustain_beats=sustain, centroid=0.5))
    for name in DIFFICULTIES:
        events = select_notes(cands, 180.0, 64 * 60 / 180, name)
        for i, ev in enumerate(events):
            if ev.kinds[0] != "long":
                continue
            end = ev.ends[0][0]
            assert abs(end * 2 - round(end * 2)) < 1e-9, (name, ev.beat, end)
            assert end - ev.beat >= DIFFICULTIES[name].min_long_beats - 1e-9
            nxt = next((e.beat for e in events[i + 1:]
                        if e.beat >= end - 0.25 + 1e-9
                        and e.beat > ev.beat + 1e-9), None)
            if nxt is not None:
                assert nxt - end >= 0.25 - 1e-9, (name, ev.beat, end, nxt)


def test_long_ratio_cap_strict():
    """E2E 问题 7：持续音供给充足时实际占比不得超 cap（分母=事件数）。"""
    cands = []
    for i in range(int(128 * 4)):
        beat = i * 0.25
        sustain = 1.37 if beat % 2 == 0 else 0.0   # 大量持续音候选
        cands.append(Candidate(beat=beat, strength=0.9, pitch=65.0,
                               sustain_beats=sustain, centroid=0.5))
    for name, p in DIFFICULTIES.items():
        events = select_notes(cands, 180.0, 128 * 60 / 180, name)
        st = chart_stats(events, 128 * 60 / 180)
        print(f"{name:8s} 长按占比={st['long_ratio']:.3f} cap={p.long_ratio_cap}")
        assert st["long_ratio"] <= p.long_ratio_cap + 1e-9, (name, st)


def test_polarized_section_shape():
    """E2E 问题 8：倍率两极化（0.6 vs 1.15）时段落形状不能被补选拉平，
    副歌局部 NPS 不得爆表。"""
    bpm, duration = 180.0, 60.0
    total_beats = duration * bpm / 60.0     # 180 拍，前半主歌后半副歌
    cands = []
    for i in range(int(total_beats * 4)):
        beat = i * 0.25
        mult = 0.6 if beat < total_beats / 2 else 1.15
        frac = beat % 1.0
        base = {0.0: 0.95, 0.5: 0.7}.get(frac, 0.45)
        cands.append(Candidate(beat=beat, strength=base, pitch=65.0,
                               centroid=0.5, section_mult=mult))
    for name in ("NORMAL", "EXPERT"):
        p = DIFFICULTIES[name]
        events = select_notes(cands, bpm, duration, name)
        half = total_beats / 2
        verse = sum(ev.n_notes for ev in events if ev.beat < half)
        chorus = sum(ev.n_notes for ev in events if ev.beat >= half)
        chorus_nps = chorus / (duration / 2)
        print(f"{name}: 主歌 {verse} 音符 副歌 {chorus} 音符 "
              f"副歌局部NPS={chorus_nps:.2f} 上界={p.nps_hi}")
        # 倍率比 1.15/0.6≈1.9，形状至少保留 1.4 倍对比
        assert chorus > verse * 1.4, (name, verse, chorus)
        assert chorus_nps <= p.nps_hi * 1.3, (name, chorus_nps)


def test_low_difficulty_section_shape_not_inverted():
    """E2E 第二轮：EASY/NORMAL intro/verse 比 chorus 密（形状反转）。

    复现机制：低倍率段正拍 onset 强、高倍率段候选弱（副歌 16 分
    被细分封顶过滤后只剩弱正拍），贪心先填低段且每小节配额 +1
    容差让低段超额，总量到目标时副歌还没填满。修复后低难度须按
    段落倍率封顶每段密度，副歌密度不得低于主歌。
    """
    bpm, duration = 180.0, 60.0
    total_beats = duration * bpm / 60.0          # 180 拍，前半主歌后半副歌
    half = total_beats / 2
    cands = []
    for i in range(int(total_beats * 4)):
        beat = i * 0.25
        frac = beat % 1.0
        if beat < half:      # 主歌 mult 0.75，正拍强 onset 充足
            mult = 0.75
            strength = {0.0: 1.0, 0.5: 0.9}.get(frac, 0.8)
        else:                # 副歌 mult 1.0，候选整体弱
            mult = 1.0
            strength = {0.0: 0.55, 0.5: 0.5}.get(frac, 0.45)
        cands.append(Candidate(beat=beat, strength=strength, pitch=65.0,
                               centroid=0.5, section_mult=mult))
    for name in ("EASY", "NORMAL"):
        p = DIFFICULTIES[name]
        events = select_notes(cands, bpm, duration, name)
        st = chart_stats(events, duration)
        def seg_nps(lo, hi):
            notes = sum(ev.n_notes + (1 if ev.kinds[0] == "long" else 0)
                        for ev in events if lo <= ev.beat < hi)
            return notes / ((hi - lo) * 60.0 / bpm)
        verse_nps = seg_nps(0, half)
        chorus_nps = seg_nps(half, total_beats)
        print(f"{name}: 主歌 {verse_nps:.2f} NPS 副歌 {chorus_nps:.2f} NPS "
              f"全曲 {st['nps']:.2f} (区间 {p.nps_lo}-{p.nps_hi})")
        assert chorus_nps >= verse_nps, (name, verse_nps, chorus_nps)
        assert p.nps_lo <= st["nps"] <= p.nps_hi, (name, st)


def test_empty_and_sparse():
    assert select_notes([], BPM, DURATION, "EXPERT") == []
    few = [Candidate(beat=float(b), strength=0.9) for b in range(0, 64, 4)]
    events = select_notes(few, BPM, DURATION, "EXPERT")
    assert 0 < len(events) <= len(few)   # 候选不够就全选，不报错不编造



def test_slider_node_gap_and_tail_flick_gap():
    """滑条判定第四节：长按时长（节点间隔）逐档达下限，尾粉尾后 >=8 分。"""
    from chartforge.lane_assign import DIFFICULTIES as LANE_DIFF
    cands = make_candidates()
    for name in DIFFICULTIES:
        events = select_notes(cands, BPM, DURATION, name)
        for i, ev in enumerate(events):
            if ev.kinds[0] != "long":
                continue
            dur = ev.ends[0][0] - ev.beat
            assert dur >= DIFFICULTIES[name].min_long_beats - 1e-9
            assert dur >= LANE_DIFF[name].min_node_gap_beats - 1e-9, (name, dur)
            if ev.end_flicks[0]:
                nxt = next((e.beat for e in events[i + 1:]
                            if e.beat >= ev.ends[0][0] - 1e-9), None)
                if nxt is not None:
                    assert nxt - ev.ends[0][0] >= 0.5 - 1e-9, \
                        (name, ev.beat, ev.ends[0][0], nxt)


def test_difficulties_table_consistent_with_lane_assign():
    """DIFFICULTIES 唯一参数表：取舍层与轨道层逐档开关/间隔一致。"""
    from chartforge.lane_assign import DIFFICULTIES as LANE_DIFF
    assert set(DIFFICULTIES) == set(LANE_DIFF)
    for name, p in DIFFICULTIES.items():
        lane = LANE_DIFF[name]
        # select 间隔可严于 lane 下限（阶段 6E H/EX/SP 1.0 > 0.5）
        assert p.min_double_gap >= lane.min_double_gap_beats, name
        assert (p.flick_ratio > 0) == lane.allow_flick, name
        assert (p.slide_ratio > 0) == lane.allow_directional, name
        assert p.min_long_beats >= lane.min_node_gap_beats, name

def _peak_nps(events, bpm, window_s=2.0):
    """2 秒窗峰值（双押每键、长按头尾各计 1，与 enforce_peak_cap 同口径）。"""
    beat_s = 60.0 / bpm
    times = []
    for ev in events:
        times.extend([ev.beat * beat_s] * ev.n_notes)
        if ev.kinds[0] == "long" and ev.ends[0]:
            times.append(ev.ends[0][0] * beat_s)
    if not times:
        return 0.0
    arr = np.array(sorted(times))
    counts = np.searchsorted(arr, arr + window_s) - np.arange(len(arr))
    return float(counts.max() / window_s)


def test_target_nps_monotonic_and_ordered():
    """目标表：难度序严格递增、BPM 非递减（快歌饱和）、时长非递增、
    SP/EX 目标差 >=10%、区间包住目标、长歌因子弱化后下限 0.92。"""
    names = ["EASY", "NORMAL", "HARD", "EXPERT", "SPECIAL"]
    for bpm in (76.0, 88.0, 120.0, 160.0, 190.0):
        for dur in (110.0, 240.0, 315.0):
            targets = [target_nps(DIFFICULTIES[n], bpm, dur) for n in names]
            assert targets == sorted(targets) and len(set(targets)) == 5
            assert targets[4] / targets[3] >= 1.10
            for n in names:
                lo, hi = scaled_nps_interval(DIFFICULTIES[n], bpm, dur)
                assert lo < target_nps(DIFFICULTIES[n], bpm, dur) < hi
    for n in names:
        p = DIFFICULTIES[n]
        by_bpm = [target_nps(p, b, 240.0)
                  for b in (76.0, 88.0, 120.0, 160.0, 190.0, 220.0)]
        assert by_bpm == sorted(by_bpm), (n, by_bpm)      # 非递减（饱和封顶）
        assert by_bpm[0] < by_bpm[3] < by_bpm[4]          # 慢<锚<快
        by_dur = [target_nps(p, 160.0, d) for d in (110.0, 240.0, 365.0)]
        assert by_dur == sorted(by_dur, reverse=True)
    assert long_song_factor(120.0) == 1.0
    assert abs(long_song_factor(240.0) - 0.9604) < 1e-9
    assert long_song_factor(600.0) >= 0.92


def test_fill_grid_candidates_gates():
    """补点门槛：只补稳定高倍率段反拍空格；低档不补、HARD 只补 8 分、
    合成强度低于真实 onset、稀疏候选不发明。"""
    bpm, duration = 160.0, 60.0
    total_beats = duration * bpm / 60.0
    cands = []
    for i in range(int(total_beats)):
        beat = float(i)
        mult = 0.5 if beat < total_beats / 2 else 1.1   # 前半稀疏段/后半副歌
        cands.append(Candidate(beat=beat, strength=0.9, pitch=65.0,
                               centroid=0.5, section_mult=mult))
    filled = fill_grid_candidates(cands, bpm, duration, "EXPERT")
    synth = [c for c in filled if c.synthetic]
    assert synth, "副歌反拍空格应补合成候选"
    assert all(c.beat >= total_beats / 2 - 4 for c in synth)
    assert all(abs(c.beat % 1.0 - round(c.beat % 1.0)) > 0.1 for c in synth)
    assert all(c.strength < 0.5 and c.sustain_beats == 0.0 for c in synth)
    assert all(c.pitch == 65.0 for c in synth)           # 音高借邻居
    for name in ("EASY", "NORMAL"):
        out = fill_grid_candidates(cands, bpm, duration, name)
        assert not any(c.synthetic for c in out), name
    hard = [c for c in fill_grid_candidates(cands, bpm, duration, "HARD")
            if c.synthetic]
    assert hard and all(abs(c.beat % 1.0 - 0.5) < 1e-9 for c in hard)
    # 候选整体稀疏（每 4 拍一个）：局部密度不支持，不发明
    few = [Candidate(beat=float(b), strength=0.9, section_mult=1.1)
           for b in range(0, 64, 4)]
    out = fill_grid_candidates(few, bpm, duration, "SPECIAL")
    assert not any(c.synthetic for c in out)


def test_supply_capped_special_denser_than_expert():
    """供给封顶场景（只有正拍真实 onset）：补点后 SPECIAL 真比
    EXPERT 密，合成占比不超逐档上限，合成只做 tap，双押守规矩。"""
    bpm, duration = 160.0, 120.0
    total_beats = duration * bpm / 60.0
    cands = [Candidate(beat=float(i), strength=0.9, pitch=65.0,
                       centroid=0.5, section_mult=1.0)
             for i in range(int(total_beats))]
    stats = {}
    for name in ("HARD", "EXPERT", "SPECIAL"):
        events = select_notes(cands, bpm, duration, name)
        st = chart_stats(events, duration)
        stats[name] = st
        print(f"{name:8s} NPS={st['nps']:.2f} 合成={st['synthetic_events']}"
              f"({st['synthetic_ratio']:.1%}) 双押={st['double_ratio']:.1%}")
        assert st["synthetic_events"] > 0, name
        # 合成事件数 <= 占比上限 × 目标事件数（select_goal 口径近似）
        p = DIFFICULTIES[name]
        goal = target_nps(p, bpm, duration) * duration \
            / (1.0 + p.double_ratio) \
            * {"HARD": 1.05, "EXPERT": 1.05}.get(name, 1.0)
        assert st["synthetic_events"] <= int(p.synthetic_frac * goal) + 1
        for ev in events:
            if ev.synthetic:
                # 反哺 O：合成事件可被双押/粉键池升级（审计扩池），
                # 但不做绿条
                assert "long" not in ev.kinds
        assert abs(st["double_ratio"] - p.double_ratio) <= 0.03, (name, st)
        assert _peak_nps(events, bpm) <= \
            default_peak_cap_nps(p, bpm, duration) + 1e-9, name
    assert stats["SPECIAL"]["notes"] > stats["EXPERT"]["notes"] * 1.08
    assert stats["EXPERT"]["notes"] > stats["HARD"]["notes"]
    # 无补点时 EX/SP 计数接近（SP 双押占比略高），补点是密度差主来源
    ex_no = select_notes(cands, bpm, duration, "EXPERT", fill_grid=False)
    sp_no = select_notes(cands, bpm, duration, "SPECIAL", fill_grid=False)
    assert chart_stats(sp_no, duration)["notes"] >= \
        chart_stats(ex_no, duration)["notes"]


def test_synthetic_never_displaces_real():
    """真实供给充足时合成候选一个不选：HARD 四分之三小节正拍+8 分
    真实候选齐全、四分之一小节缺 8 分（空格可补），总量靠真实即可
    达目标，合成不得挤占（哪怕缺口小节配额未满）。"""
    bpm, duration = 160.0, 60.0
    total_beats = duration * bpm / 60.0
    cands = []
    for i in range(int(total_beats)):
        fracs = (0.0,) if int(i // 4) % 4 == 3 else (0.0, 0.5)
        for frac in fracs:
            cands.append(Candidate(beat=i + frac, strength=0.85, pitch=65.0,
                                   centroid=0.5, section_mult=1.0))
    filled = fill_grid_candidates(cands, bpm, duration, "HARD")
    assert any(c.synthetic for c in filled)      # 确有可补空格，测试才有意义
    events = select_notes(cands, bpm, duration, "HARD")
    st = chart_stats(events, duration)
    print(f"HARD NPS={st['nps']:.2f} 合成={st['synthetic_events']}")
    assert st["synthetic_events"] == 0
    assert abs(st["nps"] - target_nps(DIFFICULTIES["HARD"], bpm, duration)) < 0.5
    # 丰盛候选集（16 分全格）EXPERT 亦零合成
    events = select_notes(make_candidates(), BPM, DURATION, "EXPERT")
    assert chart_stats(events, DURATION)["synthetic_events"] == 0


def test_peak_cap_enforced_in_selection():
    """峰值前移：聚集候选下选后 2 秒窗峰值不超默认上限（事后
    enforce_peak_cap 应无事可做）；显式 peak_cap_nps 生效，inf 关闭。"""
    bpm, duration = 160.0, 60.0
    total_beats = duration * bpm / 60.0
    # 前半 16 分全格强候选、后半只有正拍：无约束时前半峰值爆表
    cands = []
    for i in range(int(total_beats * 4)):
        beat = i * 0.25
        if beat >= total_beats / 2 and beat % 1.0 != 0.0:
            continue
        cands.append(Candidate(beat=beat, strength=0.95, pitch=65.0,
                               centroid=0.5, section_mult=1.0))
    for name in DIFFICULTIES:
        p = DIFFICULTIES[name]
        events = select_notes(cands, bpm, duration, name)
        cap = default_peak_cap_nps(p, bpm, duration)
        peak = _peak_nps(events, bpm)
        print(f"{name:8s} 峰值={peak:.2f} 上限={cap:.2f} 事件={len(events)}")
        assert events and peak <= cap + 1e-9, (name, peak, cap)
    capped = select_notes(cands, bpm, duration, "EXPERT", peak_cap_nps=3.0)
    assert _peak_nps(capped, bpm) <= 3.0 + 1e-9
    uncapped = select_notes(cands, bpm, duration, "EXPERT",
                            peak_cap_nps=float("inf"))
    assert _peak_nps(uncapped, bpm) > 3.0
    assert len(uncapped) > len(capped)


if __name__ == "__main__":
    for fn in [test_all_difficulties_nps_and_ratios, test_constraints,
               test_section_density_shape, test_slow_song_nps_scales_down,
               test_detect_sustains, test_long_tail_snapped_and_gap,
               test_long_ratio_cap_strict, test_polarized_section_shape,
               test_low_difficulty_section_shape_not_inverted,
               test_empty_and_sparse]:
        fn()
        print(f"PASS {fn.__name__}")
    print("全部通过")


def test_double_span_plan_quota_and_big_on_strong_beats():
    """阶段5 双押跨度计划：配比贴参数表，大跨优先小节头，
    双押总量口径不变，第二颗音高已编码轨道意图。"""
    cands = make_candidates()
    for name in ("NORMAL", "HARD", "EXPERT", "SPECIAL"):
        p = DIFFICULTIES[name]
        events = select_notes(cands, BPM, DURATION, name)
        doubles = [ev for ev in events if ev.n_notes > 1]
        assert doubles and all(ev.double_span is not None for ev in doubles)
        assert all(len(ev.pitches) == 2 for ev in doubles)
        n = len(doubles)
        for frac, mix in zip(
                (sum(1 for ev in doubles if ev.double_span <= 2) / n,
                 sum(1 for ev in doubles if ev.double_span == 3) / n,
                 sum(1 for ev in doubles if ev.double_span >= 4) / n),
                p.double_span_mix):
            assert abs(frac - mix) <= 1.5 / n, (name, frac, mix)
        st = chart_stats(events, DURATION)
        assert abs(st["double_ratio"] - p.double_ratio) <= 0.03
    # 大跨落强拍：EXPERT 大跨中小节头占比高于近跨
    events = select_notes(cands, BPM, DURATION, "EXPERT")
    big = [ev for ev in events if (ev.double_span or 0) >= 4]
    near = [ev for ev in events if ev.double_span is not None
            and ev.double_span <= 2]
    bar_frac = lambda evs: sum(1 for ev in evs
                               if abs(ev.beat % 4) < 1e-6) / max(1, len(evs))
    assert bar_frac(big) > bar_frac(near), (bar_frac(big), bar_frac(near))


def test_green_trajectory_plan_quota():
    """阶段5 绿条计划：slide 占长按贴参数，SP 有 hidden_arc、
    EX 无，计划不改长按总量。"""
    cands = make_candidates()
    for name in ("HARD", "EXPERT", "SPECIAL"):
        p = DIFFICULTIES[name]
        events = select_notes(cands, BPM, DURATION, name)
        longs = [ev for ev in events if ev.kinds[0] == "long"]
        assert longs
        plans = [ev.trajectories[0] for ev in longs]
        assert all(plan and plan["shape"] in
                   ("straight", "relay", "slide", "step", "fold",
                    "zigzag", "hidden_arc")
                   for plan in plans)
        slide_frac = sum(1 for plan in plans
                         if plan["shape"] not in ("straight", "relay")) / len(plans)
        assert abs(slide_frac - p.green_slide_frac) <= 1.5 / len(plans), \
            (name, slide_frac)
        hidden = sum(1 for plan in plans if plan["shape"] == "hidden_arc")
        if name == "SPECIAL":
            assert hidden > 0
            assert all(plan["excursion"] <= 3 for plan in plans)
        else:
            assert hidden == 0, name
        # 跨轨计划范围 >=2 为常态（HARD 以上）
        cross = [plan for plan in plans
                 if plan["shape"] not in ("straight", "relay")]
        # 幅度>=2 占比按官方绿条幅度分布收（阶段 6E excursion1 上调）
        assert sum(1 for plan in cross if plan["excursion"] >= 2) \
            >= 0.5 * len(cross), name


def test_stage5_params_calibrated_official_130():
    """阶段5 整合校准：double_span_mix/green_slide_frac 按官方
    130 张中位数（EASY/NORMAL/HARD 不再外推，低档无 Slide）。"""
    expected = {
        # 难度: (双押>=4 占比, 平均跨度约, green_slide_frac)
        "EASY": (0.475, 3.17, 0.0),
        "NORMAL": (0.774, 4.13, 0.0),
        "HARD": (0.735, 4.06, 0.350),
        "EXPERT": (0.644, 3.93, 0.476),
        "SPECIAL": (0.558, 3.69, 0.686),
    }
    for name, (ge4, mean_span, slide_frac) in expected.items():
        p = DIFFICULTIES[name]
        assert abs(sum(p.double_span_mix) - 1.0) < 1e-9, name
        assert abs(sum(p.double_big_mix) - 1.0) < 1e-9, name
        assert p.double_span_mix[2] == ge4, name
        big_mean = sum(s * w for s, w in zip((4, 5, 6), p.double_big_mix))
        plan_mean = (2 * p.double_span_mix[0] + 3 * p.double_span_mix[1]
                     + big_mean * p.double_span_mix[2])
        assert abs(plan_mean - mean_span) <= 0.05, (name, plan_mean)
        assert p.green_slide_frac == slide_frac, name
    # EASY 大跨全为跨度 4（1-5 轨，官方无跨度 5/6）
    assert DIFFICULTIES["EASY"].double_big_mix == (1.0, 0.0, 0.0)



def test_stage5_double_flick_ratios_calibrated_official_130():
    """反哺轮 O 校准：double_ratio（head 口径）= 官方双押/head
    18.3/23.9/27.0/35.0/38.5% + 达标余量（旧换算方向反了）；
    粉键/方向键按官方按下口径 HARD 3.2%、EX 4.9%、SP 1.6%+7.5%。"""
    from chartforge.lane_assign import DIFFICULTIES as LANE_DIFF
    # 阶段 6E 按压口径：官方双押按下组占比中位
    # E12.1/N15.7/H14.2/EX24.6/SP25.3% + 约 1pp 余量
    want_double = {"EASY": 0.13, "NORMAL": 0.17, "HARD": 0.16,
                   "EXPERT": 0.25, "SPECIAL": 0.27}
    for name, want in want_double.items():
        assert DIFFICULTIES[name].double_ratio == want, name
        assert LANE_DIFF[name].allow_double, name
        assert LANE_DIFF[name].allow_offbeat_double, name
    assert DIFFICULTIES["HARD"].flick_ratio == 0.032
    assert DIFFICULTIES["EXPERT"].flick_ratio == 0.05
    assert DIFFICULTIES["SPECIAL"].flick_ratio == 0.016
    assert DIFFICULTIES["SPECIAL"].slide_ratio == 0.075


def test_stage6e_double_pressdown_onbeat_and_gap():
    """阶段6E 双押按压口径：EX 双押事件占比约 25%（非判定点
    40%），落点正拍占多数、相邻双押间隔 >=1 拍，省下的物量
    换成更多单音事件（事件数高于旧双押配额折算）。"""
    cands = make_candidates()
    events = select_notes(cands, BPM, DURATION, "EXPERT")
    doubles = [ev for ev in events if ev.n_notes > 1]
    assert doubles
    assert abs(len(doubles) / len(events) - 0.25) <= 0.03
    onbeat = sum(1 for ev in doubles
                 if abs(ev.beat - round(ev.beat)) < 1e-6)
    assert onbeat / len(doubles) >= 0.65, onbeat / len(doubles)
    gaps = np.diff(sorted(ev.beat for ev in doubles))
    assert (gaps >= 1.0 - 1e-9).all(), gaps.min()
    # SP 双押按压占比仍高于 EX（身份），方向键配额不稀释
    sp = select_notes(cands, BPM, DURATION, "SPECIAL")
    st_sp = chart_stats(sp, DURATION)
    assert st_sp["double_ratio"] > len(doubles) / len(events)
    assert abs(st_sp["slide_ratio"] - 0.075) <= 0.02


def test_stage6e_synthetic_support_quality():
    """合成补点质量：同相位重复+邻居支撑的空格强度高于无支撑
    格；无支撑 16 分格不生成。"""
    bpm, duration = 160.0, 60.0
    total_beats = duration * bpm / 60.0
    cands = []
    for i in range(int(total_beats)):
        # 每小节第 2 拍的 8 分位在真实候选里反复出现（相位重复），
        # 其余反拍只有正拍邻居支撑
        cands.append(Candidate(beat=float(i), strength=0.9, pitch=65.0,
                               centroid=0.5, section_mult=1.1))
        if i % 4 == 2:
            cands.append(Candidate(beat=i + 0.5, strength=0.8,
                                   pitch=70.0, centroid=0.5,
                                   section_mult=1.1))
    filled = fill_grid_candidates(cands, bpm, duration, "EXPERT")
    synth = [c for c in filled if c.synthetic]
    assert synth
    repeated = [c for c in synth if abs(c.beat % 4 - 2.5) < 1e-9]
    plain = [c for c in synth if abs(c.beat % 1 - 0.5) < 1e-9
             and abs(c.beat % 4 - 2.5) > 1e-9]
    if repeated and plain:
        assert np.mean([c.strength for c in repeated]) > \
            np.mean([c.strength for c in plain])
    # 16 分合成只出现在有支撑处：强度下限高于无支撑理论值
    synth16 = [c for c in synth if abs(c.beat % 1 - 0.5) > 1e-9]
    assert all(c.strength > 0.14 for c in synth16)


def test_stage6e_short_green_cap_and_shapes():
    """短绿配额封顶 + 形态变体进入计划（step/relay）。"""
    cands = make_candidates()
    for name in ("HARD", "EXPERT", "SPECIAL"):
        events = select_notes(cands, BPM, DURATION, name)
        longs = [ev for ev in events if ev.kinds[0] == "long"]
        assert longs
        short = sum(1 for ev in longs
                    if ev.ends[0][0] - ev.beat <= 0.5 + 1e-9)
        cap = {"HARD": 0.04, "EXPERT": 0.16, "SPECIAL": 0.36}[name]
        # 计划层短绿受封顶（ensure_long_floor 不在本层，容差 1 条）
        assert short <= cap * len(longs) + 1, (name, short, len(longs))
    events = select_notes(cands, BPM, DURATION, "EXPERT")
    shapes = {ev.trajectories[0]["shape"] for ev in events
              if ev.kinds[0] == "long" and ev.trajectories[0]}
    assert shapes & {"step", "relay", "zigzag"}, shapes
