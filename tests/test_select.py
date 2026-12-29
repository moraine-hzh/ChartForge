"""select.py 合成测试（源自用户的 note_select 原型测试）：可直接运行，也兼容 pytest。"""
import numpy as np

from chartforge.select import (DIFFICULTIES, Candidate, chart_stats,
                                   detect_sustains, select_notes, target_nps)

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
              f"粉键={st['flick_ratio']:.2%} 方向={st['directional_ratio']:.2%} "
              f"长按={st['long_ratio']:.2%} 尾粉={st['end_flicks']}")
        assert p.nps_lo <= st["nps"] <= p.nps_hi, (name, st)
        assert abs(st["double_ratio"] - p.double_ratio) <= 0.03, (name, st)
        assert abs(st["flick_ratio"] - p.flick_ratio) <= 0.025, (name, st)
        assert abs(st["directional_ratio"] - p.directional_ratio) <= 0.02, (name, st)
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
            if ev.n_notes > 1:      # 双押只在正拍
                assert abs(ev.beat - round(ev.beat)) < 1e-6, (name, ev.beat)
            if name in ("EASY", "NORMAL"):
                assert "flick" not in ev.kinds and "directional" not in ev.kinds
            if name != "SPECIAL":
                assert "directional" not in ev.kinds
            if name == "EASY":
                assert ev.n_notes == 1
                assert abs(ev.beat - round(ev.beat)) < 1e-6  # 4 分封顶
        # 粉键后间隔 >= 8 分、粉键不连放（<1 拍）
        flick_beats = [ev.beat for ev in events
                       if ev.kinds[0] in ("flick", "directional")]
        for i, ev in enumerate(events):
            if ev.kinds[0] in ("flick", "directional") and i + 1 < len(events):
                assert events[i + 1].beat - ev.beat >= 0.5 - 1e-9
        assert (np.diff(flick_beats) >= 1.0 - 1e-9).all() if len(flick_beats) > 1 else True
        # 长按互不重叠
        spans = [(ev.beat, ev.ends[0][0]) for ev in events
                 if ev.kinds[0] == "long"]
        for (a1, b1), (a2, b2) in zip(spans, spans[1:]):
            assert b1 <= a2 + 1e-9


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


def test_empty_and_sparse():
    assert select_notes([], BPM, DURATION, "EXPERT") == []
    few = [Candidate(beat=float(b), strength=0.9) for b in range(0, 64, 4)]
    events = select_notes(few, BPM, DURATION, "EXPERT")
    assert 0 < len(events) <= len(few)   # 候选不够就全选，不报错不编造


if __name__ == "__main__":
    for fn in [test_all_difficulties_nps_and_ratios, test_constraints,
               test_section_density_shape, test_slow_song_nps_scales_down,
               test_detect_sustains, test_empty_and_sparse]:
        fn()
        print(f"PASS {fn.__name__}")
    print("全部通过")
