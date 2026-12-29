"""fusion.py 测试：原型场景移植（合成信号）+ 新增助手的真值校验 + 流程入口 fuse_grid。"""

import numpy as np
import pytest

from chartforge.beat import BeatGrid
from chartforge.chart import ChartConfig, analyze
from chartforge.fusion import (
    beat_alternation_contrast,
    chroma_from_magnitude,
    chroma_from_signal,
    curve_peaks,
    decide_downbeat,
    decide_octave,
    extract_octave_evidence,
    extract_phase_evidence,
    fuse,
    fuse_grid,
    hcdf_from_chroma,
    octave_ambiguity,
    octave_ambiguity_prompt,
    octave_candidates,
    section_bar_alignment,
)
from chartforge.stft import frame_count, freqs, magnitude_spectrogram
from tests.synth import click_train, sine

RNG = np.random.default_rng(20261227)


def make_groove(bpm=140.0, offset=0.37, n_bars=16, downbeat_shift=0):
    """合成律动：kick 在 1/3 拍、snare 在 2/4 拍、HCDF 峰在小节线。downbeat_shift = 相位真值 k。"""
    beat = 60.0 / bpm
    kick_t, snare_t, hcdf_t, onset_t, onset_s = [], [], [], [], []
    for bar in range(n_bars):
        base = offset + (bar * 4 + downbeat_shift) * beat
        for b in (0, 2):
            kick_t.append(base + b * beat)
        for b in (1, 3):
            snare_t.append(base + b * beat)
        hcdf_t.append(base)
        for b in range(4):
            onset_t.append(base + b * beat)
            onset_s.append(1.0 if b == 0 else 0.6)
    jit = lambda t: np.array(t) + RNG.normal(0, 0.005, len(t))  # noqa: E731
    return {
        "kick_t": jit(kick_t), "kick_s": np.ones(len(kick_t)),
        "snare_t": jit(snare_t), "snare_s": np.ones(len(snare_t)),
        "hcdf_t": jit(hcdf_t), "hcdf_v": np.ones(len(hcdf_t)),
        "onset_t": jit(onset_t), "onset_s": np.array(onset_s),
        "sections": np.array([offset + downbeat_shift * beat, offset + (downbeat_shift + 32) * beat]),
    }


# ---------------------------------------------------------------- 原型场景移植


def test_downbeat_standard_groove():
    g = make_groove()
    ev = extract_phase_evidence(
        140.0, 0.37, onset_times=g["onset_t"], onset_strengths=g["onset_s"],
        low_times=g["kick_t"], low_strengths=g["kick_s"],
        snare_times=g["snare_t"], snare_strengths=g["snare_s"],
        hcdf_times=g["hcdf_t"], hcdf_values=g["hcdf_v"],
        section_boundaries=g["sections"])
    r = decide_downbeat(ev)
    assert r["phase"] == 0 and r["confidence"] > 0.3 and not r["ambiguous"], r


def test_downbeat_shifted_phase():
    g = make_groove(downbeat_shift=2)
    ev = extract_phase_evidence(
        140.0, 0.37, onset_times=g["onset_t"], onset_strengths=g["onset_s"],
        low_times=g["kick_t"], low_strengths=g["kick_s"],
        snare_times=g["snare_t"], snare_strengths=g["snare_s"],
        hcdf_times=g["hcdf_t"], hcdf_values=g["hcdf_v"])
    assert decide_downbeat(ev)["phase"] == 2


def test_hcdf_alone_finds_phase_without_drums():
    g = make_groove(downbeat_shift=1)
    ev = extract_phase_evidence(140.0, 0.37, hcdf_times=g["hcdf_t"], hcdf_values=g["hcdf_v"])
    assert decide_downbeat(ev)["phase"] == 1


def test_family_dedup_no_double_count():
    ev1 = [{"family": "low", "scores": [10.0, 1.0, 5.0, 1.0]}]
    ev2 = ev1 + [{"family": "low", "scores": [20.0, 2.0, 10.0, 2.0]}]
    r1, r2 = decide_downbeat(ev1), decide_downbeat(ev2)
    assert np.allclose(r1["scores"], r2["scores"]) and r2["per_family"]["low"]["n_evidence"] == 2


def test_snapped_section_excluded():
    ev = [{"family": "hcdf", "scores": [0.0, 0.0, 5.0, 0.0]},
          {"family": "section", "scores": [9.0, 0.0, 0.0, 0.0], "snapped": True}]
    r = decide_downbeat(ev)
    assert r["phase"] == 2 and len(r["excluded"]) == 1 and r["excluded"][0]["family"] == "section"


def test_flat_evidence_ambiguous():
    r = decide_downbeat([{"family": "accent", "scores": [1.0, 1.0, 1.0, 1.0]}])
    assert r["confidence"] == 0.0 and r["ambiguous"]


def test_octave_picks_true_bpm():
    candidates = [70.0, 140.0, 280.0]
    ev = extract_octave_evidence(candidates, offset=0.37,
                                 section_boundaries=np.array([0.37, 0.37 + 32 * 60 / 140]))
    assert decide_octave(candidates, ev)["bpm"] == 140.0


def test_octave_slow_song_not_doubled():
    candidates = [44.0, 88.0, 176.0]
    ev = extract_octave_evidence(candidates, offset=0.0, section_boundaries=np.array([0.0, 32 * 60 / 88]))
    assert decide_octave(candidates, ev)["bpm"] == 88.0


def test_octave_fast_song_not_halved():
    candidates = [95.0, 190.0, 380.0]
    ev = extract_octave_evidence(
        candidates, offset=0.0, section_boundaries=np.array([0.0, 32 * 60 / 190]),
        beat_strengths=np.array([0.15, 1.0, 0.0]), hat_rate_hz=190 / 60 * 2)
    assert decide_octave(candidates, ev)["bpm"] == 190.0


def test_snare_and_on_beat_ratio_excluded_from_octave():
    candidates = [70.0, 140.0]
    base = extract_octave_evidence(candidates)
    poisoned = base + [{"family": "snare", "scores": [100.0, 0.0]},
                       {"family": "on_beat_ratio", "scores": [1.0, 0.0]}]
    r_base, r_pois = decide_octave(candidates, base), decide_octave(candidates, poisoned)
    assert np.allclose(r_base["scores"], r_pois["scores"])
    assert {e["family"] for e in r_pois["excluded"]} == {"snare", "on_beat_ratio"}


def test_half_time_snare_still_sets_phase():
    beat = 60 / 140
    snare_t = np.array([0.37 + (bar * 4 + 2) * beat for bar in range(16)])
    hcdf_t = np.array([0.37 + bar * 4 * beat for bar in range(16)])
    phase_ev = extract_phase_evidence(140.0, 0.37, snare_times=snare_t, snare_strengths=np.ones(16),
                                      hcdf_times=hcdf_t, hcdf_values=np.ones(16))
    octave_ev = extract_octave_evidence([70.0, 140.0], offset=0.37,
                                        section_boundaries=np.array([0.37, 0.37 + 32 * beat]))
    r = fuse([70.0, 140.0], octave_ev, phase_ev)
    assert r["downbeat"]["phase"] == 0 and r["octave"]["bpm"] == 140.0
    assert "confidence" in r["octave"] and "confidence" in r["downbeat"]


def test_hcdf_from_chroma_peaks_at_chord_change():
    chroma = np.zeros((12, 80))
    chroma[[0, 4, 7], :40] = 1.0   # C E G
    chroma[[7, 11, 2], 40:] = 1.0  # G B D
    chroma += RNG.normal(0, 0.02, chroma.shape)
    curve = hcdf_from_chroma(chroma, smooth_sigma_frames=1.0)
    peak = int(np.argmax(curve))
    assert abs(peak - 40) <= 3 and curve[peak] > 5 * np.median(curve)


def test_hcdf_flat_chroma_no_peaks():
    chroma = np.tile(np.eye(12)[0][:, None], (1, 50)).astype(float)
    chroma[[4, 7], :] = 1.0
    assert hcdf_from_chroma(chroma).max() < 1e-6


def test_evidence_length_mismatch_raises():
    with pytest.raises(ValueError):
        decide_downbeat([{"family": "low", "scores": [1.0, 2.0]}])


def test_weak_evidence_not_inflated():
    r = decide_octave([119.0, 120.0, 121.0], extract_octave_evidence([119.0, 120.0, 121.0]))
    assert r["confidence"] < 0.05 and r["ambiguous"], r


def test_invalid_inputs_raise():
    for fn in (lambda: decide_downbeat([], beats_per_bar=0),
               lambda: decide_downbeat([{"family": "low", "scores": [float("nan"), 1, 2, 3]}]),
               lambda: decide_downbeat([{"family": "typo_family", "scores": [1, 2, 3, 4]}]),
               lambda: extract_phase_evidence(120.0, 0.0, beats_per_bar=3, snare_times=[0.0])):
        with pytest.raises(ValueError):
            fn()
    ev = extract_phase_evidence(120.0, 0.0, low_times=[0.0, 1.0])
    assert ev and ev[0]["family"] == "low"


# ---------------------------------------------------------------- 新增助手


def test_chroma_folds_to_pitch_classes():
    """C 大三和弦（C4 E4 G4）→ chroma 能量集中在音级 0/4/7：长窗（8192 点）≥ 90%；
    onset 用的短窗（1024 点，C4 处一个频点 1.4 个半音）主瓣跨音级，只能到 ~65%——这就是 chroma 要长窗的原因。"""
    sr = 22050
    y = sine(261.63, 0.5, sr, 0.3) + sine(329.63, 0.5, sr, 0.3) + sine(392.00, 0.5, sr, 0.3)
    chroma, fps = chroma_from_signal(y, sr)
    assert chroma.shape[1] == frame_count(len(y), 8192, 1024) and fps == pytest.approx(22050 / 1024)
    total = chroma.sum(axis=1)
    top3 = set(np.argsort(total)[-3:])
    assert top3 == {0, 4, 7}, total
    assert total[list(top3)].sum() / total.sum() > 0.9
    short = chroma_from_magnitude(magnitude_spectrogram(y, 1024, 256), freqs(1024, sr)).sum(axis=1)
    assert short[[0, 4, 7]].sum() / short.sum() < 0.8
    # 两种接口在同一窗长下一致
    same = chroma_from_magnitude(magnitude_spectrogram(y, 8192, 1024), freqs(8192, sr))
    np.testing.assert_allclose(same, chroma, rtol=1e-6, atol=1e-6)
    with pytest.raises(ValueError):
        chroma_from_magnitude(same, freqs(1024, sr))


def test_curve_peaks_finds_click_positions():
    y, times = click_train(120.0, 4.0, 22050, start=1.1)
    flux = np.zeros((len(y) // 256) + 1)
    flux[np.round(times * 22050 / 256).astype(int)] = 1.0
    t, s = curve_peaks(flux, 22050 / 256, 256, 22050)
    assert len(t) == len(times)
    assert np.max(np.abs(t - times)) < 0.005
    assert s.max() == pytest.approx(1.0)
    assert curve_peaks(np.zeros(5), 10.0, 256, 22050)[0].size == 0


def test_octave_candidates_from_tempo_list():
    cands = octave_candidates([(189.0, 2.4), (94.53, 2.3), (63.02, 1.8), (126.05, 1.7)])
    assert cands == [94.53, 189.0]            # 378 超出 250 不进候选；94.53 用 tempo 实测值
    assert octave_candidates([(88.06, 2.57), (176.12, 2.53)]) == [88.06, 176.12]
    assert octave_candidates([(200.0, 1.0), (100.0, 0.9)]) == [100.0, 200.0]
    assert octave_candidates([(200.0, 1.0), (100.0, 0.9)], max_bpm=150.0) == [100.0]
    with pytest.raises(ValueError):
        octave_candidates([])


def test_beat_alternation_contrast_separates_half_tempo():
    """强弱交替（周期 2 拍）的 click 轨：原速对比度高，半速把强弱并进一拍 → 对比度≈0；
    周期 4 拍的重音模式在半速下仍有 2 拍级的交替（弱一些），所以 alternation 只是证据之一。"""
    _, times = click_train(150.0, 20.0, 22050, start=0.3, accents=(1.0, 0.3))
    strengths = np.ones(len(times))
    strengths[1::2] = 0.3
    c150 = beat_alternation_contrast(times, strengths, 150.0, 0.3)
    c75 = beat_alternation_contrast(times, strengths, 75.0, 0.3)
    assert c150 > 0.4 and c75 < 0.02, (c150, c75)
    _, times4 = click_train(150.0, 20.0, 22050, start=0.3, accents=(1.0, 0.3, 0.6, 0.3))
    s4 = times4 * 0 + 0.3
    s4[0::4] = 1.0
    s4[2::4] = 0.6
    assert beat_alternation_contrast(times4, s4, 150.0, 0.3) > beat_alternation_contrast(times4, s4, 75.0, 0.3)
    assert beat_alternation_contrast(np.empty(0), np.empty(0), 150.0, 0.3) == 0.0


def test_section_bar_alignment_is_period_only():
    """段落格对齐分对小节格相位做搜索：只衡量"边界间距是不是小节周期的整数倍"，整体平移不降分；
    间距不规则才降分。倍频判定要的正是周期证据。"""
    beat = 60.0 / 150.0
    bounds = [0.3 + k * 16 * beat for k in range(1, 6)]
    s150, phi150 = section_bar_alignment(bounds, 150.0, 0.3)
    s75, phi75 = section_bar_alignment(bounds, 75.0, 0.3)
    assert s150 == pytest.approx(1.0) and abs(((0.3 + phi150) - bounds[0]) % (4 * beat)) < 0.01
    assert s75 == pytest.approx(1.0)                       # 16 拍在 75 BPM 下是 8 小节，同样落线
    assert section_bar_alignment([b + 0.3 for b in bounds], 150.0, 0.3)[0] == pytest.approx(1.0)
    irregular = [0.3 + 16 * beat, 0.3 + 32 * beat, 0.3 + 50 * beat, 0.3 + 64 * beat]
    assert section_bar_alignment(irregular, 150.0, 0.3)[0] < 0.8
    assert section_bar_alignment([], 150.0, 0.3) == (0.0, 0.0)


def test_fuse_grid_synthetic_accented_clicks():
    """流程入口：150 BPM 重音 click 轨 + 每 8 小节一条段落边界 → 倍频选 150（非 75 / 300），小节相位 0。"""
    y, times = click_train(150.0, 40.0, 22050, start=0.3, accents=(1.0, 0.3, 0.6, 0.3))
    times = times + RNG.normal(0, 0.003, len(times))
    strengths = np.ones(len(times))
    strengths[1::4] = strengths[3::4] = 0.3
    strengths[2::4] = 0.6
    beat = 60.0 / 150.0
    bounds = [0.3 + k * 32 * beat for k in range(1, 6)]
    r = fuse_grid(times, strengths, [75.0, 150.0, 300.0], section_boundaries=bounds,
                  low_times=times[0::4], low_strengths=np.ones(len(times[0::4])),
                  acf_scores=[(75.0, 1.9), (150.0, 2.0), (300.0, 1.2)])
    assert r["bpm"] == 150.0, r["octave_by_prior"]
    beat_err = (r["offset"] - 0.3 + beat / 2) % beat - beat / 2
    assert abs(beat_err) < 0.01, beat_err
    assert r["bar_start_mod"] == 0 and r["bar_confidence"] > 0.3
    assert r["octave_agree"] and r["downbeat"]["excluded"] == []
    assert set(r["octave"]["per_family"]) == {"prior", "bar_duration", "alternation", "section", "acf"}
    # JSON 可序列化（报告用）
    import json
    json.dumps(r)


def test_fuse_grid_phase_evidence_includes_unsnapped_sections():
    """流程入口传给相位判定的段落边界是未吸附的（snapped=False）：section 族进票、excluded 为空。"""
    r = fuse_grid([0.3, 0.7, 1.1], [1.0, 1.0, 1.0], [120.0], section_boundaries=[5.0])
    assert r["downbeat"]["excluded"] == [] and "section" in r["downbeat"]["per_family"]


def test_first_barline_property():
    g = BeatGrid(bpm=120.0, offset=0.1, bar_start_mod=3)
    assert g.first_barline == pytest.approx(0.1 + 3 * 0.5)   # t ≥ 0 的第一条小节线


# ---------------------------------------------------------------- 管道接入


def test_analyze_uses_fusion_for_grid():
    """analyze 走 fusion：重音 click 轨的 tempo 顶层读成半速 75（已知歧义），倍频判定纠正到 150，
    小节相位由重音定为 0，明细进 diagnostics。"""
    y, _ = click_train(150.0, 30.0, 22050, start=0.3, accents=(1.0, 0.3, 0.6, 0.3))
    a = analyze(y, 22050, ChartConfig(pitch_kw=None))
    assert abs(a.bpm - 150.0) < 1.5, (a.bpm, a.grid.fusion["octave_by_prior"])
    assert abs(a.diagnostics["bpm_tempo_top"] / a.bpm - 0.5) < 0.02   # tempo 顶层 = 半速
    assert a.grid.bar_start_mod == 0
    assert a.diagnostics["octave_agree"] and a.grid.fusion["octave"]["bpm"] == a.bpm
    assert a.low_times is not None and len(a.low_times) >= 20


# ---------------------------------------------------------------- 倍频歧义兜底

# 关卡 3 真实歌曲实测（慢, 快, chosen, fusion 置信, 慢层交替 alt_slow, 应报歧义）：
# 判错翻倍两首必须报，判对四首 + 长歌/现场不得误报，钢琴/原慢歌待人工应报。
_AMBIGUITY_SAMPLES = [
    ("エガク88→176判错", 88.06, 176.12, 176.12, 0.215, 0.169, True),
    ("Embrace76→152判错", 76.00, 152.00, 152.00, 0.285, 0.234, True),
    ("OUTSIDER148判对", 74.02, 148.05, 148.05, 0.292, 0.020, False),
    ("Requiem154判对", 76.99, 153.98, 153.98, 0.309, 0.147, False),
    ("キズナ189判对", 94.53, 189.00, 189.00, 0.161, 0.057, False),
    ("Masquerade190判对", 95.04, 189.94, 189.94, 0.138, 0.008, False),
    ("长歌159.94", 79.97, 159.94, 159.94, 0.380, 0.009, False),
    ("现场195.02", 97.51, 195.02, 195.02, 0.353, 0.002, False),
    ("钢琴选慢95.04待人工", 95.04, 189.65, 95.04, 0.296, 0.033, True),
    ("原慢歌选199.97嫌疑", 99.98, 199.97, 199.97, 0.141, 0.099, True),
]


@pytest.mark.parametrize("name,slow,fast,chosen,conf,alt_slow,expected",
                         _AMBIGUITY_SAMPLES, ids=[s[0] for s in _AMBIGUITY_SAMPLES])
def test_octave_ambiguity_calibration_samples(name, slow, fast, chosen, conf, alt_slow, expected):
    """样本校准：置信单独分不开对错（判对 190 的 0.138 < 判错 Embrace 的 0.285），
    靠慢层交替结构分；chosen 永不被改。"""
    amb = octave_ambiguity([slow, fast], chosen, conf, alternation=[alt_slow, 0.0])
    assert amb["ambiguous"] is expected, amb
    assert amb["candidates"] == [slow, fast] and amb["chosen"] == chosen
    assert amb["confidence"] == amb["margin"] == conf and amb["reason"]
    import json
    json.dumps(amb)


def test_octave_ambiguity_given_and_mainstream_never_flagged():
    # 给定 BPM = 单候选、置信 0，也不报（用户已二选一过）
    assert not octave_ambiguity([76.0], 76.0, 0.0)["ambiguous"]
    # 慢候选 ≥100 的主流速度对：置信再低、交替再强也不打扰
    assert not octave_ambiguity([120.0, 240.0], 240.0, 0.05,
                                 alternation=[0.4, 0.4])["ambiguous"]
    # 选慢且置信达标不报；无 alternation 时不凭置信单独报快歌（防 189/190 型误报）
    assert not octave_ambiguity([88.0, 176.0], 88.0, 0.5)["ambiguous"]
    assert not octave_ambiguity([95.0, 190.0], 190.0, 0.1)["ambiguous"]


def test_octave_ambiguity_prior_disagreement_flags():
    amb = octave_ambiguity([88.0, 176.0], 176.0, 0.4, alternation=[0.0, 0.0],
                           octave_agree=False)
    assert amb["ambiguous"] and "双先验" in amb["reason"]


def test_octave_ambiguity_prompt_is_two_choice_rerun():
    amb = octave_ambiguity([76.0, 152.0], 152.0, 0.285, alternation=[0.234, 0.237])
    prompt = octave_ambiguity_prompt(amb)
    assert "慢 76.0" in prompt and "快 152.0" in prompt
    assert "--given-bpm 76.0" in prompt and "bpm_source=given" in prompt
    assert octave_ambiguity_prompt(
        octave_ambiguity([74.0, 148.0], 148.0, 0.292, alternation=[0.02, 0.027])) is None


def test_octave_ambiguity_report_quality_fields():
    """报告质量字段：rule/severity/alternative/borderline，只报不改判定。

    红线样本：判错翻倍两首仍报（エガク medium、Embrace high），
    判对中速/快速六首零误报且不出提示；贴线只有 Requiem
    （alt 0.147 贴 0.15 强门槛）标 borderline，其余不标。
    """
    expected = {
        "エガク88→176判错": ("alt_strong", "medium", False),
        "Embrace76→152判错": ("alt_strong", "high", False),
        "钢琴选慢95.04待人工": ("chosen_slow_low_conf", "low", False),
        "原慢歌选199.97嫌疑": ("alt_weak", "medium", False),
        "Requiem154判对": ("no_trigger", "none", True),
    }
    for name, slow, fast, chosen, conf, alt_slow, exp in _AMBIGUITY_SAMPLES:
        amb = octave_ambiguity([slow, fast], chosen, conf,
                               alternation=[alt_slow, 0.0])
        assert amb["ambiguous"] is exp and amb["chosen"] == chosen
        assert amb["alternative_bpm"] == (fast if chosen == slow else slow)
        assert amb["chosen_is"] == ("slow" if chosen == slow else "fast")
        if name in expected:
            rule, severity, borderline = expected[name]
            assert (amb["rule"], amb["severity"], amb["borderline"]) == \
                (rule, severity, borderline), (name, amb)
        if not exp:
            # 中速/快速判对样本：零误报 = 不报歧义且无用户提示
            assert octave_ambiguity_prompt(amb) is None
            if name != "Requiem154判对":
                assert amb["borderline"] is False, (name, amb)
    # 主流速度区网格扫描：慢候选 ≥100 时任何置信/交替都不报、不贴线
    for slow in (100.0, 110.0, 120.0, 150.0):
        for conf in (0.0, 0.1, 0.3):
            amb = octave_ambiguity([slow, slow * 2], slow * 2, conf,
                                   alternation=[0.5, 0.5])
            assert not amb["ambiguous"] and not amb["borderline"]
            assert amb["rule"] == "mainstream"
    # score_margin 是倍频对内分差，第三候选（300）不掺进来
    amb = octave_ambiguity([75.0, 150.0, 300.0], 150.0, 0.3,
                           scores=[1.0, 3.0, 2.9],
                           alternation=[0.01, 0.2, 0.2])
    assert amb["score_margin"] == 2.0 and amb["alternative_bpm"] == 75.0
    assert amb["alternation_fast"] == 0.2
    # NaN 证据明确报错，不静默当无结构
    for bad in ({"alternation": [float("nan"), 0.0]},
                {"scores": [1.0, float("inf")]}):
        try:
            octave_ambiguity([76.0, 152.0], 152.0, 0.2, **bad)
            raise AssertionError("NaN/Inf 证据应抛错")
        except ValueError:
            pass
    # 提示带证据强弱分诊
    prompt = octave_ambiguity_prompt(
        octave_ambiguity([76.0, 152.0], 152.0, 0.285,
                         alternation=[0.234, 0.237]))
    assert "证据强" in prompt


def test_fuse_grid_reports_octave_ambiguity_without_changing_bpm():
    """fuse_grid 结果带 octave_ambiguity 字段且 JSON 可序列化；判定本身不变。"""
    y, times = click_train(150.0, 40.0, 22050, start=0.3, accents=(1.0, 0.3, 0.6, 0.3))
    strengths = np.ones(len(times))
    strengths[1::4] = strengths[3::4] = 0.3
    strengths[2::4] = 0.6
    r = fuse_grid(times, strengths, [75.0, 150.0, 300.0],
                  acf_scores=[(75.0, 1.9), (150.0, 2.0), (300.0, 1.2)])
    amb = r["octave_ambiguity"]
    assert r["bpm"] == 150.0 and amb["chosen"] == 150.0
    assert amb["candidates"] == [75.0, 150.0] and isinstance(amb["ambiguous"], bool)
    import json
    json.dumps(r)
