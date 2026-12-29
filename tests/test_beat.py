"""beat.py 合成测试（源自用户的 beat_grid_prototype 测试，可直接运行，也兼容 pytest）。

场景：120/180 BPM click 加抖动和弱拍噪声、offset 非零、
副歌密度变化（主歌 8 分、副歌 16 分）。
"""

import numpy as np
import pytest

from chartforge.beat import (
    BeatGrid,
    build_beat_grid,
    beats_to_times,
    estimate_bar_phase,
    estimate_offset,
    on_beat_ratio,
    quantize_onsets,
    quantize_onsets_tempo_map,
    times_to_beats,
)

RNG = np.random.default_rng(20261227)


def make_song(bpm, offset, n_beats=64, jitter_ms=8.0, noise_ratio=0.3,
              chorus_from=None):
    """合成 onset：整拍强、8 分中、副歌段加 16 分弱，再撒弱拍噪声。

    返回 (times, strengths, true_beats)，true_beats 与 times 对应
    （噪声的 true_beats 为 nan）。
    """
    beat = 60.0 / bpm
    times, strengths, true_beats = [], [], []
    for b in range(n_beats):
        # 整拍强 onset
        times.append(offset + b * beat)
        strengths.append(1.0)
        true_beats.append(float(b))
        # 8 分位
        times.append(offset + (b + 0.5) * beat)
        strengths.append(0.55)
        true_beats.append(b + 0.5)
        # 副歌段 16 分位
        if chorus_from is not None and b >= chorus_from:
            for frac in (0.25, 0.75):
                times.append(offset + (b + frac) * beat)
                strengths.append(0.35)
                true_beats.append(b + frac)
    times = np.array(times)
    strengths = np.array(strengths)
    true_beats = np.array(true_beats)
    # 抖动
    times = times + RNG.normal(0, jitter_ms / 1000.0, times.size)
    # 弱拍噪声：随机位置、弱强度
    n_noise = int(times.size * noise_ratio)
    noise_times = RNG.uniform(offset, offset + n_beats * beat, n_noise)
    noise_strengths = RNG.uniform(0.05, 0.25, n_noise)
    times = np.concatenate([times, noise_times])
    strengths = np.concatenate([strengths, noise_strengths])
    true_beats = np.concatenate([true_beats, np.full(n_noise, np.nan)])
    order = np.argsort(times)
    return times[order], strengths[order], true_beats[order]


def phase_error_ms(est, true, bpm):
    beat = 60.0 / bpm
    d = abs((est - true) % beat)
    return min(d, beat - d) * 1000.0


def test_offset_120bpm():
    bpm, offset = 120.0, 0.137
    times, strengths, _ = make_song(bpm, offset)
    est, _ = estimate_offset(times, strengths, bpm)
    err = phase_error_ms(est, offset, bpm)
    print(f"120BPM offset 真值 {offset*1000:.0f}ms 估计 {est*1000:.1f}ms 误差 {err:.2f}ms")
    assert err < 10.0


def test_offset_180bpm():
    bpm, offset = 180.0, 0.251
    times, strengths, _ = make_song(bpm, offset, jitter_ms=6.0)
    est, _ = estimate_offset(times, strengths, bpm)
    err = phase_error_ms(est, offset, bpm)
    print(f"180BPM offset 真值 {offset*1000:.0f}ms 估计 {est*1000:.1f}ms 误差 {err:.2f}ms")
    assert err < 10.0


def test_offset_zero_and_near_beat_edge():
    # offset 接近一拍末尾，环形处理不能翻车
    bpm = 150.0
    beat = 60.0 / bpm
    for offset in (0.0, beat - 0.012):
        times, strengths, _ = make_song(bpm, offset)
        est, _ = estimate_offset(times, strengths, bpm)
        err = phase_error_ms(est, offset, bpm)
        print(f"150BPM offset {offset*1000:.0f}ms 误差 {err:.2f}ms")
        assert err < 10.0


def test_quantize_accuracy():
    bpm, offset = 180.0, 0.251
    times, strengths, true_beats = make_song(
        bpm, offset, jitter_ms=6.0, chorus_from=32)
    est, _ = estimate_offset(times, strengths, bpm)
    result = quantize_onsets(times, bpm, est)
    real = ~np.isnan(true_beats)
    beat_match = np.abs(result["beats"][real] - true_beats[real]) < 1e-6
    acc = beat_match.mean()
    med_err = np.median(np.abs(result["errors_ms"][real]))
    print(f"量化拍数命中率 {acc:.3f}，吸附误差中位 {med_err:.2f}ms")
    assert acc > 0.95
    # 格类型分布抽查
    types = np.array(result["grid_types"])[real]
    print("格类型分布:", {t: int((types == t).sum())
                          for t in ("quarter", "eighth", "sixteenth",
                                    "triplet", "off")})
    assert (types == "off").mean() < 0.05


def test_triplet_quantize():
    bpm, offset = 120.0, 0.1
    beat = 60.0 / bpm
    # 三连音符：每拍 3 个
    true_beats = np.array([b + k / 3 for b in range(16) for k in range(3)])
    times = offset + true_beats * beat + RNG.normal(0, 0.005, true_beats.size)
    result = quantize_onsets(times, bpm, offset)
    acc = (np.abs(result["beats"] - true_beats) < 1e-6).mean()
    print(f"三连量化命中率 {acc:.3f}")
    assert acc > 0.9


def test_on_beat_ratio():
    bpm, offset = 120.0, 0.137
    times, strengths, _ = make_song(bpm, offset)
    est, _ = estimate_offset(times, strengths, bpm)
    stats = on_beat_ratio(times, strengths, bpm, est)
    # 对照：offset 故意偏半拍，比例应明显掉下来
    bad = on_beat_ratio(times, strengths, bpm, est + 0.25)
    print(f"强 onset 落拍 {stats['strong_on_beat']:.3f}，"
          f"落格 {stats['strong_on_grid']:.3f}，"
          f"偏半拍对照 {bad['strong_on_beat']:.3f}")
    assert stats["strong_on_beat"] > 0.8
    assert stats["strong_on_grid"] >= stats["strong_on_beat"]
    assert bad["strong_on_beat"] < 0.3


def test_chorus_density_change():
    # 主歌稀、副歌密，offset 估计不应被副歌 16 分带偏
    bpm, offset = 189.0, 0.083
    times, strengths, _ = make_song(
        bpm, offset, n_beats=96, jitter_ms=7.0, chorus_from=48)
    est, _ = estimate_offset(times, strengths, bpm)
    err = phase_error_ms(est, offset, bpm)
    stats = on_beat_ratio(times, strengths, bpm, est)
    print(f"189BPM 副歌加密 offset 误差 {err:.2f}ms，"
          f"强 onset 落拍 {stats['strong_on_beat']:.3f}")
    assert err < 10.0
    assert stats["strong_on_beat"] > 0.8


def test_edge_cases():
    est, score = estimate_offset([], [], 120.0)
    assert est == 0.0 and score == 0.0
    result = quantize_onsets([], 120.0, 0.1)
    assert result["beats"].size == 0
    stats = on_beat_ratio([], [], 120.0, 0.1)
    assert stats["n_total"] == 0
    # 强度全零不崩
    times, _, _ = make_song(120.0, 0.2)
    est, _ = estimate_offset(times, np.zeros_like(times), 120.0)
    assert 0.0 <= est < 0.5


def test_extreme_bpm_and_half_beat_offset():
    for bpm in (60.0, 240.0):
        beat = 60.0 / bpm
        for offset in (0.137, beat / 2):  # 含 offset 恰在半拍
            times, strengths, _ = make_song(bpm, offset, jitter_ms=5.0)
            est, _ = estimate_offset(times, strengths, bpm)
            err = phase_error_ms(est, offset, bpm)
            print(f"{bpm:.0f}BPM offset {offset*1000:.0f}ms 误差 {err:.2f}ms")
            assert err < 10.0


def test_equal_strength_ambiguity_diagnostic():
    # 整拍与 8 分强度相等：半拍歧义，rival_ratio 应接近 1 报警
    bpm, offset = 120.0, 0.137
    beat = 60.0 / bpm
    times, strengths = [], []
    for b in range(64):
        times += [offset + b * beat, offset + (b + 0.5) * beat]
        strengths += [1.0, 1.0]
    times = np.array(times) + RNG.normal(0, 0.006, len(times))
    _, _, diag = estimate_offset(times, np.array(strengths), bpm,
                                 return_diagnostics=True)
    print(f"等强度 rival_ratio {diag['rival_ratio']:.3f}")
    assert diag["rival_ratio"] > 0.95
    # 有强弱区分时 ratio 明显低于 1
    times2, strengths2, _ = make_song(bpm, offset)
    _, _, diag2 = estimate_offset(times2, strengths2, bpm,
                                  return_diagnostics=True)
    print(f"强弱分明 rival_ratio {diag2['rival_ratio']:.3f}")
    assert diag2["rival_ratio"] < 0.92


def test_tempo_map_variable_bpm():
    # 120 BPM 32 拍 -> 180 BPM，拍数跨段连续
    tempo_map = [(0, 120.0), (32, 180.0)]
    offset = 0.1
    true_beats = np.array([b + f for b in range(64)
                           for f in (0.0, 0.5)])
    times = beats_to_times(true_beats, tempo_map, offset)
    times = times + RNG.normal(0, 0.005, times.size)
    result = quantize_onsets_tempo_map(times, tempo_map, offset)
    acc = (np.abs(result["beats"] - true_beats) < 1e-6).mean()
    print(f"变速量化命中率 {acc:.3f}，末拍 {result['beats'][-1]:.1f}")
    assert acc > 0.95
    # 拍-时往返一致，含弱起负拍
    probe = np.array([-1.5, -0.5, 0.0, 31.5, 32.0, 40.25])
    back = times_to_beats(beats_to_times(probe, tempo_map, offset),
                          tempo_map, offset)
    assert np.allclose(back, probe)


def test_three_four_and_pickup():
    # 3/4 拍：每 3 拍一个重音，小节起点在拍数 mod 3 == 1
    bpm, offset = 150.0, 0.2
    beat = 60.0 / bpm
    times, strengths = [], []
    # 弱起：offset 前半拍一个弱音（拍数 -0.5）
    times.append(offset - 0.5 * beat)
    strengths.append(0.4)
    for b in range(60):
        times.append(offset + b * beat)
        strengths.append(1.0 if b % 3 == 1 else 0.5)
        times.append(offset + (b + 0.5) * beat)
        strengths.append(0.3)
    times = np.array(times) + RNG.normal(0, 0.005, len(times))
    strengths = np.array(strengths)
    est, _ = estimate_offset(times, strengths, bpm)
    assert phase_error_ms(est, offset, bpm) < 10.0
    bar_mod, scores = estimate_bar_phase(times, strengths, bpm, est,
                                         beats_per_bar=3)
    print(f"3/4 小节起点 mod {bar_mod}，scores {np.round(scores, 2)}")
    assert bar_mod == 1
    # 弱起音量化为负拍数
    result = quantize_onsets(times[:1], bpm, offset)
    assert result["beats"][0] == -0.5


def test_grid_wrapper():
    bpm, offset = 120.0, 0.137
    times, strengths, _ = make_song(bpm, offset)
    grid = build_beat_grid(times, strengths, bpm)
    assert isinstance(grid, BeatGrid)
    assert phase_error_ms(grid.offset, offset, bpm) < 10.0
    assert grid.beat_sec == pytest.approx(0.5)
    assert grid.rival_ratio < 0.92
    assert 0 <= grid.bar_start_mod < 4 and len(grid.bar_scores) == 4
    # 时间 ↔ 拍数互逆
    beats = grid.beat_of_time([0.0, 0.3, 7.7])
    np.testing.assert_allclose(grid.time_of_beat(beats), [0.0, 0.3, 7.7])
    # 封装量化与直接调用一致
    direct = quantize_onsets(times, bpm, grid.offset)
    wrapped = grid.quantize(times)
    np.testing.assert_allclose(wrapped["beats"], direct["beats"])


def test_bad_inputs():
    # NaN 丢弃不污染结果，长度不一致报错
    times, strengths, _ = make_song(120.0, 0.137)
    t2 = np.concatenate([times, [np.nan, np.inf]])
    s2 = np.concatenate([strengths, [1.0, np.nan]])
    est, score = estimate_offset(t2, s2, 120.0)
    assert np.isfinite(score)
    assert phase_error_ms(est, 0.137, 120.0) < 10.0
    for fn in (lambda: estimate_offset([0.1, 0.6], [1.0], 120.0),
               lambda: on_beat_ratio([0.1, 0.6], [1.0], 120.0, 0.1)):
        try:
            fn()
            raise AssertionError("长度不一致应报错")
        except ValueError:
            pass
    result = quantize_onsets([np.nan], 120.0, 0.1)
    assert result["grid_types"] == ["off"]


if __name__ == "__main__":
    for fn in (test_offset_120bpm, test_offset_180bpm,
               test_offset_zero_and_near_beat_edge, test_quantize_accuracy,
               test_triplet_quantize, test_on_beat_ratio,
               test_chorus_density_change, test_edge_cases,
               test_extreme_bpm_and_half_beat_offset,
               test_equal_strength_ambiguity_diagnostic,
               test_tempo_map_variable_bpm,
               test_three_four_and_pickup,
               test_bad_inputs):
        fn()
        print(f"PASS {fn.__name__}")
    print("全部通过")
