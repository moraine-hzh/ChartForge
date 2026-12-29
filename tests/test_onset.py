"""onset.py 测试：谱通量性质 + 合成 click 序列的检出数量与时间精度（阶段 1 验收：< 20 ms）。"""

import numpy as np
import pytest

from chartforge.onset import detect_onsets, parabolic_interpolate, pick_peaks, spectral_flux
from tests.synth import click_train, sine

TOL = 0.020  # 阶段 1 验收阈值：onset 时间误差 < 20 ms


def test_spectral_flux_is_half_wave_rectified_sum_of_increases():
    # 3 帧 × 2 bin：bin0 先升后降，bin1 一直降。只有"上升"计入通量。
    mag = np.array([[1.0, 5.0], [3.0, 4.0], [2.0, 3.0]])
    flux = spectral_flux(mag)
    np.testing.assert_allclose(flux, [0.0, 2.0, 0.0])
    # lag=2：第 2 帧与第 0 帧比
    np.testing.assert_allclose(spectral_flux(mag, lag=2), [0.0, 0.0, 1.0])
    # 幅度整体缩放 k 倍，线性通量也缩放 k 倍
    np.testing.assert_allclose(spectral_flux(10.0 * mag), 10.0 * flux)
    # 对数压缩后不再线性
    assert not np.allclose(spectral_flux(10.0 * mag, gamma=1.0), 10.0 * spectral_flux(mag, gamma=1.0))


def test_max_filter_suppresses_vibrato_false_flux():
    """SuperFlux 式频率轴 max-filter：参考帧取 ±3 bin 的滑动最大，压掉颤音 / 滑音跨 bin 的假通量，
    真正的 onset（新出现的能量）不受影响。"""
    from chartforge.stft import magnitude_spectrogram

    sr = 22050
    t = np.arange(2 * sr) / sr
    chirp = 0.5 * np.sin(2 * np.pi * (1000.0 * t + 25.0 * t**2))  # 1000 → 1100 Hz，1024 点窗下约 4.6 个 bin
    mag = magnitude_spectrogram(chirp, 1024, 256)
    plain = spectral_flux(mag)[10:-10]      # 去掉首尾（信号起止处的能量突变）
    filtered = spectral_flux(mag, max_filter=3)[10:-10]
    assert filtered.mean() < plain.mean() / 3.0, (plain.mean(), filtered.mean())
    # 单频稳态正弦（一直在 bin 中心附近）两者都接近 0：max-filter 不会凭空造通量
    steady = magnitude_spectrogram(sine(1000.0, 1.0, sr), 1024, 256)
    assert spectral_flux(steady, max_filter=3)[3:-3].mean() < 1e-3 * np.abs(steady).max()
    # click 序列：开 max_filter 仍全部检出、时间精度不变
    y, times = click_train(120.0, 4.0, sr, start=0.5)
    res = detect_onsets(y, sr, max_filter=3)
    assert len(res) == len(times)
    assert np.max(np.abs(res.times - times)) < TOL


def test_parabolic_interpolate_recovers_vertex():
    x = np.arange(11, dtype=float)
    y = -(x - 4.3) ** 2 + 7.0
    pos, val = parabolic_interpolate(y, 4)
    assert pos == pytest.approx(4.3, abs=1e-9)
    assert val == pytest.approx(7.0, abs=1e-9)
    assert parabolic_interpolate(y, 0) == (0.0, y[0])  # 端点原样返回


def test_pick_peaks_threshold_and_spacing():
    flux = np.zeros(200)
    flux[50] = 1.0
    flux[120] = 0.5
    flux[123] = 0.4  # 与 120 相距 3 帧
    flux[160] = 0.4
    flux[161] = 0.45  # 161 才是局部极大（160 落在 161 的 pre_max 窗内）
    flux[190] = 0.06  # 高于绝对门限 → 保留
    flux[195] = 0.04  # 低于绝对门限 → 丢弃
    kw = dict(pre_max=2, post_max=2, pre_avg=8, post_avg=8, delta=0.05, ratio=None)
    np.testing.assert_array_equal(pick_peaks(flux, wait=3, **kw), [50, 120, 123, 161, 190])
    # wait = 4：123 与 120 相距 3 < 4 → 丢弃
    np.testing.assert_array_equal(pick_peaks(flux, wait=4, **kw), [50, 120, 161, 190])


def test_pick_peaks_relative_threshold_rejects_stationary_noise():
    # 平稳噪声的通量只有小幅随机起伏：加性门限压不住，相对门限（ρ 倍局部均值）把它压掉
    rng = np.random.default_rng(0)
    flux = np.ones(2000) + 0.15 * rng.standard_normal(2000)
    flux[1000] = 4.0  # 一个真正的尖峰
    kw = dict(pre_max=2, post_max=2, pre_avg=8, post_avg=8, wait=3, delta=0.01)
    assert len(pick_peaks(flux, ratio=None, **kw)) > 10
    np.testing.assert_array_equal(pick_peaks(flux, ratio=1.5, **kw), [1000])


def _errors(detected: np.ndarray, truth: np.ndarray) -> np.ndarray:
    """真值与检出都是升序且一一对应时，直接逐个相减。"""
    assert len(detected) == len(truth), f"detected {len(detected)} onsets, expected {len(truth)}"
    assert np.all(np.diff(detected) > 0)
    return detected - truth


def test_click_120bpm_onset_accuracy(click_120):
    y, truth = click_120
    res = detect_onsets(y, 22050)
    err = _errors(res.times, truth)
    coarse = _errors(res.coarse_times, truth)
    ms = 1e3
    print(
        f"\n[onset 120 BPM] {len(res.times)} onsets (truth {len(truth)}), "
        f"coarse: mean {coarse.mean() * ms:+.2f} ms, max |err| {np.abs(coarse).max() * ms:.2f} ms | "
        f"refined: mean {err.mean() * ms:+.2f} ms, max |err| {np.abs(err).max() * ms:.2f} ms (tolerance {TOL * ms:.0f} ms)"
    )
    assert np.abs(err).max() < TOL
    assert res.strengths.shape == res.times.shape
    assert np.all((res.strengths > 0) & (res.strengths <= 1.0))
    assert res.fps == pytest.approx(22050 / 256)


def test_refined_error_within_short_window_bound(click_120):
    # 短窗 N₂ = 256、H₂ = 32 的理论偏差上界 N/4 − H/2 = 48 样本 ≈ 2.2 ms（单侧提前），加插值余量取 5 ms
    y, truth = click_120
    res = detect_onsets(y, 22050, refine=True)
    assert np.abs(res.times - truth).max() < 0.005
    coarse = detect_onsets(y, 22050, refine=False)
    # 长窗 N₁ = 1024、H₁ = 256 的偏差上界 128 样本 ≈ 5.8 ms
    assert np.abs(coarse.times - truth).max() < 0.012
    assert np.abs(coarse.times - truth).max() >= 0.003  # 长窗确有系统性提前


@pytest.mark.parametrize("bpm", [90.0, 150.0, 180.0, 240.0])
def test_click_other_bpms(bpm):
    sr = 22050
    y, truth = click_train(bpm, 8.0, sr)
    res = detect_onsets(y, sr)
    err = _errors(res.times, truth)
    print(f"\n[onset {bpm:.0f} BPM] {len(res.times)} onsets, max |err| {np.abs(err).max() * 1e3:.2f} ms, mean {err.mean() * 1e3:+.2f} ms")
    assert np.abs(err).max() < TOL


def test_silence_has_no_onsets():
    res = detect_onsets(np.zeros(22050), 22050)
    assert len(res) == 0


def test_white_noise_floor_produces_no_onsets():
    # 纯噪声没有"新事件"，通量是平稳的随机起伏：相对门限（ρ·局部均值）应把它全部压掉
    rng = np.random.default_rng(1)
    res = detect_onsets(rng.standard_normal(22050) * 0.1, 22050)
    assert len(res) == 0


def test_hard_truncated_signal_has_no_edge_artifact():
    # 信号在末尾被硬截断：镜像填充造成的边界"拐点"不应被当成 onset
    y = sine(440.0, 1.0, 22050)
    res = detect_onsets(y, 22050)
    assert len(res) == 0


def test_sustained_sine_has_single_onset_at_its_start():
    sr = 22050
    y = np.zeros(int(2.0 * sr))
    start = int(0.5 * sr)
    # 从过零点开始的持续正弦（阶跃型 onset），带 2 ms 升余弦起音避免不连续
    n = len(y) - start
    ramp = int(0.002 * sr)
    env = np.ones(n)
    env[:ramp] = 0.5 * (1 - np.cos(np.pi * np.arange(ramp) / ramp))
    y[start:] = env * np.sin(2 * np.pi * 440.0 * np.arange(n) / sr)
    res = detect_onsets(y, sr)
    assert len(res) == 1
    assert abs(res.times[0] - 0.5) < TOL
    print(f"\n[onset sustained sine] t = {res.times[0] * 1e3:.2f} ms (truth 500.00 ms)")


def test_rejects_bad_input():
    with pytest.raises(ValueError):
        detect_onsets(np.zeros((10, 10)), 22050)
    with pytest.raises(ValueError):
        detect_onsets(np.zeros(0), 22050)
    with pytest.raises(ValueError):
        spectral_flux(np.zeros(10))
