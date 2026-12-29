"""stft.py 测试：用解析解已知的合成信号验证 STFT 的帧对齐、频率轴、相位和能量守恒。"""

import numpy as np
import pytest

from chartforge.stft import (
    frame_count,
    frame_times,
    frame_to_time,
    freqs,
    hann,
    magnitude_spectrogram,
    stft,
    time_to_frame,
)
from tests.synth import impulse, sine

SR = 22050
N = 1024
H = 256


def test_hann_window_shape():
    w = hann(N)
    assert w.shape == (N,)
    assert w[0] == pytest.approx(0.0)
    assert w[N // 2] == pytest.approx(1.0)
    # 周期形式：w[0] = w[N]，去掉首点后关于中心对称
    assert w[1] == pytest.approx(w[-1])
    np.testing.assert_allclose(w[1:], w[1:][::-1])
    # Σ w = N / 2
    assert w.sum() == pytest.approx(N / 2)
    # 窗的 DFT 在所有非零整数 bin 上为 0（周期形式 ⇒ bin 中心的正弦无泄漏）
    assert np.max(np.abs(np.fft.rfft(w))[2:]) < 1e-9


def test_frame_count_and_time_axis():
    y = np.zeros(5000)
    m = frame_count(len(y), N, H)
    assert m == 1 + 5000 // H == 20
    assert stft(y, N, H).shape == (20, N // 2 + 1)
    assert frame_count(len(y), N, H, center=False) == 1 + (5000 - N) // H

    t = frame_times(m, SR, H)
    assert t[0] == 0.0
    assert t[1] == pytest.approx(H / SR)
    assert time_to_frame(frame_to_time([0.0, 3.5, 10.0], SR, H), SR, H) == pytest.approx([0.0, 3.5, 10.0])


def test_frequency_axis():
    f = freqs(N, SR)
    assert f.shape == (N // 2 + 1,)
    assert f[1] == pytest.approx(SR / N)
    assert f[-1] == pytest.approx(SR / 2)


def test_bin_centered_sine_has_no_leakage():
    k0 = 100
    f0 = k0 * SR / N
    mag = magnitude_spectrogram(sine(f0, 1.0, SR), N, H)
    interior = mag[4:-4]  # 不碰两端镜像填充的帧
    assert np.all(interior.argmax(axis=1) == k0)
    # Hann 主瓣占 4 个 bin：{k0−1, k0, k0+1} 非零（相邻 bin 恰为峰值的一半），主瓣之外应为 0
    assert np.allclose(interior[:, k0 - 1], interior[:, k0] / 2) and np.allclose(interior[:, k0 + 1], interior[:, k0] / 2)
    outside_main_lobe = np.delete(interior, [k0 - 1, k0, k0 + 1], axis=1)
    leakage = outside_main_lobe.max() / interior[:, k0].max()
    assert leakage < 1e-9


def test_phase_advances_by_2pi_f_hop_per_frame():
    # 对 bin 中心的正弦，X[m, k0] 是解析的：
    #   X[m, k0] = (N/4)·exp(j·(φ + 2π·k0·(m·H − N/2)/N − π/2))
    # 所以相邻帧相位差 = 2π·f0·H/sr（只由帧移决定），这也是相位偏差类 onset 检测的基础。
    # 取 k0 = 101 使每帧推进 2π·101/4 = 25.25 个周期（即 π/2），避免整周期被 mod 2π 吞掉。
    k0 = 101
    f0 = k0 * SR / N
    phase0 = 0.7
    spec = stft(sine(f0, 0.5, SR, phase=phase0), N, H)
    step = np.angle(spec[11:40, k0] / spec[10:39, k0])
    expected_step = 2.0 * np.pi * k0 * H / N
    np.testing.assert_allclose(step, np.arctan2(np.sin(expected_step), np.cos(expected_step)), atol=1e-9)

    m = 10
    expected = phase0 + 2 * np.pi * k0 * (m * H - N / 2) / N - np.pi / 2
    assert np.angle(spec[m, k0]) == pytest.approx(np.arctan2(np.sin(expected), np.cos(expected)), abs=1e-9)
    assert np.abs(spec[m, k0]) == pytest.approx(N / 4)


def test_impulse_envelope_equals_window():
    # δ[n − s0] 的幅度谱：|X[m, k]| = w[s0 − m·H + N/2]（脉冲落在窗内时），否则为 0。
    # 这条性质说明"脉冲的时频包络就是窗函数本身"，是 onset.py 里时间偏差分析的出发点。
    s0 = 5000
    mag = magnitude_spectrogram(impulse(10000, s0), N, H)
    n = s0 - np.arange(mag.shape[0]) * H + N // 2
    inside = (n >= 0) & (n < N)
    w = hann(N)
    for k in (0, 50, 300, N // 2):
        np.testing.assert_allclose(mag[inside, k], w[n[inside]], atol=1e-12)
        assert np.all(mag[~inside, k] == 0.0)
    # 能量最大的帧 = 中心离 s0 最近的帧
    assert mag[:, 100].argmax() == round(s0 / H)


def test_impulse_envelope_without_centering():
    # center=False：第 m 帧起点是样本 m·H，|X[m, k]| = w[s0 − m·H]
    s0 = 5000
    mag = magnitude_spectrogram(impulse(10000, s0), N, H, center=False)
    n = s0 - np.arange(mag.shape[0]) * H
    inside = (n >= 0) & (n < N)
    w = hann(N)
    np.testing.assert_allclose(mag[inside, 7], w[n[inside]], atol=1e-12)
    assert np.all(mag[~inside, 7] == 0.0)


def test_parseval_energy_conservation():
    # 单边谱加权重求和 = N · Σ(加窗帧)²：
    #   |X_0|² + |X_{N/2}|² + 2·Σ_{k=1}^{N/2−1} |X_k|² = N·Σ_n |x[n]·w[n]|²
    rng = np.random.default_rng(0)
    y = rng.standard_normal(5000)
    spec = stft(y, N, H)
    weights = np.full(N // 2 + 1, 2.0)
    weights[0] = 1.0
    weights[-1] = 1.0
    total = (np.abs(spec) ** 2 * weights).sum(axis=1)

    padded = np.pad(y, (N // 2, N // 2), mode="reflect")
    w = hann(N)
    for m in range(3, 17):
        frame = padded[m * H : m * H + N] * w
        assert total[m] == pytest.approx(N * np.sum(frame**2), rel=1e-9)


def test_magnitude_equals_abs_of_stft():
    y = sine(440.0, 0.3, SR) + 0.5 * sine(1320.0, 0.3, SR)
    np.testing.assert_allclose(magnitude_spectrogram(y, N, H), np.abs(stft(y, N, H)), atol=1e-12)


def test_signal_shorter_than_window():
    # 比窗还短的信号：镜像填充退化为边缘填充，不能报错，帧数仍为 1 + n // H
    y = np.ones(300)
    spec = stft(y, N, H)
    assert spec.shape == (1 + 300 // H, N // 2 + 1)


def test_rejects_bad_input():
    with pytest.raises(ValueError):
        stft(np.zeros((10, 2)), N, H)
    with pytest.raises(ValueError):
        stft(np.zeros(1000), N, 0)
    with pytest.raises(ValueError):
        stft(np.zeros(1000), N, H, window=hann(N // 2))
