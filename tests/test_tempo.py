"""tempo.py 测试：自相关性质 + 已知 BPM 的 click 序列验证估计误差 < 1 BPM（阶段 1 验收）。"""

import numpy as np
import pytest

from chartforge.tempo import autocorrelate, estimate_tempo, estimate_tempo_from_audio
from tests.synth import click_train

SR = 22050
TOL = 1.0  # 阶段 1 验收阈值：BPM 误差 < 1


def test_autocorrelate_of_periodic_impulse_train_peaks_at_period():
    # 周期 T = 10 帧的脉冲串：r 在 τ = 10, 20 处有峰，且峰的过采样位置恰在整数周期上
    x = np.zeros(200)
    x[::10] = 1.0
    r, lags = autocorrelate(x, max_lag=25, oversample=8)
    assert r[0] == pytest.approx(1.0)
    assert lags[0] == 0.0 and lags[1] == pytest.approx(0.125)
    window = (lags > 5) & (lags < 15)
    assert lags[window][r[window].argmax()] == pytest.approx(10.0, abs=0.13)
    assert r[np.argmin(np.abs(lags - 20.0))] > 0.5


def test_autocorrelate_constant_signal_is_degenerate():
    with pytest.raises(ValueError):
        autocorrelate(np.ones(100), 10)


def test_autocorrelate_oversampling_is_exact_interpolation():
    # 过采样自相关在整数滞后处必须与直接定义 r[τ] = Σ x[n]x[n+τ] 完全一致（Nyquist bin 处理正确）
    rng = np.random.default_rng(0)
    x = rng.standard_normal(300)
    r, lags = autocorrelate(x, max_lag=20, oversample=4)
    xc = x - x.mean()
    for tau in range(0, 21):
        direct = np.dot(xc[: len(xc) - tau], xc[tau:]) / np.dot(xc, xc)
        assert r[tau * 4] == pytest.approx(direct, abs=1e-12)
    # 过采样点上的值 = 功率谱的逆 DTFT 直接求值（band-limited 插值的定义式），在所有 0.25 步长的 τ 上比对。
    # 插值网格由 FFT 长度决定，这里用与 autocorrelate 相同的取法：不小于 2n 的最小 2 的幂
    nfft = 1 << (2 * len(x) - 1).bit_length()
    p = np.abs(np.fft.rfft(xc, nfft)) ** 2
    rc = np.full(len(lags), p[0])
    for k in range(1, nfft // 2):
        rc += 2.0 * p[k] * np.cos(2.0 * np.pi * k * lags / nfft)
    rc += p[nfft // 2] * np.cos(np.pi * lags)
    np.testing.assert_allclose(r, rc / rc[0], atol=1e-12)


def test_click_120bpm_tempo_accuracy(click_120):
    y, _ = click_120
    res = estimate_tempo_from_audio(y, SR)
    print(
        f"\n[tempo 120 BPM] estimate {res.bpm:.3f}, error {res.bpm - 120:+.3f} (tolerance {TOL})"
        f" | candidates: {', '.join(f'{b:.2f}({s:.2f})' for b, s in res.candidates)}"
    )
    assert abs(res.bpm - 120.0) < TOL


@pytest.mark.parametrize("bpm", [90.0, 120.0, 150.0, 180.0, 200.0])
def test_click_other_bpms(bpm):
    y, _ = click_train(bpm, 12.0, SR)
    res = estimate_tempo_from_audio(y, SR)
    print(f"\n[tempo {bpm:.0f} BPM] estimate {res.bpm:.3f}, error {res.bpm - bpm:+.3f}")
    assert abs(res.bpm - bpm) < TOL


def test_candidates_are_sorted_and_include_half_tempo(click_120):
    y, _ = click_120
    res = estimate_tempo_from_audio(y, SR)
    scores = [s for _, s in res.candidates]
    assert scores == sorted(scores, reverse=True)
    assert res.candidates[0][0] == pytest.approx(res.bpm)
    assert any(abs(b - 60.0) < 1.0 for b, _ in res.candidates)
    assert res.bpm_grid[0] == 60.0 and res.bpm_grid[-1] == pytest.approx(250.0)
    assert res.acf_lags[-1] >= 4 * res.fps - 0.5  # 最慢 BPM 的周期 × H = 4 个 1 s 周期


def test_accented_eighth_notes_resolve_to_beat():
    # 240 BPM 的 click 串强弱交替（每两下一个重拍）→ 听觉上的节拍是 120：
    # r 在 0.25 s 和 0.5 s 都有峰，谐波求和 + 先验应选 120
    y, _ = click_train(240.0, 12.0, SR, accents=(1.0, 0.3))
    res = estimate_tempo_from_audio(y, SR)
    print(f"\n[tempo accented 240] estimate {res.bpm:.3f}")
    assert abs(res.bpm - 120.0) < TOL


def test_prior_can_be_disabled():
    # 关闭先验：纯 240 BPM click 串的最短一致周期就是 240 本身
    y, _ = click_train(240.0, 12.0, SR)
    res = estimate_tempo_from_audio(y, SR, prior_sigma=None)
    print(f"\n[tempo 240 BPM, no prior] estimate {res.bpm:.3f}")
    assert abs(res.bpm - 240.0) < TOL


def test_estimate_tempo_from_envelope_directly():
    # 直接用合成的理想 onset 包络：周期 1.5 s（40 BPM 低于搜索下限，这里用 0.4 s = 150 BPM）
    fps = 100.0
    env = np.zeros(int(fps * 20))
    env[:: int(0.4 * fps)] = 1.0
    res = estimate_tempo(env, fps, min_bpm=60.0, max_bpm=250.0)
    assert abs(res.bpm - 150.0) < TOL


def test_rejects_bad_input():
    with pytest.raises(ValueError):
        estimate_tempo(np.zeros(100), 100.0)
    with pytest.raises(ValueError):
        estimate_tempo(np.ones(100), 100.0, min_bpm=300.0, max_bpm=100.0)
