"""hpss.py 合成测试（源自 HPSS 原型测试）：分离 SNR、能量集中、onset/YIN 下游收益。

可直接运行（python test_hpss_prototype.py），兼容 pytest。
合成信号：旋律音阶（每音 0.5 秒）+ 镲声 click（每 0.25 秒），
真值两轨已知，直接算分离后各份对真值的 SNR。
"""
import numpy as np

from chartforge.hpss import apply_hpss, hpss, hpss_masks, split_for_analysis
from chartforge.onset import detect_onsets
from chartforge.yin import yin_pitch

SR = 22050


def make_mix():
    """返回 (mix, melody_true, perc_true, clicks, notes)。"""
    rng = np.random.default_rng(7)
    dur = 8.0
    t = np.arange(int(dur * SR)) / SR
    notes = [440, 494, 523, 587, 659, 587, 523, 494] * 2
    melody = np.zeros_like(t)
    for i, f in enumerate(notes):
        s, e = int(i * 0.5 * SR), int((i + 1) * 0.5 * SR)
        seg = t[s:e] - i * 0.5
        env = np.minimum(1, seg * 100) * np.exp(-seg * 1.5)
        melody[s:e] = (np.sin(2 * np.pi * f * seg)
                       + 0.3 * np.sin(4 * np.pi * f * seg)) * env * 0.45
    perc = np.zeros_like(t)
    clicks = []
    for i in range(32):
        ct = i * 0.25
        clicks.append(ct)
        idx, n = int(ct * SR), int(0.04 * SR)
        noise = np.diff(rng.standard_normal(n), prepend=0)
        perc[idx:idx + n] += noise * np.exp(-np.arange(n) / SR * 100) * 0.5
    return melody + perc, melody, perc, clicks, notes


def _snr(est, true):
    return 10 * np.log10(np.sum(true ** 2) / np.sum((est - true) ** 2))


def test_reconstruction_and_shape():
    mix, *_ = make_mix()
    r = hpss(mix, SR)
    assert r.harmonic.shape == mix.shape
    assert r.percussive.shape == mix.shape
    err = np.max(np.abs(r.harmonic + r.percussive - mix))
    print(f"reconstruction max err={err:.2e}")
    assert err < 1e-9


def test_pure_sustained_goes_harmonic():
    t = np.arange(4 * SR) / SR
    tone = 0.3 * np.sin(2 * np.pi * 440 * t) + 0.2 * np.sin(2 * np.pi * 220 * t)
    r = hpss(tone, SR)
    print(f"pure sustained harmonic_ratio={r.harmonic_energy_ratio:.3f}")
    assert r.harmonic_energy_ratio > 0.95
    assert r.percussive_energy_ratio < 0.05


def test_pure_clicks_go_percussive():
    _, _, perc, _, _ = make_mix()
    r = hpss(perc, SR)
    print(f"pure clicks percussive_ratio={r.percussive_energy_ratio:.3f}")
    assert r.percussive_energy_ratio > 0.6
    assert r.percussive_energy_ratio > r.harmonic_energy_ratio


def test_mix_separation_snr():
    mix, melody, perc, _, _ = make_mix()
    r = hpss(mix, SR)
    harm_gain = _snr(r.harmonic, melody) - _snr(mix, melody)
    perc_gain = _snr(r.percussive, perc) - _snr(mix, perc)
    print(f"harmonic SNR {_snr(mix, melody):.1f} -> "
          f"{_snr(r.harmonic, melody):.1f} dB (+{harm_gain:.1f})")
    print(f"percussive SNR {_snr(mix, perc):.1f} -> "
          f"{_snr(r.percussive, perc):.1f} dB (+{perc_gain:.1f})")
    assert harm_gain > 6
    assert perc_gain > 6


def test_percussive_energy_concentrated_at_clicks():
    mix, _, _, clicks, _ = make_mix()
    r = hpss(mix, SR)
    window = np.zeros(len(mix), dtype=bool)
    for ct in clicks:
        window[int(ct * SR):int((ct + 0.08) * SR)] = True
    frac = np.sum(r.percussive[window] ** 2) / np.sum(r.percussive ** 2)
    print(f"percussive energy in click windows={frac:.3f} "
          f"(time fraction={window.mean():.3f})")
    assert frac > 0.85


def test_percussive_feeds_onset():
    mix, _, _, clicks, _ = make_mix()
    percussive, _ = split_for_analysis(mix, SR)
    res = detect_onsets(percussive, SR)
    hit = sum(any(abs(x - c) <= 0.05 for x in res.times) for c in clicks)
    print(f"percussive onset click hit={hit}/{len(clicks)} "
          f"detected={len(res)}")
    assert hit / len(clicks) >= 0.9


def test_harmonic_feeds_yin():
    mix, _, _, _, notes = make_mix()

    def yin_accuracy(sig):
        f0, conf, times = yin_pitch(sig, SR)
        truth = np.array([notes[min(int(tt / 0.5), len(notes) - 1)]
                          for tt in times], dtype=float)
        frac = times % 0.5
        sel = (conf > 0.5) & (frac > 0.06) & (frac < 0.44)
        cents = np.abs(1200 * np.log2(np.maximum(f0[sel], 1) / truth[sel]))
        return float(np.mean(cents < 50))

    _, harmonic = split_for_analysis(mix, SR)
    acc_mix, acc_harm = yin_accuracy(mix), yin_accuracy(harmonic)
    print(f"YIN within-50-cents mix={acc_mix:.3f} harmonic={acc_harm:.3f}")
    assert acc_harm >= 0.95
    assert acc_harm >= acc_mix


def test_timing_not_shifted():
    # 持续音 + 1.0 秒处单个 click：打击份峰值应在 click 附近，
    # 前处理不许把 onset 时间戳挪走
    t = np.arange(3 * SR) / SR
    sig = 0.3 * np.sin(2 * np.pi * 440 * t)
    sig[int(1.0 * SR):int(1.0 * SR) + 200] += np.hanning(200)
    r = hpss(sig, SR)
    peak_t = np.argmax(np.abs(r.percussive)) / SR
    print(f"percussive peak at {peak_t:.4f}s (click at 1.0s)")
    assert abs(peak_t - 1.0) < 0.01


def test_stereo_and_masks():
    mix, *_ = make_mix()
    stereo = np.stack([mix, mix * 0.8], axis=1)
    r = hpss(stereo, SR, return_masks=True)
    assert r.harmonic.shape == stereo.shape
    assert np.max(np.abs(r.harmonic + r.percussive - stereo)) < 1e-9
    assert r.harmonic_mask.shape[0] == 2  # (声道, bin, 帧)
    assert np.allclose(r.harmonic_mask + r.percussive_mask, 1.0)
    assert np.all((r.harmonic_mask >= 0) & (r.harmonic_mask <= 1))


def test_margin_biases_harmonic():
    mix, *_ = make_mix()
    low = hpss(mix, SR, margin=0.5).harmonic_energy_ratio
    high = hpss(mix, SR, margin=2.0).harmonic_energy_ratio
    print(f"margin 0.5 harmonic_ratio={low:.3f}, margin 2.0={high:.3f}")
    assert high > low


def test_silence_empty_short_nan():
    r = hpss(np.zeros(SR * 2), SR)
    assert np.all(r.harmonic == 0) and np.all(r.percussive == 0)
    assert r.harmonic_energy_ratio == 0.0
    r = hpss(np.array([]), SR)
    assert r.harmonic.shape == (0,)
    r = hpss(np.sin(np.arange(500) / 10), SR)  # 短于 n_fft
    assert r.harmonic.shape == (500,)
    sig = np.sin(np.arange(SR) / 10)
    sig[100] = np.nan
    r = hpss(sig, SR)
    assert np.all(np.isfinite(r.harmonic))
    assert np.all(np.isfinite(r.percussive))


def test_masks_direct_and_invalid():
    mag = np.abs(np.random.default_rng(0).standard_normal((100, 200)))
    mask_h, mask_p = hpss_masks(mag)
    assert mask_h.shape == mag.shape
    assert np.allclose(mask_h + mask_p, 1.0)
    for bad in (lambda: hpss(np.zeros(SR), 0),
                lambda: hpss(np.zeros(SR), SR, kernel_harmonic=14),
                lambda: hpss(np.zeros(SR), SR, margin=0),
                lambda: hpss_masks(np.zeros(10))):
        try:
            bad()
        except ValueError:
            pass
        else:
            raise AssertionError("应抛 ValueError")


def test_hop_too_large_and_bad_channels_raise():
    x = np.random.default_rng(0).standard_normal(22050)
    for bad in (lambda: hpss(x, 22050, hop=2048),
                lambda: hpss(np.zeros((1000, 0)), 22050)):
        try:
            bad()
            raise AssertionError("应报错")
        except ValueError:
            pass
    # hop=n_fft//2 仍精确重构且长度不变
    r = hpss(x, 22050, hop=1024)
    assert len(r.harmonic) == len(x)
    assert np.max(np.abs(r.harmonic + r.percussive - x)) < 1e-9


if __name__ == "__main__":
    test_reconstruction_and_shape()
    test_pure_sustained_goes_harmonic()
    test_pure_clicks_go_percussive()
    test_mix_separation_snr()
    test_percussive_energy_concentrated_at_clicks()
    test_percussive_feeds_onset()
    test_harmonic_feeds_yin()
    test_timing_not_shifted()
    test_stereo_and_masks()
    test_margin_biases_harmonic()
    test_silence_empty_short_nan()
    test_masks_direct_and_invalid()
    test_hop_too_large_and_bad_channels_raise()
    print("all passed")


def test_apply_hpss_default_off():
    """可选前处理默认关：不传 enabled 时两份都是输入拷贝，管线行为不变。"""
    mix, *_ = make_mix()
    perc, harm = apply_hpss(mix, SR)
    assert np.array_equal(perc, mix) and np.array_equal(harm, mix)
    assert perc is not mix and harm is not mix and perc is not harm
    perc_on, harm_on = apply_hpss(mix, SR, enabled=True)
    assert np.allclose(perc_on + harm_on, mix, atol=1e-9)
    assert not np.allclose(perc_on, mix)  # 开了才真的分离
