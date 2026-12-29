"""frontend.py 共享前端测试：一次 STFT 派生量与现有各模块实现逐点等价。

等价性是本模块的立身之本：odf/odf_low 对 onset、chroma 对 fusion、
rms/centroid 对 chart._energy_envelope，换管线调用时口径不变。
"""

import numpy as np
import pytest

from chartforge.chart import _energy_envelope
from chartforge.frontend import DEFAULT_BANDS, compute_frontend
from chartforge.fusion import chroma_from_magnitude, chroma_from_signal
from chartforge.onset import detect_onsets, spectral_flux
from chartforge.stft import freqs, magnitude_spectrogram
from tests.synth import click_train, sine

SR = 22050


def _mix():
    y, _ = click_train(120.0, 4.0, SR)
    return y + 0.3 * sine(440.0, 4.0, SR) + 0.2 * sine(110.0, 4.0, SR)


def test_defaults_match_onset_resolution():
    f = compute_frontend(_mix(), SR)
    assert (f.n_fft, f.hop_length) == (1024, 256)
    assert f.fps == SR / 256
    assert f.magnitude.shape[1] == 513
    assert np.allclose(f.times, np.arange(len(f.times)) * 256 / SR)
    assert np.allclose(f.freqs, freqs(1024, SR))


def test_odf_matches_detect_onsets_flux():
    y = _mix()
    f = compute_frontend(y, SR)
    res = detect_onsets(y, SR, refine=False)
    assert np.allclose(f.magnitude, magnitude_spectrogram(y, 1024, 256))
    assert np.allclose(f.odf, res.flux)
    assert np.allclose(f.odf_low, res.flux_low)


def test_odf_params_passthrough():
    y = _mix()
    f = compute_frontend(y, SR, lag=2, gamma=10.0, max_filter=3)
    assert np.allclose(f.odf, spectral_flux(f.magnitude, lag=2, gamma=10.0,
                                            max_filter=3))
    for name, (lo, hi) in f.band_bins.items():
        assert np.allclose(f.band_flux[name],
                           spectral_flux(f.magnitude[:, lo:hi], lag=2,
                                         gamma=10.0, max_filter=3))


def test_band_flux_partitions_spectrum():
    f = compute_frontend(_mix(), SR)
    assert [name for name, _, _ in DEFAULT_BANDS] == list(f.band_bins)
    ranges = list(f.band_bins.values())
    assert ranges[0][0] == 1 and ranges[-1][1] == f.magnitude.shape[1]
    for (_, hi), (lo_next, _) in zip(ranges[:-1], ranges[1:]):
        assert hi == lo_next  # 无缝划分，不重不漏
    total = sum(f.band_flux.values())
    assert np.allclose(total, spectral_flux(f.magnitude[:, 1:]))


def test_band_rms_and_energy_envelope_equivalence():
    y = _mix()
    f = compute_frontend(y, SR)
    t, rms, centroid = _energy_envelope(y, SR)
    assert np.allclose(f.times, t)
    assert np.allclose(f.rms, rms)
    assert np.allclose(f.centroid, centroid)
    # 分频段功率和 = 全频功率（跳过 DC 的微小差异除外）
    band_power = sum(r ** 2 for r in f.band_rms.values())
    assert np.allclose(band_power[5:-5], (f.rms ** 2)[5:-5], rtol=1e-3, atol=1e-6)


def test_low_sine_energy_in_low_band():
    f = compute_frontend(sine(110.0, 2.0, SR), SR)
    mid = slice(10, -10)
    assert f.band_rms["low"][mid].mean() > 5 * f.band_rms["high"][mid].mean()
    assert f.centroid[mid].mean() < 0.05


def test_chroma_matches_fusion():
    y = _mix()
    f = compute_frontend(y, SR)
    assert f.chroma.shape == (12, f.magnitude.shape[0])
    assert np.allclose(f.chroma, chroma_from_magnitude(f.magnitude, f.freqs))
    # 长窗第二分辨率与 fusion.chroma_from_signal 同口径
    chroma_long, fps = chroma_from_signal(y, SR)
    assert np.allclose(f.chroma_long, chroma_long)
    assert f.chroma_long_fps == fps
    assert np.allclose(f.chroma_long_times,
                       np.arange(f.chroma_long.shape[1]) * 1024 / SR)


def test_chroma_peak_pitch_class():
    # A4=440Hz -> 音级 9；长窗 chroma 应把能量集中到该音级
    f = compute_frontend(sine(440.0, 2.0, SR), SR)
    col = f.chroma_long[:, 10:-10].mean(axis=1)
    assert int(np.argmax(col)) == 9
    assert col[9] > 0.8 * col.sum()


def test_long_chroma_can_be_disabled():
    f = compute_frontend(_mix(), SR, long_chroma=False)
    assert f.chroma_long is None
    assert f.chroma_long_fps is None and f.chroma_long_times is None
    assert f.chroma is not None  # 同窗粗 chroma 不受影响


def test_custom_bands_and_resolution():
    f = compute_frontend(_mix(), SR, n_fft=2048, hop_length=512,
                         bands=(("low", 0.0, 500.0), ("high", 500.0, None)))
    assert f.magnitude.shape[1] == 1025
    assert list(f.band_bins) == ["low", "high"]
    assert f.band_bins["low"][1] == f.band_bins["high"][0]


def test_invalid_inputs_raise():
    y = _mix()
    with pytest.raises(ValueError):
        compute_frontend(np.zeros((2, 100)), SR)
    with pytest.raises(ValueError):
        compute_frontend(np.zeros(0), SR)
    with pytest.raises(ValueError):
        compute_frontend(y, 0)
    with pytest.raises(ValueError):  # 频段不相接
        compute_frontend(y, SR, bands=(("low", 0.0, 250.0),
                                       ("high", 500.0, None)))
    with pytest.raises(ValueError):  # 频段名重复
        compute_frontend(y, SR, bands=(("low", 0.0, 250.0),
                                       ("low", 250.0, None)))
    with pytest.raises(ValueError):  # 上限超 Nyquist
        compute_frontend(y, SR, bands=(("all", 0.0, SR),))
