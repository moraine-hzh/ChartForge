"""audio.py 测试：读取、单声道化、重采样。"""

import numpy as np
import pytest
import soundfile as sf

from chartforge.audio import (
    BASE_SR, DEFAULT_SR, PRIMING_EDIT_LIST, PRIMING_NONE, PRIMING_UNKNOWN, load_audio, load_audio_info, resample, to_mono, write_wav,
)
from tests.synth import sine

SR_IN = 44100


def test_to_mono_averages_channels():
    y = np.zeros((10, 2))
    y[:, 0] = 1.0
    y[:, 1] = 3.0
    assert np.allclose(to_mono(y), 2.0)
    assert to_mono(np.arange(10.0)).shape == (10,)


def test_resample_halves_length_and_keeps_frequency():
    y = sine(440.0, 0.5, SR_IN)
    y2 = resample(y, SR_IN, DEFAULT_SR)
    assert len(y2) == round(len(y) * DEFAULT_SR / SR_IN)
    spec = np.abs(np.fft.rfft(y2))
    freqs = np.fft.rfftfreq(len(y2), 1.0 / DEFAULT_SR)
    assert abs(freqs[spec.argmax()] - 440.0) < 2.0
    np.testing.assert_allclose(np.max(np.abs(y2)), np.max(np.abs(y)), rtol=1e-3)


def test_load_wav_mixes_to_mono_and_resamples(tmp_path):
    duration = 1.0
    t = np.arange(int(duration * SR_IN)) / SR_IN
    left = 0.5 * np.sin(2 * np.pi * 1000.0 * t)
    right = 0.3 * np.sin(2 * np.pi * 1000.0 * t)
    path = tmp_path / "stereo.wav"
    sf.write(path, np.stack([left, right], axis=1), SR_IN)

    audio = load_audio(path, sr=DEFAULT_SR)
    assert audio.sr == DEFAULT_SR
    assert audio.channels == 1
    assert abs(len(audio.y) - duration * DEFAULT_SR) <= 2
    assert abs(audio.duration - 1.0) < 1e-3

    spec = np.abs(np.fft.rfft(audio.y))
    freqs = np.fft.rfftfreq(len(audio.y), 1.0 / audio.sr)
    assert abs(freqs[spec.argmax()] - 1000.0) < 5.0
    # 两声道平均振幅 0.4；PCM_16 量化 + 重采样滤波器过渡带，容差 1e-2
    assert abs(np.max(np.abs(audio.y)) - 0.4) < 1e-2


def test_write_then_load_roundtrip(tmp_path):
    y = sine(220.0, 0.25, DEFAULT_SR, amp=0.5)
    path = tmp_path / "mono.wav"
    write_wav(path, y, DEFAULT_SR)
    audio = load_audio(path, sr=DEFAULT_SR)
    assert np.allclose(audio.y, y, atol=1e-4)  # 原生即目标采样率：不重采样，逐样本一致


def _ffmpeg() -> str | None:
    import os
    import shutil
    return shutil.which(os.environ.get("CHARTFORGE_FFMPEG") or "ffmpeg")


def test_m4a_fallback_via_ffmpeg(tmp_path):
    """soundfile 读不了 m4a 时回退到 ffmpeg：解码、单声道、重采样到 22050，与 wav 路径的结果一致。"""
    import subprocess

    ffmpeg = _ffmpeg()
    if ffmpeg is None:
        pytest.skip("ffmpeg 不在 PATH，跳过 m4a 回退测试")
    t = np.arange(2.0 * SR_IN) / SR_IN
    left = 0.5 * np.sin(2 * np.pi * 1000.0 * t)
    right = 0.3 * np.sin(2 * np.pi * 1000.0 * t)
    wav = tmp_path / "stereo.wav"
    sf.write(wav, np.stack([left, right], axis=1), SR_IN)
    m4a = tmp_path / "stereo.m4a"
    subprocess.run([ffmpeg, "-v", "error", "-y", "-i", str(wav), "-c:a", "aac", "-b:a", "192k", str(m4a)], check=True)
    with pytest.raises(sf.LibsndfileError):
        sf.read(str(m4a))

    audio = load_audio(m4a, sr=DEFAULT_SR)
    assert audio.sr == DEFAULT_SR and audio.channels == 1
    assert abs(audio.duration - 2.0) < 0.1
    # 与 soundfile 路径的结果比对：AAC 有编码延迟，允许 ±50 ms 的整体偏移，取中间 1 s 做互相关
    ref = load_audio(wav, sr=DEFAULT_SR).y
    lag_max = int(0.05 * DEFAULT_SR)
    mid = slice(int(0.5 * DEFAULT_SR), int(1.5 * DEFAULT_SR))
    best = max(
        (float(np.dot(ref[mid], audio.y[int(0.5 * DEFAULT_SR) + d : int(1.5 * DEFAULT_SR) + d])), d)
        for d in range(-lag_max, lag_max + 1)
    )
    corr, lag = best
    norm = np.sqrt(np.sum(ref[mid] ** 2) * np.sum(audio.y[int(0.5 * DEFAULT_SR) + lag : int(1.5 * DEFAULT_SR) + lag] ** 2))
    assert corr / norm > 0.95, corr / norm
    assert abs(np.max(np.abs(audio.y)) - 0.4) < 0.05  # 两声道平均振幅
    # 解码链记录：mp4 容器、aac、priming 按 edit list 裁（ffmpeg 默认），基准 44.1 kHz
    base, info = load_audio_info(m4a, sr=DEFAULT_SR)
    assert base.channels == 1 and info.container == "mp4" and info.codec == "aac"
    assert info.sample_rate == SR_IN and info.channels == 2 and info.base_sr == BASE_SR
    assert info.priming in (PRIMING_EDIT_LIST, PRIMING_UNKNOWN) and info.duration_s == pytest.approx(2.0, abs=0.1)
    assert any("edit list" in step for step in info.chain) and info.chain[-1].startswith("分析分支")
    stereo, _ = load_audio_info(m4a, sr=BASE_SR, mono=False)
    assert stereo.channels == 2 and stereo.sr == BASE_SR
    # 找不到 ffmpeg 时报 RuntimeError
    with pytest.raises(RuntimeError):
        load_audio(m4a, sr=DEFAULT_SR, ffmpeg="definitely-not-a-binary")
