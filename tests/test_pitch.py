"""pitch.py 合成信号测试（源自用户的 YIN 原型测试 + 封装接口与 pyin 交叉验证）。可直接运行，也兼容 pytest。"""

import warnings

import numpy as np
import pytest

from chartforge.pitch import (
    estimate_pitches,
    f0_of_midi,
    midi_of,
    note_segments,
    smooth_f0,
    yin_pitch,
)

SR = 22050


def _sine(freq: float, seconds: float = 1.0) -> np.ndarray:
    t = np.arange(int(SR * seconds)) / SR
    return 0.5 * np.sin(2 * np.pi * freq * t)


def _median_f0(audio: np.ndarray) -> tuple[float, float]:
    f0, conf, _ = yin_pitch(audio, SR)
    return float(np.median(f0)), float(np.median(conf))


def test_sine_220():
    f0, conf = _median_f0(_sine(220.0))
    assert abs(f0 - 220.0) / 220.0 < 0.01, f0
    assert conf > 0.9, conf


def test_sine_440():
    f0, conf = _median_f0(_sine(440.0))
    assert abs(f0 - 440.0) / 440.0 < 0.01, f0
    assert conf > 0.9, conf


def test_sawtooth_harmonics():
    # 带谐波的锯齿波 196 Hz（G3），验谐波不把基频带偏到倍频
    t = np.arange(SR) / SR
    phase = 196.0 * t
    audio = 0.5 * (2.0 * (phase - np.floor(phase + 0.5)))
    f0, conf = _median_f0(audio)
    assert abs(f0 - 196.0) / 196.0 < 0.02, f0
    assert conf > 0.8, conf


def test_silence_low_confidence():
    f0, conf, _ = yin_pitch(np.zeros(SR), SR)
    assert np.all(conf == 0.0)
    assert np.all(f0 == 0.0)


def test_noise_low_confidence():
    rng = np.random.default_rng(42)
    audio = 0.5 * rng.standard_normal(SR)
    _, conf, _ = yin_pitch(audio, SR)
    assert float(np.median(conf)) < 0.5, float(np.median(conf))


def test_frequency_slide():
    # 2 秒内 200 -> 400 Hz 线性滑动，取 0.5s 与 1.5s 附近帧核对
    seconds = 2.0
    t = np.arange(int(SR * seconds)) / SR
    freq = 200.0 + 100.0 * t
    phase = 2 * np.pi * np.cumsum(freq) / SR
    audio = 0.5 * np.sin(phase)
    f0, conf, times = yin_pitch(audio, SR)
    for target_t, expected in [(0.5, 250.0), (1.5, 350.0)]:
        i = int(np.argmin(np.abs(times - target_t)))
        assert abs(f0[i] - expected) / expected < 0.05, (target_t, f0[i])
        assert conf[i] > 0.8, conf[i]




def _synthetic_mix() -> tuple[np.ndarray, list[float]]:
    """人声旋律（基频+二次谐波）+ C 大调三音垫音 + 鼓点噪声，4 秒。"""
    rng = np.random.default_rng(0)
    melody = [440.0, 523.25, 659.25, 587.33]
    mix = np.zeros(SR * 4)
    for i, freq in enumerate(melody):
        seg = slice(i * SR, (i + 1) * SR)
        t = np.arange(SR) / SR
        mix[seg] += 0.5 * np.sin(2 * np.pi * freq * t)
        mix[seg] += 0.15 * np.sin(2 * np.pi * 2 * freq * t)
        for chord_freq in (261.63, 329.63, 392.0):
            mix[seg] += 0.12 * np.sin(
                2 * np.pi * chord_freq * np.arange(SR * 4) / SR
            )[seg]
    for beat in range(8):  # 120 BPM 鼓点
        start, n = int(beat * 0.5 * SR), int(0.05 * SR)
        mix[start : start + n] += (
            0.4 * rng.standard_normal(n) * np.exp(-np.arange(n) / (0.01 * SR))
        )
    return mix, melody


def _mix_hit_rate(**kwargs) -> float:
    mix, melody = _synthetic_mix()
    f0, _, times = yin_pitch(mix, SR, **kwargs)
    rates = []
    for i, freq in enumerate(melody):
        mask = (times > i + 0.15) & (times < i + 0.85)
        rates.append(
            float((np.abs(12 * np.log2(np.maximum(f0[mask], 1.0) / freq)) < 1).mean())
        )
    return float(np.mean(rates))


def test_mix_needs_pre_emphasis():
    # 裸 YIN 锁和弦根音（命中率近 0）；预加重后应大部分命中旋律
    assert _mix_hit_rate() < 0.3
    assert _mix_hit_rate(pre_emphasis=0.97) > 0.8
    assert _mix_hit_rate(pre_emphasis=0.97, fmin=150.0) > 0.8


def test_smooth_f0_fixes_octave_jumps():
    f0 = np.full(41, 440.0)
    f0[10] = 880.0  # 高八度野点
    f0[20:22] = 220.0  # 低八度两帧
    f0[30] = 0.0  # 无声帧保持 0
    conf = np.full(41, 0.95)
    smoothed = smooth_f0(f0, conf)
    assert np.all(np.abs(smoothed[[10, 20, 21]] - 440.0) / 440.0 < 0.03), smoothed
    assert smoothed[30] == 0.0
    assert abs(float(np.median(smoothed[smoothed > 0])) - 440.0) < 1.0


def test_edge_cases():
    # 空音频返回空结果
    f0, conf, times = yin_pitch(np.array([]), SR)
    assert len(f0) == len(conf) == len(times) == 0
    # 极短音频补零算一帧，不崩
    f0, conf, _ = yin_pitch(np.array([0.1, -0.1]), SR)
    assert len(f0) == 1 and np.isfinite(f0).all()
    # NaN/Inf 按静音处理，不输出垃圾基频
    for bad in (np.full(SR, np.nan), np.full(SR, np.inf)):
        f0, conf, _ = yin_pitch(bad, SR)
        assert np.all(f0 == 0.0) and np.all(conf == 0.0)
    # 立体声取均值，不再交织减半频率
    mono = _sine(440.0)
    f0, conf = _median_f0(np.stack([mono, mono], axis=1))
    assert abs(f0 - 440.0) / 440.0 < 0.01, f0
    # 非法参数报错
    for kwargs in ({"sr": 0}, {"fmin": 500.0, "fmax": 100.0}, {"hop_length": 0}):
        try:
            yin_pitch(mono, kwargs.pop("sr", SR), **kwargs)
        except ValueError:
            pass
        else:
            raise AssertionError(f"应抛 ValueError: {kwargs}")


def _voice(freq_t: np.ndarray, amp: float = 0.5) -> np.ndarray:
    """带谐波的人声合成：基频轨迹 freq_t（逐样本），谐波按 1/k 衰减。"""
    phase = 2 * np.pi * np.cumsum(freq_t) / SR
    out = np.zeros_like(freq_t)
    for k in range(1, 6):
        out += amp / k * np.sin(k * phase)
    return out


def _hit_rate(f0, times, true_freq, mask=None) -> float:
    """误差 <1 半音的帧占比。true_freq 可为标量或逐帧数组。"""
    ok = np.abs(12 * np.log2(np.maximum(f0, 1.0) / true_freq)) < 1
    return float(ok[mask].mean()) if mask is not None else float(ok.mean())


def test_vibrato_and_portamento():
    # 颤音 ±50 cents、5 Hz：裸 YIN 应跟住，smooth_f0 不能把颤音压平
    t = np.arange(SR * 2) / SR
    freq_t = 440.0 * 2 ** ((50 / 1200) * np.sin(2 * np.pi * 5 * t))
    f0, conf, times = yin_pitch(_voice(freq_t), SR)
    true = 440.0 * 2 ** ((50 / 1200) * np.sin(2 * np.pi * 5 * times))
    mask = (times > 0.2) & (times < 1.8)
    assert _hit_rate(f0, times, true, mask) > 0.95
    cents = np.abs(1200 * np.log2(np.maximum(f0[mask], 1.0) / true[mask]))
    assert float(np.median(cents)) < 15, float(np.median(cents))
    smoothed = smooth_f0(f0, conf)
    cents_s = np.abs(1200 * np.log2(np.maximum(smoothed[mask], 1.0) / true[mask]))
    assert float(np.percentile(cents_s, 90)) < 15, float(np.percentile(cents_s, 90))
    # 滑音：0.3~0.8s 内 440 -> 880 对数滑行
    freq_t = np.where(t < 0.3, 440.0, np.where(t > 0.8, 880.0, 440.0 * 2 ** ((t - 0.3) / 0.5)))
    f0, conf, times = yin_pitch(_voice(freq_t), SR)
    true = np.where(times < 0.3, 440.0, np.where(times > 0.8, 880.0, 440.0 * 2 ** ((times - 0.3) / 0.5)))
    glide = (times > 0.35) & (times < 0.75)
    assert _hit_rate(f0, times, true, glide) > 0.95


def test_breathy_noise_needs_lowpass():
    # 气声白噪声：SNR 5 dB 裸 YIN 基本失效，预加重更糟，低通救回
    rng = np.random.default_rng(7)
    t = np.arange(SR * 2) / SR
    clean = _voice(np.full_like(t, 523.25))
    sig_rms = float(np.sqrt(np.mean(clean**2)))
    noise = rng.standard_normal(len(t))
    noise *= sig_rms / 10 ** (5 / 20) / np.sqrt(np.mean(noise**2))
    mask = None
    for kwargs, bound in [
        ({}, (None, 0.4)),
        ({"pre_emphasis": 0.97}, (None, 0.4)),
        ({"lowpass_hz": 2500.0}, (0.9, None)),
    ]:
        f0, _, times = yin_pitch(clean + noise, SR, **kwargs)
        if mask is None:
            mask = (times > 0.2) & (times < 1.8)
        rate = _hit_rate(f0, times, 523.25, mask)
        lo, hi = bound
        assert (lo is None or rate > lo) and (hi is None or rate < hi), (kwargs, rate)


def test_high_female_range():
    # 800~1300 Hz 高音区；1300 超旧 fmax=1200 会锁半频，默认 fmax 已抬高
    t = np.arange(SR) / SR
    for base in (800.0, 1000.0, 1200.0, 1300.0):
        f0, conf, times = yin_pitch(_voice(np.full_like(t, base)), SR)
        assert _hit_rate(f0, times, base) > 0.95, base
        assert abs(float(np.median(f0)) - base) / base < 0.01, base


def _bass_mix(bass_amp: float) -> tuple[np.ndarray, list[float]]:
    """人声旋律 + 强贝斯线（55~82 Hz，谐波按 k^-0.7 衰减），4 秒。"""
    melody = [440.0, 523.25, 659.25, 587.33]
    bass = [55.0, 65.41, 82.41, 73.42]
    mix = np.zeros(SR * 4)
    for i, (mf, bf) in enumerate(zip(melody, bass)):
        seg = slice(i * SR, (i + 1) * SR)
        tt = np.arange(SR) / SR
        mix[seg] += _voice(np.full(SR, mf))
        for k in range(1, 9):
            mix[seg] += bass_amp / k**0.7 * np.sin(2 * np.pi * k * bf * tt)
    return mix, melody


def _melody_hit_rate(mix, melody, **kwargs) -> float:
    f0, _, times = yin_pitch(mix, SR, **kwargs)
    rates = [
        _hit_rate(f0, times, mf, (times > i + 0.15) & (times < i + 0.85))
        for i, mf in enumerate(melody)
    ]
    return float(np.mean(rates))


def test_bass_line_needs_spectral_tilt():
    # 强贝斯：裸 YIN 锁贝斯周期，预加重只救回一部分，频谱倾斜救回
    for bass_amp in (0.6, 1.0):
        mix, melody = _bass_mix(bass_amp)
        assert _melody_hit_rate(mix, melody) < 0.1, bass_amp
        assert _melody_hit_rate(mix, melody, spectral_tilt=1.5) > 0.9, bass_amp
        assert (
            _melody_hit_rate(mix, melody, spectral_tilt=1.5, lowpass_hz=3000.0) > 0.9
        ), bass_amp
    mix, melody = _bass_mix(0.6)
    assert _melody_hit_rate(mix, melody, pre_emphasis=0.97) < 0.8


def test_bass_plus_breath_combined():
    # 贝斯 + 气声并存：倾斜放大噪声，须叠低通；SNR 10 dB 可救
    mix, melody = _bass_mix(0.6)
    rng = np.random.default_rng(3)
    voice_rms = 0.39  # _voice(amp=0.5) 的近似 RMS，只为定噪声量级
    noise = rng.standard_normal(len(mix))
    noise *= voice_rms / 10 ** (10 / 20) / np.sqrt(np.mean(noise**2))
    assert _melody_hit_rate(mix + noise, melody, spectral_tilt=1.5) < 0.5
    assert (
        _melody_hit_rate(
            mix + noise, melody, spectral_tilt=1.5, lowpass_hz=2000.0
        )
        > 0.9
    )


def test_three_minutes_performance():
    import time

    t = np.arange(SR * 180) / SR
    audio = 0.5 * np.sin(2 * np.pi * 330.0 * t)
    start = time.perf_counter()
    f0, conf, _ = yin_pitch(audio, SR)
    elapsed = time.perf_counter() - start
    assert len(f0) > 7000
    assert abs(float(np.median(f0)) - 330.0) / 330.0 < 0.01
    assert elapsed < 5.0, f"3 分钟音频耗时 {elapsed:.2f}s"


# ---------------------------------------------------------------- 封装接口

def _agreement(a, b, times):
    """在两者都判定有声的帧上，MIDI 相差 < 1 半音的比例与共同有声帧数。"""
    ma = a.midi_at(times)
    mb = b.midi_at(times)
    both = np.isfinite(ma) & np.isfinite(mb)
    if not both.any():
        return 0.0, 0
    return float((np.abs(ma[both] - mb[both]) < 1.0).mean()), int(both.sum())


def test_estimate_pitches_wrapper_and_segments():
    # 三段旋律 A4 → C5 → (静音) → E5
    y = np.concatenate([
        _sine(440.0, 0.5), _sine(523.25, 0.5), np.zeros(int(0.3 * SR)), _sine(659.25, 0.5),
    ])
    res = estimate_pitches(y, SR)
    assert res.backend == "yin"
    assert len(res.times) == len(res.f0) == len(res.midi) == len(res.confidence)
    assert 0.0 < res.voiced_ratio < 1.0
    assert np.isnan(res.midi[~res.voiced]).all()  # 低置信/无声帧 = 无音高
    for t0, t1, m in ((0.1, 0.4, 69), (0.6, 0.9, 72), (1.5, 1.8, 76)):
        seg = res.midi[(res.times > t0) & (res.times < t1)]
        assert np.nanmedian(np.abs(seg - m)) < 0.1, (t0, t1, np.nanmedian(seg))
    segs = note_segments(res)
    assert [round(s["midi_median"]) for s in segs] == [69, 72, 76], segs
    assert all(s["end_s"] > s["start_s"] for s in segs)
    assert abs(res.midi_at([0.25])[0] - 69) < 0.1
    assert np.isnan(res.midi_at([1.15])[0])  # 静音段
    np.testing.assert_allclose(f0_of_midi([69, 60]), [440.0, 261.6255653], rtol=1e-6)
    np.testing.assert_allclose(midi_of([440.0, 880.0]), [69.0, 81.0])
    assert np.isnan(midi_of([0.0]))
    with pytest.raises(ValueError):
        estimate_pitches(y, SR, backend="nope")


def test_pyin_cross_check_synthetic_mix():
    """pyin 可选后端与默认 YIN 在合成混音上的交叉验证：同等预处理下共同有声帧 ±1 半音一致率应高。

    注意预处理（预加重）必须对两个后端一致：不预加重时两者都会锁到和弦音，
    但 pyin 的 voiced_prob 不能当置信度用（HMM 前的观测概率，多音混音上中位仅 0.24），
    封装里改为在 pyin 选出的周期上评估 YIN 的 d'。
    """
    pytest.importorskip("librosa")
    mix, _ = _synthetic_mix()
    kw = dict(fmin=150.0, fmax=1600.0, pre_emphasis=0.97)
    yin = estimate_pitches(mix, SR, **kw)
    for center in (False, True):
        pyin = estimate_pitches(mix, SR, backend="pyin", center=center, **kw)
        assert pyin.backend == "pyin"
        times = np.linspace(0.2, 3.8, 400)
        agree, n = _agreement(yin, pyin, times)
        print(f"\n[pitch cross-check 合成混音 center={center}] 共同有声帧 {n}，±1 半音一致率 {agree:.3f}；"
              f"有声率 yin {yin.voiced_ratio:.2f} / pyin {pyin.voiced_ratio:.2f}")
        assert n > 50
        assert agree > 0.8
    # 不预加重：pyin 与裸 YIN 一样被和弦带偏，但置信度仍是"该周期上的周期性"（有界、无 NaN）
    bare = estimate_pitches(mix, SR, backend="pyin", fmin=150.0, fmax=1600.0)
    assert np.isfinite(bare.confidence).all() and bare.confidence.max() <= 1.0
    assert 0.5 < bare.voiced_ratio < 1.0


def test_pyin_confidence_and_silence():
    pytest.importorskip("librosa")
    kw = dict(backend="pyin")
    # 纯音：置信度（1 − d'）应接近 1，基频准确
    res = estimate_pitches(_sine(440.0), SR, **kw)
    v = res.voiced
    assert v.mean() > 0.8, v.mean()
    assert abs(float(np.median(res.f0[v])) - 440.0) / 440.0 < 0.01
    assert float(np.median(res.confidence[v])) > 0.9
    # 静音：f0 = 0、置信度 0、MIDI 全 NaN
    res = estimate_pitches(np.zeros(SR), SR, **kw)
    assert np.all(res.f0 == 0.0) and np.all(res.confidence == 0.0)
    assert np.isnan(res.midi).all() and res.voiced_ratio == 0.0
    # 全无声输入过 smooth_f0 不应产生 All-NaN 警告
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        assert np.all(smooth_f0(res.f0, res.confidence) == 0.0)
    # 空输入与非法参数
    assert len(estimate_pitches(np.zeros(0), SR, **kw).f0) == 0
    with pytest.raises(ValueError):
        estimate_pitches(_sine(440.0), SR, backend="pyin", lowpass_hz=SR)
    # yin 后端不认识的参数要报错，而不是被静默吞掉
    with pytest.raises(TypeError):
        estimate_pitches(_sine(440.0), SR, resolution=0.01)
    # 预加重对两个后端生效：裸 YIN 锁和弦，预加重后跟旋律
    mix, melody = _synthetic_mix()
    for backend in ("yin", "pyin"):
        bare = estimate_pitches(mix, SR, backend=backend, fmin=150.0, fmax=1600.0)
        good = estimate_pitches(mix, SR, backend=backend, fmin=150.0, fmax=1600.0, pre_emphasis=0.97)
        hits = []
        for res in (bare, good):
            ok = []
            for i, f in enumerate(melody):
                m = res.midi[(res.times > i + 0.15) & (res.times < i + 0.85)]
                ok.append(np.isfinite(m).any() and abs(np.nanmedian(m) - midi_of(np.array([f]))[0]) < 1.0)
            hits.append(sum(ok))
        print(f"\n[预加重 {backend}] 命中旋律段数 裸 {hits[0]}/4 → 预加重 {hits[1]}/4")
        assert hits[1] >= 3 and hits[1] > hits[0], (backend, hits)


# ---------------------------------------------------------------- 阶段 4 后端策略

def _melody_with_rests():
    """12 秒合成真值：旋律音（含休止）+ 和弦垫音 + 贝斯 + 鼓点。返回 (y, notes)。"""
    rng = np.random.default_rng(0)
    notes = [(69, 0.5, 1.0), (72, 1.8, 0.8), (76, 2.9, 1.2), (74, 4.4, 0.7),
             (71, 5.4, 1.0), (67, 6.8, 0.9), (72, 8.0, 1.4), (79, 9.8, 0.8), (76, 10.9, 0.9)]
    t = np.arange(SR * 12) / SR
    y = np.zeros_like(t)
    for m, start, dur in notes:
        f = 440.0 * 2 ** ((m - 69) / 12)
        seg = (t >= start) & (t < start + dur)
        tt = t[seg] - start
        env = np.minimum(1, tt / 0.03) * np.minimum(1, (dur - tt) / 0.05)
        for k in range(1, 6):
            y[seg] += 0.45 / k * np.sin(2 * np.pi * k * f * tt) * env
    for cf in (261.63, 329.63, 392.0):
        y += 0.10 * np.sin(2 * np.pi * cf * t)
    for k in range(1, 6):
        y += 0.25 / k**0.8 * np.sin(2 * np.pi * k * 65.41 * t)
    for beat in np.arange(0, 12, 0.5):
        i, n = int(beat * SR), int(0.05 * SR)
        y[i:i + n] += 0.35 * rng.standard_normal(n) * np.exp(-np.arange(n) / (0.01 * SR))
    return y, notes


def _truth_masks(res, notes):
    true_midi = np.full(len(res.times), np.nan)
    edge = np.zeros(len(res.times), bool)
    for m, start, dur in notes:
        true_midi[(res.times >= start) & (res.times < start + dur)] = m
        edge |= (np.abs(res.times - start) < 0.08) | (np.abs(res.times - start - dur) < 0.08)
    return true_midi, np.isfinite(true_midi) & ~edge, ~np.isfinite(true_midi) & ~edge


def test_pyin_tuned_defaults_synthetic_truth():
    """阶段 4 调参默认（no_trough 0.1 / beta (2,8) / conf 0.4）合成真值回归：
    旋律召回高、休止误报低、音高准；旧默认（librosa 默认 + conf 0.5）召回明显更低。"""
    pytest.importorskip("librosa")
    y, notes = _melody_with_rests()
    kw = dict(fmin=150.0, fmax=1600.0, pre_emphasis=0.97)
    tuned = estimate_pitches(y, SR, backend="pyin", **kw)
    assert tuned.conf_threshold == 0.4
    tm, active, rest = _truth_masks(tuned, notes)
    v = tuned.voiced
    assert v[active].mean() > 0.85, v[active].mean()
    assert v[rest].mean() < 0.1, v[rest].mean()
    assert (np.abs(tuned.midi[active & v] - tm[active & v]) < 1).mean() > 0.95
    old = estimate_pitches(y, SR, backend="pyin", conf_threshold=0.5,
                           no_trough_prob=0.01, beta_parameters=(2, 18), **kw)
    assert old.voiced_ratio < tuned.voiced_ratio


def test_fusion_and_auto_backends():
    pytest.importorskip("librosa")
    mix, _ = _synthetic_mix()
    kw = dict(fmin=150.0, fmax=1600.0, pre_emphasis=0.97)
    pyin = estimate_pitches(mix, SR, backend="pyin", **kw)
    fus = estimate_pitches(mix, SR, backend="fusion", **kw)
    assert fus.backend == "fusion"
    # 两后端帧数可差 1（末帧取舍），合并截到较短者，故容差放一帧量级
    assert fus.voiced_ratio >= pyin.voiced_ratio - 0.01
    assert fus.fill_ratio is not None and 0.0 <= fus.fill_ratio <= 1.0
    assert fus.voiced_ratio_pyin == pytest.approx(pyin.voiced_ratio)
    assert fus.voiced_ratio_yin is not None
    assert set(np.unique(fus.frame_source)) <= {0, 1, 2}
    assert (fus.frame_source[fus.voiced] > 0).all()
    assert (fus.frame_source[~fus.voiced] == 0).all()
    with pytest.raises(ValueError):
        estimate_pitches(mix, SR, backend="fusion", center=True, **kw)
    # auto：正常走 pyin；门槛抬到不可能时整首切 yin，两个 ratio 都记录
    auto = estimate_pitches(mix, SR, backend="auto", **kw)
    assert auto.backend == "auto:pyin"
    forced = estimate_pitches(mix, SR, backend="auto", auto_voiced_threshold=0.99, **kw)
    assert forced.backend == "auto:yin"
    assert forced.voiced_ratio_pyin == pytest.approx(pyin.voiced_ratio)
    assert forced.voiced_ratio_yin == pytest.approx(forced.voiced_ratio)


def test_diagnostics_and_frame_source():
    import json

    res = estimate_pitches(_sine(440.0), SR)  # yin 默认
    assert res.conf_threshold == 0.5
    assert res.voiced_ratio_yin == pytest.approx(res.voiced_ratio)
    assert res.voiced_ratio_pyin is None and res.fill_ratio is None
    assert set(np.unique(res.frame_source)) <= {0, 2}
    diag = res.diagnostics
    json.dumps(diag)  # 须可直接进 diagnostics/meta
    assert diag["pitch_backend"] == "yin"
    assert diag["pitch_voiced_ratio"] == pytest.approx(res.voiced_ratio)
    assert diag["pitch_n_voiced"] == int(res.voiced.sum())
    assert diag["pitch_n_frames"] == len(res.midi)
    empty = estimate_pitches(np.zeros(0), SR, backend="fusion")
    assert empty.voiced_ratio == 0.0 and empty.diagnostics["pitch_n_frames"] == 0
    with pytest.raises(ValueError):
        estimate_pitches(_sine(440.0), SR, backend="fusion", fill_conf_threshold=1.5)


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for test in tests:
        test()
        print(f"PASS {test.__name__}")
    print(f"{len(tests)} passed")
