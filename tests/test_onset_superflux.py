"""onset_superflux 合成测试 + 与 onset_band 同混音对比。

由原型 test_superflux_prototype 改名对齐并入（原 5 个测试阈值不变，
strength 断言按并入后的 0-1 归一口径更新），另增来源不进取舍 1 个。
可直接运行（python -m tests.test_onset_superflux），兼容 pytest。
合成信号只查机制不报成绩（真实歌曲校准另行）。
"""
import numpy as np
import pytest

from chartforge import onset_superflux
from chartforge.onset_band import detect_onsets as detect_band
from chartforge.onset_superflux import detect_onsets as detect_sf
from tests.test_onset_band import SR, _match, make_mix


def _report(name, res, truth):
    pairs = _match(res, truth)
    recall = len(pairs) / len(truth)
    precision = len(pairs) / max(len(res), 1)
    src_acc = np.mean([a == b for _, a, b in pairs]) if pairs else 0.0
    errors = np.array([e for e, _, _ in pairs]) * 1000
    print(f"{name}: truth={len(truth)} detected={len(res)} "
          f"recall={recall:.3f} precision={precision:.3f} "
          f"source_acc={src_acc:.3f} bias_median={np.median(errors):.1f}ms "
          f"p90abs={np.percentile(np.abs(errors), 90):.1f}ms")
    return recall, precision, src_acc, np.median(errors)


def test_mix_compare():
    audio, truth = make_mix()
    band = _report("band     ", detect_band(audio, SR), truth)
    sf = _report("superflux", detect_sf(audio, SR), truth)
    # 合成混音上召回不许明显输给 onset_band（单 ODF 拾取的已知代价
    # 是同刻弱事件，容忍 5 个百分点）
    assert sf[0] >= band[0] - 0.05, (sf, band)
    assert sf[1] >= 0.8, sf
    assert sf[2] >= 0.75, sf
    assert abs(sf[3]) <= 10, sf


def _vibrato_tone(freq=440.0, dur=3.0, depth_cents=50, rate=6.0):
    """颤音长音：音高 ±depth_cents、rate Hz 摆动，无新 onset（除起音）。"""
    t = np.arange(int(dur * SR)) / SR
    cents = depth_cents * np.sin(2 * np.pi * rate * t)
    inst_freq = freq * 2.0 ** (cents / 1200.0)
    phase = np.cumsum(inst_freq) / SR * 2 * np.pi
    env = np.minimum(1, t * 50) * np.minimum(1, (dur - t) * 20)
    sig = np.sin(phase) + 0.4 * np.sin(2 * phase) + 0.15 * np.sin(3 * phase)
    return sig * env * 0.5


def test_vibrato_false_peaks():
    # 起音在 0.5s，之后 2.5s 纯颤音：起音之后检出的都是假峰
    audio = np.zeros(int(3.5 * SR))
    tone = _vibrato_tone()
    audio[int(0.5 * SR):int(0.5 * SR) + len(tone)] += tone
    for name, fn in [("band", detect_band), ("superflux", detect_sf)]:
        res = fn(audio, SR)
        false_peaks = int(np.sum(res.times > 0.7))
        print(f"vibrato {name}: detected={len(res)} "
              f"false_after_onset={false_peaks}")
        if name == "superflux":
            assert false_peaks <= 2, false_peaks


def test_click_precision():
    beat = 0.5
    audio = np.zeros(int(10.5 * SR))
    truth_t = [0.5 + i * beat for i in range(20)]
    for t in truth_t:
        i = int(t * SR)
        audio[i:i + 64] += np.hanning(64)
    res = detect_sf(audio, SR)
    pairs = _match(res, [(t, "high") for t in truth_t])
    errors = np.abs([e for e, _, _ in pairs]) * 1000
    print(f"click matched={len(pairs)}/20 max_err={errors.max():.1f}ms")
    assert len(pairs) >= 19
    assert errors.max() < 15


def test_silence_noise_empty_stereo():
    assert len(detect_sf(np.zeros(SR * 2), SR)) == 0
    rng = np.random.default_rng(1)
    res = detect_sf(rng.standard_normal(SR * 2) * 0.1, SR)
    print(f"white noise onsets={len(res)}")
    assert len(res) <= 5
    assert len(detect_sf(np.array([]), SR)) == 0
    audio, _ = make_mix()
    stereo = np.stack([audio, audio * 0.8], axis=1)
    assert len(detect_sf(stereo, SR)) > 40


def test_invalid_params_and_shared_result_type():
    from chartforge.onset_band import OnsetResult as BandResult
    audio, _ = make_mix()
    res = detect_sf(audio, SR)
    assert isinstance(res, BandResult)     # 与 onset_band 同一类
    # 并入改动：strengths 归一 0-1（本曲最大值 = 1），与 onset.py 同口径
    assert np.all(res.strengths >= 0.0)
    assert np.all(res.strengths <= 1.0)
    assert res.strengths.max() == pytest.approx(1.0)
    assert set(res.sources.tolist()) <= {"low", "mid", "high"}
    assert res.band_strengths.shape == (len(res), 3)
    for bad in (lambda: detect_sf(audio, SR, k=-1),
                lambda: detect_sf(np.zeros((100, 2, 2)), SR)):
        try:
            bad()
            raise AssertionError("应报错")
        except ValueError:
            pass




def test_source_weights_do_not_affect_selection():
    # 来源标注只标注、不进取舍：标注权重改到极端，检出集合与
    # times/strengths/coarse 必须逐字不变（只许 sources/band_strengths 变）
    audio, _ = make_mix()
    base = detect_sf(audio, SR)
    saved = onset_superflux.BAND_WEIGHTS
    try:
        onset_superflux.BAND_WEIGHTS = np.array([0.01, 1.0, 100.0])
        alt = detect_sf(audio, SR)
    finally:
        onset_superflux.BAND_WEIGHTS = saved
    assert len(alt) == len(base)
    np.testing.assert_array_equal(alt.times, base.times)
    np.testing.assert_array_equal(alt.strengths, base.strengths)
    np.testing.assert_array_equal(alt.coarse_times, base.coarse_times)

if __name__ == "__main__":
    test_mix_compare()
    test_vibrato_false_peaks()
    test_click_precision()
    test_silence_noise_empty_stereo()
    test_invalid_params_and_shared_result_type()
    test_source_weights_do_not_affect_selection()
    print("all passed")
