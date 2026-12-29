"""onset_band 合成测试：鼓+旋律+贝斯+镲混音，测召回/来源/偏差。

由原型 test_onset_prototype 改名对齐并入（原 4 个测试阈值不变），
另增 strength 归一、来源不进取舍、参数校验 3 个测试。
合成信号只查机制不报成绩（真实歌曲校准另行）。
可直接运行（python -m tests.test_onset_band），兼容 pytest。
"""
import numpy as np
import pytest

from chartforge import onset_band
from chartforge.onset_band import detect_onsets

SR = 22050


def _kick(dur=0.25):
    t = np.arange(int(dur * SR)) / SR
    freq = 120 * np.exp(-t * 30) + 45
    phase = np.cumsum(freq) / SR * 2 * np.pi
    return np.sin(phase) * np.exp(-t * 18) * 0.9


def _bass(freq, dur=0.4):
    t = np.arange(int(dur * SR)) / SR
    sig = sum(np.sin(2 * np.pi * freq * h * t) / h for h in (1, 2, 3))
    env = np.minimum(1, t * 200) * np.exp(-t * 4)
    return sig * env * 0.35


def _melody(freq, dur=0.35):
    t = np.arange(int(dur * SR)) / SR
    sig = np.sin(2 * np.pi * freq * t) + 0.4 * np.sin(4 * np.pi * freq * t)
    env = np.minimum(1, t * 300) * np.exp(-t * 3)
    return sig * env * 0.4


def _hat(dur=0.06, rng=None):
    rng = rng or np.random.default_rng(0)
    noise = rng.standard_normal(int(dur * SR))
    # 简单高通：差分
    hp = np.diff(noise, prepend=0)
    t = np.arange(len(hp)) / SR
    return hp * np.exp(-t * 120) * 0.25


def make_mix():
    """180 BPM、8 小节：底鼓正拍、镲 8 分、贝斯跟根音、旋律 8 分音阶。

    返回 (audio, truth) truth 为 [(time, source)]，同刻多来源只记
    最强者（底鼓 > 旋律 > 贝斯 > 镲），与合并标注口径一致。
    """
    rng = np.random.default_rng(42)
    bpm = 180
    beat = 60 / bpm
    dur = beat * 4 * 8 + 0.5
    audio = np.zeros(int(dur * SR))
    truth = {}

    def add(sig, t, source, priority):
        i = int(t * SR)
        j = min(len(audio), i + len(sig))
        audio[i:j] += sig[: j - i]
        key = round(t, 3)
        if key not in truth or priority > truth[key][1]:
            truth[key] = (source, priority)

    scale = [440, 494, 523, 587, 659, 587, 523, 494]
    roots = [55, 55, 65.4, 49]
    for bar in range(8):
        for b in range(4):
            t = (bar * 4 + b) * beat
            add(_kick(), t, "low", 4)
            add(_bass(roots[bar % 4]), t, "low", 2)
            add(_hat(rng=rng), t, "high", 1)
            add(_melody(scale[(bar * 4 + b) % 8]), t, "mid", 3)
            t8 = t + beat / 2
            add(_hat(rng=rng), t8, "high", 1)
            add(_melody(scale[(bar * 4 + b + 4) % 8] * 1.5), t8, "mid", 3)
    truth_list = sorted((t, s) for t, (s, _) in truth.items())
    return audio, truth_list


def _match(detected, truth, tol=0.05):
    """一对一贪心匹配，返回 (命中数, [(误差, 真来源, 检来源)])。"""
    used = set()
    pairs = []
    for tt, ts in truth:
        best, best_err = None, tol
        for i, dt in enumerate(detected.times):
            if i in used:
                continue
            err = abs(dt - tt)
            if err <= best_err:
                best, best_err = i, err
        if best is not None:
            used.add(best)
            pairs.append((detected.times[best] - tt, ts,
                          detected.sources[best]))
    return pairs


def test_mix_recall_source_bias():
    audio, truth = make_mix()
    res = detect_onsets(audio, SR)
    pairs = _match(res, truth)
    recall = len(pairs) / len(truth)
    precision = len(pairs) / max(len(res), 1)
    src_acc = np.mean([a == b for _, a, b in pairs])
    errors = np.array([e for e, _, _ in pairs]) * 1000
    print(f"truth={len(truth)} detected={len(res)} recall={recall:.3f} "
          f"precision={precision:.3f} source_acc={src_acc:.3f}")
    print(f"bias mean={errors.mean():.1f}ms median={np.median(errors):.1f}ms "
          f"p90abs={np.percentile(np.abs(errors), 90):.1f}ms")
    assert recall >= 0.85, recall
    assert precision >= 0.8, precision
    assert src_acc >= 0.75, src_acc
    assert abs(np.median(errors)) <= 10, np.median(errors)


def test_click_precision():
    # 纯 click：120 BPM，精修后误差应 < 10ms
    beat = 0.5
    audio = np.zeros(int(10.5 * SR))
    truth_t = [0.5 + i * beat for i in range(20)]
    for t in truth_t:
        i = int(t * SR)
        audio[i:i + 64] += np.hanning(64)
    res = detect_onsets(audio, SR)
    pairs = _match(res, [(t, "high") for t in truth_t])
    errors = np.abs([e for e, _, _ in pairs]) * 1000
    print(f"click matched={len(pairs)}/20 max_err={errors.max():.1f}ms")
    assert len(pairs) >= 19
    assert errors.max() < 15


def test_silence_and_noise():
    res = detect_onsets(np.zeros(SR * 2), SR)
    assert len(res) == 0
    rng = np.random.default_rng(1)
    res = detect_onsets(rng.standard_normal(SR * 2) * 0.1, SR)
    print(f"white noise onsets={len(res)}")
    assert len(res) <= 5


def test_empty_and_stereo():
    assert len(detect_onsets(np.array([]), SR)) == 0
    audio, _ = make_mix()
    stereo = np.stack([audio, audio * 0.8], axis=1)
    res = detect_onsets(stereo, SR)
    assert len(res) > 40




def test_strengths_normalized_0_1():
    # 并入改动：strengths 归一 0-1（本曲最大值 = 1），与 onset.py 同口径
    audio, _ = make_mix()
    res = detect_onsets(audio, SR)
    assert len(res) > 0
    assert np.all(res.strengths >= 0.0)
    assert np.all(res.strengths <= 1.0)
    assert res.strengths.max() == pytest.approx(1.0)
    # 字段形状/取值域：times 升序、sources 只取三频带、band_strengths (N,3)
    assert np.all(np.diff(res.times) >= 0)
    assert set(res.sources.tolist()) <= {"low", "mid", "high"}
    assert res.band_strengths.shape == (len(res), 3)
    assert res.coarse_times.shape == res.times.shape


def test_source_weights_do_not_affect_selection():
    # 来源标注只标注、不进取舍：把标注权重改到极端，检出集合与
    # times/strengths/coarse 必须逐字不变（只许 sources/band_strengths 变）
    audio, _ = make_mix()
    base = detect_onsets(audio, SR)
    saved = onset_band.BAND_WEIGHTS
    try:
        onset_band.BAND_WEIGHTS = np.array([100.0, 1.0, 0.01])
        alt = detect_onsets(audio, SR)
    finally:
        onset_band.BAND_WEIGHTS = saved
    assert len(alt) == len(base)
    np.testing.assert_array_equal(alt.times, base.times)
    np.testing.assert_array_equal(alt.strengths, base.strengths)
    np.testing.assert_array_equal(alt.coarse_times, base.coarse_times)


def test_invalid_params():
    audio, _ = make_mix()
    with pytest.raises(ValueError):
        detect_onsets(audio, SR, k=-1)
    with pytest.raises(ValueError):
        detect_onsets(audio, SR, min_interval_s=0)
    with pytest.raises(ValueError):
        detect_onsets(np.zeros((100, 2, 2)), SR)

if __name__ == "__main__":
    test_mix_recall_source_bias()
    test_click_precision()
    test_silence_and_noise()
    test_empty_and_stereo()
    test_strengths_normalized_0_1()
    test_source_weights_do_not_affect_selection()
    test_invalid_params()
    print("all passed")
