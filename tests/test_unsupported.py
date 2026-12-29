"""unsupported.py 合成信号测试。

全部真值构造时已知：恒速直网格应 supported；变速（阶跃/渐快）、
rubato、swing、三连网格、非 4/4 应标 unsupported 且 code 对得上；
偶发三连只 warning；证据不足 inconclusive。另验：不修改输入、
报告可 JSON 序列化、raise_if_unsupported 防静默吸附、音频入口。
"""

import json

import numpy as np
import pytest

from chartforge.unsupported import (
    UnsupportedMusicError,
    detect_unsupported,
    detect_unsupported_from_audio,
    raise_if_unsupported,
)

SR = 22050


def make_seq(beat_times, offs=(0.5,), accent=4, beat_w=0.8, off_w=0.5,
             bar_w=1.0, jitter_s=0.0, seed=0):
    """拍点 + 拍内 offbeat 的合成 onset 序列。offs 是拍内相位。"""
    bt = np.asarray(beat_times, dtype=float)
    t, w = [], []
    for i, b in enumerate(bt):
        t.append(b)
        w.append(bar_w if i % accent == 0 else beat_w)
        if i + 1 < len(bt):
            for o in offs:
                t.append(b + o * (bt[i + 1] - b))
                w.append(off_w)
    t, w = np.asarray(t), np.asarray(w)
    if jitter_s:
        rng = np.random.default_rng(seed)
        t = t + rng.normal(0.0, jitter_s, t.size)
    order = np.argsort(t)
    return t[order], w[order]


def straight_beats(n=48, bpm=120.0, start=0.5):
    return start + np.arange(n) * (60.0 / bpm)


# ---------------------------------------------------------------- 支持侧

def test_straight_4_4_supported_given_bpm():
    t, w = make_seq(straight_beats(), beat_w=0.75, jitter_s=0.005)
    r = detect_unsupported(t, w, bpm=120.0, offset_s=0.5)
    assert r.status == "supported"
    assert r.supported is True
    assert r.findings == []
    assert r.n_beats_tracked == 48


def test_straight_4_4_supported_auto_bpm_offset():
    t, w = make_seq(straight_beats(), beat_w=0.75, jitter_s=0.005)
    r = detect_unsupported(t, w)
    assert r.status == "supported"
    assert r.bpm_source == "estimated"
    assert r.bpm_used == pytest.approx(120.0, abs=2.0)


def test_straight_sixteenths_not_swing_or_triplet():
    t, w = make_seq(straight_beats(), offs=(0.25, 0.5, 0.75),
                    beat_w=0.85, off_w=0.45)
    r = detect_unsupported(t, w, bpm=120.0, offset_s=0.5)
    assert r.status == "supported"
    assert "swing" not in r.codes and "triplet_grid" not in r.codes


def test_4_4_beat3_accent_not_non_4_4():
    bt = straight_beats()
    t, w = [], []
    for i, b in enumerate(bt):
        t.append(b)
        w.append([1.0, 0.55, 0.85, 0.55][i % 4])
        t.append(b + 0.25)
        w.append(0.45)
    r = detect_unsupported(np.array(t), np.array(w), bpm=120.0, offset_s=0.5)
    assert r.status == "supported"
    assert "non_4_4" not in r.codes


def test_dropped_onsets_still_supported():
    rng = np.random.default_rng(7)
    t, w = make_seq(straight_beats(), jitter_s=0.004)
    keep = rng.random(t.size) > 0.25
    r = detect_unsupported(t[keep], w[keep], bpm=120.0, offset_s=0.5)
    assert r.status == "supported"


# ---------------------------------------------------------------- 变速/rubato

def test_tempo_step_change_unsupported():
    bt = np.concatenate([0.5 + np.arange(24) * 0.5,
                         0.5 + 24 * 0.5 + np.arange(24) * 0.4])  # 120 -> 150
    t, w = make_seq(bt)
    r = detect_unsupported(t, w, bpm=120.0, offset_s=0.5)
    assert r.status == "unsupported"
    assert r.supported is False
    f = r.findings[0]
    assert f.code == "tempo_change" and f.severity == "unsupported"
    assert f.evidence["kind"] == "step"
    assert f.evidence["bpm_before"] == pytest.approx(120.0, abs=3.0)
    assert f.evidence["bpm_after"] == pytest.approx(150.0, abs=3.0)


def test_tempo_drift_unsupported():
    per = np.linspace(0.5, 60.0 / 138.0, 48)  # 120 -> 138 渐快
    bt = 0.5 + np.concatenate([[0.0], np.cumsum(per[:-1])])
    t, w = make_seq(bt)
    r = detect_unsupported(t, w, bpm=120.0, offset_s=0.5)
    assert r.status == "unsupported"
    f = [f for f in r.findings if f.code == "tempo_change"][0]
    assert f.evidence["kind"] == "drift"
    assert f.evidence["trend_pct"] > 6.0


def test_rubato_unsupported_not_tempo_change():
    per = 0.5 * (1.0 + 0.12 * np.sin(2 * np.pi * np.arange(64) / 16.0))
    bt = 0.5 + np.concatenate([[0.0], np.cumsum(per[:-1])])
    t, w = make_seq(bt)
    r = detect_unsupported(t, w, bpm=120.0, offset_s=0.5)
    assert r.status == "unsupported"
    assert "rubato" in r.codes
    assert "tempo_change" not in r.codes
    f = [f for f in r.findings if f.code == "rubato"][0]
    assert f.evidence["range_pct"] > 9.0


# ---------------------------------------------------------------- swing/三连

@pytest.mark.parametrize("phase", [0.62, 2.0 / 3.0])
def test_swing_unsupported(phase):
    t, w = make_seq(straight_beats(), offs=(phase,), beat_w=0.85, off_w=0.55)
    r = detect_unsupported(t, w, bpm=120.0, offset_s=0.5)
    assert r.status == "unsupported"
    f = [f for f in r.findings if f.code == "swing"][0]
    assert f.evidence["offbeat_phase_median"] == pytest.approx(phase, abs=0.03)
    assert "triplet_grid" not in r.codes  # 只有延迟位、没有 1/3 位，不是三连


def test_triplet_grid_unsupported():
    t, w = make_seq(straight_beats(), offs=(1.0 / 3.0, 2.0 / 3.0),
                    beat_w=0.9, off_w=0.55)
    r = detect_unsupported(t, w, bpm=120.0, offset_s=0.5)
    assert r.status == "unsupported"
    assert "triplet_grid" in r.codes
    assert "swing" not in r.codes
    assert r.n_beats_tracked == 48  # 跟踪器不能把三连位当拍点（180 BPM 假拍）


def test_occasional_triplet_fill_is_warning_only():
    bt = straight_beats()
    t, w = make_seq(bt, beat_w=0.85)
    extra_t, extra_w = [], []
    for i in range(8, 12):  # 4 拍三连填充，其余直八分
        for o in (1.0 / 3.0, 2.0 / 3.0):
            extra_t.append(bt[i] + o * 0.5)
            extra_w.append(0.5)
    t = np.concatenate([t, extra_t])
    w = np.concatenate([w, extra_w])
    order = np.argsort(t)
    r = detect_unsupported(t[order], w[order], bpm=120.0, offset_s=0.5)
    assert r.status == "supported"
    assert r.codes == ["triplet_occasional"]
    assert r.findings[0].severity == "warning"


# ---------------------------------------------------------------- 非 4/4

@pytest.mark.parametrize("accent", [3, 5])
def test_non_4_4_unsupported(accent):
    t, w = make_seq(straight_beats(60), accent=accent, beat_w=0.55)
    r = detect_unsupported(t, w, bpm=120.0, offset_s=0.5)
    assert r.status == "unsupported"
    f = [f for f in r.findings if f.code == "non_4_4"][0]
    assert f.evidence["beats_per_bar_candidate"] == accent


def test_non_4_4_auto_bpm():
    t, w = make_seq(straight_beats(), accent=3, beat_w=0.55)
    r = detect_unsupported(t, w)
    assert r.status == "unsupported"
    assert "non_4_4" in r.codes


# ---------------------------------------------------------------- 报告语义

def test_insufficient_evidence_inconclusive():
    r = detect_unsupported(np.arange(8) * 0.5 + 0.5, np.ones(8),
                           bpm=120.0, offset_s=0.5)
    assert r.status == "inconclusive"
    assert r.supported is None
    assert detect_unsupported([], []).status == "inconclusive"


def test_input_not_modified_and_report_jsonable():
    t, w = make_seq(straight_beats(), offs=(2.0 / 3.0,), beat_w=0.85)
    t0, w0 = t.copy(), w.copy()
    r = detect_unsupported(t, w, bpm=120.0, offset_s=0.5)
    assert np.array_equal(t, t0) and np.array_equal(w, w0)
    assert r.diagnostics["quantized"] is False
    payload = json.loads(json.dumps(r.to_dict(), ensure_ascii=False))
    assert payload["status"] == "unsupported"
    assert payload["findings"][0]["code"] == "swing"
    assert "swing" in payload["summary_zh"]


def test_raise_if_unsupported_blocks_silent_snap():
    t, w = make_seq(straight_beats(), offs=(2.0 / 3.0,), beat_w=0.85)
    r = detect_unsupported(t, w, bpm=120.0, offset_s=0.5)
    with pytest.raises(UnsupportedMusicError) as exc:
        raise_if_unsupported(r)
    assert exc.value.report is r
    ok_t, ok_w = make_seq(straight_beats())
    ok = detect_unsupported(ok_t, ok_w, bpm=120.0, offset_s=0.5)
    assert raise_if_unsupported(ok) is ok


def test_invalid_inputs_raise():
    with pytest.raises(ValueError):
        detect_unsupported([1.0, 2.0], [1.0])
    with pytest.raises(ValueError):
        detect_unsupported([1.0, 2.0], [1.0, 1.0], bpm=0.0)


# ---------------------------------------------------------------- 音频入口

def _click_audio(t, w, duration_s=26.0):
    y = np.zeros(int(duration_s * SR))
    tt = np.arange(int(0.03 * SR)) / SR
    click = np.sin(2 * np.pi * 1000.0 * tt) * np.exp(-tt / 0.004)
    for ti, wi in zip(t, w):
        i = int(ti * SR)
        y[i:i + len(click)] += wi * click
    return y


@pytest.mark.parametrize("offs,want_status,want_code", [
    ((0.5,), "supported", None),
    ((2.0 / 3.0,), "unsupported", "swing"),
    ((1.0 / 3.0, 2.0 / 3.0), "unsupported", "triplet_grid"),
])
def test_from_audio_click_signal(offs, want_status, want_code):
    t, w = make_seq(straight_beats(), offs=offs, beat_w=0.85, off_w=0.55)
    r = detect_unsupported_from_audio(_click_audio(t, w), SR,
                                      bpm=120.0, offset_s=0.5)
    assert r.status == want_status
    if want_code:
        assert want_code in r.codes
    assert r.diagnostics["onset_detector"].endswith("detect_onsets")
