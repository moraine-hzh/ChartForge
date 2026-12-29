"""section_detect.py（帧级分级版）测试，源自段落检测原型测试：合成拼接不同密度/音色/能量的段落，验边界误差。

可直接运行（python3 test_section_detect_prototype.py），也兼容 pytest。
"""

import numpy as np

from chartforge.section_detect import (_merge_similar, detect_sections,
                                         snap_to_bars)

SR = 22050
RNG = np.random.default_rng(42)


def _tone(freq, dur, amp, harmonics=1):
    t = np.arange(int(dur * SR)) / SR
    y = sum(np.sin(2 * np.pi * freq * h * t) / h
            for h in range(1, harmonics + 1))
    return amp * y / np.sqrt(sum(1.0 / h ** 2 for h in range(1, harmonics + 1)))  # 等 RMS 归一化


def _section(dur, base, amp, harmonics, beat_hz, noise_amp):
    """一段合成音乐：根音+五度持续音 + 定速鼓点噪声。"""
    y = _tone(base, dur, amp, harmonics) + _tone(base * 1.5, dur,
                                                 amp * 0.6, harmonics)
    step = int(SR / beat_hz)
    for s in range(0, y.size, step):
        seg = RNG.standard_normal(min(800, y.size - s))
        y[s:s + seg.size] += noise_amp * seg * np.exp(
            -np.arange(seg.size) / 150)
    return y


def _boundaries(sections):
    return [s["start_s"] for s in sections[1:]]


def test_four_sections_boundaries_and_levels():
    """疏主歌 -> 密副歌 -> 疏间奏(换调) -> 最密尾杀，边界 10/20/28。"""
    song = np.concatenate([
        _section(10, 220, 0.15, 1, 1, 0.05),
        _section(10, 220, 0.45, 6, 4, 0.30),
        _section(8, 330, 0.18, 2, 1.5, 0.06),
        _section(10, 220, 0.55, 8, 6, 0.40),
    ])
    sections = detect_sections(song, SR)
    bounds = _boundaries(sections)
    print("检出段落:", sections)
    assert len(bounds) == 3, f"应检出 3 个边界，实际 {bounds}"
    for got, want in zip(bounds, [10.0, 20.0, 28.0]):
        assert abs(got - want) < 1.5, f"边界 {got} 偏离真值 {want} 超过 1.5s"
    levels = [s["energy_level"] for s in sections]
    # 副歌/尾杀能量等级应高于主歌/间奏，尾杀最高
    assert levels[1] > levels[0] and levels[3] > levels[2]
    assert levels[3] == max(levels)
    # 密度倍率随等级单调
    mults = [s["density_multiplier"] for s in sections]
    assert mults[3] > mults[0]


def test_energy_only_change():
    """同音色同调，只变响变密（典型主歌->副歌），靠能量对比曲线检出。"""
    song = np.concatenate([
        _section(12, 262, 0.12, 3, 1, 0.04),
        _section(12, 262, 0.50, 3, 4, 0.35),
    ])
    sections = detect_sections(song, SR)
    bounds = _boundaries(sections)
    print("能量突变检出:", sections)
    assert len(bounds) == 1 and abs(bounds[0] - 12.0) < 1.5, bounds
    assert sections[1]["energy_level"] > sections[0]["energy_level"]


def test_homogeneous_no_false_boundary():
    """全程同纹理不应切出假段落。"""
    song = _section(30, 220, 0.3, 4, 2, 0.15)
    sections = detect_sections(song, SR)
    print("同质检出:", sections)
    assert len(sections) == 1, sections


def test_silence_and_short():
    """静音不崩、极短音频返回单段、空音频返回空列表。"""
    silence = np.zeros(SR * 20)
    sections = detect_sections(silence, SR)
    assert len(sections) == 1
    short = _section(3, 220, 0.3, 2, 2, 0.1)
    assert len(detect_sections(short, SR)) == 1
    assert detect_sections(np.zeros(0), SR) == []


def test_stereo_input():
    """立体声 (n, 2) 输入结果应与单声道一致量级，不崩不减半。"""
    mono = np.concatenate([
        _section(10, 220, 0.15, 1, 1, 0.05),
        _section(10, 220, 0.45, 6, 4, 0.30),
    ])
    stereo = np.column_stack([mono, mono])
    bounds = _boundaries(detect_sections(stereo, SR))
    assert len(bounds) == 1 and abs(bounds[0] - 10.0) < 1.5, bounds


def _verse(dur=10):
    return _section(dur, 220, 0.15, 1, 1, 0.05)


def _chorus(dur=10):
    return _section(dur, 220, 0.45, 6, 4, 0.30)


def test_gradual_transition():
    """4 秒 crossfade 与 6 秒 build-up：边界应落在过渡区间内。"""
    v, c = _verse(14), _chorus(14)
    fade = np.linspace(0, 1, 4 * SR)
    song = np.concatenate([v[:10 * SR],
                           v[10 * SR:] * (1 - fade) + c[:4 * SR] * fade,
                           c[4 * SR:]])
    bounds = _boundaries(detect_sections(song, SR))
    print("crossfade 检出:", bounds)
    assert len(bounds) == 1 and 9.0 <= bounds[0] <= 15.0, bounds

    v, c = _verse(10), _chorus(16)
    ramp = c[:6 * SR] * np.linspace(0.15, 1, 6 * SR)
    bounds = _boundaries(detect_sections(
        np.concatenate([v, ramp, c[6 * SR:]]), SR))
    print("build-up 检出:", bounds)
    assert len(bounds) == 1 and 9.0 <= bounds[0] <= 17.0, bounds


def test_repeated_chorus_same_level():
    """主歌-副歌-主歌-副歌：两次副歌（及两次主歌）等级应一致。"""
    song = np.concatenate([_verse(), _chorus(), _verse(), _chorus()])
    sections = detect_sections(song, SR)
    print("重复副歌检出:", sections)
    assert len(sections) == 4, sections
    levels = [s["energy_level"] for s in sections]
    assert levels[1] == levels[3], levels
    assert levels[0] == levels[2], levels
    assert levels[1] > levels[0]


def test_short_intro_4s():
    """4 秒短 intro 应能检出（边界 4 / 14）。"""
    intro = _section(4, 440, 0.1, 1, 0.5, 0.02)
    song = np.concatenate([intro, _verse(), _chorus()])
    bounds = _boundaries(detect_sections(song, SR))
    print("短 intro 检出:", bounds)
    assert len(bounds) == 2, bounds
    assert abs(bounds[0] - 4.0) < 1.5 and abs(bounds[1] - 14.0) < 1.5


def test_fade_out_no_false_section():
    """同质曲结尾 8 秒 fade out 不应切出假的低能量段。"""
    song = _section(24, 220, 0.4, 4, 3, 0.2)
    song[16 * SR:] *= np.linspace(1, 0, 8 * SR)
    sections = detect_sections(song, SR)
    print("fade out 检出:", sections)
    assert len(sections) == 1, sections
    # 主歌-副歌-fade：只应有 10 秒一处边界
    c = _chorus(16)
    c[10 * SR:] *= np.linspace(1, 0, 6 * SR)
    bounds = _boundaries(detect_sections(np.concatenate([_verse(), c]), SR))
    assert len(bounds) == 1 and abs(bounds[0] - 10.0) < 1.5, bounds


def test_snap_to_bars():
    """边界吸附小节线：180BPM 一小节 1.333s，offset 0.2。"""
    sections = [
        {"start_s": 0.0, "end_s": 10.1, "energy_level": 2},
        {"start_s": 10.1, "end_s": 20.3, "energy_level": 4},
        {"start_s": 20.3, "end_s": 30.0, "energy_level": 2},
    ]
    snapped = snap_to_bars(sections, bpm=180, offset_s=0.2)
    print("吸附结果:", snapped)
    bar = 60 / 180 * 4
    for sec in snapped[1:]:
        k = (sec["start_s"] - 0.2) / bar
        assert abs(k - round(k)) < 1e-3, sec  # 时间保留 3 位小数
    assert snapped[0]["start_s"] == 0.0 and snapped[-1]["end_s"] == 30.0
    assert sections[0]["end_s"] == 10.1  # 原列表不被改
    # max_shift 太小则保留原边界
    kept = snap_to_bars(sections, bpm=180, offset_s=0.2, max_shift_s=0.05)
    assert kept[1]["start_s"] == 10.1
    assert snap_to_bars([], bpm=180) == []


def test_levels_not_polarized():
    """段间能量差中等时等级不应拉成 1/5 两极（E2E 回归）。"""
    song = np.concatenate([
        _section(12, 220, 0.20, 3, 2, 0.10),
        _section(12, 220, 0.35, 4, 3, 0.18),
    ])
    sections = detect_sections(song, SR)
    print("中差等级检出:", sections)
    assert len(sections) == 2, sections
    levels = [s["energy_level"] for s in sections]
    assert levels[1] > levels[0], levels
    assert not (levels[0] == 1 and levels[1] == 5), levels


def test_quiet_outro_kept():
    """真·安静 outro（低 10dB 以上）不被 fade 规则并掉。"""
    outro = _section(8, 220, 0.03, 1, 0.5, 0.01)
    outro[int(6 * SR):] *= np.linspace(1, 0, len(outro) - int(6 * SR))
    song = np.concatenate([_verse(), _chorus(), outro])
    sections = detect_sections(song, SR)
    print("安静 outro 检出:", sections)
    bounds = _boundaries(sections)
    assert any(abs(b - 20.0) < 1.5 for b in bounds), bounds
    assert sections[-1]["energy_level"] < sections[-2]["energy_level"]


def test_merge_similar_adjacent():
    """能量分接近且音色相同的相邻段合并；能量差大的不合并。"""
    fr = 10.0
    n = 300
    features = np.tile(np.arange(36, dtype=float), (n, 1))
    energy_db = np.concatenate([np.full(100, -20.0), np.full(100, -19.0),
                                np.full(100, -8.0)])
    flux = np.full(n, 0.2)
    bounds = _merge_similar([0.0, 10.0, 20.0, 30.0], features,
                            energy_db, flux, fr)
    assert bounds == [0.0, 20.0, 30.0], bounds


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"PASS {name}")
    print("全部测试通过")
