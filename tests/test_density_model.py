"""密度目标模型 + 峰值尺单一来源测试（阶段 6 遗留修复 G）。

钉住：峰值尺分难度表与 note_select/generator_skeleton 副本同值
（那两处改 import density_model 前靠本测试防漂移）、NPS 锚点与
note_select 参数表同值、歌曲特征可算且退化输入不编造、密度因子
钳制与难度收缩、evaluate_chart 峰值双报口径。
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT / "scripts", ROOT / "src"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
import evaluate_chart as ev  # noqa: E402
from chartforge import density_model as dm  # noqa: E402


def test_peak_ruler_matches_generation_copies():
    # 生成侧两份副本（E 路文件）与单一来源同值，改一处须同步
    from chartforge import generator_skeleton as gs
    from chartforge import note_select as ns
    assert dm.PEAK_ABS_CAP == ns.PEAK_ABS_CAP == gs.PEAK_ABS_CAP
    assert dm.PEAK_MEAN_MULT == ns.PEAK_MEAN_MULT == gs.PEAK_MEAN_MULT
    assert dm.PEAK_WINDOW_S == ns.PEAK_WINDOW_S == 2.0
    # EX/SP 绝对上限已脱离旧尺 10.0（阶段 5 反哺轮 O）
    assert dm.PEAK_ABS_CAP["EXPERT"] == 11.5
    assert dm.PEAK_ABS_CAP["SPECIAL"] == 13.0


def test_peak_cap_nps_formula_and_errors():
    assert dm.peak_cap_nps("EXPERT", 5.0) == pytest.approx(9.0)   # 5*1.8
    assert dm.peak_cap_nps("EXPERT", 8.0) == pytest.approx(11.5)  # 绝对上限
    assert dm.peak_cap_nps("EASY", 1.0) == pytest.approx(2.4)     # 倍率 2.4
    assert dm.peak_cap_nps("special", 8.0) == pytest.approx(13.0)
    assert dm.peak_cap_legacy(8.0) == pytest.approx(10.0)         # 旧尺顶格
    with pytest.raises(ValueError):
        dm.peak_cap_nps("NOPE", 5.0)
    with pytest.raises(ValueError):
        dm.peak_cap_nps("EXPERT", -1.0)


def test_nps_anchor_matches_note_select_params():
    from chartforge.note_select import DIFFICULTIES
    for diff, (lo, hi) in dm.NPS_ANCHOR_INTERVAL.items():
        assert DIFFICULTIES[diff].nps_lo == pytest.approx(lo)
        assert DIFFICULTIES[diff].nps_hi == pytest.approx(hi)
    # evaluate 侧不再自带一份（阶段 4 的 EASY (0.7,1.4) 已漂移）
    assert ev.NPS_TARGET is dm.NPS_ANCHOR_INTERVAL
    assert ev.NPS_TARGET["EASY"] == (0.8, 1.5)


def _synthetic_candidates(n_bars=32):
    cands = []
    for bar in range(n_bars):
        chorus = bar >= n_bars // 2
        steps = 8 if chorus else 4  # 副歌 8 分、主歌 4 分
        for i in range(steps):
            beat = bar * 4 + i * (4.0 / steps)
            cands.append({"beat": beat,
                          "strength": 0.9 if i % 2 == 0 else 0.4,
                          "pitch": 60 + (i % 5),
                          "sustain_beats": 1.0 if i == 0 else 0.0,
                          "centroid": 0.6})
    return cands


def test_song_features_synthetic():
    cands = _synthetic_candidates()
    sections = [{"start_s": 0.0, "end_s": 48.0, "energy_level": 2,
                 "density_multiplier": 0.75},
                {"start_s": 48.0, "end_s": 96.0, "energy_level": 5,
                 "density_multiplier": 1.15}]
    f = dm.song_features(cands, sections, bpm=120.0, duration_s=96.0,
                         diagnostics={"pitch_voiced_ratio": 0.4,
                                      "n_low_peaks": 384,
                                      "n_hcdf_peaks": 96})
    assert f.n_candidates == len(cands)
    assert f.cand_per_beat == pytest.approx(len(cands) / 192.0)
    assert f.chorus_share == pytest.approx(0.5)
    assert f.low_share == pytest.approx(0.5)
    assert f.section_contrast > 0
    assert f.frac_on_beat > f.frac_16th
    assert f.voiced_ratio == pytest.approx(0.4)
    assert f.low_peaks_per_beat == pytest.approx(2.0)
    assert 0.0 < f.active_share <= 1.0


def test_song_features_degenerate_returns_zero_and_scale_one():
    f = dm.song_features([], [], bpm=120.0, duration_s=60.0)
    assert f.n_candidates == 0
    assert dm.density_scale_for("EXPERT", f) == 1.0
    f2 = dm.song_features(_synthetic_candidates(4), [], bpm=0, duration_s=0)
    assert dm.density_scale_for("HARD", f2) == 1.0
    with pytest.raises(ValueError):
        dm.density_scale_for("NOPE", f)


def test_density_scale_shrink_and_clamp(monkeypatch):
    # 用假系数验机制（真系数由校准拟合，见 density_model 注释）：
    # 难度收缩使低档因子更靠近 1，钳制 [0.80, 1.35]
    monkeypatch.setattr(dm, "COEF", {"cand_per_beat": 0.5})
    monkeypatch.setattr(dm, "FEATURE_CENTER", {"cand_per_beat": 1.0})
    monkeypatch.setattr(dm, "FEATURE_SCALE", {"cand_per_beat": 0.5})
    monkeypatch.setattr(dm, "INTERCEPT", 0.0)
    dense = dm.SongFeatures(bpm=160.0, duration_s=200.0,
                            n_candidates=1000, cand_per_beat=2.0)
    assert dm.density_scale_for("EXPERT", dense) == pytest.approx(dm.SCALE_HI)
    sparse = dm.SongFeatures(bpm=160.0, duration_s=200.0,
                             n_candidates=100, cand_per_beat=0.2)
    assert dm.density_scale_for("EXPERT", sparse) == pytest.approx(dm.SCALE_LO)
    mid = dm.SongFeatures(bpm=160.0, duration_s=200.0,
                          n_candidates=500, cand_per_beat=1.25)
    # 现行系数五档同因子（难度收缩经 LOSO 否决，见 density_model
    # COEF 注释）；机制本身用 monkeypatch 验
    assert dm.density_scale_for("EASY", mid) == \
        dm.density_scale_for("EXPERT", mid)
    monkeypatch.setattr(dm, "DIFF_SHRINK",
                        {**dm.DIFF_SHRINK, "EASY": 0.55})
    s_easy = dm.density_scale_for("EASY", mid)
    s_ex = dm.density_scale_for("EXPERT", mid)
    assert 1.0 < s_easy < s_ex
    assert math.log(s_easy) == pytest.approx(0.55 * math.log(s_ex))
    # 缺失特征（None）按中心值计，不编造、不抛错
    monkeypatch.setattr(dm, "COEF", {"voiced_ratio": -1.0})
    monkeypatch.setattr(dm, "FEATURE_CENTER", {"voiced_ratio": 0.3})
    monkeypatch.setattr(dm, "FEATURE_SCALE", {"voiced_ratio": 0.1})
    assert dm.density_scale_for("EXPERT", mid) == pytest.approx(1.0)


def test_evaluate_peak_unified_ruler_dual_basis():
    # 构造 EXPERT 谱：均值约 5.1 NPS、峰值 10.0（旧尺约 9.2 会
    # 判超；统一尺 budget 基数上限 11.37 应判过，实际均值基数
    # min(11.5, 5*1.8)=9 诊断判超——双报口径同时出现）
    notes = [{"time_ms": i * 200.0, "lane": i % 7, "type": "tap"}
             for i in range(500)]  # 100s 跨度约 5 NPS，峰值 5
    burst = [{"time_ms": 50100.0 + i * 200.0, "lane": i % 7, "type": "tap"}
             for i in range(10)]  # 与骨架错开半格，2s 窗 20 个 -> 峰值 10.0
    meta = {"difficulty": "EXPERT", "bpm": 160,
            "budget": {"mean_nps": 6.32, "peak_cap_nps": 11.37}}
    rep = ev.evaluate(meta, notes + burst,
                      ref_stats={"note_count": 506, "duration_s": 100.0,
                                 "difficulty": "EXPERT"})
    assert "统一峰值尺上限 min(11.5, 均值×1.8)=11.37，budget 目标均值基数） ✓" in rep
    assert "峰值形状诊断（实际均值基数）" in rep
    assert "旧尺 min(10, 均值×1.8)" in rep
    # 无 budget 时退到实际均值基数并标注
    rep2 = ev.evaluate({"difficulty": "EXPERT", "bpm": 160}, notes + burst,
                       ref_stats={"note_count": 506, "duration_s": 100.0,
                                  "difficulty": "EXPERT"})
    assert "实际均值基数（meta 无 budget）" in rep2


def test_density_metrics_peak_fields():
    notes = [{"time_ms": i * 200.0, "lane": i % 7, "type": "tap"}
             for i in range(101)]  # 跨度 20s，均值 5.05，峰值 5.0
    dmtr = ev.density_metrics(notes, difficulty="EXPERT")
    assert dmtr["peak_strict_nps"] == pytest.approx(5.0)
    assert dmtr["peak_cap_nps"] == pytest.approx(min(11.5, 5.05 * 1.8))
    assert dmtr["peak_pass"] is True
    assert dmtr["peak_mean_ratio"] == pytest.approx(5.0 / 5.05)
    assert dmtr["peak_cap_legacy_nps"] == pytest.approx(min(10.0, 5.05 * 1.8))
    # 难度未知不猜档位：cap 为 None，峰值本身仍报
    dmtr2 = ev.density_metrics(notes)
    assert dmtr2["peak_cap_nps"] is None and dmtr2["peak_pass"] is None
    assert dmtr2["peak_strict_nps"] == pytest.approx(5.0)
