"""阶段 6 遗留 F：声部仲裁 + 重复段复现接主线（chart.py）。

合成 AnalysisResult 直构（不经音频分析）：四段各 16 拍，
A / B / A' / C，A 与 A' 候选指纹完全相同、B/C 不同。
断言 meta 状态、标签派生、exact/镜像复现与相似度、开关与
无源标签优雅降级。合成信号只验接线，不代表真实歌曲结论。
"""
from __future__ import annotations

import json

import numpy as np
import pytest

from chartforge.beat import BeatGrid
from chartforge.chart import (
    AnalysisResult,
    ChartConfig,
    _derive_repeat_groups,
    _derive_voice_labels,
    _voice_strength_offsets,
    generate_chart,
)
from chartforge.select import Candidate

BPM = 120.0
BEAT_S = 60.0 / BPM
SECTION_BEATS = 16
N_SECTIONS = 4
DURATION_S = SECTION_BEATS * N_SECTIONS * BEAT_S  # 32 s


def _section_candidates(start_beat: float, kind: str) -> list[Candidate]:
    cands = []
    scale = [69, 72, 74, 76, 74, 72, 69, 67]
    for k in range(SECTION_BEATS * 2):  # 每 0.5 拍一个候选
        beat = start_beat + k * 0.5
        if kind in ("A", "A2"):
            if k % 2 == 0:  # 正拍旋律（有音高）
                cands.append(Candidate(
                    beat=beat, strength=0.9 if k % 8 == 0 else 0.8,
                    pitch=float(scale[(k // 2) % len(scale)]),
                    sustain_beats=1.0 if k % 8 == 0 else 0.0,
                    centroid=0.4, section_mult=1.0))
            else:  # 反拍鼓（无音高、高质心）
                cands.append(Candidate(
                    beat=beat, strength=0.6, pitch=None,
                    centroid=0.85, section_mult=1.0))
        else:  # B / C：稀疏低音高，与 A 指纹明显不同
            if k % 4 == 0:
                cands.append(Candidate(
                    beat=beat, strength=0.5, pitch=57.0 if kind == "B" else 60.0,
                    centroid=0.2, section_mult=1.0))
    return cands


def _analysis(pitched: bool = True, band: bool = False,
              detector_groups: bool = False) -> AnalysisResult:
    kinds = ["A", "B", "A2", "C"]
    cands: list[Candidate] = []
    for i, kind in enumerate(kinds):
        cands.extend(_section_candidates(i * SECTION_BEATS, kind))
    if not pitched:
        for c in cands:
            c.pitch = None
            c.sustain_beats = 0.0
    sections = []
    for i in range(N_SECTIONS):
        sec = {"start_s": i * SECTION_BEATS * BEAT_S,
               "end_s": (i + 1) * SECTION_BEATS * BEAT_S,
               "energy_level": 4, "density_multiplier": 1.0}
        if detector_groups and i in (0, 2):
            sec["repeat_group_id"] = 7
        sections.append(sec)
    bands = None
    if band:
        bands = np.array([[0.8, 0.1, 0.1] if c.pitch is None else [0.1, 0.8, 0.1]
                          for c in cands], dtype=float)
    return AnalysisResult(
        bpm=BPM, grid=BeatGrid(bpm=BPM, offset=0.0, bar_start_mod=0,
                               rival_ratio=0.5),
        duration_s=DURATION_S,
        onset_times=np.array([]), onset_strengths=np.array([]),
        beats=np.array([]), grid_types=[], candidates=cands,
        pitch=None, pitch_segments=[], sections=sections,
        diagnostics={}, candidate_band_strengths=bands)


def test_voice_labels_proxy_and_offsets():
    a = _analysis()
    labels, vocal_flags, detail = _derive_voice_labels(a)
    assert labels is not None and detail["label_source"] == "proxy"
    assert detail["label_counts"]["drum"] > 0
    assert detail["label_counts"].get("vocal", 0) > 0  # A/A' 段有音高占比 0.5
    # EASY 跟鼓骨架：旋律降权、鼓不动；NORMAL 跟旋律：鼓降权
    off_easy, status, _ = _voice_strength_offsets(a, "EASY", 0.0, ChartConfig())
    assert status == "applied_proxy"
    drum_i = labels.index("drum")
    vocal_i = labels.index("vocal")
    # 人声段鼓层有 ×0.85 修正（小幅降），旋律在 EASY 被仲裁表大幅降
    assert off_easy[vocal_i] < off_easy[drum_i] < 0
    off_norm, _, _ = _voice_strength_offsets(a, "NORMAL", 0.0, ChartConfig())
    assert off_norm[drum_i] < 0
    # 候选池不被仲裁修改（多难度复用）
    assert a.candidates[vocal_i].strength == pytest.approx(0.9)


def test_repeat_groups_fingerprint():
    a = _analysis()
    groups, detail = _derive_repeat_groups(a, 0.72)
    assert detail["group_source"] == "fingerprint"
    assert [0, 2] in groups
    assert detail["pair_similarities"]["0->2"] == pytest.approx(1.0)


@pytest.mark.parametrize("difficulty,mode", [("NORMAL", "exact"),
                                             ("HARD", "mirror"),
                                             ("EXPERT", "mirror")])
def test_generate_wires_voice_and_repeat(difficulty, mode):
    a = _analysis()
    ch = generate_chart(a, difficulty)
    assert ch.notes
    assert ch.meta["voice_arbitration"] == "applied_proxy"
    assert ch.meta["repeat_mirror"] == "applied"
    detail = ch.meta["repeat_mirror_detail"]
    assert detail["mode"] == mode
    replaced = [r for r in detail["replaced"] if r["section"] == 2]
    assert replaced, detail
    r = replaced[0]
    # 复现后节奏与首次段一致（冲突丢弃至多吃掉一小部分）
    assert r["rhythm_similarity_after"] >= 0.9
    assert r["lane_similarity_after"] >= 0.9
    assert r["rhythm_similarity_after"] >= r["rhythm_similarity_before"]
    # meta JSON 往返一致
    assert json.loads(json.dumps(ch.to_dict()))["meta"]["repeat_mirror"] == "applied"


def test_switches_disable_both():
    a = _analysis()
    cfg = ChartConfig(voice_arbitration=False, repeat_mirror=False)
    ch = generate_chart(a, "HARD", cfg)
    assert ch.notes
    assert ch.meta["voice_arbitration"] == "disabled"
    assert ch.meta["repeat_mirror"] == "disabled"
    ch2 = generate_chart(a, "HARD", cfg)
    assert [(n.time_ms, n.lane, n.type) for n in ch.sorted_notes()] == \
           [(n.time_ms, n.lane, n.type) for n in ch2.sorted_notes()]


def test_no_source_labels_degrades_gracefully():
    # 全无音高且无频带：仲裁跳过不崩，重复复现仍可按节奏指纹走
    a = _analysis(pitched=False)
    ch = generate_chart(a, "NORMAL")
    assert ch.notes
    assert ch.meta["voice_arbitration"] == "skipped_no_source_labels"
    assert ch.meta["repeat_mirror"] in ("applied", "no_repeat_applied",
                                        "no_repeat_detected")


def test_band_labels_apply_without_pitch():
    a = _analysis(pitched=False, band=True)
    labels, _, detail = _derive_voice_labels(a)
    assert labels is not None and detail["label_source"] == "band"
    ch = generate_chart(a, "NORMAL")
    assert ch.meta["voice_arbitration"] == "applied_band"


def test_detector_repeat_group_id_preferred():
    a = _analysis(detector_groups=True)
    groups, detail = _derive_repeat_groups(a, 0.99)  # 指纹门槛拉满也不影响检测器组
    assert detail["group_source"] == "detector"
    assert groups == [[0, 2]]
    ch = generate_chart(a, "HARD", ChartConfig(repeat_min_similarity=0.99))
    assert ch.meta["repeat_mirror"] == "applied"


def test_empty_candidates_no_crash():
    a = _analysis()
    a.candidates = []
    a.sections = []
    ch = generate_chart(a, "NORMAL")
    assert ch.notes == []
    assert ch.meta["voice_arbitration"] == "skipped_no_candidates"
    assert ch.meta["repeat_mirror"] == "no_repeat_detected"


def test_pattern_sets_fractional_section_start():
    """段界带小数毛刺时相对拍仍对齐（否则相似度恒为 0）。"""
    from types import SimpleNamespace

    from chartforge.chart import _jaccard, _pattern_sets

    def ev(beat, lane=1, kind="tap"):
        return SimpleNamespace(beat=beat, lanes=(lane,), kinds=(kind,))

    a_rhythm, _ = _pattern_sets([ev(16.0), ev(16.5, 5)], 15.87, "exact")
    b_rhythm, _ = _pattern_sets([ev(48.0), ev(48.5, 5)], 47.93, "exact")
    assert _jaccard(a_rhythm, b_rhythm) == 1.0


def test_switch_validation():
    a = _analysis()
    with pytest.raises(ValueError):
        generate_chart(a, "NORMAL", ChartConfig(voice_arbitration="yes"))
    with pytest.raises(ValueError):
        generate_chart(a, "NORMAL", ChartConfig(voice_arbitration_strength=1.5))
    with pytest.raises(ValueError):
        generate_chart(a, "NORMAL", ChartConfig(repeat_min_similarity=-0.1))
