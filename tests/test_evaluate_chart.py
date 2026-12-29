"""evaluate_chart 修尺子测试（阶段 4，关卡 3 §6 第 7–9 项）。

钉住：密度比/NPS/峰值上限统一关卡 3 新口径（生成严格÷首末跨度、
官方(音符−6)÷文档时长），旧口径只剩 density_ratio_legacy 显式字段，
预测等级委托 src difficulty_predict 不再复制实现。
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT / "scripts", ROOT / "src"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
import evaluate_chart as ev  # noqa: E402


def taps(n, step_ms=1000.0, start_ms=0.0):
    return [{"time_ms": start_ms + i * step_ms, "lane": i % 7, "type": "tap"}
            for i in range(n)]


def test_density_metrics_new_caliber_vs_legacy():
    # 生成 101 个严格事件、首末跨度 100s -> 生成 NPS 1.01
    # 官方 106 音/100s -> (106-6)/100 = 1.0，密度比 1.01 合格
    # 旧口径退化为总数比 101/106，与新口径不同且只作 legacy 追溯
    dm = ev.density_metrics(taps(101), ref_stats={
        "note_count": 106, "duration_s": 100.0})
    assert dm["span_s"] == pytest.approx(100.0)
    assert dm["gen_nps_new"] == pytest.approx(1.01)
    assert dm["official_nps_new"] == pytest.approx(1.0)
    assert dm["density_ratio"] == pytest.approx(1.01)
    assert dm["density_pass"] is True
    assert dm["density_ratio_legacy"] == pytest.approx(101 / 106)


def test_gen_nps_denominator_is_span_not_official_duration():
    # 生成谱只占 10s 跨度、官方文档时长 100s：旧口径会把生成 NPS
    # 摊到 100s（0.21），新口径按自身跨度算（21/10=2.1）
    dm = ev.density_metrics(taps(21, step_ms=500.0), ref_stats={
        "note_count": 206, "duration_s": 100.0})
    assert dm["gen_nps_new"] == pytest.approx(2.1)
    assert dm["density_ratio"] == pytest.approx(2.1 / 2.0)
    assert dm["density_ratio_legacy"] == pytest.approx(21 / 206)


def test_ref_notes_official_side_minus6_own_span():
    # ref_notes 按官方谱对待：106 事件跨度 105s -> (106-6)/105
    dm = ev.density_metrics(taps(101), ref_notes=taps(106))
    assert dm["official_note_count"] == 106
    assert dm["official_duration_s"] == pytest.approx(105.0)
    assert dm["official_nps_new"] == pytest.approx(100 / 105)
    assert dm["density_ratio"] == pytest.approx(1.01 / (100 / 105))


def test_density_metrics_no_ref_or_no_span_is_none():
    dm = ev.density_metrics(taps(11))
    assert dm["gen_nps_new"] == pytest.approx(1.1)
    assert dm["density_ratio"] is None and dm["density_pass"] is None
    assert dm["density_ratio_legacy"] is None
    dm = ev.density_metrics(taps(1), ref_stats={
        "note_count": 106, "duration_s": 100.0})
    assert dm["span_s"] is None and dm["gen_nps_new"] is None
    assert dm["density_ratio"] is None
    assert dm["density_ratio_legacy"] == pytest.approx(1 / 106)


def test_evaluate_text_new_caliber_and_legacy_labelled():
    rep = ev.evaluate({"difficulty": "EASY", "bpm": 120}, taps(101),
                      ref_stats={"note_count": 106, "duration_s": 100.0,
                                 "difficulty": "EASY", "level": 6})
    assert "首末严格事件跨度 span_s: 100.00s" in rep
    assert "NPS（严格）: 1.01" in rep
    assert "密度比 生成/官方 density_ratio: 1.01" in rep
    assert "density_ratio_legacy（旧口径，不推荐引用）: 0.95" in rep
    # 峰值上限用统一峰值尺（阶段 6 修复 G）：无 meta budget 时退到
    # 实际均值基数，HARD 上限 min(10, 2.1*1.8)=3.78（均值用新口径
    # 跨度分母，非旧口径 0.21*1.8）；旧尺只在诊断行以 legacy 出现
    rep2 = ev.evaluate({"difficulty": "HARD", "bpm": 120},
                       taps(21, step_ms=500.0),
                       ref_stats={"note_count": 206, "duration_s": 100.0,
                                  "difficulty": "HARD"})
    assert "统一峰值尺上限 min(10, 均值×1.8)=3.78" in rep2
    assert "实际均值基数（meta 无 budget）" in rep2


def test_predict_level_delegates_to_src():
    from chartforge.difficulty_predict import predict_level as src_predict
    notes = taps(400, step_ms=125.0)
    assert ev.predict_level(notes, "EXPERT") == src_predict(notes, "EXPERT")
    # 旧接口约定保留：空谱/未知档位 None（src 版抛 ValueError）
    assert ev.predict_level([], "EXPERT") is None
    assert ev.predict_level(notes, "NOPE") is None
    assert ev.predict_level(notes, "") is None
    # 复制实现已删除，不再有第二份锚点表漂移
    assert not hasattr(ev, "_TIER_ANCHORS")
    assert not hasattr(ev, "CONSERVATIVE_BIAS")
