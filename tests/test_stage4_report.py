"""stage4_report 双口径测试：活跃段定义、补充官方参照、装配与 CLI。

口径定义见 scripts/stage4_report.py 模块 docstring。合成谱钉住：
活跃箱筛选/末箱合并、Δ≥0、Embrace 补充参照回填、同 title 多 stem
（慢歌补验盲测/给定）不撞、BPM 盲测/给定标注、两口径合格数都报。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT / "scripts", ROOT / "src"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
import stage4_report as s4  # noqa: E402


def taps(times_ms):
    return [{"time_ms": t, "lane": i % 7, "type": "tap"}
            for i, t in enumerate(times_ms)]


def chart(title, diff, notes, bpm=120.0, source="estimated", predicted=20):
    return {"meta": {"title": title, "difficulty": diff, "bpm": bpm,
                     "offset_ms": 0.0, "bpm_source": source,
                     "predicted_level": predicted, "peak_removed": 2},
            "notes": notes}


# ---------------------------------------------------------------- 活跃段
def test_active_segment_selects_dense_bins():
    # 20s 跨度、5s 箱：前两箱各 20 事件（4/s），后两箱各 2 事件（0.4/s）
    # 全谱平均 44/20=2.2，门槛 0.75*2.2=1.65 -> 只选前两箱
    times = [i * 250 for i in range(40)] + [10000, 12500, 15000, 20000]
    m = s4.active_segment_metrics(taps(times), bin_s=5.0, threshold_frac=0.75)
    assert m["n_bins"] == 4 and m["n_active_bins"] == 2
    assert m["active_events"] == 40
    assert m["active_duration_s"] == pytest.approx(10.0)
    assert m["active_nps"] == pytest.approx(4.0)
    assert m["mean_nps"] == pytest.approx(2.2)
    assert m["active_time_fraction"] == pytest.approx(0.5)
    assert m["active_event_fraction"] == pytest.approx(40 / 44)


def test_active_segment_uniform_equals_mean_and_tail_bin_merged():
    # 均匀 1/s、跨度 21s：5s 箱末箱 1s < 半箱并入前箱 -> 4 箱全活跃
    m = s4.active_segment_metrics(taps([i * 1000 for i in range(22)]))
    assert m["n_bins"] == 4 and m["n_active_bins"] == 4
    assert m["active_nps"] == pytest.approx(m["mean_nps"])
    assert m["active_time_fraction"] == pytest.approx(1.0)


def test_active_segment_empty_and_bad_params():
    m = s4.active_segment_metrics([])
    assert m["active_nps"] is None and m["n_bins"] is None
    with pytest.raises(ValueError):
        s4.active_segment_metrics(taps([0, 1000]), bin_s=0)
    with pytest.raises(ValueError):
        s4.active_segment_metrics(taps([0, 1000]), threshold_frac=0)


# ---------------------------------------------------------------- 单档双口径
def test_chart_metrics_dual_caliber_and_delta_nonnegative():
    # OUTSIDER EXPERT 官方 (871-6)/106.3；生成前密后疏
    times = [i * 250 for i in range(40)] + [10000, 12500, 15000, 20000]
    m = s4.chart_metrics(chart("OUTSIDER RODEO", "EXPERT", taps(times)),
                         "OUTSIDER RODEO", "EXPERT")
    assert m["density_ratio"] == pytest.approx(
        (44 / 20) / (865 / 106.3), rel=1e-4)
    assert m["density_ratio_active"] == pytest.approx(
        4.0 / (865 / 106.3), rel=1e-4)
    assert m["density_delta"] >= 0
    assert m["density_delta"] == pytest.approx(
        m["density_ratio_active"] - m["density_ratio"], rel=1e-4)
    assert m["density_ratio_legacy"] == pytest.approx(44 / 871, rel=1e-4)
    assert m["peak_removed"] == 2
    assert m["level_category"] == "under_ge2"  # 官方27-预测20


def test_embrace_extra_official_ref_fills_density_and_level():
    # 慢歌补验不在校准表：补充参照 (376-6)/115、官方等级 22
    m = s4.chart_metrics(
        chart("Embrace of light", "EXPERT", taps([i * 500 for i in range(41)]),
              bpm=76.0, source="given", predicted=22),
        "Embrace of light", "EXPERT",
        extra_refs=s4.load_official_json(None, []))
    assert m["official_note_count"] == 376
    assert m["official_nps_new"] == pytest.approx(370 / 115, rel=1e-4)
    assert m["density_ratio"] is not None
    assert m["official_level"] == 22 and m["level_category"] == "exact"
    # SPECIAL 无官方参照仍 null，不编造
    m2 = s4.chart_metrics(
        chart("Embrace of light", "SPECIAL", taps([i * 500 for i in range(41)])),
        "Embrace of light", "SPECIAL",
        extra_refs=s4.load_official_json(None, []))
    assert m2["density_ratio"] is None and m2["density_ratio_active"] is None


# ---------------------------------------------------------------- 装配/CLI
def _write(out: Path, stem: str, diff: str, ch: dict):
    d = out / stem
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{diff}.json").write_text(json.dumps(ch, ensure_ascii=False),
                                    encoding="utf-8")
    (d / f"{diff}.bestdori.json").write_text("[]", encoding="utf-8")


def test_scan_same_title_two_stems_and_bpm_labels(tmp_path):
    out = tmp_path / "validation"
    notes = taps([i * 500 for i in range(41)])
    for diff in ("EXPERT", "SPECIAL"):
        _write(out, "慢歌补验-blind", diff,
               chart("Embrace of light", diff, notes, bpm=152.0,
                     source="estimated", predicted=24))
        _write(out, "慢歌补验-given76", diff,
               chart("Embrace of light", diff, notes, bpm=76.0,
                     source="given", predicted=22))
    errors, warnings = [], []
    scanned = s4.scan_charts_dirs([str(out)], errors, warnings)
    assert errors == [] and len(scanned) == 2  # 同 title 不同 stem 不撞
    report = s4.build_report(scanned, [], s4.load_official_json(None, []),
                             errors, warnings)
    by_stem = {s["stem"]: s for s in report["songs"]}
    blind, given = by_stem["慢歌补验-blind"], by_stem["慢歌补验-given76"]
    assert blind["bpm_label"] == "盲测" and blind["counts_toward_blind_test"]
    assert given["bpm_label"] == "给定（不计盲测）"
    assert given["counts_toward_blind_test"] is False
    assert blind["bpm_official"] == 76  # 补充参照表
    assert blind["ex_sp"]["same_strict_count"] is True
    s = report["summary"]
    assert s["density_comparable"] == 2  # 两版 EXPERT；SPECIAL 无官方
    assert "density_pass_gate3" in s and "density_pass_active" in s
    md = s4.format_markdown(report)
    assert "密度比(关卡3)" in md and "密度比(活跃段)" in md
    assert "给定（不计盲测）" in md
    # definitions 带口径变更理由/活跃段自选择偏差说明
    assert "自选择" in report["definitions"]["active_segment"]
    assert "不推荐引用" in report["definitions"]["density_ratio_legacy"]


def test_cli_end_to_end(tmp_path, capsys):
    out = tmp_path / "out"
    notes = taps([i * 250 for i in range(81)])  # 81 事件/20s
    _write(out, "outsider", "EXPERT",
           chart("OUTSIDER RODEO", "EXPERT", notes, bpm=148.0, predicted=26))
    gen = tmp_path / "generate.json"
    gen.write_text(json.dumps([{
        "title": "OUTSIDER RODEO", "bpm_official": 148, "bpm_est": 148.0,
        "bpm_source": "estimated", "duration_s": 265.0,
        "sections": [{"start_s": 0, "end_s": 30, "energy_level": 1}],
        "charts": {"EXPERT": {}}}]), encoding="utf-8")
    json_path, md_path = tmp_path / "s4.json", tmp_path / "s4.md"
    rc = s4.main(["--charts-dir", str(out), "--generate-json", str(gen),
                  "--json", str(json_path), "--md", str(md_path)])
    assert rc == 0
    report = json.loads(json_path.read_text(encoding="utf-8"))
    song = report["songs"][0]
    assert song["section_levels"] == [1] and song["bpm_label"] == "盲测"
    assert song["charts"]["EXPERT"]["density_delta"] is not None
    assert "阶段4 双口径" in md_path.read_text(encoding="utf-8")
    # 缺失目录显式报错退出码 2
    rc = s4.main(["--charts-dir", str(tmp_path / "nope")])
    assert rc == 2
    capsys.readouterr()
