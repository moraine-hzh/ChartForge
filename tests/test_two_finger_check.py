"""two_finger_check 双指可解性求解器测试（阶段 6 工作流 J）。

合成谱钉口径：规则与分级见 docs/阶段6-毒配置清单.md P-01..P-15，
预算 EX AVOID≤2/SP≤4、HARD 与 AVOID+ 零容忍。官谱 130 张回归
数字见脚本 docstring 与工作流报告（不在单测里跑全量官谱）。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))
import two_finger_check as tf  # noqa: E402


def bpm(value=180):
    return {"type": "BPM", "beat": 0, "bpm": value}


def tap(beat, lane, **kw):
    return {"type": "Single", "beat": beat, "lane": lane, **kw}


def bar(points, typ="Slide"):
    return {"type": typ,
            "connections": [{"beat": b, "lane": lane} for b, lane in points]}


def rules(result, severity=None):
    return [f["rule"] for f in result["findings"]
            if severity is None or f["severity"] == severity]


def test_clean_chart_passes():
    chart = [bpm(),
             tap(0, 1), tap(0.5, 5), tap(1, 2), tap(1.5, 4),
             tap(2, 0), tap(2, 6),                       # 大跨双押
             bar([(3, 1), (5, 1)], "Long"), tap(4, 5),   # 锁左打右
             tap(6, 2), tap(6, 4)]                       # (2,4) 正常双押
    r = tf.check_chart(chart, "EXPERT")
    assert r["clean_solvable"] and r["two_finger_solvable"]
    assert r["hard_count"] == 0 and r["avoid_count"] == 0
    assert r["verdict"] == "PASS"


def test_user_sample_fold_tail_same_side():
    # 用户毒样本：绿条折返尾 lane2 + 最左蓝键 lane0 同拍，左半边小跨度
    chart = [bpm(), bar([(0, 2), (1, 4), (2, 2)]), tap(2, 0)]
    r = tf.check_chart(chart, "EXPERT")
    assert not r["clean_solvable"]          # 无干净解法
    assert r["two_finger_solvable"]         # 双指能打，但只有毒解
    assert "P-05" in rules(r, "AVOID+")
    assert r["verdict"] == "FAIL"
    assert any("AVOID+" in reason for reason in r["fail_reasons"])


def test_same_side_double_and_span1():
    r = tf.check_chart([bpm(), tap(0, 0), tap(0, 2)], "EXPERT")
    assert "P-02" in rules(r, "AVOID") and not r["clean_solvable"]
    r = tf.check_chart([bpm(), tap(0, 4), tap(0, 6)], "SPECIAL")
    assert "P-02" in rules(r, "AVOID")
    # 跨中线 span2 不是毒
    r = tf.check_chart([bpm(), tap(0, 1), tap(0, 3)], "EXPERT")
    assert r["avoid_count"] == 0 and r["clean_solvable"]
    # span1 两颗散音 HARD
    r = tf.check_chart([bpm(), tap(0, 1), tap(0, 2)], "EXPERT")
    assert "P-02" in rules(r, "HARD")


def test_triple_including_bar_node_is_hard():
    chart = [bpm(), bar([(0, 3), (2, 3), (4, 3)], "Long"),
             tap(2, 0), tap(2, 6)]          # 节点+双押 = 三押
    r = tf.check_chart(chart, "EXPERT")
    assert "P-01" in rules(r, "HARD")
    assert not r["two_finger_solvable"]


def test_green_tail_plus_double_is_hard():
    # Masquerade 候选实测型：绿条尾 + 双押同拍 = 三指需求
    chart = [bpm(), bar([(0, 2), (2, 2)], "Long"), tap(2, 0), tap(2, 5)]
    r = tf.check_chart(chart, "EXPERT")
    assert "P-01" in rules(r, "HARD") and not r["two_finger_solvable"]


def test_green_lock_same_side_scatter():
    # 左半边锁绿 lane2，期间散音 lane0：另一手必须同挤左半边或交叉
    chart = [bpm(), bar([(0, 2), (4, 2)], "Long"), tap(2, 0)]
    r = tf.check_chart(chart, "EXPERT")
    assert not r["clean_solvable"] and r["two_finger_solvable"]
    assert "P-04" in rules(r, "AVOID")


def test_opposing_directionals():
    def dirn(beat, lane, direction):
        return {"type": "Directional", "beat": beat, "lane": lane,
                "direction": direction, "width": 1}
    r = tf.check_chart([bpm(), dirn(0, 2, "Right"), dirn(0, 4, "Left")],
                       "SPECIAL")
    assert "P-06" in rules(r, "HARD")       # 相向 span2 手指必撞
    r = tf.check_chart([bpm(), dirn(0, 1, "Right"), dirn(0, 5, "Left")],
                       "SPECIAL")
    assert "P-06" not in rules(r)           # span4 相向可接受


def test_double_green_crossing():
    chart = [bpm(), bar([(0, 1), (4, 5)]), bar([(0, 5), (4, 1)])]
    r = tf.check_chart(chart, "SPECIAL")
    assert "P-03" in rules(r, "AVOID")
    assert not r["clean_solvable"]


def test_forced_speed_hard():
    # 右手锁绿 lane6，左手 lane0 -> lane4 在 0.25 拍 @240BPM 内
    chart = [bpm(240), bar([(0, 6), (4, 6)], "Long"),
             tap(2, 0), tap(2.25, 4)]
    r = tf.check_chart(chart, "EXPERT")
    assert not r["two_finger_solvable"]
    assert "P-08" in rules(r, "HARD")


def test_flick_chain_forced_by_lock():
    # 右手锁绿，左手粉键后 0.25 拍同手连抗（回收不够）
    chart = [bpm(), bar([(0, 6), (4, 6)], "Long"),
             tap(1, 1, flick=True), tap(1.25, 2)]
    r = tf.check_chart(chart, "EXPERT")
    assert "P-06" in rules(r, "AVOID")


def test_avoid_budget_expert():
    chart = [bpm()]
    for i in range(3):                      # 3 处同侧双押 > EX 预算 2
        chart += [tap(i * 4, 0), tap(i * 4, 2)]
    r = tf.check_chart(chart, "EXPERT")
    assert r["avoid_count"] == 3 and r["verdict"] == "FAIL"
    assert any("预算" in reason for reason in r["fail_reasons"])
    assert tf.PARAMS["EXPERT"]["avoid_max"] == 2
    assert tf.PARAMS["SPECIAL"]["avoid_max"] == 4
    assert tf.PARAMS["HARD"]["avoid_max"] == 0


def test_internal_format_and_cli(tmp_path, capsys):
    chart = {"meta": {"bpm": 180, "offset_ms": 0, "difficulty": "EXPERT"},
             "notes": [
                 {"time_ms": 0, "lane": 1, "type": "tap"},
                 {"time_ms": 333, "lane": 5, "type": "flick",
                  "direction": "up"},
                 {"time_ms": 667, "lane": 2, "type": "long",
                  "end_ms": 1333, "end_lane": 2,
                  "connections": [{"time_ms": 667, "lane": 2},
                                  {"time_ms": 1333, "lane": 2}]},
                 {"time_ms": 1000, "lane": 5, "type": "tap"}]}
    r = tf.check_chart(chart)
    assert r["difficulty"] == "EXPERT" and r["two_finger_solvable"]
    p = tmp_path / "chart.json"
    p.write_text(json.dumps(chart), encoding="utf-8")
    assert tf.main([str(p), "--format", "json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["summary"]["EXPERT"]["charts"] == 1
    assert payload["charts"][0]["verdict"] in ("PASS", "FAIL")
