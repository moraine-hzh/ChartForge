"""段落分级两套实现 A/B：仓库 section.py vs section_detect.py（帧级）。

两套的边界检测骨架相同（SSM Foote novelty + 能量/通量对比融合、
同一特征前端），差异在：
- A 仓库版 section.py：能量等级按段落分自身的 P10/P90 映射
  （段数 <4 时 min-max），无相邻相似段合并，fade 头尾合并只看
  均值低 4 dB 以上。
- B 原型版 section_detect.py：等级按全曲帧级能量分 p10-p90
  参照 + 向中心收缩，有相邻相似段合并，fade 合并要求均值只
  低 4-10 dB（真·安静 outro 保留）。

本脚本在合成信号（真值边界与段间能量序已知）上对比：
边界检出（漏检/误检/定位误差）、等级序是否符合真值序、
重复段等级一致性、等级两极化（中等能量差被拉成 1/5）。
结论只用于决定后续删哪套，本脚本不删任何代码；合成信号
结论不能替代真实歌曲验证，删之前应在校准歌曲上再跑一轮。

用法（仓库根目录）：
    python scripts/section_ab.py [--json out/section_ab.json]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402

from chartforge import section as section_a  # noqa: E402
from chartforge import section_detect as section_b  # noqa: E402

SR = 22050
MATCH_TOL_S = 2.5  # 边界匹配容差（秒）


# ---------------------------------------------------------------- 合成信号

def _tone(rng, freq, dur, amp, harmonics=1):
    t = np.arange(int(dur * SR)) / SR
    y = sum(np.sin(2 * np.pi * freq * h * t) / h
            for h in range(1, harmonics + 1))
    return amp * y / np.sqrt(sum(1.0 / h ** 2 for h in range(1, harmonics + 1)))


def _seg(rng, dur, base, amp, harmonics, beat_hz, noise_amp):
    """一段合成音乐：根音+五度持续音 + 定速鼓点噪声（同 tests/test_section 口径）。"""
    y = _tone(rng, base, dur, amp, harmonics) + _tone(rng, base * 1.5, dur,
                                                      amp * 0.6, harmonics)
    step = int(SR / beat_hz)
    for s in range(0, y.size, step):
        seg = rng.standard_normal(min(800, y.size - s))
        y[s:s + seg.size] += noise_amp * seg * np.exp(-np.arange(seg.size) / 150)
    return y


def _verse(rng, dur=10):
    return _seg(rng, dur, 220, 0.15, 1, 1, 0.05)


def _chorus(rng, dur=10):
    return _seg(rng, dur, 220, 0.45, 6, 4, 0.30)


def scenarios():
    """[(名称, 音频, 真值边界[s], 真值段能量序[相对大小], 说明)]。

    能量序用相对秩表示：数值大=能量高，相等=应同级；None=不验序。
    """
    out = []

    rng = np.random.default_rng(42)
    out.append(("four_sections 疏-密-疏-最密",
                np.concatenate([_verse(rng), _chorus(rng),
                                _seg(rng, 8, 330, 0.18, 2, 1.5, 0.06),
                                _seg(rng, 10, 220, 0.55, 8, 6, 0.40)]),
                [10.0, 20.0, 28.0], [1, 3, 2, 4], "基本盘：边界+序"))

    rng = np.random.default_rng(1)
    out.append(("repeated_chorus 主-副-主-副",
                np.concatenate([_verse(rng), _chorus(rng), _verse(rng), _chorus(rng)]),
                [10.0, 20.0, 30.0], [1, 2, 1, 2], "重复段应同级"))

    rng = np.random.default_rng(2)
    out.append(("moderate_gap 中等能量差两段",
                np.concatenate([_seg(rng, 12, 220, 0.20, 3, 2, 0.10),
                                _seg(rng, 12, 220, 0.35, 4, 3, 0.18)]),
                [12.0], [1, 2], "中等差不应拉成 1/5 两极"))

    rng = np.random.default_rng(3)
    outro = _seg(rng, 8, 220, 0.03, 1, 0.5, 0.01)
    outro[int(6 * SR):] *= np.linspace(1, 0, len(outro) - int(6 * SR))
    out.append(("quiet_outro 真·安静尾奏",
                np.concatenate([_verse(rng), _chorus(rng), outro]),
                [10.0, 20.0], [2, 3, 1], "低 10dB+ 的 outro 不应被 fade 规则并掉"))

    rng = np.random.default_rng(4)
    song = _chorus(rng, 30)
    song[int(24 * SR):] *= np.linspace(1, 0.05, len(song) - int(24 * SR))
    out.append(("fade_out 同质曲尾 fade",
                song, [], [1], "fade 不是段落切换，不应切段"))

    rng = np.random.default_rng(11)
    song = _seg(rng, 24, 220, 0.4, 4, 3, 0.2)
    song[16 * SR:] *= np.linspace(1, 0, 8 * SR)
    out.append(("fade_to_zero 8s 长尾 fade 到零",
                song, [], [1],
                "段均值低出 10dB+ 的 fade：B 靠段首连续衰减判据合并"))

    rng = np.random.default_rng(5)
    out.append(("homogeneous 同质 30s",
                _verse(rng, 30), [], [1], "无真边界不应误切"))

    rng = np.random.default_rng(6)
    out.append(("short_intro 4s 前奏",
                np.concatenate([_seg(rng, 4, 330, 0.10, 1, 0.5, 0.02),
                                _chorus(rng, 14)]),
                [4.0], [1, 2], "短段检出（核宽下限）"))

    rng = np.random.default_rng(7)
    out.append(("extreme_ends 极静头尾+主副歌",
                np.concatenate([_seg(rng, 8, 220, 0.04, 1, 0.5, 0.01),
                                _verse(rng), _chorus(rng), _verse(rng), _chorus(rng),
                                _seg(rng, 8, 220, 0.04, 1, 0.5, 0.01)]),
                [8.0, 18.0, 28.0, 38.0, 48.0], [1, 2, 3, 2, 3, 1],
                "极端段在场时主/副歌等级仍应拉开且重复一致"))

    rng = np.random.default_rng(8)
    out.append(("small_span 同能量换调",
                np.concatenate([_seg(rng, 12, 220, 0.25, 3, 2, 0.12),
                                _seg(rng, 12, 330, 0.25, 3, 2, 0.12)]),
                [12.0], [1, 1], "能量几乎不变：等级应接近，不硬分级"))

    rng = np.random.default_rng(9)
    build = _verse(rng, 20)
    build[10 * SR:] += _chorus(rng, 10) * np.linspace(0, 1, 10 * SR)
    out.append(("gradual_build 10s 渐强过渡",
                build, [10.0], None, "渐变边界落在过渡区间内即可（容差放宽看定位）"))

    rng = np.random.default_rng(10)
    out.append(("three_levels 三档能量",
                np.concatenate([_seg(rng, 10, 220, 0.12, 1, 1, 0.04),
                                _seg(rng, 10, 220, 0.28, 3, 2.5, 0.15),
                                _seg(rng, 10, 220, 0.50, 7, 5, 0.35)]),
                [10.0, 20.0], [1, 2, 3], "三档应单调且中间档不贴边"))
    return out


# ---------------------------------------------------------------- 评估

def _match_bounds(got, want):
    """贪心匹配边界，返回 (匹配对[(got,want)], 漏检数, 误检数)。"""
    got, want = sorted(got), sorted(want)
    used = [False] * len(got)
    pairs = []
    for w in want:
        best, best_d = None, MATCH_TOL_S
        for i, g in enumerate(got):
            if not used[i] and abs(g - w) <= best_d:
                best, best_d = i, abs(g - w)
        if best is not None:
            used[best] = True
            pairs.append((got[best], w))
    return pairs, len(want) - len(pairs), len(got) - len(pairs)


def _level_violations(levels, order):
    """段数与真值一致时验序：真值序大者等级不得更小、相等者等级差<=1。

    返回违规对数；段数对不上返回 None（边界问题已单独计）。
    """
    if order is None or len(levels) != len(order):
        return None
    bad = 0
    for i in range(len(order)):
        for j in range(i + 1, len(order)):
            if order[i] < order[j] and levels[i] >= levels[j]:
                bad += 1
            elif order[i] > order[j] and levels[i] <= levels[j]:
                bad += 1
            elif order[i] == order[j] and abs(levels[i] - levels[j]) > 1:
                bad += 1
    return bad


def evaluate(module, audio, want_bounds, order):
    sections = module.detect_sections(audio, SR)
    got_bounds = [s["start_s"] for s in sections[1:]]
    levels = [s["energy_level"] for s in sections]
    pairs, missed, false = _match_bounds(got_bounds, want_bounds)
    mae = float(np.mean([abs(g - w) for g, w in pairs])) if pairs else None
    return {
        "n_sections": len(sections),
        "bounds": [round(b, 2) for b in got_bounds],
        "levels": levels,
        "multipliers": [s["density_multiplier"] for s in sections],
        "missed": missed,
        "false": false,
        "boundary_mae_s": None if mae is None else round(mae, 3),
        "level_violations": _level_violations(levels, order),
        "polarized": bool(levels and min(levels) == 1 and max(levels) == 5),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--json", help="结果写 JSON 到此路径")
    args = ap.parse_args()

    rows = []
    totals = {"A": dict(missed=0, false=0, viol=0, viol_scenarios=0, polarized=0, mae=[]),
              "B": dict(missed=0, false=0, viol=0, viol_scenarios=0, polarized=0, mae=[])}
    for name, audio, want_bounds, order, note in scenarios():
        res = {"scenario": name, "note": note, "want_bounds": want_bounds,
               "want_order": order,
               "A_section_py": evaluate(section_a, audio, want_bounds, order),
               "B_section_detect_py": evaluate(section_b, audio, want_bounds, order)}
        rows.append(res)
        for key, tag in (("A_section_py", "A"), ("B_section_detect_py", "B")):
            r, t = res[key], totals[tag]
            t["missed"] += r["missed"]
            t["false"] += r["false"]
            t["polarized"] += int(r["polarized"])
            if r["level_violations"] is not None:
                t["viol"] += r["level_violations"]
                t["viol_scenarios"] += 1
            if r["boundary_mae_s"] is not None:
                t["mae"].append(r["boundary_mae_s"])
        print(f"\n== {name}（{note}）真值边界 {want_bounds} 序 {order}")
        for key, label in (("A_section_py", "A section.py       "),
                           ("B_section_detect_py", "B section_detect.py")):
            r = res[key]
            print(f"  {label} 段数={r['n_sections']} 边界={r['bounds']} "
                  f"等级={r['levels']} 倍率={r['multipliers']} "
                  f"漏={r['missed']} 误={r['false']} MAE={r['boundary_mae_s']} "
                  f"序违规={r['level_violations']} 两极={r['polarized']}")

    print("\n== 汇总（合成信号）")
    for tag, label in (("A", "A section.py（段落分 P10/P90）"),
                       ("B", "B section_detect.py（帧级 p10-p90+收缩+合并）")):
        t = totals[tag]
        mae = round(float(np.mean(t["mae"])), 3) if t["mae"] else None
        print(f"  {label}: 漏检={t['missed']} 误检={t['false']} "
              f"序违规={t['viol']}（{t['viol_scenarios']} 个可验场景）"
              f" 两极化场景={t['polarized']} 边界MAE均值={mae}s")

    # 建议：边界错误权重最高，其次序违规，再次两极化
    def score(t):
        return 3 * (t["missed"] + t["false"]) + 2 * t["viol"] + t["polarized"]
    sa, sb = score(totals["A"]), score(totals["B"])
    if sa == sb:
        verdict = "两套合成信号打平，删哪套需真实歌曲再验"
    elif sb < sa:
        verdict = ("建议保留 B section_detect.py（帧级分级），后续删除 "
                   "A section.py 并把 chart.py 切到 B（本任务不删、不切）")
    else:
        verdict = ("建议保留 A section.py（段落分 P10/P90），后续删除 "
                   "B section_detect.py（本任务不删）")
    print(f"\n建议（合成信号口径，分数越低越好 A={sa} B={sb}）：{verdict}")
    print("注意：合成信号只验构造真值，真实歌曲的段落纹理/混音差异未覆盖；"
          "正式删除前应在校准歌曲上复跑并人工核对段落表。")

    if args.json:
        Path(args.json).write_text(json.dumps(
            {"scenarios": rows, "totals": {k: {**v, "mae": v["mae"]}
                                           for k, v in totals.items()},
             "score": {"A": sa, "B": sb}, "verdict": verdict},
            ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"JSON 已写 {args.json}")


if __name__ == "__main__":
    main()
