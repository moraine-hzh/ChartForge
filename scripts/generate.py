"""生成校准歌曲谱面（五档可选）并打印验收报告（音符数、NPS vs 官方、密度曲线、轨道分布、段落、预测等级）。

用法（仓库根目录）：
    python scripts/generate.py                       # 全部歌曲，NORMAL + HARD，写到 out/
    python scripts/generate.py --difficulties EASY NORMAL HARD EXPERT SPECIAL
    python scripts/generate.py --json out/report.json
    python scripts/generate.py --pitch-backend yin   # 本机无 librosa 时显式选 yin（默认 pyin 会报错，不 fallback）

每档写两份：内部 JSON（<难度>.json）与 Bestdori 数组
（<难度>.bestdori.json，走 export.export_bestdori，offset_mode
默认 bpm_line：BPM 线在 offset 拍数处、音符绝对拍；--offset-mode
zero 则 BPM 线在 beat 0、音符以第一拍为 0）。

歌曲清单：calibration/songs.local.json（已 gitignore）。官方音符数按游戏尺寸时长统计，
本地音频是完整版，所以对比的是 NPS 和密度曲线形状，不是总音符数。
BPM 默认由估计模块给出、官方值只作对照打印；--given-bpm（别名
--bpm）是慢歌（如エガクミライ）显式给定入口，meta/diagnostics 标注
bpm_source='given'，校准盲测不要用它喂官方值。倍频拿不准时打印
「慢/快二选一」歧义提示（不改判定，JSON 报告带 octave_ambiguity
字段），用户确认另一速度后用 --given-bpm 二选一重跑。
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np  # noqa: E402

from calibrate import load_cached  # noqa: E402
from evaluate_chart import CALIBRATION_SONGS, playability_checks  # noqa: E402
from chartforge.chart import DIFFICULTIES, ChartConfig, analyze, generate_chart  # noqa: E402
from chartforge.export import export_bestdori, to_internal_json  # noqa: E402
from chartforge.fusion import octave_ambiguity_prompt  # noqa: E402


def bar(values, width: int = 30, scale: float | None = None) -> str:
    v = np.asarray(values, dtype=float)
    scale = scale if scale is not None else (v.max() if v.size and v.max() > 0 else 1.0)
    return " ".join(f"{int(round(x / scale * width)) or '.'}" for x in v)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--songs", default=str(ROOT / "calibration" / "songs.local.json"))
    p.add_argument("--difficulties", nargs="+", default=["NORMAL", "HARD"],
                   choices=list(DIFFICULTIES), metavar="DIFF",
                   help="五档可选：EASY NORMAL HARD EXPERT SPECIAL（默认 NORMAL HARD）")
    p.add_argument("--out", default=str(ROOT / "out"))
    p.add_argument("--json", default=None, help="把完整报告写到这个 JSON")
    p.add_argument("--no-centroid-fallback", action="store_true")
    p.add_argument("--title", default=None, help="只跑标题包含该子串的歌")
    p.add_argument("--onset-impl", default="glm", choices=["glm", "band", "superflux"],
                   help="onset 实现开关（默认 glm；band/superflux 的 tempo/fusion 证据仍显式另跑 glm）")
    p.add_argument("--pitch-backend", default="pyin", choices=["pyin", "yin"],
                   help="音高后端（默认 pyin，无 librosa 时显式报错不 fallback；本机请显式选 yin）")
    p.add_argument("--given-bpm", "--bpm", type=float, default=None, dest="given_bpm",
                   help="显式给定 BPM 跳过估计（慢歌入口/倍频歧义二选一重跑，标注 bpm_source='given'；校准盲测勿喂官方值）")
    p.add_argument("--offset-mode", default="bpm_line", choices=["bpm_line", "zero"],
                   help="Bestdori 导出 offset 编码（默认 bpm_line）")
    args = p.parse_args()

    songs = json.loads(Path(args.songs).read_text(encoding="utf-8"))["songs"]
    if args.title:
        songs = [s for s in songs if args.title in s["title"]]
    cfg = ChartConfig(bpm=args.given_bpm, onset_impl=args.onset_impl,
                      pitch_backend=args.pitch_backend,
                      centroid_fallback=not args.no_centroid_fallback)
    report = []
    for song in songs:
        y = load_cached(Path(song["path"]), 22050)
        c = cfg  # BPM 默认估计、官方值只作对照；--given-bpm 时 bpm_source='given' 标注
        t0 = time.perf_counter()
        a = analyze(y, 22050, c)
        t_an = time.perf_counter() - t0
        d = a.diagnostics
        print(f"\n=== {song['title']}（{song.get('artist', '')}）官方 {song['bpm']:.0f} BPM，音频 {a.duration_s:.0f} s ===")
        print(f"BPM {a.bpm:.2f}（来源 {a.bpm_source}，与官方差 {a.bpm - song['bpm']:+.2f}）  偏移 {a.grid.offset * 1000:.0f} ms  "
              f"rival {a.grid.rival_ratio:.2f}  小节相位{'可信' if d['bar_reliable'] else '不可信'}  "
              f"onset {a.onset_impl}（证据 {d['evidence_impl']}）音高 {a.pitch_backend}  分析 {t_an:.1f} s")
        # 倍频歧义兜底：只报慢/快二选一、不改判定；给定 BPM 时不打扰（单候选本就不报）
        amb = a.grid.fusion.get("octave_ambiguity") if a.grid.fusion else None
        if amb and a.bpm_source != "given":
            prompt = octave_ambiguity_prompt(amb)
            if prompt:
                print(prompt)
        print(f"onset {d['n_onsets']} → 量化后候选 {d['n_candidates']}（离格 {d['n_off_grid']}）  "
              f"有音高 {d['n_pitched']}  持续音候选 {d['n_sustain']}（音高 {d['n_sustain_pitch']} / 能量 {d['n_sustain_energy']}）")
        print("段落等级: " + " ".join(f"{s['start_s']:.0f}s:{s['energy_level']}" for s in d["sections"]))
        out_dir = Path(args.out) / Path(song["path"]).stem
        entry = {"title": song["title"], "artist": song.get("artist", ""), "bpm_official": song["bpm"],
                 "bpm_est": a.bpm, "bpm_source": a.bpm_source, "octave_ambiguity": amb,
                 "duration_s": a.duration_s, "diagnostics": {k: v for k, v in d.items() if k != "sections"},
                 "sections": d["sections"], "charts": {}}
        for diff in args.difficulties:
            t0 = time.perf_counter()
            ch = generate_chart(a, diff, c, title=song["title"])
            st = ch.meta["stats"]
            lanes = np.array(st["lanes"], dtype=float)
            lane_pct = lanes / max(1, lanes.sum()) * 100
            print(f"  [{diff}] 音符 {st['notes']}（类型 {st['types']}，事件 {st['events']}）"
                  f"  NPS {st['nps']:.2f}（目标区间 {ch.meta['budget']['nps_interval']}，峰值2s {ch.meta['peak_nps_2s']:.2f}"
                  f"/上限 {ch.meta['budget']['peak_cap_nps']:.2f}）  预测等级 {ch.meta['predicted_level']}"
                  f"  轨道% {' '.join(f'{x:3.0f}' for x in lane_pct)}  生成 {time.perf_counter() - t0:.1f} s"
                  f"  丢弃 {ch.meta['n_dropped']} 降级 {ch.meta['demoted']}"
                  f"  长按保底转化 {ch.meta['long_converted']} 峰值删 {ch.meta['peak_removed']}")
            dens = st["density"]
            print("          每10s: " + " ".join(f"{x:3d}" for x in dens))
            print("          曲线: " + bar(dens))
            # 官方 NPS（游戏尺寸时长）与可玩性检查（评估器规则）
            ref = CALIBRATION_SONGS.get(song["title"])
            if ref and diff in ref["counts"]:
                off_nps = ref["counts"][diff] / ref["duration_s"]
                print(f"          官方 {ref['counts'][diff]} 音符 / {ref['duration_s']} s = NPS {off_nps:.2f}"
                      f"  → 生成/官方 = {st['nps'] / off_nps:.2f}")
            notes_d = [dict(time_ms=n.time_ms, lane=n.lane, type=n.type,
                            **({"end_ms": n.end_ms} if n.end_ms is not None else {}),
                            **({"end_lane": n.end_lane} if n.end_lane is not None else {}),
                            **({"end_flick": True} if n.end_flick else {}),
                            **({"direction": n.direction} if n.type == "slide" else {}))
                       for n in ch.sorted_notes()]
            issues = playability_checks(notes_d, ch.bpm, diff)
            print(f"          可玩性检查: {'通过' if not issues else f'{len(issues)} 个问题，例如 ' + '；'.join(issues[:3])}")
            entry.setdefault("checks", {})[diff] = {"issues": len(issues), "examples": issues[:5]}
            out_dir.mkdir(parents=True, exist_ok=True)
            (out_dir / f"{diff}.json").write_text(to_internal_json(ch), encoding="utf-8")
            try:
                elements, warnings = export_bestdori(ch, offset_mode=args.offset_mode)
                (out_dir / f"{diff}.bestdori.json").write_text(
                    json.dumps(elements, ensure_ascii=False), encoding="utf-8")
                if warnings:
                    print(f"          Bestdori 导出警告: {warnings}")
            except Exception as exc:  # Bestdori 导出失败不影响内部 JSON
                print(f"          (Bestdori 导出跳过: {exc!r})")
            entry["charts"][diff] = {**st, "predicted_level": ch.meta["predicted_level"],
                                     "peak_nps_2s": ch.meta["peak_nps_2s"],
                                     "budget": ch.meta["budget"]}
        report.append(entry)
    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    raise SystemExit(main())
