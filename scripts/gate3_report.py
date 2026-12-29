#!/usr/bin/env python3
"""ChartForge 关卡 3 校准验收报告（新口径，裁决 b/c 落地）。

用法（仓库根目录，协调者约定）：
    python scripts/gate3_report.py \
        --generate-json out/generate_rest.json out/generate_egaku.json \
        --pitch-json out/pitch_voiced.json --out-dir out \
        --json out/gate3_report.json

输入：
  1. generate.py 的 --json 报告（list，可多个合并；每首含
     title/bpm_official/bpm_est/bpm_source/duration_s/diagnostics/
     sections/charts/checks）。报告 entry 不存音频 stem，故 stem 靠扫描
     --out-dir 子目录、读内部 JSON 的 meta.title 匹配（内部格式
     meta.title/meta.difficulty/meta.bpm/meta.offset_ms，见
     src/chartforge/export.py 与 chart.Chart.to_dict）。匹配不上、
     重复 title、entry.charts 有而文件缺失，都进 errors 并以退出码 2
     显式报错（报告 JSON 仍写出），不静默跳过。
  2. out/<stem>/<DIFF>.json 内部谱面（DIFF=EASY/NORMAL/HARD/EXPERT/
     SPECIAL；<DIFF>.bestdori.json 不读，往返校验现算）。
  3. --pitch-json（可选）：每首 voiced_pyin/voiced_yin。接受三种形态：
     pitch_check.py 的 {"results": [{title, voiced_pyin, voiced_yin}] }、
     裸 list [{title, ...}]、{title: {voiced_pyin, voiced_yin}}。
     文件缺失/某首缺失标 pitch_status="unverified"（未验），不编造。

口径定义（报告 JSON 的 definitions 字段同步带一份，供最终报告引用）：
  - 严格口径事件数 = evaluate_chart.note_events(notes) 长度：tap/flick/
    方向滑键/长按头/非 hidden 中间节点/长按尾各计 1（官方物量口径）。
  - 按下事件数 = evaluate_chart.press_events(notes) 长度：严格口径去掉
    长按尾松手（long_tail）；尾粉键（end_flick 的尾）是滑动动作，保留。
  - 首末生成音跨度 span_s = (严格事件最大 time_ms − 最小 time_ms)/1000。
    注意：跨度不含首音前/末音后的静默，与官方侧文档时长（整曲游戏尺寸
    时长）分母不对称，这是裁决 c 的既定口径，读密度比时须知情。
    严格事件 <2 个或跨度为 0 时 span_s/gen_nps_new 等为 null。
  - 生成侧 NPS新 gen_nps_new = 严格事件数 ÷ span_s；
    按下 NPS press_nps = 按下事件数 ÷ span_s（同跨度分母）。
  - 官方侧 NPS新 official_nps_new = (官方音符数 − 6) ÷ 文档时长；
    −6 是每谱固定 6 个技能音符（黄键），生成器不生成，故官方侧先扣掉
    再比。官方音符数/时长/等级出自 evaluate_chart.CALIBRATION_SONGS
    （来源《官方谱密度统计.md》）。无官方参照的档位（四首歌的 SPECIAL、
    非校准歌）official_* / density_ratio / official_level 为 null。
  - 密度比新口径 density_ratio = gen_nps_new ÷ official_nps_new，
    合格线 0.9–1.1（含端点）判定 density_pass；无官方参照为 null。
  - 预测等级 predicted_level 优先内部 JSON meta.predicted_level，
    缺失时用 evaluate_chart.predict_level(notes, difficulty) 现算，
    来源记在 predicted_level_source（meta/recomputed/null）。
    level_diff = 官方等级 − 预测等级；分类 level_category：
    exact（=0 精确）/ float_plus1（=+1 单向浮动合格）/
    over（<0 报高）/ under_ge2（≥2 低估）。可比档位 = 两边都有等级，
    五首校准歌共 21 个（4 首×4 档 + キズナミュージック♪ 5 档）。
  - 峰值 peak_nps_2s_strict = evaluate_chart.peak_nps(严格事件, 2s)
    的 2 秒滑窗 [t, t+2s) 峰值 NPS；上限 peak_cap =
    min(10, gen_nps_new × 1.8)，注意均值用的是新口径 gen_nps_new
    （严格事件数÷首末跨度），不是旧口径的严格数÷文档/音频时长。
    meta_peak_nps_2s 保留内部 JSON meta.peak_nps_2s 原值对照
    （生成侧在 lane 分配前的 skeleton 事件上算，与现算值可有小差）。
  - peak_removed 取 meta.peak_removed 原值（峰值封顶事后删音数），
    缺失为 null。
  - 类型占比 ratios：分母统一为按下事件数（press_events 长度，
    ratio_denominator="press_events"），分子：
      long  = type=="long" 的音符数（长按头数；中间节点不另计）；
      flick = type=="flick" 音符数 + 长按尾粉键数（end_flick/tail_flick）
              + 非 hidden 中间节点中带 flick 的节点数（含尾粉键口径）；
      slide = type=="slide" 的音符数（方向滑键，SPECIAL 特有）；
      double = 参与双押的按下事件数，即同一时刻（round(time_ms)
              分组，与 playability_checks 同口径）≥2 个按下事件时，
              这些事件全部计入分子；同时报 double_moments（双押时刻数）
              与 double_press_events（参与事件数）两个原始计数。
    原始计数在 counts，占比在 ratios；分母为 0 时占比为 null。
  - 轨道分布 lane_pct_press：按下事件按 lane 0–6 的百分比（7 个数，
    和约 100；越界 lane 计入分母但不进任何一轨，另报
    lane_out_of_range 计数）。长按尾的 end_lane 不计（松手非按下）。
  - 可玩性违规 playability_violations =
    len(evaluate_chart.playability_checks(notes, bpm, difficulty))，
    bpm 取 meta.bpm，缺失退回 generate 报告 bpm_est；examples 只留
    前 10 条。缺 bpm 时违规数为 null 并在 examples 说明。
  - Bestdori 往返 roundtrip：chartforge.export.roundtrip_check(
    内部 dict, offset_mode="bpm_line")，返回问题清单，空 = 无差
    （ok=true）；ok=false 时 issues 留前 10 条。导入/导出异常时
    ok=null 并记 error（未验，不冒充通过）。注意该校验只对表长按
    头/尾，中间判定节点不在其对表范围（export.py docstring 明示）。
  - 每首汇总：bpm_est/bpm_official/bpm_diff/bpm_source 取 generate
    报告；offset_ms 取内部 JSON meta.offset_ms（generate 的
    diagnostics 里没有 offset；各档不一致时 offset_ms 为 null 并在
    offset_ms_by_difficulty 逐档列出）；rival_ratio/n_onsets 取
    diagnostics（缺失退回 meta.rival_ratio / null）；
    section_levels 为 sections 的 energy_level 序列；
    voiced_pyin/voiced_yin <0.05 标 pitch_absent（主口径看 pyin，
    pyin 缺失才看 yin；两者各自的标记在 pitch_absent_pyin/yin；
    都缺失 pitch_status="unverified"、pitch_absent=null）。
  - 标注：OUTSIDER RODEO / Requiem for Fate / Masquerade Rhapsody
    Request half_beat_pending=true（半拍歧义待人工，关卡2文档 §3.2，
    其生成数字暂定）；エガクミライ given=true、
    counts_toward_blind_test=false（给定 BPM 88，不计盲测，§3.1），
    若其 bpm_source 不是 "given" 会进 warnings 提醒核对。
  - 顶层 summary：密度比合格/可比、预测等级 exact/float_plus1/over/
    under_ge2 计数（另报 abs 偏差≥2 计数）、可玩性总违规、
    往返失败/已验/未验数、峰值超上限数、缺失谱面数。

只依赖标准库 + evaluate_chart（标准库）；往返校验需 chartforge.export
（经 chart.py 依赖 numpy），导入失败时逐档记 ok=null，不拖垮整份报告。
不调参、不改生成代码；本脚本只读输入、写 --json 指定的一份报告。
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT / "src", ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import evaluate_chart as ev  # noqa: E402

DIFFICULTIES = ("EASY", "NORMAL", "HARD", "EXPERT", "SPECIAL")
SKILL_NOTES = 6  # 每谱固定技能音符数，官方侧 NPS新先扣掉（生成器不生成）
HALF_BEAT_PENDING = {"OUTSIDER RODEO", "Requiem for Fate",
                     "Masquerade Rhapsody Request"}
GIVEN_TITLES = {"エガクミライ"}  # 给定 BPM，不计盲测（关卡2文档 §3.1）
LEVEL_CATEGORY_ZH = {"exact": "精确", "float_plus1": "单向浮动+1",
                     "over": "报高", "under_ge2": "低估≥2"}

DEFINITIONS = {
    "strict_events": "note_events 长度：长按头/非hidden节点/尾各计1（官方物量）",
    "press_events": "press_events 长度：严格口径去掉长按尾松手，尾粉键保留",
    "span_s": "(严格事件最大time_ms-最小time_ms)/1000，不含首末静默",
    "gen_nps_new": "严格事件数/span_s",
    "press_nps": "按下事件数/span_s",
    "official_nps_new": "(官方音符数-6)/文档时长，-6为技能音符；无官方参照为null",
    "density_ratio": "gen_nps_new/official_nps_new，合格线0.9-1.1含端点",
    "level_diff": "官方等级-预测等级；0精确/+1单向浮动/<0报高/≥2低估",
    "peak_cap": "min(10, gen_nps_new*1.8)，均值用新口径；峰值为严格口径2s滑窗",
    "ratios_denominator": "按下事件数；flick含尾粉键；double为参与双押的按下事件数",
    "lane_pct_press": "按下事件的7轨百分比，长按尾end_lane不计",
    "roundtrip": "export.roundtrip_check(offset_mode='bpm_line')，空清单=无差",
}


def _r(x, nd=6):
    return None if x is None else round(float(x), nd)


# ---------------------------------------------------------------- 官方参照
def official_ref(title: str, difficulty: str) -> dict | None:
    """校准歌某档官方参照；无官方参照（无此歌/无此档，如四首的 SPECIAL）返回 None。"""
    song = ev.CALIBRATION_SONGS.get(title)
    if song is None or difficulty not in song["counts"]:
        return None
    return {"note_count": song["counts"][difficulty],
            "duration_s": song["duration_s"],
            "level": song.get("levels", {}).get(difficulty)}


def official_nps_new(note_count: float, duration_s: float) -> float:
    """官方侧 NPS新 = (官方音符数 − 6) ÷ 文档时长（−6 技能音符）。"""
    return (note_count - SKILL_NOTES) / duration_s


def classify_level(official_level, predicted_level) -> tuple[int | None, str | None]:
    """(level_diff=官方−预测, 分类)；任一缺失返回 (None, None)。"""
    if official_level is None or predicted_level is None:
        return None, None
    diff = int(official_level) - int(predicted_level)
    if diff == 0:
        cat = "exact"
    elif diff == 1:
        cat = "float_plus1"
    elif diff < 0:
        cat = "over"
    else:
        cat = "under_ge2"
    return diff, cat


# ---------------------------------------------------------------- 单档指标
def chart_metrics(chart: dict, title: str, difficulty: str,
                  bpm_fallback: float | None = None,
                  file_label: str | None = None) -> dict:
    """一张内部谱面 dict 的关卡 3 新口径指标（口径见模块 docstring）。"""
    meta = chart.get("meta", {}) or {}
    notes = sorted(chart.get("notes", []) or [], key=lambda n: n["time_ms"])
    strict = ev.note_events(notes)
    press = ev.press_events(notes)
    span_s = None
    if len(strict) >= 2:
        span = (strict[-1]["time_ms"] - strict[0]["time_ms"]) / 1000.0
        span_s = span if span > 0 else None
    gen_nps = len(strict) / span_s if span_s else None
    press_nps = len(press) / span_s if span_s else None

    ref = official_ref(title, difficulty)
    off_nps = official_nps_new(ref["note_count"], ref["duration_s"]) if ref else None
    ratio = gen_nps / off_nps if (gen_nps is not None and off_nps) else None
    density_pass = (0.9 - 1e-12 <= ratio <= 1.1 + 1e-12) if ratio is not None else None

    predicted = meta.get("predicted_level")
    pred_source = "meta" if predicted is not None else None
    if predicted is None:
        pred = ev.predict_level(notes, difficulty)
        if pred is not None:
            predicted, pred_source = pred["predicted_level"], "recomputed"
    official_level = ref["level"] if ref else None
    level_diff, level_cat = classify_level(official_level, predicted)

    peak, peak_t = ev.peak_nps(strict, 2.0)
    peak_cap = min(10.0, gen_nps * 1.8) if gen_nps is not None else None
    meta_peak = meta.get("peak_nps_2s")

    # 类型计数/占比：分母统一按下事件数（定义见 docstring）
    n_long = sum(1 for n in notes if n["type"] == "long")
    n_flick = sum(1 for n in notes if n["type"] == "flick")
    n_flick += sum(1 for n in notes if n["type"] == "long"
                   and n.get("end_flick", n.get("tail_flick")))
    n_flick += sum(1 for n in notes if n["type"] == "long"
                   for c in n.get("connections", [])[1:-1]
                   if not c.get("hidden") and c.get("flick"))
    n_slide = sum(1 for n in notes if n["type"] == "slide")
    by_time = Counter(round(e["time_ms"]) for e in press)
    double_moments = sum(1 for c in by_time.values() if c >= 2)
    double_press = sum(c for c in by_time.values() if c >= 2)
    denom = len(press)
    ratios = {k: _r(v / denom) if denom else None for k, v in
              (("long", n_long), ("flick", n_flick),
               ("slide", n_slide), ("double", double_press))}

    lane_counts = Counter(e["lane"] for e in press)
    bpm_used = meta.get("bpm") or bpm_fallback
    if bpm_used:
        issues = ev.playability_checks(notes, float(bpm_used), difficulty)
        violations, examples = len(issues), issues[:10]
    else:
        violations, examples = None, ["缺 bpm（meta.bpm 与 bpm_est 均无），可玩性未验"]

    return {
        "difficulty": difficulty,
        "file": file_label,
        "bpm": meta.get("bpm"),
        "offset_ms": meta.get("offset_ms"),
        "n_notes": len(notes),
        "strict_events": len(strict),
        "press_events": len(press),
        "first_strict_ms": _r(strict[0]["time_ms"], 3) if strict else None,
        "last_strict_ms": _r(strict[-1]["time_ms"], 3) if strict else None,
        "span_s": _r(span_s),
        "gen_nps_new": _r(gen_nps),
        "press_nps": _r(press_nps),
        "official_note_count": ref["note_count"] if ref else None,
        "official_duration_s": ref["duration_s"] if ref else None,
        "official_nps_new": _r(off_nps),
        "density_ratio": _r(ratio),
        "density_pass": density_pass,
        "predicted_level": predicted,
        "predicted_level_source": pred_source,
        "official_level": official_level,
        "level_diff": level_diff,
        "level_category": level_cat,
        "level_category_zh": LEVEL_CATEGORY_ZH.get(level_cat),
        "peak_nps_2s_strict": _r(peak),
        "peak_window_start_ms": _r(peak_t, 3) if strict else None,
        "peak_cap": _r(peak_cap),
        "peak_pass": (peak <= peak_cap + 1e-9) if peak_cap is not None else None,
        "meta_peak_nps_2s": _r(meta_peak),
        "peak_meta_diff": _r(peak - meta_peak) if meta_peak is not None else None,
        "peak_removed": meta.get("peak_removed"),
        "counts": {"long": n_long, "flick_incl_tail": n_flick,
                   "slide": n_slide, "double_moments": double_moments,
                   "double_press_events": double_press},
        "ratios": ratios,
        "ratio_denominator": "press_events",
        "ratio_denominator_count": denom,
        "lane_counts_press": [lane_counts.get(i, 0) for i in range(7)],
        "lane_pct_press": [_r(x * 100, 3) for x in ev.lane_hist(press)],
        "lane_out_of_range": sum(c for lane, c in lane_counts.items()
                                 if not 0 <= lane <= 6),
        "playability_violations": violations,
        "playability_examples": examples,
        "roundtrip": roundtrip_result(chart),
        "meta_stats": meta.get("stats"),
        "budget": meta.get("budget"),
        "n_dropped": meta.get("n_dropped"),
        "demoted": meta.get("demoted"),
        "long_converted": meta.get("long_converted"),
    }


def roundtrip_result(chart: dict) -> dict:
    """Bestdori 往返（bpm_line）：ok True/False/None(未验)，附差异摘要。"""
    try:
        from chartforge.export import roundtrip_check
        issues = roundtrip_check(chart, offset_mode="bpm_line")
    except Exception as exc:  # 导入失败（无 numpy 等）或导出拒绝：显式未验
        return {"ok": None, "offset_mode": "bpm_line", "n_issues": None,
                "issues": [], "error": f"{type(exc).__name__}: {exc}"}
    return {"ok": len(issues) == 0, "offset_mode": "bpm_line",
            "n_issues": len(issues), "issues": issues[:10], "error": None}


# ---------------------------------------------------------------- 输入装配
def load_generate_entries(paths: list[str], errors: list[str]) -> list[dict]:
    """合并多个 generate --json 报告；重复 title 进 errors（保留先到者）。"""
    entries, seen = [], {}
    for path in paths:
        try:
            data = json.loads(Path(path).read_text(encoding="utf-8"))
        except Exception as exc:
            errors.append(f"generate 报告读不了 {path}: {type(exc).__name__}: {exc}")
            continue
        if isinstance(data, dict):  # 容错：{"results"/"songs": [...]}
            data = data.get("results") or data.get("songs") or []
        if not isinstance(data, list):
            errors.append(f"generate 报告不是 list {path}: {type(data).__name__}")
            continue
        for entry in data:
            title = entry.get("title")
            if not title:
                errors.append(f"generate 报告 {path} 有 entry 缺 title: {entry!r:.200}")
                continue
            if title in seen:
                errors.append(f"generate 报告 title 重复 {title!r}"
                              f"（{seen[title]} 与 {path}），保留先到者")
                continue
            seen[title] = path
            entries.append(entry)
    return entries


def scan_out_dir(out_dir: str, errors: list[str], warnings: list[str]) -> dict:
    """扫描 out/<stem>/<DIFF>.json，按 meta.title 建索引。

    返回 {title: {"stem": stem, "charts": {DIFF: (path, chart_dict)}}}。
    meta.title 缺失/文件坏/同 title 同档多份都进 errors，不静默跳过。
    """
    index: dict[str, dict] = {}
    base = Path(out_dir)
    if not base.is_dir():
        errors.append(f"out-dir 不存在或不是目录: {out_dir}")
        return index
    for sub in sorted(p for p in base.iterdir() if p.is_dir()):
        for f in sorted(sub.glob("*.json")):
            if f.name.endswith(".bestdori.json"):
                continue
            diff = f.stem.upper()
            if diff not in DIFFICULTIES:
                warnings.append(f"忽略非难度内部谱面文件: {f}")
                continue
            try:
                chart = json.loads(f.read_text(encoding="utf-8"))
            except Exception as exc:
                errors.append(f"内部谱面读不了 {f}: {type(exc).__name__}: {exc}")
                continue
            meta = chart.get("meta", {}) or {}
            title = meta.get("title")
            if not title:
                errors.append(f"内部谱面 meta.title 缺失，无法与 generate 报告匹配: {f}")
                continue
            meta_diff = str(meta.get("difficulty") or diff).upper()
            if meta_diff != diff:
                warnings.append(f"{f} 文件名难度 {diff} 与 meta.difficulty "
                                f"{meta_diff} 不一致，按文件名计")
            slot = index.setdefault(title, {"stem": sub.name, "charts": {}})
            if slot["stem"] != sub.name:
                errors.append(f"title {title!r} 出现在多个 stem 目录: "
                              f"{slot['stem']!r} 与 {sub.name!r}")
            if diff in slot["charts"]:
                errors.append(f"title {title!r} 难度 {diff} 有多份内部谱面，"
                              f"保留 {slot['charts'][diff][0]}，另有 {f}")
                continue
            slot["charts"][diff] = (str(f), chart)
    return index


def load_pitch(path: str | None, warnings: list[str]) -> dict:
    """pitch_voiced.json -> {title: {voiced_pyin, voiced_yin}}；缺失返回 {} 并警告。"""
    if not path:
        warnings.append("未给 --pitch-json，voiced ratio 未验")
        return {}
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except Exception as exc:
        warnings.append(f"pitch 文件读不了 {path}（voiced 未验）: "
                        f"{type(exc).__name__}: {exc}")
        return {}
    rows = []
    if isinstance(data, dict) and isinstance(data.get("results"), list):
        rows = data["results"]
    elif isinstance(data, list):
        rows = data
    elif isinstance(data, dict):
        rows = [{"title": t, **(v if isinstance(v, dict) else {})}
                for t, v in data.items()]
    out = {}
    for row in rows:
        if isinstance(row, dict) and row.get("title"):
            out[row["title"]] = {"voiced_pyin": row.get("voiced_pyin"),
                                 "voiced_yin": row.get("voiced_yin")}
    if not out:
        warnings.append(f"pitch 文件 {path} 里没解析出任何 title/voiced，voiced 未验")
    return out


def _pitch_fields(pitch: dict | None) -> dict:
    pyin = (pitch or {}).get("voiced_pyin")
    yin = (pitch or {}).get("voiced_yin")
    absent_pyin = pyin < 0.05 if pyin is not None else None
    absent_yin = yin < 0.05 if yin is not None else None
    absent = absent_pyin if absent_pyin is not None else absent_yin
    return {"voiced_pyin": pyin, "voiced_yin": yin,
            "pitch_absent_pyin": absent_pyin, "pitch_absent_yin": absent_yin,
            "pitch_absent": absent,
            "pitch_status": ("unverified" if absent is None
                             else "absent" if absent else "verified")}


def build_report(entries: list[dict], index: dict, pitch: dict,
                 errors: list[str], warnings: list[str]) -> dict:
    """装配完整报告 dict（songs/summary/definitions/errors/warnings）。"""
    songs = []
    entry_titles = set()
    for entry in entries:
        title = entry["title"]
        entry_titles.add(title)
        slot = index.get(title)
        diag = entry.get("diagnostics", {}) or {}
        sections = entry.get("sections", []) or []
        song = {
            "title": title,
            "artist": entry.get("artist"),
            "stem": slot["stem"] if slot else None,
            "bpm_est": entry.get("bpm_est"),
            "bpm_official": entry.get("bpm_official"),
            "bpm_diff": _r(entry["bpm_est"] - entry["bpm_official"])
                        if entry.get("bpm_est") is not None
                        and entry.get("bpm_official") is not None else None,
            "bpm_source": entry.get("bpm_source"),
            "given": title in GIVEN_TITLES,
            "counts_toward_blind_test": title not in GIVEN_TITLES,
            "half_beat_pending": title in HALF_BEAT_PENDING,
            "duration_s_audio": entry.get("duration_s"),
            "rival_ratio": diag.get("rival_ratio"),
            "n_onsets": diag.get("n_onsets"),
            "diagnostics": diag,
            "sections": sections,
            "section_levels": [s.get("energy_level") for s in sections
                               if isinstance(s, dict)],
            **_pitch_fields(pitch.get(title)),
            "charts": {},
        }
        if song["given"] and song["bpm_source"] != "given":
            warnings.append(f"{title} 应为给定 BPM（given），但 bpm_source="
                            f"{song['bpm_source']!r}，请核对生成方式")
        if slot is None:
            errors.append(f"generate 报告的 {title!r} 在 out-dir 下找不到"
                          f" meta.title 匹配的内部谱面（stem 匹配失败）")
            song["offset_ms"] = None
            song["offset_source"] = None
            song["offset_ms_by_difficulty"] = {}
            songs.append(song)
            continue
        expected = set((entry.get("charts") or {}).keys())
        found = set(slot["charts"].keys())
        for diff in sorted(expected - found):
            errors.append(f"{title} {diff}: generate 报告有此档但 "
                          f"out/{slot['stem']}/{diff}.json 缺失")
            song["charts"][diff] = {"difficulty": diff, "error": "内部谱面文件缺失"}
        for diff in sorted(found - expected):
            if expected:
                warnings.append(f"{title} {diff}: 有内部谱面但 generate 报告 "
                                f"charts 里没有此档，照常评估")
        offsets = {}
        for diff in DIFFICULTIES:
            if diff not in slot["charts"]:
                continue
            path, chart = slot["charts"][diff]
            metrics = chart_metrics(chart, title, diff,
                                    bpm_fallback=entry.get("bpm_est"),
                                    file_label=path)
            # rival_ratio 退回 meta（diagnostics 缺失时）
            if song["rival_ratio"] is None:
                song["rival_ratio"] = (chart.get("meta", {}) or {}).get("rival_ratio")
            offsets[diff] = metrics["offset_ms"]
            song["charts"][diff] = metrics
        uniq = {v for v in offsets.values() if v is not None}
        song["offset_ms_by_difficulty"] = offsets
        song["offset_ms"] = uniq.pop() if len(uniq) == 1 else None
        song["offset_source"] = ("meta.offset_ms" if song["offset_ms"] is not None
                                 else None)
        if len(uniq) > 1:
            warnings.append(f"{title} 各档 meta.offset_ms 不一致: {offsets}")
        if not offsets or all(v is None for v in offsets.values()):
            warnings.append(f"{title} offset 找不到（diagnostics 无 offset，"
                            f"meta.offset_ms 也缺失），记 null")
        songs.append(song)
    for title in sorted(set(index) - entry_titles):
        errors.append(f"out-dir 里有内部谱面 title {title!r}"
                      f"（stem={index[title]['stem']!r}）但 generate 报告里没有此歌")

    charts = [c for s in songs for c in s["charts"].values() if "error" not in c]
    missing = sum(1 for s in songs for c in s["charts"].values() if "error" in c)
    dens = [c for c in charts if c["density_ratio"] is not None]
    lvl = [c for c in charts if c["level_category"] is not None]
    summary = {
        "n_songs": len(songs),
        "n_charts": len(charts),
        "n_missing_charts": missing,
        "density_pass": sum(1 for c in dens if c["density_pass"]),
        "density_comparable": len(dens),
        "density_fail": sum(1 for c in dens if not c["density_pass"]),
        "level_comparable": len(lvl),
        "level_exact": sum(1 for c in lvl if c["level_category"] == "exact"),
        "level_float_plus1": sum(1 for c in lvl if c["level_category"] == "float_plus1"),
        "level_over": sum(1 for c in lvl if c["level_category"] == "over"),
        "level_under_ge2": sum(1 for c in lvl if c["level_category"] == "under_ge2"),
        "level_abs_deviation_ge2": sum(1 for c in lvl if abs(c["level_diff"]) >= 2),
        "playability_total_violations": sum(
            c["playability_violations"] for c in charts
            if c["playability_violations"] is not None),
        "playability_unverified_charts": sum(
            1 for c in charts if c["playability_violations"] is None),
        "roundtrip_fail": sum(1 for c in charts if c["roundtrip"]["ok"] is False),
        "roundtrip_checked": sum(1 for c in charts if c["roundtrip"]["ok"] is not None),
        "roundtrip_unverified": sum(1 for c in charts if c["roundtrip"]["ok"] is None),
        "peak_over_cap": sum(1 for c in charts if c["peak_pass"] is False),
        "n_errors": len(errors),
        "n_warnings": len(warnings),
    }
    return {"schema_version": 1, "definitions": DEFINITIONS, "songs": songs,
            "summary": summary, "errors": errors, "warnings": warnings}


# ---------------------------------------------------------------- 人类摘要
def _cell_ratio(c: dict | None) -> str:
    if not c or "error" in c or c["density_ratio"] is None:
        return "-"
    return f"{c['density_ratio']:.2f}{'✓' if c['density_pass'] else '✗'}"


def _cell_level(c: dict | None) -> str:
    if not c or "error" in c or c["predicted_level"] is None:
        return "-"
    off = c["official_level"] if c["official_level"] is not None else "-"
    return f"{c['predicted_level']}/{off}"


def format_summary(report: dict) -> str:
    lines = ["=== 关卡3 新口径摘要（密度比=生成NPS新/官方NPS新，合格 0.9-1.1）==="]
    for song in report["songs"]:
        tags = []
        if song["given"]:
            tags.append("given不计盲测")
        if song["half_beat_pending"]:
            tags.append("半拍待人工")
        if song["pitch_status"] == "unverified":
            tags.append("voiced未验")
        elif song["pitch_absent"]:
            tags.append("pitch_absent")
        lines.append(
            f"{song['title']} stem={song['stem']} "
            f"BPM est={song['bpm_est']} official={song['bpm_official']} "
            f"source={song['bpm_source']} offset_ms={song['offset_ms']} "
            f"rival={song['rival_ratio']} n_onsets={song['n_onsets']} "
            f"voiced pyin/yin={song['voiced_pyin']}/{song['voiced_yin']} "
            f"段落等级={song['section_levels']}"
            + (f" [{' '.join(tags)}]" if tags else ""))
    short = {"EASY": "E", "NORMAL": "N", "HARD": "H", "EXPERT": "EX", "SPECIAL": "SP"}
    for title, cell in (("密度比", _cell_ratio), ("预测/官方等级", _cell_level)):
        lines.append(f"-- {title} --")
        lines.append("歌曲".ljust(30) + "".join(short[d].rjust(9) for d in DIFFICULTIES))
        for song in report["songs"]:
            lines.append(song["title"][:30].ljust(30) + "".join(
                cell(song["charts"].get(d)).rjust(9) for d in DIFFICULTIES))
    s = report["summary"]
    lines.append(
        f"汇总: 密度比合格 {s['density_pass']}/{s['density_comparable']}，"
        f"预测等级可比 {s['level_comparable']}（精确 {s['level_exact']}、"
        f"单向浮动+1 {s['level_float_plus1']}、报高 {s['level_over']}、"
        f"低估≥2 {s['level_under_ge2']}），"
        f"可玩性总违规 {s['playability_total_violations']}，"
        f"往返失败 {s['roundtrip_fail']}/{s['roundtrip_checked']}"
        f"（未验 {s['roundtrip_unverified']}），"
        f"峰值超上限 {s['peak_over_cap']}，缺失谱面 {s['n_missing_charts']}")
    for w in report["warnings"]:
        lines.append(f"警告: {w}")
    for e in report["errors"]:
        lines.append(f"错误: {e}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="ChartForge 关卡3 新口径评估报告")
    ap.add_argument("--generate-json", nargs="+", action="append", required=True,
                    metavar="PATH", help="generate.py --json 报告（可多个合并）")
    ap.add_argument("--pitch-json", default=None,
                    help="voiced ratio 报告（缺失则标未验）")
    ap.add_argument("--out-dir", default="out",
                    help="内部谱面目录 out/<stem>/<DIFF>.json")
    ap.add_argument("--json", default=None, help="完整报告 JSON 输出路径")
    args = ap.parse_args(argv)

    errors: list[str] = []
    warnings: list[str] = []
    gen_paths = [p for group in args.generate_json for p in group]
    entries = load_generate_entries(gen_paths, errors)
    index = scan_out_dir(args.out_dir, errors, warnings)
    pitch = load_pitch(args.pitch_json, warnings)
    report = build_report(entries, index, pitch, errors, warnings)
    report["inputs"] = {"generate_json": gen_paths,
                        "pitch_json": args.pitch_json, "out_dir": args.out_dir}
    # summary 里的计数在 build 时已含当时 errors/warnings；此处刷新以防口径漂移
    report["summary"]["n_errors"] = len(report["errors"])
    report["summary"]["n_warnings"] = len(report["warnings"])
    if args.json:
        out = Path(args.json)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, ensure_ascii=False, indent=2),
                       encoding="utf-8")
    print(format_summary(report))
    return 2 if report["errors"] else 0


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(main())
