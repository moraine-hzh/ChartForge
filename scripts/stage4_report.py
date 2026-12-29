#!/usr/bin/env python3
"""ChartForge 阶段 4 双口径评估报告（修尺子：关卡 3 §6 第 7–9 项落地）。

为什么改口径（理由，输出 JSON 的 definitions 同步带一份）：
  关卡 3 前 evaluate_chart.evaluate() 的密度比两侧同用官方 cut 时长作
  分母、官方未扣技能音符，退化为总音符数之比；generate.py 打印的又是
  另一套旧口径（生成分母为完整音频时长）。两把尺子都量错了对象：
  生成谱是完整版（4–5 分钟，含 intro/主歌/outro 稀疏段），官方谱是
  cut 版（约 2 分钟，偏向副歌），直接比总数或比完整时长平均都会把
  「完整版结构稀疏」误读成「生成太稀」。阶段 4 起统一到关卡 3 新口径
  为主口径，旧口径只留显式字段 density_ratio_legacy 追溯、不推荐引用；
  预测等级唯一实现收敛到 src/chartforge/difficulty_predict（见
  evaluate_chart.predict_level 薄封装），不再两份复制漂移。

双报口径（合格线都不放宽，仍 0.9–1.1，两口径合格数都报）：
  a. 关卡 3 新口径 density_ratio（与关卡 3 报告可比，主口径）：
     生成侧 NPS = 严格事件数 ÷ 首末严格事件跨度 span_s；
     官方侧 NPS = (官方音符数 − 6) ÷ 文档时长（−6 技能音符）；
     density_ratio = 生成侧 ÷ 官方侧。单档其余指标（严格/按下数、
     预测 vs 官方分类、peak_removed、可玩性违规、类型占比、轨道分布）
     复用 gate3_report.chart_metrics，口径与关卡 3 完全一致。
  b. 段落加权（活跃段）口径 density_ratio_active（诊断口径）：
     官方侧不变；生成侧只在「活跃段」算 NPS。活跃段定义：把首末跨度
     按 --active-bin-s（默认 5s）切成等宽时间箱（末箱不足半箱并入
     前箱），箱密度 = 箱内严格事件数 ÷ 箱时长；箱密度 ≥
     --active-threshold-frac（默认 0.75）× 全谱平均密度（严格事件数
     ÷ span_s）的箱为活跃箱；活跃段 NPS = 活跃箱事件数 ÷ 活跃箱总
     时长。门槛默认 0.75 的理由：生成侧段落倍率归一化后最低档
     （energy_level=1 稀疏段）约 0.6×平均、次低档约 0.75–0.8×，
     0.5 门槛几乎切不掉任何段（实测活跃时长占比约 0.94、Δ 近乎
     无信息），0.75 大致只剔除最低档稀疏段；门槛可调，调参须在
     报告里注明（active_params 字段随报告走）。
     density_delta = density_ratio_active − density_ratio，
     量化完整版稀疏段对密度比的系统性压低幅度。
     为何用谱面自身密度分箱、不用 meta sections：谱面 meta 只有
     section_mults（倍率序列，无段落起止时间），验收集/慢歌补验又
     没有 generate 报告的 sections（start_s/end_s/energy_level）；
     自身密度法对校准/验收集/补验同一把尺子、只依赖谱面本身。
     代价须知情：按自身密度选段有自选择偏差，活跃段 NPS 恒 ≥ 全谱
     平均（被选箱密度都高于未选箱），density_delta ≥ 0 是构造使然，
     有信息量的是它的大小、不是符号；它回答「若只看高密度段，密度
     还差多少」，不证明生成已达标，更不能替代主口径合格判定——
     两口径合格数并列报，正是为了看清差距里有多少是结构性的。

输入装配（协调者全量跑法见 --help 示例）：
  --charts-dir 可给多个目录；每个目录的直接子目录是一个 stem
  （<stem>/<DIFF>.json 内部谱面，.bestdori.json 不读），目录本身直接
  含 <DIFF>.json 时也算一个 stem。身份以 stem 为准、title 取
  meta.title——慢歌补验盲测/给定两版同 title 不同 stem，不会撞。
  --generate-json（可选，可多个）提供 bpm_official/bpm_source/
  sections 等，按 title 匹配；同 title 多个 stem 时不猜、记 warning，
  BPM 标注退回谱面 meta.bpm_source。官方参照：校准五首用
  evaluate_chart.CALIBRATION_SONGS；慢歌补验《Embrace of light》
  官方数据（关卡 3 报告 §5：游戏版约 115s、等级 6/11/16/22、音符
  83/159/277/376）内置为补充参照；--official-json 可再给/覆盖
  {title: {bpm, duration_s, counts: {DIFF: n}, levels: {DIFF: lv}}}。
  无官方参照的档位（验收集四类、四首校准歌的 SPECIAL）密度比与等级
  分类为 null，只报自洽指标，不编造。

每首另报：BPM 盲测/给定标注（bpm_source=given 标「给定，不计盲测」，
estimated 标「盲测」）、EX vs SP 计数差（严格/按下事件数差，供给封顶
时为 0）、段落等级序列（generate 报告有 sections 时）。
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT / "src", ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import evaluate_chart as ev  # noqa: E402
import gate3_report as g3  # noqa: E402

DIFFICULTIES = g3.DIFFICULTIES
SKILL_NOTES = g3.SKILL_NOTES

# 补充官方参照（非校准集）：慢歌补验，来源关卡 3 报告 §5。
# duration_s=115 为游戏版约数（报告原文「游戏版约 115 s」），引用时知情。
EXTRA_OFFICIAL_REFS = {
    "Embrace of light": {
        "bpm": 76, "duration_s": 115.0,
        "counts": {"EASY": 83, "NORMAL": 159, "HARD": 277, "EXPERT": 376},
        "levels": {"EASY": 6, "NORMAL": 11, "HARD": 16, "EXPERT": 22},
        "source": "关卡3报告§5慢歌补验（duration_s为约数）",
    },
}

DEFINITIONS = {
    "density_ratio": "关卡3新口径（主口径）：生成严格事件数/首末跨度span_s "
                     "÷ 官方(音符数-6)/文档时长，合格线0.9-1.1含端点；"
                     "与关卡3报告可比",
    "density_ratio_active": "段落加权口径（诊断）：官方侧不变，生成侧只在"
                            "活跃段算NPS（活跃箱严格事件数/活跃箱总时长）"
                            "÷ 官方侧NPS；合格线仍0.9-1.1，不替代主口径",
    "active_segment": "首末跨度按active_bin_s切等宽箱（末箱不足半箱并入前箱），"
                      "箱密度>=active_threshold_frac×全谱平均密度者为活跃箱；"
                      "用谱面自身密度而非meta sections，因meta无段落边界、"
                      "验收集无generate sections，统一口径可比；自选择偏差使"
                      "活跃NPS恒>=全谱平均，delta大小才是信息量",
    "density_delta": "density_ratio_active - density_ratio，量化完整版稀疏段"
                     "对密度比的系统性压低幅度（构造上>=0）",
    "density_ratio_legacy": "旧口径严格事件总数之比（官方未-6），仅追溯，"
                            "不推荐引用",
    "level_category": "官方等级-预测等级：0精确/+1单向浮动/<0报高/>=2低估；"
                      "预测唯一实现src/chartforge/difficulty_predict",
    "bpm_label": "bpm_source=given标给定（不计盲测），estimated标盲测，"
                 "缺失标未知",
    "ex_sp_diff": "EXPERT与SPECIAL严格/按下事件数差（EX-SP），0=供给封顶同计数",
    "ratios_denominator": "类型占比分母=按下事件数（同gate3_report）",
    "lane_pct_press": "按下事件7轨百分比（同gate3_report）",
    "peak_removed": "meta.peak_removed原值（峰值封顶事后删音数），缺失null",
    "playability_violations": "evaluate_chart.playability_checks违规数",
}


def _r(x, nd=6):
    return None if x is None else round(float(x), nd)


# ---------------------------------------------------------------- 活跃段
def active_segment_metrics(notes: list[dict], bin_s: float = 5.0,
                           threshold_frac: float = 0.75) -> dict:
    """活跃段 NPS（定义与理由见模块 docstring 口径 b）。

    返回 active_nps/active_duration_s/active_events/active_time_fraction/
    active_event_fraction/mean_nps/threshold_nps/n_bins/n_active_bins；
    跨度不可算时数值字段为 None。
    """
    if bin_s <= 0:
        raise ValueError("active bin_s 必须为正")
    if not 0 < threshold_frac <= 1:
        raise ValueError("active threshold_frac 必须在 (0, 1]")
    strict = ev.note_events(notes)
    span_s = ev.event_span_s(strict)
    base = {"active_bin_s": bin_s, "active_threshold_frac": threshold_frac,
            "mean_nps": None, "threshold_nps": None, "n_bins": None,
            "n_active_bins": None, "active_events": None,
            "active_duration_s": None, "active_nps": None,
            "active_time_fraction": None, "active_event_fraction": None}
    if span_s is None:
        return base
    first_ms = min(e["time_ms"] for e in strict)
    n_bins = max(1, math.ceil(span_s / bin_s))
    durations = [bin_s] * n_bins
    durations[-1] = span_s - bin_s * (n_bins - 1)
    counts = [0] * n_bins
    for e in strict:
        idx = int((e["time_ms"] - first_ms) / 1000.0 / bin_s)
        counts[min(idx, n_bins - 1)] += 1
    if n_bins >= 2 and durations[-1] < bin_s / 2:  # 末箱太短并入前箱，免密度虚高
        counts[-2] += counts[-1]
        durations[-2] += durations[-1]
        counts.pop()
        durations.pop()
        n_bins -= 1
    mean_nps = len(strict) / span_s
    threshold = threshold_frac * mean_nps
    active = [(c, d) for c, d in zip(counts, durations)
              if d > 0 and c / d >= threshold - 1e-12]
    active_events = sum(c for c, _ in active)
    active_duration = sum(d for _, d in active)
    return {**base,
            "mean_nps": _r(mean_nps), "threshold_nps": _r(threshold),
            "n_bins": n_bins, "n_active_bins": len(active),
            "active_events": active_events,
            "active_duration_s": _r(active_duration),
            "active_nps": _r(active_events / active_duration)
                          if active_duration else None,
            "active_time_fraction": _r(active_duration / span_s),
            "active_event_fraction": _r(active_events / len(strict))}


# ---------------------------------------------------------------- 官方参照
def official_ref(title: str, difficulty: str,
                 extra_refs: dict | None = None) -> dict | None:
    """官方参照：校准表优先，其次补充表（内置 Embrace + --official-json）。"""
    ref = g3.official_ref(title, difficulty)
    if ref is not None:
        return ref
    song = (extra_refs or {}).get(title)
    if not song or difficulty not in (song.get("counts") or {}):
        return None
    return {"note_count": song["counts"][difficulty],
            "duration_s": song["duration_s"],
            "level": (song.get("levels") or {}).get(difficulty)}


def load_official_json(path: str | None, errors: list[str]) -> dict:
    """--official-json -> 补充参照表（覆盖内置同 title）；读不了进 errors。"""
    refs = {t: dict(v) for t, v in EXTRA_OFFICIAL_REFS.items()}
    if not path:
        return refs
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except Exception as exc:
        errors.append(f"official-json 读不了 {path}: {type(exc).__name__}: {exc}")
        return refs
    if not isinstance(data, dict):
        errors.append(f"official-json 不是 {{title: {{...}}}} 对象: {path}")
        return refs
    for title, song in data.items():
        if not isinstance(song, dict) or "counts" not in song \
                or "duration_s" not in song:
            errors.append(f"official-json {title!r} 缺 counts/duration_s，跳过")
            continue
        refs[title] = song
    return refs


# ---------------------------------------------------------------- 单档指标
def chart_metrics(chart: dict, title: str, difficulty: str,
                  bpm_fallback: float | None = None,
                  file_label: str | None = None,
                  extra_refs: dict | None = None,
                  active_bin_s: float = 5.0,
                  active_threshold_frac: float = 0.75) -> dict:
    """单档双口径指标：gate3 新口径全量 + 活跃段口径 + legacy 追溯字段。"""
    m = g3.chart_metrics(chart, title, difficulty,
                         bpm_fallback=bpm_fallback, file_label=file_label)
    notes = sorted(chart.get("notes", []) or [], key=lambda n: n["time_ms"])

    # 补充官方参照（gate3 只认校准表）：无官方字段时用补充表回填，
    # 公式与 gate3 同（官方 (音符-6)/时长、等级分类同 classify_level）
    if m["official_note_count"] is None:
        ref = official_ref(title, difficulty, extra_refs)
        if ref is not None:
            off_nps = g3.official_nps_new(ref["note_count"], ref["duration_s"])
            ratio = m["gen_nps_new"] / off_nps if m["gen_nps_new"] else None
            m["official_note_count"] = ref["note_count"]
            m["official_duration_s"] = ref["duration_s"]
            m["official_nps_new"] = _r(off_nps)
            m["density_ratio"] = _r(ratio)
            m["density_pass"] = (0.9 - 1e-12 <= ratio <= 1.1 + 1e-12) \
                if ratio is not None else None
            m["official_level"] = ref["level"]
            diff, cat = g3.classify_level(ref["level"], m["predicted_level"])
            m["level_diff"], m["level_category"] = diff, cat
            m["level_category_zh"] = g3.LEVEL_CATEGORY_ZH.get(cat)

    act = active_segment_metrics(notes, active_bin_s, active_threshold_frac)
    off_nps = m["official_nps_new"]
    ratio_active = act["active_nps"] / off_nps \
        if (act["active_nps"] is not None and off_nps) else None
    m.update(act)
    m["density_ratio_active"] = _r(ratio_active)
    m["density_pass_active"] = (0.9 - 1e-12 <= ratio_active <= 1.1 + 1e-12) \
        if ratio_active is not None else None
    m["density_delta"] = _r(ratio_active - m["density_ratio"]) \
        if (ratio_active is not None and m["density_ratio"] is not None) else None
    m["density_ratio_legacy"] = _r(m["strict_events"] / m["official_note_count"]) \
        if m["official_note_count"] else None
    return m


# ---------------------------------------------------------------- 输入扫描
def scan_charts_dirs(dirs: list[str], errors: list[str],
                     warnings: list[str]) -> list[dict]:
    """扫描谱面目录 -> [{stem, title, charts: {DIFF: (path, chart)}}]。

    每个 --charts-dir 的直接子目录是一个 stem；目录本身直接含
    <DIFF>.json 时也算 stem。无难度谱面的子目录记 warning 跳过
    （如 out/ 下的 validation/ 嵌套目录，须单独 --charts-dir 指它）。
    stem 重名进 errors 并保留先到者，不静默合并。
    """
    songs, seen = [], {}
    for base_dir in dirs:
        base = Path(base_dir)
        if not base.is_dir():
            errors.append(f"charts-dir 不存在或不是目录: {base_dir}")
            continue
        candidates = [base] + sorted(p for p in base.iterdir() if p.is_dir())
        for sub in candidates:
            files = {f.stem.upper(): f for f in sorted(sub.glob("*.json"))
                     if not f.name.endswith(".bestdori.json")
                     and f.stem.upper() in DIFFICULTIES}
            if not files:
                if sub != base:
                    warnings.append(f"子目录无难度谱面，跳过: {sub}")
                continue
            stem = sub.name
            if stem in seen:
                errors.append(f"stem 重名 {stem!r}（{seen[stem]} 与 {sub}），"
                              f"保留先到者")
                continue
            charts, title = {}, None
            for diff in DIFFICULTIES:
                if diff not in files:
                    continue
                try:
                    chart = json.loads(files[diff].read_text(encoding="utf-8"))
                except Exception as exc:
                    errors.append(f"内部谱面读不了 {files[diff]}: "
                                  f"{type(exc).__name__}: {exc}")
                    continue
                meta = chart.get("meta", {}) or {}
                if title is None:
                    title = meta.get("title")
                elif meta.get("title") not in (None, title):
                    warnings.append(f"{files[diff]} meta.title "
                                    f"{meta.get('title')!r} 与同 stem {title!r} "
                                    f"不一致，按先到者计")
                meta_diff = str(meta.get("difficulty") or diff).upper()
                if meta_diff != diff:
                    warnings.append(f"{files[diff]} 文件名难度 {diff} 与 "
                                    f"meta.difficulty {meta_diff} 不一致，"
                                    f"按文件名计")
                charts[diff] = (str(files[diff]), chart)
            if not charts:
                continue
            if not title:
                errors.append(f"stem {stem!r} 谱面 meta.title 缺失，title 记 null")
            seen[stem] = str(sub)
            songs.append({"stem": stem, "title": title, "charts": charts})
    return songs


def bpm_label(bpm_source) -> tuple[str, bool | None]:
    """(中文标注, 是否计盲测)；given=给定不计盲测，estimated=盲测。"""
    if bpm_source == "given":
        return "给定（不计盲测）", False
    if bpm_source == "estimated":
        return "盲测", True
    return "未知", None


# ---------------------------------------------------------------- 装配
def build_report(scanned: list[dict], entries: list[dict],
                 extra_refs: dict, errors: list[str],
                 warnings: list[str], active_bin_s: float = 5.0,
                 active_threshold_frac: float = 0.75) -> dict:
    """装配完整报告 dict（definitions/songs/summary/errors/warnings）。"""
    entry_by_title = {e["title"]: e for e in entries}
    title_stems: dict[str, list[str]] = {}
    for s in scanned:
        title_stems.setdefault(s["title"], []).append(s["stem"])

    songs = []
    for s in scanned:
        title, stem = s["title"], s["stem"]
        entry = entry_by_title.get(title)
        if entry is not None and len(title_stems.get(title, [])) > 1:
            warnings.append(f"title {title!r} 有多个 stem "
                            f"{title_stems[title]}，generate 报告无法区分，"
                            f"不套用（BPM 标注退回 meta.bpm_source）")
            entry = None
        charts = {}
        meta_bpm = meta_source = None
        for diff in DIFFICULTIES:
            if diff not in s["charts"]:
                continue
            path, chart = s["charts"][diff]
            meta = chart.get("meta", {}) or {}
            meta_bpm = meta_bpm or meta.get("bpm")
            meta_source = meta_source or meta.get("bpm_source")
            charts[diff] = chart_metrics(
                chart, title, diff,
                bpm_fallback=(entry or {}).get("bpm_est"),
                file_label=path, extra_refs=extra_refs,
                active_bin_s=active_bin_s,
                active_threshold_frac=active_threshold_frac)
        bpm_source = (entry or {}).get("bpm_source") or meta_source
        label, blind = bpm_label(bpm_source)
        official_bpm = (entry or {}).get("bpm_official")
        if official_bpm is None:
            song_ref = ev.CALIBRATION_SONGS.get(title) or extra_refs.get(title)
            official_bpm = (song_ref or {}).get("bpm")
        ex, sp = charts.get("EXPERT"), charts.get("SPECIAL")
        ex_sp = None
        if ex and sp:
            ex_sp = {
                "strict_diff_ex_minus_sp": ex["strict_events"] - sp["strict_events"],
                "press_diff_ex_minus_sp": ex["press_events"] - sp["press_events"],
                "same_strict_count": ex["strict_events"] == sp["strict_events"],
            }
        sections = (entry or {}).get("sections") or []
        songs.append({
            "stem": stem, "title": title,
            "bpm_est": (entry or {}).get("bpm_est") or meta_bpm,
            "bpm_official": official_bpm,
            "bpm_source": bpm_source,
            "bpm_label": label,
            "counts_toward_blind_test": blind,
            "duration_s_audio": (entry or {}).get("duration_s"),
            "section_levels": [x.get("energy_level") for x in sections
                               if isinstance(x, dict)] or None,
            "ex_sp": ex_sp,
            "charts": charts,
        })
    for title in sorted(set(entry_by_title) - set(title_stems)):
        warnings.append(f"generate 报告有 {title!r} 但 charts-dir 里无此歌谱面")

    charts = [c for s in songs for c in s["charts"].values()]
    dens = [c for c in charts if c["density_ratio"] is not None]
    lvl = [c for c in charts if c["level_category"] is not None]
    deltas = [c["density_delta"] for c in dens if c["density_delta"] is not None]
    summary = {
        "n_songs": len(songs),
        "n_charts": len(charts),
        "density_comparable": len(dens),
        "density_pass_gate3": sum(1 for c in dens if c["density_pass"]),
        "density_pass_active": sum(1 for c in dens if c["density_pass_active"]),
        "density_delta_mean": _r(sum(deltas) / len(deltas)) if deltas else None,
        "density_delta_max": _r(max(deltas)) if deltas else None,
        "level_comparable": len(lvl),
        "level_exact": sum(1 for c in lvl if c["level_category"] == "exact"),
        "level_float_plus1": sum(1 for c in lvl
                                 if c["level_category"] == "float_plus1"),
        "level_over": sum(1 for c in lvl if c["level_category"] == "over"),
        "level_under_ge2": sum(1 for c in lvl
                               if c["level_category"] == "under_ge2"),
        "playability_total_violations": sum(
            c["playability_violations"] for c in charts
            if c["playability_violations"] is not None),
        "peak_removed_total": sum(c["peak_removed"] for c in charts
                                  if isinstance(c["peak_removed"], (int, float))),
        "peak_removed_max": max((c["peak_removed"] for c in charts
                                 if isinstance(c["peak_removed"], (int, float))),
                                default=None),
        "ex_sp_same_strict_songs": sum(
            1 for s in songs if s["ex_sp"] and s["ex_sp"]["same_strict_count"]),
        "ex_sp_compared_songs": sum(1 for s in songs if s["ex_sp"]),
        "n_errors": len(errors),
        "n_warnings": len(warnings),
    }
    return {"schema_version": 1, "definitions": DEFINITIONS,
            "active_params": {"active_bin_s": active_bin_s,
                              "active_threshold_frac": active_threshold_frac},
            "songs": songs, "summary": summary,
            "errors": errors, "warnings": warnings}


# ---------------------------------------------------------------- markdown
def _fmt(x, nd=2):
    return "-" if x is None else f"{x:.{nd}f}"


def format_markdown(report: dict) -> str:
    ap = report["active_params"]
    lines = [
        "# ChartForge 阶段4 双口径评估",
        "",
        f"主口径=关卡3新口径（生成严格÷首末跨度 ÷ 官方(音符−6)÷文档时长）；"
        f"活跃段口径=生成侧只算活跃箱（{ap['active_bin_s']}s箱、箱密度≥"
        f"{ap['active_threshold_frac']}×全谱平均）÷ 同一官方侧。"
        f"合格线两口径同为 0.9–1.1；Δ=活跃−主口径，量化稀疏段压低"
        f"（构造上≥0，看大小）。",
        "",
    ]
    for song in report["songs"]:
        lines.append(
            f"## {song['title']}（stem={song['stem']}，BPM "
            f"{_fmt(song['bpm_est'])}／官方 {_fmt(song['bpm_official'], 0)}，"
            f"{song['bpm_label']}"
            + (f"，段落等级 {song['section_levels']}"
               if song["section_levels"] else "") + "）")
        if song["ex_sp"]:
            e = song["ex_sp"]
            lines.append(f"EX−SP 严格事件差 {e['strict_diff_ex_minus_sp']}"
                         f"（按下差 {e['press_diff_ex_minus_sp']}）"
                         + ("，同计数（供给封顶）" if e["same_strict_count"] else ""))
        lines += ["",
                  "| 档 | 严格/按下 | 密度比(关卡3) | 密度比(活跃段) | Δ | "
                  "活跃时长占比 | 预测/官方 | peak_removed | 违规 | "
                  "长/双/粉/向占比 | 轨道% |",
                  "|---|---|---|---|---|---|---|---|---|---|---|"]
        for diff in DIFFICULTIES:
            c = song["charts"].get(diff)
            if c is None:
                continue
            r = c["ratios"]
            lines.append(
                f"| {diff} | {c['strict_events']}/{c['press_events']} "
                f"| {_fmt(c['density_ratio'])}"
                f"{'✓' if c['density_pass'] else '✗' if c['density_pass'] is not None else ''} "
                f"| {_fmt(c['density_ratio_active'])}"
                f"{'✓' if c['density_pass_active'] else '✗' if c['density_pass_active'] is not None else ''} "
                f"| {_fmt(c['density_delta'])} "
                f"| {_fmt(c['active_time_fraction'])} "
                f"| {c['predicted_level'] if c['predicted_level'] is not None else '-'}"
                f"/{c['official_level'] if c['official_level'] is not None else '-'}"
                f"{'（' + c['level_category_zh'] + '）' if c['level_category_zh'] else ''} "
                f"| {c['peak_removed'] if c['peak_removed'] is not None else '-'} "
                f"| {c['playability_violations']} "
                f"| {_fmt(r['long'])}/{_fmt(r['double'])}/{_fmt(r['flick'])}/{_fmt(r['slide'])} "
                f"| {' '.join(f'{x:.0f}' for x in c['lane_pct_press'])} |")
        lines.append("")
    s = report["summary"]
    lines += [
        "## 汇总",
        "",
        f"- 谱面 {s['n_charts']} 张／{s['n_songs']} 首（stem 计）；"
        f"密度比可比 {s['density_comparable']} 档：关卡3口径合格 "
        f"{s['density_pass_gate3']}/{s['density_comparable']}，活跃段口径合格 "
        f"{s['density_pass_active']}/{s['density_comparable']}；"
        f"Δ 均值 {_fmt(s['density_delta_mean'])}、最大 {_fmt(s['density_delta_max'])}",
        f"- 预测等级可比 {s['level_comparable']} 档：精确 {s['level_exact']}、"
        f"单向浮动+1 {s['level_float_plus1']}、报高 {s['level_over']}、"
        f"低估≥2 {s['level_under_ge2']}",
        f"- 可玩性总违规 {s['playability_total_violations']}；"
        f"peak_removed 合计 {s['peak_removed_total']}、单张最大 "
        f"{s['peak_removed_max']}；EX/SP 同严格计数 "
        f"{s['ex_sp_same_strict_songs']}/{s['ex_sp_compared_songs']} 首",
    ]
    for w in report["warnings"]:
        lines.append(f"- 警告: {w}")
    for e in report["errors"]:
        lines.append(f"- 错误: {e}")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="ChartForge 阶段4 双口径评估（关卡3新口径 + 活跃段口径）",
        epilog="全量示例（校准5 + 验收集4 + 慢歌补验2版）：\n"
               "  python scripts/stage4_report.py --charts-dir out out/validation \\\n"
               "      --generate-json out/generate_rest.json out/generate_egaku.json \\\n"
               "      --json out/stage4_report.json --md out/stage4_report.md\n"
               "只跑校准集：--charts-dir out --generate-json <同上>\n"
               "只跑验收集+补验：--charts-dir out/validation\n"
               "（out/ 下的 validation/ 是嵌套目录会被跳过并警告，须单独指。）",
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--charts-dir", nargs="+", action="append", required=True,
                    metavar="DIR",
                    help="谱面目录（可多个）：直接子目录为 stem，含 <DIFF>.json")
    ap.add_argument("--generate-json", nargs="+", action="append", default=[],
                    metavar="PATH",
                    help="generate.py --json 报告（可选，可多个；供 BPM/段落标注）")
    ap.add_argument("--official-json", default=None, metavar="PATH",
                    help="补充官方参照 {title:{bpm,duration_s,counts,levels}}，"
                         "覆盖内置补充表（Embrace of light）")
    ap.add_argument("--active-bin-s", type=float, default=5.0,
                    help="活跃段分箱宽度秒，默认 5")
    ap.add_argument("--active-threshold-frac", type=float, default=0.75,
                    help="活跃箱门槛=该比例×全谱平均密度，默认 0.75")
    ap.add_argument("--json", default=None, metavar="PATH",
                    help="完整报告 JSON 输出路径（不给则不写文件）")
    ap.add_argument("--md", default=None, metavar="PATH",
                    help="markdown 表输出路径（不给则打印到 stdout）")
    args = ap.parse_args(argv)

    errors: list[str] = []
    warnings: list[str] = []
    chart_dirs = [d for group in args.charts_dir for d in group]
    gen_paths = [p for group in args.generate_json for p in group]
    scanned = scan_charts_dirs(chart_dirs, errors, warnings)
    entries = g3.load_generate_entries(gen_paths, errors) if gen_paths else []
    extra_refs = load_official_json(args.official_json, errors)
    report = build_report(scanned, entries, extra_refs, errors, warnings,
                          active_bin_s=args.active_bin_s,
                          active_threshold_frac=args.active_threshold_frac)
    report["inputs"] = {"charts_dir": chart_dirs, "generate_json": gen_paths,
                        "official_json": args.official_json}
    report["summary"]["n_errors"] = len(report["errors"])
    report["summary"]["n_warnings"] = len(report["warnings"])
    if args.json:
        out = Path(args.json)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, ensure_ascii=False, indent=2),
                       encoding="utf-8")
    md = format_markdown(report)
    if args.md:
        out = Path(args.md)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(md, encoding="utf-8")
        print(f"markdown 已写 {args.md}；汇总: {report['summary']}")
    else:
        print(md, end="")
    return 2 if report["errors"] else 0


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(main())
