"""关卡 1 前置检查：解码链 / 时长核对、BPM 盲测、第一拍绝对位置 + 前 10 秒强 onset。

用法（仓库根目录）：
    python scripts/precheck.py decode        # ① 解码链 + 时长 vs 游戏版时长（官方时长只在这里对照）
    python scripts/precheck.py bpm           # ② BPM 盲测：先估后对答案，双先验、倍频证据、小节时长/段落对齐
    python scripts/precheck.py firstbeat     # ③ 第一拍四量 + 前 10 秒强 onset 列表
    python scripts/precheck.py all

官方 BPM / 游戏版时长只在本脚本（评估侧）读取 calibration/songs.local.json 与 evaluate_chart 的对照表，
估计模块的接口不接受官方值（scripts/scan_isolation.py 扫描确认）。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np  # noqa: E402

from calibrate import load_cached_info  # noqa: E402
from chartforge.audio import PRIMING_LABELS  # noqa: E402
from evaluate_chart import CALIBRATION_SONGS  # noqa: E402

SONGS = ROOT / "calibration" / "songs.local.json"


def load_songs(path: str) -> list[dict]:
    return json.loads(Path(path).read_text(encoding="utf-8"))["songs"]


# ---------------------------------------------------------------- ① 解码链

def cmd_decode(args) -> int:
    from chartforge.audio import ffmpeg_version, load_audio_info, sf

    print(f"ffmpeg      {ffmpeg_version()}")
    print(f"libsndfile  {sf.__libsndfile_version__}（soundfile {sf.__version__}）")
    print()
    rows = []
    for song in load_songs(args.songs):
        audio, info = load_audio_info(song["path"], sr=22050, verify_editlist=True)
        ref = CALIBRATION_SONGS.get(song["title"]) or {}
        game_s = ref.get("duration_s")
        diff = audio.duration - game_s if game_s else None
        chk = info.duration_check()
        print(f"=== {song['title']}（{song.get('artist', '')}）")
        print(f"    文件: {song['path']}")
        for step in info.chain:
            print(f"    {step}")
        print(f"    解码器: {info.decoder}" + (f"；编码器标签 {info.encoder_tag}" if info.encoder_tag else ""))
        print(f"    解码样本 {info.samples} @ {info.sample_rate} Hz × {info.channels} ch = {info.duration_s:.3f} s；"
              f"容器声明 {info.declared_duration_s if info.declared_duration_s is None else f'{info.declared_duration_s:.3f} s'}"
              f"（样本差 {chk['diff_samples']}，一包 {chk['packet']}：{'≤ 一包，padding 残留' if chk['within_packet'] else '超过一包'}）")
        verdict = ""
        if diff is not None:
            verdict = (f"比游戏版（{game_s:.1f} s）{'长' if diff > 0 else '短'} {abs(diff):.1f} s → "
                       + ("完整版/不同版本：只比 NPS，不比音符数" if abs(diff) > 5 else "与游戏版时长一致（≤5 s）"))
            print(f"    时长核对: {verdict}")
        print(f"    priming: {info.priming_label}；{info.priming_note}")
        print()
        rows.append({
            "title": song["title"], "path": song["path"], "container": info.container, "container_detail": info.container_detail,
            "codec": info.codec, "profile": info.profile, "sample_rate": info.sample_rate, "channels": info.channels,
            "decoder": info.decoder, "encoder_tag": info.encoder_tag, "samples": info.samples, "duration_s": info.duration_s,
            "declared_duration_s": info.declared_duration_s, "duration_check": chk, "priming": info.priming,
            "priming_samples": info.priming_samples, "padding_samples": info.padding_samples, "priming_note": info.priming_note,
            "game_duration_s": game_s, "game_diff_s": diff, "verdict": verdict, "chain": list(info.chain),
        })
    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0


def _analyze_song(song: dict):
    """盲分析：只喂音频，官方值不进任何估计接口。返回 (analysis, decode_info)。"""
    from chartforge.chart import ChartConfig, analyze

    y, dinfo = load_cached_info(Path(song["path"]), 22050)
    a = analyze(y, 22050, ChartConfig(pitch_kw=None))  # 音高与 BPM / 相位无关，省掉
    return a, dinfo


def _classify_ratio(ratio: float) -> str:
    for name, target in (("一致", 1.0), ("半速", 0.5), ("倍速", 2.0)):
        if abs(ratio / target - 1.0) < 0.02:
            return name
    return "其它"


# ---------------------------------------------------------------- ② BPM 盲测

def cmd_bpm(args) -> int:
    from chartforge.beat import on_beat_ratio

    rows = []
    print("盲测：估计只用音频（analyze 不接受官方值），下面先估后对答案。双先验：prior_centers 主线 120 / 对照 150。\n")
    for song in load_songs(args.songs):
        a, dinfo = _analyze_song(song)        # 估计完成之后才读官方值
        official = float(song["bpm"])
        f = a.grid.fusion
        ratio = a.bpm / official
        beat = a.grid.beat_sec
        print(f"=== {song['title']}（{song.get('artist', '')}）  解码链 {PRIMING_LABELS.get(dinfo['priming'], dinfo['priming'])}，{dinfo['sample_rate']} Hz")
        cands = ", ".join(f"{b:.2f}:{s:.2f}" for b, s in a.diagnostics["bpm_candidates"][:5])
        print(f"    tempo 顶层 {a.diagnostics['bpm_tempo_top']:.2f}；候选 {cands}")
        print(f"    倍频候选集 {[(c['bpm'], round(c['offset'] * 1000, 1), round(c['rival_ratio'], 2)) for c in f['candidates']]}  (bpm, offset ms, rival)")
        names = [c["bpm"] for c in f["candidates"]]
        for label, key in (("奇偶交替对比度", "alternation"), ("段落边界-小节格对齐分（原始，偏向快候选，仅展示）", "section_alignment"), ("段落边界对齐 z 分（扣掉格密的便宜，用于判定）", "section_alignment_z"), ("ACF 周期性得分", "acf")):
            vals = f.get(key)
            print(f"    {label}: " + ("无" if vals is None else ", ".join(f"{b:g}→{v:.3f}" for b, v in zip(names, vals))))
        for d in f["octave_by_prior"]:
            fam = ", ".join(f"{k}=" + "/".join(f"{v:.2f}" for v in p["merged_scores"]) for k, p in d["per_family"].items())
            print(f"    先验中心 {d['prior_center']:.0f}: 判定 {d['bpm']:.2f}（置信 {d['confidence']:.2f}{'，歧义' if d['ambiguous'] else ''}）"
                  f"  归一分[{', '.join(f'{b:g}' for b in names)}]: {fam}")
        print(f"    消融（主线先验，去掉某族后的判定）: {f['octave_ablation']}")
        agree = "两先验一致" if f["octave_agree"] else f"两先验不一致（对照判 {[d['bpm'] for d in f['octave_by_prior']]}）"
        flips = []
        for b in names:
            bar = 4 * 60.0 / b
            flips.append(f"{b:g}(小节 {bar:.2f} s{'，在 2–4 s 内' if 2.0 <= bar <= 4.0 else '，不在 2–4 s'})")
        print(f"    最终 BPM {a.bpm:.2f}  官方 {official:.0f}  比值 {ratio:.4f} → {_classify_ratio(ratio)}；{agree}")
        print(f"    小节时长合理性: {'; '.join(flips)}")
        # on_beat_ratio 只作展示，不进消歧（半速拍线是原速子集）
        obr = a.grid.on_beat_ratio(a.onset_times, a.onset_strengths)
        half = min(names, key=lambda b: abs(b - a.bpm / 2)) if any(abs(b - a.bpm / 2) / (a.bpm / 2) < 0.05 for b in names) else None
        line = f"    强 onset 落整拍率（展示用）: {a.bpm:.1f} BPM 下 {obr['strong_on_beat']:.3f}（随机基线约 {2 * 0.05 / beat:.2f}）"
        if half:
            obr_h = on_beat_ratio(a.onset_times, a.onset_strengths, half, f["candidates"][names.index(half)]["offset"])
            line += f"；半速 {half:.1f} BPM 下 {obr_h['strong_on_beat']:.3f}（同样高——分不了倍频）"
        print(line)
        bounds = a.diagnostics["sections_raw"]
        if bounds:
            bar = a.grid.bar_sec
            d = [(b - a.grid.first_barline) % bar for b in bounds]
            d = [min(x, bar - x) for x in d]
            print(f"    未吸附段落边界到最终小节线距离 (s): {[round(x, 2) for x in d]}")
        print()
        rows.append({
            "title": song["title"], "bpm_est": a.bpm, "bpm_official": official, "ratio": ratio, "verdict": _classify_ratio(ratio),
            "bpm_tempo_top": a.diagnostics["bpm_tempo_top"], "tempo_candidates": a.diagnostics["bpm_candidates"],
            "fusion": f, "offset_s": a.grid.offset, "octave_agree": f["octave_agree"], "bar_durations": {f"{b:g}": 4 * 60.0 / b for b in names},
            "strong_on_beat": obr, "sections_raw": bounds, "priming": dinfo["priming"], "decode_chain": list(dinfo["chain"]),
        })
    wrong = [r for r in rows if r["verdict"] != "一致"]
    print(f"盲测结果：{len(rows) - len(wrong)}/{len(rows)} 首与官方一致" + ("" if not wrong else f"；不一致：{[(r['title'], round(r['bpm_est'], 2), r['verdict']) for r in wrong]}"))
    if wrong:
        print("→ 有盲测错误：BPM 模块只能宣称「给定 BPM 可用」，估计值仅供人工核对。")
    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(json.dumps(rows, ensure_ascii=False, indent=2, default=float), encoding="utf-8")
    return 0


# ---------------------------------------------------------------- ③ 第一拍绝对位置

def cmd_firstbeat(args) -> int:
    rows = []
    for song in load_songs(args.songs):
        a, dinfo = _analyze_song(song)
        g = a.grid
        f = g.fusion
        beat, bar = g.beat_sec, g.bar_sec
        pf = f["downbeat"]["per_family"]
        k = g.bar_start_mod
        contrib = {fam: p["contribution"][k] for fam, p in pf.items()}
        basis = max(contrib, key=contrib.get) if contrib else "无"
        strong = a.onset_times[a.onset_strengths >= 0.3]
        s_str = a.onset_strengths[a.onset_strengths >= 0.3]
        first_strong_t = float(strong[0]) if len(strong) else None
        # 首个强 onset 所在小节的小节头
        musical_bar1 = None
        if first_strong_t is not None:
            n = (first_strong_t - g.offset) / beat
            head_idx = np.floor((n - k) / 4) * 4 + k
            musical_bar1 = g.offset + head_idx * beat
        print(f"=== {song['title']}（{song.get('artist', '')}）")
        print(f"    ① priming_status: {PRIMING_LABELS.get(dinfo['priming'], dinfo['priming'])}；{dinfo['priming_note']}")
        print(f"       解码链: {' | '.join(dinfo['chain'][:3])}")
        print(f"    ② 拍相位秒数 offset = {g.offset * 1000:.1f} ms（正值 = 第一拍在音频 t=0 之后；解码时间轴 t=0 = 解码输出第一个样本）"
              f"  rival_ratio {g.rival_ratio:.2f}  BPM {g.bpm:.2f}（一拍 {beat * 1000:.1f} ms）")
        scores = "  ".join(f"k={i}:{s:.2f}" for i, s in enumerate(g.bar_scores))
        fams = "  ".join(f"{fam}→k={int(np.argmax(p['contribution']))}({'/'.join(f'{v:.2f}' for v in p['contribution'])})"
                        for fam, p in pf.items())
        print(f"    ③ 小节相位 k = {k}（第 {k} 拍是小节第一拍）  融合分 [{scores}]  置信 {g.bar_confidence:.2f}"
              f"{'  ← 歧义，需人工核对' if g.bar_ambiguous else ''}")
        print(f"       各族贡献（拍 k 顺序 0..3）: {fams}；主导族 = {basis}；snare 族未提供（尚无军鼓检测）")
        print(f"    ④ 第一小节线绝对时间 = {g.first_barline:.3f} s（t ≥ 0 的第一条小节线 = offset + k·拍长）"
              + (f"；首个强 onset 所在小节的小节头 = {musical_bar1:.3f} s" if musical_bar1 is not None else ""))
        if first_strong_t is not None:
            nb = (first_strong_t - g.offset) / beat
            print(f"       首个强 onset t = {first_strong_t * 1000:.0f} ms（强度 {float(s_str[0]):.2f}），在第 {nb:.2f} 拍"
                  f"（距最近拍线 {abs((nb - round(nb)) * beat) * 1000:.0f} ms）")
        extra = []
        if len(a.hcdf_times):
            extra.append(f"首个 HCDF 峰 t = {a.hcdf_times[0] * 1000:.0f} ms")
        if len(a.low_times):
            extra.append(f"首个低频峰 t = {a.low_times[0] * 1000:.0f} ms")
        if extra:
            print("       " + "；".join(extra))
        # 拍线 vs 半拍线：全曲 onset 强度落在拍线 ±60 ms 与半拍线 ±60 ms 内的质量。接近相等 = 半拍歧义，
        # 拍格可能整体差半拍（rival_ratio 高时尤其），只能人工听。on_beat_ratio 分不了这个，这里分开报。
        rel_all = np.mod((a.onset_times - g.offset) / beat, 1.0)
        near_beat = np.minimum(rel_all, 1.0 - rel_all) * beat <= 0.06
        near_off = np.abs(rel_all - 0.5) * beat <= 0.06
        bm, om = float(a.onset_strengths[near_beat].sum()), float(a.onset_strengths[near_off].sum())
        print(f"       全曲 onset 强度质量：拍线 ±60 ms = {bm:.0f}，半拍线 ±60 ms = {om:.0f}，比值 拍/半拍 = {bm / max(om, 1e-9):.2f}"
              f"{'  ← 接近 1：半拍歧义，拍格可能差半拍，需人工听' if 0.7 < bm / max(om, 1e-9) < 1.4 else ''}")
        strong = a.onset_times[a.onset_strengths >= 0.3]
        s_str = a.onset_strengths[a.onset_strengths >= 0.3]
        if not len(strong[strong <= 10.0]):
            print("       （前 10 秒没有强度 ≥ 0.3 的 onset：前奏很轻。列前 10 秒最强的 5 个 onset 供核对）")
            m10 = a.onset_times <= 10.0
            idx = np.argsort(-a.onset_strengths[m10])[:5]
            strong, s_str = np.sort(a.onset_times[m10][idx]), a.onset_strengths[m10][idx][np.argsort(a.onset_times[m10][idx])]
        print(f"       前 10 秒强 onset（强度 ≥ 0.3）：时间 ms / 强度 / 拍序号 / 小节内位置 / 距最近拍线 ms")
        listing = []
        for t, s in zip(strong, s_str):
            if t > 10.0:
                break
            nb = (t - g.offset) / beat
            in_bar = (nb - k) % 4
            off_ms = (nb - round(nb)) * beat * 1000
            listing.append({"t_ms": round(float(t) * 1000, 1), "strength": round(float(s), 3), "beat": round(float(nb), 2),
                            "in_bar": round(float(in_bar), 2), "off_beat_ms": round(float(off_ms), 1)})
            print(f"         {t * 1000:7.0f}  {s:.2f}  拍 {nb:6.2f}  小节内 {in_bar:4.2f}  {off_ms:+5.0f}")
        print()
        rows.append({
            "title": song["title"], "bpm": g.bpm, "priming_status": dinfo["priming"], "priming_note": dinfo["priming_note"],
            "offset_ms": g.offset * 1000, "rival_ratio": g.rival_ratio, "bar_start_mod": k, "bar_scores": list(g.bar_scores),
            "bar_confidence": g.bar_confidence, "bar_ambiguous": g.bar_ambiguous, "basis_family": basis,
            "first_barline_s": g.first_barline, "first_strong_onset_s": first_strong_t,
            "musical_bar1_s": musical_bar1, "strong_onsets_10s": listing, "decode_chain": list(dinfo["chain"]),
        })
    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(json.dumps(rows, ensure_ascii=False, indent=2, default=float), encoding="utf-8")
    return 0


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=["decode", "bpm", "firstbeat", "all"])
    p.add_argument("--songs", default=str(SONGS))
    p.add_argument("--json", default=None, help="结果 JSON 输出路径（all 时按 <stem>.decode/bpm/firstbeat.json 写）")
    args = p.parse_args()
    cmds = {"decode": cmd_decode, "bpm": cmd_bpm, "firstbeat": cmd_firstbeat}
    todo = list(cmds) if args.command == "all" else [args.command]
    for name in todo:
        if args.command == "all" and args.json:
            jp = Path(args.json)
            sub = jp.with_name(f"{jp.stem}.{name}{jp.suffix}")
        else:
            sub = Path(args.json) if args.json else None
        sub_args = argparse.Namespace(**{**vars(args), "json": str(sub) if sub else None})
        cmds[name](sub_args)
    return 0


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    raise SystemExit(main())
