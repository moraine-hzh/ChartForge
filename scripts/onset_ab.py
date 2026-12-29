"""onset 三方 A/B：glm（onset.py 主线）vs band（onset_band）vs superflux。

⚠️ 全部是合成信号（程序生成的鼓+贝斯+镲+旋律混音 / 颤音长音 / 白噪声，
真值已知），只查机制与相对差距，不代表真实歌曲成绩；真实校准走
calibration/ 歌曲集，结论别从这里外推。

同输入口径：每个场景同一段波形喂三个检测器（各自默认参数），比：
- 密度：检出数 / 时长（个/秒），附对真值的 recall/precision（±50ms 匹配）
- 来源分布：low/mid/high 占比与来源准确率（glm 无来源标注，记 —；
  来源只标注不进取舍，这里只看分布不拿它判胜负）
- 落拍比例：beat.on_beat_ratio（真值 BPM、offset=0、容差默认 ±30ms）
  的 strong_on_beat（强度前 30%）与 all_on_beat
- BPM 翻转：把各检测器的 (times, strengths) 统一打成事件包络
  （fps=sr/128）喂同一个 tempo.estimate_tempo（默认先验），
  est/真值 ≈0.5 记半速翻转、≈2 记倍速翻转、≈1 记正确。
  注意生产口径里 glm 的 BPM 走 flux/flux_low 自相关、不是事件包络；
  脚本另打一行 glm 原生 flux 口径作参考，事件包络口径是为了
  只隔离"换检测器"这一个变量。

用法：python scripts/onset_ab.py [--tol-ms 30] [--json out.json]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402

from chartforge.beat import on_beat_ratio  # noqa: E402
from chartforge.onset import detect_onsets as detect_glm  # noqa: E402
from chartforge.onset_band import detect_onsets as detect_band  # noqa: E402
from chartforge.onset_superflux import detect_onsets as detect_sf  # noqa: E402
from chartforge.tempo import estimate_tempo  # noqa: E402

SR = 22050
DETECTORS = [("glm", detect_glm), ("band", detect_band), ("superflux", detect_sf)]


# ---------------------------------------------------------------- 合成信号
# 与 tests/test_onset_band.make_mix 同构造（脚本自带一份，不 import tests）。

def _kick(dur=0.25):
    t = np.arange(int(dur * SR)) / SR
    freq = 120 * np.exp(-t * 30) + 45
    phase = np.cumsum(freq) / SR * 2 * np.pi
    return np.sin(phase) * np.exp(-t * 18) * 0.9


def _bass(freq, dur=0.4):
    t = np.arange(int(dur * SR)) / SR
    sig = sum(np.sin(2 * np.pi * freq * h * t) / h for h in (1, 2, 3))
    env = np.minimum(1, t * 200) * np.exp(-t * 4)
    return sig * env * 0.35


def _melody(freq, dur=0.35):
    t = np.arange(int(dur * SR)) / SR
    sig = np.sin(2 * np.pi * freq * t) + 0.4 * np.sin(4 * np.pi * freq * t)
    env = np.minimum(1, t * 300) * np.exp(-t * 3)
    return sig * env * 0.4


def _hat(rng, dur=0.06):
    noise = rng.standard_normal(int(dur * SR))
    hp = np.diff(noise, prepend=0)  # 简单高通
    t = np.arange(len(hp)) / SR
    return hp * np.exp(-t * 120) * 0.25


def make_mix(bpm, bars):
    """底鼓正拍、镲 8 分、贝斯跟根音、旋律 8 分音阶。返回 (audio, truth, bpm)。

    truth 为 [(time, source)]，同刻多来源只记最强者
    （底鼓 > 旋律 > 贝斯 > 镲），与合并标注口径一致。
    """
    rng = np.random.default_rng(42)
    beat = 60 / bpm
    dur = beat * 4 * bars + 0.5
    audio = np.zeros(int(dur * SR))
    truth = {}

    def add(sig, t, source, priority):
        i = int(t * SR)
        j = min(len(audio), i + len(sig))
        audio[i:j] += sig[: j - i]
        key = round(t, 3)
        if key not in truth or priority > truth[key][1]:
            truth[key] = (source, priority)

    scale = [440, 494, 523, 587, 659, 587, 523, 494]
    roots = [55, 55, 65.4, 49]
    for bar in range(bars):
        for b in range(4):
            t = (bar * 4 + b) * beat
            add(_kick(), t, "low", 4)
            add(_bass(roots[bar % 4]), t, "low", 2)
            add(_hat(rng), t, "high", 1)
            add(_melody(scale[(bar * 4 + b) % 8]), t, "mid", 3)
            t8 = t + beat / 2
            add(_hat(rng), t8, "high", 1)
            add(_melody(scale[(bar * 4 + b + 4) % 8] * 1.5), t8, "mid", 3)
    truth_list = sorted((t, s) for t, (s, _) in truth.items())
    return audio, truth_list, float(bpm)


def make_vibrato():
    """0.5s 起音的颤音长音（±50 音分、6Hz），之后无新 onset、无拍。"""
    freq, dur, depth_cents, rate = 440.0, 3.0, 50, 6.0
    t = np.arange(int(dur * SR)) / SR
    cents = depth_cents * np.sin(2 * np.pi * rate * t)
    inst_freq = freq * 2.0 ** (cents / 1200.0)
    phase = np.cumsum(inst_freq) / SR * 2 * np.pi
    env = np.minimum(1, t * 50) * np.minimum(1, (dur - t) * 20)
    sig = np.sin(phase) + 0.4 * np.sin(2 * phase) + 0.15 * np.sin(3 * phase)
    audio = np.zeros(int(3.5 * SR))
    audio[int(0.5 * SR):int(0.5 * SR) + len(sig)] += sig * env * 0.5
    return audio, [(0.5, "mid")], None


def make_noise():
    rng = np.random.default_rng(1)
    return rng.standard_normal(SR * 2) * 0.1, [], None


SCENARIOS = [
    ("mix90（8分旋律=180细分，探倍速翻转）", lambda: make_mix(90, 4)),
    ("mix120", lambda: make_mix(120, 5)),
    ("mix180", lambda: make_mix(180, 8)),
    ("vibrato颤音长音（无拍）", make_vibrato),
    ("whitenoise白噪声（无拍）", make_noise),
]


# ---------------------------------------------------------------- 指标

def _match(times, sources, truth, tol=0.05):
    """一对一贪心匹配，返回 [(误差秒, 真来源, 检来源)]。"""
    used = set()
    pairs = []
    for tt, ts in truth:
        best, best_err = None, tol
        for i, dt in enumerate(times):
            if i in used:
                continue
            err = abs(dt - tt)
            if err <= best_err:
                best, best_err = i, err
        if best is not None:
            used.add(best)
            pairs.append((times[best] - tt, ts,
                          sources[best] if sources is not None else None))
    return pairs


def _event_envelope_bpm(times, strengths, dur_s):
    """(times, strengths) 打成事件包络喂 estimate_tempo，返回估计 BPM。"""
    fps = SR / 128.0
    env = np.zeros(max(1, int(np.ceil(dur_s * fps))))
    if len(times):
        idx = np.clip(np.round(np.asarray(times) * fps).astype(int),
                      0, len(env) - 1)
        np.add.at(env, idx, np.asarray(strengths, dtype=float))
    if env.max() <= 0:
        return None
    return float(estimate_tempo(env, fps).bpm)


def _verdict(est_bpm, truth_bpm):
    if est_bpm is None or truth_bpm is None:
        return "n/a（无拍）" if truth_bpm is None else "无估计"
    ratio = est_bpm / truth_bpm
    if 0.94 <= ratio <= 1.06:
        return "正确"
    if 0.47 <= ratio <= 0.53:
        return "半速翻转"
    if 1.88 <= ratio <= 2.12:
        return "倍速翻转"
    return "其他偏差"


def run_scenario(name, audio, truth, truth_bpm, tol_ms):
    dur_s = len(audio) / SR
    rows = []
    glm_native_bpm = None
    for det_name, fn in DETECTORS:
        res = fn(audio, SR)
        times = np.asarray(res.times, dtype=float)
        strengths = np.asarray(res.strengths, dtype=float)
        sources = getattr(res, "sources", None)
        if det_name == "glm" and truth_bpm is not None:
            # 参考：生产口径 flux/flux_low 自相关（非事件包络）
            glm_native_bpm = float(
                estimate_tempo(res.flux, res.fps, odf_low=res.flux_low).bpm)
        pairs = _match(times, sources, truth)
        if sources is not None and len(times):
            dist = {s: float(np.mean(sources == s))
                    for s in ("low", "mid", "high")}
            src_acc = (float(np.mean([a == b for _, a, b in pairs]))
                       if pairs else None)
        else:
            dist, src_acc = None, None
        if truth_bpm is not None:
            obr = on_beat_ratio(times, strengths, truth_bpm, 0.0,
                                tolerance_ms=tol_ms)
            strong_on_beat = obr["strong_on_beat"]
            all_on_beat = obr["all_on_beat"]
        else:
            strong_on_beat = all_on_beat = None
        est_bpm = _event_envelope_bpm(times, strengths, dur_s)
        rows.append({
            "detector": det_name,
            "n": int(len(times)),
            "density_per_s": float(len(times) / dur_s),
            "recall": float(len(pairs) / len(truth)) if truth else None,
            "precision": float(len(pairs) / len(times)) if len(times) else None,
            "source_dist": dist,
            "source_acc": src_acc,
            "strong_on_beat": strong_on_beat,
            "all_on_beat": all_on_beat,
            "est_bpm": est_bpm,
            "bpm_ratio": (est_bpm / truth_bpm
                          if est_bpm is not None and truth_bpm else None),
            "verdict": _verdict(est_bpm, truth_bpm),
        })
    return {
        "scenario": name,
        "duration_s": dur_s,
        "truth_bpm": truth_bpm,
        "truth_n": len(truth),
        "truth_density_per_s": len(truth) / dur_s,
        "glm_native_flux_bpm": glm_native_bpm,
        "rows": rows,
    }


def _fmt(x, spec=".3f"):
    return "—" if x is None else format(x, spec)


def main() -> int:
    ap = argparse.ArgumentParser(description="onset 三方 A/B（合成信号）")
    ap.add_argument("--tol-ms", type=float, default=30.0,
                    help="落拍容差 ms（默认 30）")
    ap.add_argument("--json", default=None, help="把结果写到这个 JSON")
    args = ap.parse_args()

    print("⚠️ 合成信号 A/B：程序生成的混音/颤音/噪声，真值已知，"
          "只查机制与相对差距，不代表真实歌曲成绩。")
    print(f"落拍容差 ±{args.tol_ms:.0f}ms（真值 BPM、offset=0）；"
          "BPM 为事件包络统一口径（见模块文档）。")

    results = []
    for name, make in SCENARIOS:
        audio, truth, truth_bpm = make()
        r = run_scenario(name, audio, truth, truth_bpm, args.tol_ms)
        results.append(r)
        print(f"\n== {name}：时长 {r['duration_s']:.2f}s，真值事件 "
              f"{r['truth_n']}（密度 {r['truth_density_per_s']:.2f}/s）"
              + (f"，真值 BPM {truth_bpm:.0f}" if truth_bpm else ""))
        hdr = (f"{'检测器':<11}{'n':>5}{'密度/s':>8}{'recall':>8}{'prec':>7}"
               f"{'来源L/M/H%':>17}{'来源acc':>8}{'强落拍':>8}{'全落拍':>8}"
               f"{'估BPM':>9}{'比值':>7}  判定")
        print(hdr)
        print("-" * len(hdr))
        for row in r["rows"]:
            if row["source_dist"] is None:
                dist = "—（无标注）"
            else:
                d = row["source_dist"]
                dist = f"{d['low']*100:.0f}/{d['mid']*100:.0f}/{d['high']*100:.0f}"
            print(f"{row['detector']:<11}{row['n']:>5}"
                  f"{row['density_per_s']:>8.2f}"
                  f"{_fmt(row['recall']):>8}{_fmt(row['precision']):>7}"
                  f"{dist:>17}{_fmt(row['source_acc']):>8}"
                  f"{_fmt(row['strong_on_beat']):>8}"
                  f"{_fmt(row['all_on_beat']):>8}"
                  f"{_fmt(row['est_bpm'], '.1f'):>9}"
                  f"{_fmt(row['bpm_ratio'], '.2f'):>7}  {row['verdict']}")
        if r["glm_native_flux_bpm"] is not None:
            print(f"参考：glm 原生 flux/flux_low 口径 BPM = "
                  f"{r['glm_native_flux_bpm']:.1f}"
                  f"（判定 {_verdict(r['glm_native_flux_bpm'], truth_bpm)}；"
                  "事件包络口径与生产口径的差不算检测器差距）")

    # 汇总：翻转次数（只数有拍场景）与相对 glm 的密度比/判定不一致
    print("\n== 汇总（有拍场景）")
    for det_name, _ in DETECTORS:
        flips = [r["scenario"] for r in results if r["truth_bpm"]
                 for row in r["rows"]
                 if row["detector"] == det_name and "翻转" in row["verdict"]]
        dens = [row["density_per_s"] / r["rows"][0]["density_per_s"]
                for r in results if r["truth_bpm"]
                for row in r["rows"] if row["detector"] == det_name]
        disagree = [r["scenario"] for r in results if r["truth_bpm"]
                    for row in r["rows"]
                    if row["detector"] == det_name
                    and row["verdict"] != r["rows"][0]["verdict"]]
        print(f"{det_name:<11} BPM翻转 {len(flips)} 次 {flips}；"
              f"密度/glm 平均 {np.mean(dens):.2f}；"
              f"判定与 glm 不一致场景 {disagree}")

    if args.json:
        Path(args.json).write_text(
            json.dumps(results, ensure_ascii=False, indent=2),
            encoding="utf-8")
        print(f"\nJSON 已写 {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
