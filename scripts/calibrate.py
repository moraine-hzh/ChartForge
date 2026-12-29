"""真实歌曲校准：对每首歌跑 onset + tempo，报告 BPM 误差与 onset 密度。

用法（仓库根目录）：
    python scripts/calibrate.py                              # 用默认参数
    python scripts/calibrate.py --gamma 1 --max-filter 3     # 覆盖 onset 参数
    python scripts/calibrate.py --prior-bpm 120 --prior-sigma 1.0
    python scripts/calibrate.py --json calibration/report.json

歌曲清单：calibration/songs.local.json（已 gitignore，格式见 songs.example.json）。
解码后的音频缓存在 data/decoded/（已 gitignore），重复运行不用再解码。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402

from chartforge.audio import DEFAULT_SR  # noqa: E402
from chartforge.onset import detect_onsets  # noqa: E402
from chartforge.tempo import estimate_tempo  # noqa: E402

CACHE_DIR = ROOT / "data" / "decoded"
CACHE_VERSION = "v4"  # v4：解码链记录随缓存保存；解码器（ffmpeg / libsndfile）版本进缓存键


def cache_key(path: Path, sr: int) -> tuple[str, dict]:
    info_path = CACHE_DIR / "decoders.json"
    if info_path.exists():
        decoders = json.loads(info_path.read_text(encoding="utf-8"))
    else:
        from chartforge.audio import ffmpeg_version, sf
        decoders = {"ffmpeg": ffmpeg_version(), "libsndfile": sf.__libsndfile_version__, "soundfile": sf.__version__}
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        info_path.write_text(json.dumps(decoders, ensure_ascii=False, indent=2), encoding="utf-8")
    key = hashlib.sha1(f"{str(path.resolve()).lower()}|{sr}|{CACHE_VERSION}|{decoders}".encode("utf-8")).hexdigest()[:16]
    return key, decoders


def load_cached_info(path: Path, sr: int) -> tuple[np.ndarray, dict]:
    """解码后的分析分支（单声道 sr Hz）+ 解码链记录。缓存 data/decoded/<key>.npy 与 <key>.json（DecodeInfo）。"""
    key, decoders = cache_key(path, sr)
    cache, meta = CACHE_DIR / f"{key}.npy", CACHE_DIR / f"{key}.json"
    if cache.exists() and meta.exists():
        return np.load(cache), json.loads(meta.read_text(encoding="utf-8"))
    from dataclasses import asdict
    from chartforge.audio import load_audio_info
    audio, dinfo = load_audio_info(path, sr=sr)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    np.save(cache, audio.y.astype(np.float32))
    meta.write_text(json.dumps({**asdict(dinfo), "chain": list(dinfo.chain), "decoders": decoders}, ensure_ascii=False, indent=2),
                    encoding="utf-8")
    return audio.y.astype(np.float32), {**asdict(dinfo), "chain": list(dinfo.chain), "decoders": decoders}


def load_cached(path: Path, sr: int) -> np.ndarray:
    return load_cached_info(path, sr)[0]


def onset_density_curve(times: np.ndarray, duration: float, window: float = 10.0) -> np.ndarray:
    """每 window 秒的 onset 数（最后一个不满的窗口按比例折算）。"""
    n = int(np.ceil(duration / window))
    counts, _ = np.histogram(times, bins=np.arange(n + 1) * window)
    widths = np.minimum(np.arange(n + 1) * window, duration)[1:] - np.arange(n) * window
    return counts / widths


def analyze(song: dict, onset_kw: dict, tempo_kw: dict, sr: int = DEFAULT_SR) -> dict:
    t0 = time.perf_counter()
    y = load_cached(Path(song["path"]), sr)
    onsets = detect_onsets(y, sr, **onset_kw)
    tempo = estimate_tempo(onsets.flux, onsets.fps, odf_low=onsets.flux_low, **tempo_kw)
    duration = len(y) / sr
    density = onset_density_curve(onsets.times, duration)
    strong = onsets.times[onsets.strengths >= 0.3]
    return {
        "title": song["title"],
        "artist": song.get("artist", ""),
        "bpm_official": float(song["bpm"]),
        "bpm_est": float(tempo.bpm),
        "bpm_err": float(tempo.bpm - song["bpm"]),
        "candidates": [(round(b, 2), round(s, 3)) for b, s in tempo.candidates],
        "duration": duration,
        "n_onsets": int(len(onsets)),
        "density_mean": float(len(onsets) / max(duration, 1e-9)),
        "density_active": float(len(onsets) / max(onsets.times[-1] - onsets.times[0], 1e-9)) if len(onsets) else 0.0,
        "density_p10s_max": float(density.max()) if len(density) else 0.0,
        "n_strong": int(len(strong)),
        "density10s": [int(c) for c in np.round(density * 10).astype(int)],
        "elapsed_s": time.perf_counter() - t0,
    }


def print_report(results: list[dict], onset_kw: dict, tempo_kw: dict) -> None:
    print("onset 参数:", {k: v for k, v in onset_kw.items()})
    print("tempo 参数:", {k: v for k, v in tempo_kw.items()})
    print()
    header = f"{'歌曲':<28}{'官方':>6}{'估计':>9}{'误差':>8}   候选 (bpm:score)                         onset  均密  活动密  10s峰值"
    print(header)
    print("-" * len(header))
    for r in results:
        name = f"{r['title'][:22]} ({r['artist'][:8]})"
        cands = ", ".join(f"{b:g}:{s:.2f}" for b, s in r["candidates"][:4])
        flag = "" if abs(r["bpm_err"]) < 1.0 else "  <-- BPM 超差"
        print(
            f"{name:<28}{r['bpm_official']:>6.0f}{r['bpm_est']:>9.2f}{r['bpm_err']:>+8.2f}   {cands:<40}"
            f"{r['n_onsets']:>6}{r['density_mean']:>6.2f}{r['density_active']:>8.2f}{r['density_p10s_max']:>8.2f}{flag}"
        )
    print()
    for r in results:
        curve = " ".join(f"{c:3d}" for c in r["density10s"])
        print(f"{r['title'][:24]:<24} 每10s onset 数: {curve}")
    print()
    ok = sum(abs(r["bpm_err"]) < 1.0 for r in results)
    print(f"BPM 达标（误差 < 1）: {ok}/{len(results)}")


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--songs", default=str(ROOT / "calibration" / "songs.local.json"))
    p.add_argument("--json", default=None, help="把完整结果写到这个 JSON 文件")
    # onset 参数
    p.add_argument("--gamma", type=float, default=None)
    p.add_argument("--lag", type=int, default=1)
    p.add_argument("--max-filter", type=int, default=0)
    p.add_argument("--delta", type=float, default=0.05)
    p.add_argument("--ratio", type=float, default=1.5)
    p.add_argument("--min-interval", type=float, default=0.035)
    # tempo 参数
    p.add_argument("--min-bpm", type=float, default=60.0)
    p.add_argument("--max-bpm", type=float, default=250.0)
    p.add_argument("--prior-bpm", type=float, default=130.0)
    p.add_argument("--prior-sigma", type=float, default=2.0)
    p.add_argument("--harmonic-decay", type=float, default=1.0)
    p.add_argument("--low-weight", type=float, default=1.0)
    args = p.parse_args()

    songs = json.loads(Path(args.songs).read_text(encoding="utf-8"))["songs"]
    onset_kw = {
        "gamma": args.gamma,
        "lag": args.lag,
        "max_filter": args.max_filter,
        "delta": args.delta,
        "ratio": args.ratio,
        "min_interval": args.min_interval,
    }
    tempo_kw = {
        "min_bpm": args.min_bpm,
        "max_bpm": args.max_bpm,
        "prior_bpm": args.prior_bpm,
        "prior_sigma": args.prior_sigma,
        "harmonic_decay": args.harmonic_decay,
        "low_weight": args.low_weight,
    }
    results = [analyze(song, onset_kw, tempo_kw) for song in songs]
    print_report(results, onset_kw, tempo_kw)
    print(f"耗时: {sum(r['elapsed_s'] for r in results):.1f} s")
    if args.json:
        Path(args.json).write_text(
            json.dumps({"onset": onset_kw, "tempo": tempo_kw, "results": results}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    return 0 if all(abs(r["bpm_err"]) < 1.0 for r in results) else 1


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    raise SystemExit(main())
