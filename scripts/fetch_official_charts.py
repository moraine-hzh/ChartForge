"""批量抓取 Bestdori 官方谱样本（阶段 5 统计分析用）。

接口（2026-12-27 已验证，见 data/official_charts_sample/README.md）：
- 歌曲列表：GET https://bestdori.com/api/songs/all.7.json
- 官方谱面：GET https://bestdori.com/api/charts/{song_id}/{difficulty}.json
  difficulty 取 easy|normal|hard|expert|special，返回 Bestdori JSON 数组。

样本构成（总数含校准五首各难度）：EXPERT 60 / SPECIAL 30 / HARD 20 /
NORMAL 10 / EASY 10，共 130 张。校准五首：エガクミライ 735、
OUTSIDER RODEO 314、Requiem for Fate 717、キズナミュージック♪ 158、
Masquerade Rhapsody Request 737（列表中标题作 "Mas?uerade ..."）；
仅 158 有 SPECIAL，其余四首各 4 难度，校准共 21 张。

抽样：固定种子确定性分层贪心。校准曲强制入选；其余按 BPM 段
（<120 / 120-160 / 160-190 / >190，取最长 BPM 段为代表 BPM；
120<=b<160、160<=b<=190）、等级、乐队（>=10 首的 bandId 单列，
其余并入 other）三维的「目标份额 - 已选份额」加权贪心补齐，
目标份额 = 0.5*总体份额 + 0.5*均匀份额，兼顾代表性与尾部覆盖。
同一首歌（校准曲除外）只入选一个难度，保证样本歌曲多样性；
标题/bandId/各难度 notes/时长完全相同的重复条目只留最小 id。

抓取规矩：请求间隔 >=1.2s、正常 UA、断点续跑跳过已抓且校验通过的
文件；遇 403/429 立刻停止并报错（退出码 2），不重试、不绕过；
其他失败记录进 manifest 的 failures 后继续，结束时退出码 1。
产物在 data/official_charts/（data/ 已 gitignore，不入库）：
{id}_{difficulty}.json 与 manifest.json（每张的 id/标题/难度/等级/
BPM/bandId/notes/抓取日期/文件，另含核对音符数与汇总分布）。

用法：
    data/venv/bin/python scripts/fetch_official_charts.py [--dry-run]
    data/venv/bin/python scripts/fetch_official_charts.py --refresh-songs
默认优先用本地歌曲列表快照（data/official_charts/songs_all.7.json，
其次 data/official_charts_sample/songs_all.7.json），保证抽样可复现；
都没有时才下载列表并存入 data/official_charts/。
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
import urllib.error
import urllib.request
from collections import Counter
from datetime import date, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = ROOT / "data" / "official_charts"
SAMPLE_SNAPSHOT = ROOT / "data" / "official_charts_sample" / "songs_all.7.json"
SONGS_URL = "https://bestdori.com/api/songs/all.7.json"
CHART_URL = "https://bestdori.com/api/charts/{song_id}/{difficulty}.json"
UA = (
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
)
MIN_INTERVAL = 1.2
DEFAULT_SEED = 20261227
CALIBRATION_IDS = (735, 314, 717, 158, 737)
# (难度名, 列表 difficulty/notes/bpm 里的键)
DIFFICULTIES = (
    ("easy", "0"),
    ("normal", "1"),
    ("hard", "2"),
    ("expert", "3"),
    ("special", "4"),
)
DEFAULT_QUOTAS = {"expert": 60, "special": 30, "hard": 20, "normal": 10, "easy": 10}
# 抽样/抓取优先级：主样本先行，万一被限流先保住 EXPERT/SPECIAL
SELECTION_ORDER = ("expert", "special", "hard", "normal", "easy")
BPM_BUCKETS = ("<120", "120-160", "160-190", ">190")
# 分层贪心三维权重
WEIGHTS = {"bpm_bucket": 3.0, "level": 2.0, "band_group": 2.0}
MAJOR_BAND_MIN_SONGS = 10


class BlockedError(Exception):
    """403/429：立刻停，不重试。"""

    def __init__(self, url: str, status: int):
        super().__init__(f"HTTP {status} for {url}; stopping immediately")
        self.url = url
        self.status = status


class FetchError(Exception):
    """其他抓取/校验失败：记录后继续，靠复跑补齐。"""


def bpm_bucket(bpm: float) -> str:
    if bpm < 120:
        return "<120"
    if bpm < 160:
        return "120-160"
    if bpm <= 190:
        return "160-190"
    return ">190"


def dominant_bpm(segments: list | None) -> float | None:
    """代表 BPM = 持续时间最长的 BPM 段（多段变速曲取主体速度）。"""
    if not segments:
        return None
    best = max(segments, key=lambda s: float(s.get("end", 0)) - float(s.get("start", 0)))
    bpm = float(best["bpm"])
    return int(bpm) if bpm.is_integer() else bpm


def song_title(song: dict) -> str:
    titles = song.get("musicTitle") or []
    for idx in (1, 0):  # 英文标题优先，缺失退回日文
        if idx < len(titles) and titles[idx]:
            return titles[idx]
    for title in titles:
        if title:
            return title
    return ""


def duplicate_ids(songs: dict) -> set[int]:
    """标题/bandId/各难度 notes/时长全同的重复条目，保留最小 id。"""
    seen: dict[tuple, int] = {}
    dupes: set[int] = set()
    for sid in sorted(songs, key=lambda s: int(s)):
        song = songs[sid]
        sig = (
            song_title(song),
            song.get("bandId"),
            tuple(sorted((song.get("notes") or {}).items())),
            song.get("length"),
        )
        if sig in seen:
            dupes.add(int(sid))
        else:
            seen[sig] = int(sid)
    return dupes


def build_candidates(
    songs: dict, difficulty: str,
    calibration_ids: tuple[int, ...] = CALIBRATION_IDS,
) -> list[dict]:
    """某难度的全部候选（已剔除重复条目，校准曲永不剔除）。"""
    key = dict(DIFFICULTIES)[difficulty]
    band_counts = Counter(song.get("bandId") for song in songs.values())
    dupes = duplicate_ids(songs) - set(calibration_ids)
    rows = []
    for sid in sorted(songs, key=lambda s: int(s)):
        song = songs[sid]
        diff = (song.get("difficulty") or {}).get(key)
        if not isinstance(diff, dict) or "playLevel" not in diff:
            continue
        if int(sid) in dupes:
            continue
        bpm = dominant_bpm((song.get("bpm") or {}).get(key))
        if bpm is None:
            continue
        band_id = song.get("bandId")
        rows.append(
            {
                "id": int(sid),
                "title": song_title(song),
                "difficulty": difficulty,
                "level": diff["playLevel"],
                "bpm": bpm,
                "bpm_bucket": bpm_bucket(bpm),
                "bandId": band_id,
                "band_group": (
                    str(band_id)
                    if band_counts.get(band_id, 0) >= MAJOR_BAND_MIN_SONGS
                    else "other"
                ),
                "notes": (song.get("notes") or {}).get(key),
                "calibration": int(sid) in calibration_ids,
            }
        )
    return rows


def _target_shares(pool: list[dict], field: str) -> dict:
    counts = Counter(row[field] for row in pool)
    n = len(pool)
    uniform = 1.0 / len(counts) if counts else 0.0
    return {k: 0.5 * (c / n) + 0.5 * uniform for k, c in counts.items()}


def select_sample(
    songs: dict,
    quotas: dict[str, int] | None = None,
    seed: int = DEFAULT_SEED,
    calibration_ids: tuple[int, ...] = CALIBRATION_IDS,
) -> list[dict]:
    """确定性分层抽样。返回按 SELECTION_ORDER 分组、组内校准优先的清单。"""
    quotas = dict(DEFAULT_QUOTAS if quotas is None else quotas)
    rng = random.Random(seed)
    used_song_ids: set[int] = set()  # 非校准曲只入选一个难度
    selected: list[dict] = []

    for difficulty in SELECTION_ORDER:
        quota = quotas.get(difficulty, 0)
        if quota <= 0:
            continue
        candidates = build_candidates(songs, difficulty, calibration_ids)
        forced = [r for r in candidates if r["id"] in calibration_ids]
        pool = [
            r
            for r in candidates
            if r["id"] not in calibration_ids and r["id"] not in used_song_ids
        ]
        if len(forced) > quota:
            raise ValueError(
                f"{difficulty}: calibration {len(forced)} exceeds quota {quota}"
            )
        if len(forced) + len(pool) < quota:
            raise ValueError(
                f"{difficulty}: only {len(forced) + len(pool)} candidates "
                f"for quota {quota}"
            )
        # 目标份额基于该难度全部候选（含校准与已被其他难度占用的歌），
        # 反映总体分布；贪心时只从 pool 里挑。
        targets = {f: _target_shares(candidates, f) for f in WEIGHTS}
        counts = {f: Counter(r[f] for r in forced) for f in WEIGHTS}
        chosen = list(forced)
        shuffled = list(pool)  # pool 已按 id 排序，shuffle 后顺序只由种子决定
        rng.shuffle(shuffled)
        while len(chosen) < quota:
            best, best_score = None, None
            for row in shuffled:
                if row in chosen:
                    continue
                score = sum(
                    WEIGHTS[f] * (targets[f][row[f]] - counts[f][row[f]] / quota)
                    for f in WEIGHTS
                )
                if best_score is None or score > best_score:
                    best, best_score = row, score
            chosen.append(best)
            for f in WEIGHTS:
                counts[f][best[f]] += 1
        used_song_ids.update(r["id"] for r in chosen if not r["calibration"])
        selected.extend(chosen)
    return selected


def count_notes(chart: list) -> int:
    """官方音符数口径：Single + Directional + 非 hidden connections。"""
    total = 0
    for el in chart:
        if not isinstance(el, dict):
            continue
        if el.get("type") in ("Single", "Directional"):
            total += 1
        elif el.get("type") in ("Long", "Slide"):
            total += sum(
                1 for c in el.get("connections") or [] if not c.get("hidden")
            )
    return total


def validate_chart(raw: bytes) -> list:
    try:
        chart = json.loads(raw)
    except (ValueError, UnicodeDecodeError) as exc:
        raise FetchError(f"response is not valid JSON: {exc}") from exc
    if not isinstance(chart, list) or not chart:
        raise FetchError("response is not a non-empty JSON array")
    if not all(isinstance(el, dict) and "type" in el for el in chart):
        raise FetchError("chart elements missing 'type'")
    if count_notes(chart) == 0:
        raise FetchError("chart contains no notes")
    return chart


def fetch_bytes(url: str, opener=urllib.request.urlopen, timeout: float = 30) -> bytes:
    req = urllib.request.Request(
        url, headers={"User-Agent": UA, "Accept": "application/json"}
    )
    try:
        with opener(req, timeout=timeout) as resp:
            return resp.read()
    except urllib.error.HTTPError as exc:
        if exc.code in (403, 429):
            raise BlockedError(url, exc.code) from exc
        raise FetchError(f"HTTP {exc.code} for {url}") from exc
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise FetchError(f"{type(exc).__name__} for {url}: {exc}") from exc


class RateLimiter:
    def __init__(self, interval: float):
        if interval < MIN_INTERVAL:
            raise ValueError(f"interval must be >= {MIN_INTERVAL}s, got {interval}")
        self.interval = interval
        self._last: float | None = None

    def wait(self) -> None:
        now = time.monotonic()
        if self._last is not None:
            remaining = self.interval - (now - self._last)
            if remaining > 0:
                time.sleep(remaining)
                now = time.monotonic()
        self._last = now


def chart_filename(row: dict) -> str:
    return f"{row['id']}_{row['difficulty']}.json"


def summarize(entries: list[dict]) -> dict:
    return {
        "total": len(entries),
        "by_difficulty": dict(
            Counter(e["difficulty"] for e in entries).most_common()
        ),
        "by_bpm_bucket": {
            b: sum(1 for e in entries if e["bpm_bucket"] == b) for b in BPM_BUCKETS
        },
        "by_bandId": dict(
            sorted(
                Counter(str(e["bandId"]) for e in entries).items(),
                key=lambda kv: -kv[1],
            )
        ),
        "levels_by_difficulty": {
            d: dict(sorted(Counter(
                e["level"] for e in entries if e["difficulty"] == d
            ).items()))
            for d, _ in DIFFICULTIES
            if any(e["difficulty"] == d for e in entries)
        },
    }


def write_manifest(
    out_dir: Path,
    entries: list[dict],
    failures: list[dict],
    seed: int,
    quotas: dict[str, int],
    stats: dict,
) -> None:
    order = {name: i for i, (name, _) in enumerate(DIFFICULTIES)}
    entries = sorted(entries, key=lambda e: (order[e["difficulty"]], e["id"]))
    manifest = {
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "source": "https://bestdori.com/api/charts/{id}/{difficulty}.json",
        "seed": seed,
        "quotas": quotas,
        "calibration_ids": list(CALIBRATION_IDS),
        "run_stats": stats,
        "summary": summarize(entries),
        "failures": failures,
        "charts": entries,
    }
    tmp = out_dir / "manifest.json.tmp"
    tmp.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    tmp.replace(out_dir / "manifest.json")


def load_songs(
    out_dir: Path,
    songs_path: Path | None,
    refresh: bool,
    limiter: RateLimiter,
    dry_run: bool,
) -> dict:
    local_copy = out_dir / "songs_all.7.json"
    if not refresh:
        for path in (songs_path, local_copy, SAMPLE_SNAPSHOT):
            if path is not None and path.exists():
                print(f"songs list: {path}")
                return json.loads(path.read_text(encoding="utf-8"))
        if dry_run:
            raise FetchError("no local songs snapshot for --dry-run")
    if dry_run:
        raise FetchError("--refresh-songs cannot combine with --dry-run")
    limiter.wait()
    raw = fetch_bytes(SONGS_URL)
    songs = json.loads(raw)
    if not isinstance(songs, dict) or not songs:
        raise FetchError("songs list is not a non-empty JSON object")
    out_dir.mkdir(parents=True, exist_ok=True)
    local_copy.write_bytes(raw)
    print(f"songs list: downloaded {len(songs)} songs -> {local_copy}")
    return songs


def parse_quotas(text: str | None) -> dict[str, int]:
    if not text:
        return dict(DEFAULT_QUOTAS)
    quotas = dict(DEFAULT_QUOTAS)
    for part in text.split(","):
        name, _, value = part.partition("=")
        name = name.strip().lower()
        if name not in quotas:
            raise ValueError(f"unknown difficulty in --quotas: {name!r}")
        quotas[name] = int(value)
    return quotas


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--songs", type=Path, default=None,
                        help="歌曲列表 JSON 路径（默认用本地快照）")
    parser.add_argument("--refresh-songs", action="store_true",
                        help="重新下载歌曲列表到 out-dir 后再抽样")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--interval", type=float, default=MIN_INTERVAL,
                        help=f"请求间隔秒数，必须 >= {MIN_INTERVAL}")
    parser.add_argument("--quotas", default=None,
                        help="如 expert=60,special=30,hard=20,normal=10,easy=10")
    parser.add_argument("--dry-run", action="store_true",
                        help="只打印抽样分布，不联网、不写文件")
    args = parser.parse_args(argv)

    try:
        limiter = RateLimiter(args.interval)
        quotas = parse_quotas(args.quotas)
    except ValueError as exc:
        parser.error(str(exc))

    out_dir: Path = args.out_dir
    try:
        songs = load_songs(out_dir, args.songs, args.refresh_songs, limiter,
                           args.dry_run)
        selection = select_sample(songs, quotas=quotas, seed=args.seed)
    except BlockedError as exc:
        print(f"BLOCKED: {exc}", file=sys.stderr)
        return 2
    except (FetchError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    print(f"selected {len(selection)} charts (seed={args.seed}, quotas={quotas})")
    print(json.dumps(summarize(selection), ensure_ascii=False, indent=2))
    if args.dry_run:
        for row in selection:
            print(f"  {row['difficulty']:7s} id={row['id']:4d} lv{row['level']:<3d} "
                  f"bpm={row['bpm']:<5} band={row['bandId']:<3} {row['title']}")
        return 0

    out_dir.mkdir(parents=True, exist_ok=True)
    # 复跑时保留已有 manifest 里的抓取日期
    previous: dict[tuple[int, str], dict] = {}
    manifest_path = out_dir / "manifest.json"
    if manifest_path.exists():
        try:
            old = json.loads(manifest_path.read_text(encoding="utf-8"))
            previous = {(e["id"], e["difficulty"]): e for e in old.get("charts", [])}
        except (ValueError, KeyError, TypeError):
            previous = {}

    entries: list[dict] = []
    failures: list[dict] = []
    stats = {"selected": len(selection), "fetched_new": 0,
             "skipped_existing": 0, "failed": 0}

    def record(row: dict, fetched_at: str, counted: int) -> None:
        entries.append(
            {
                "id": row["id"],
                "title": row["title"],
                "difficulty": row["difficulty"],
                "level": row["level"],
                "bpm": row["bpm"],
                "bpm_bucket": row["bpm_bucket"],
                "bandId": row["bandId"],
                "notes": row["notes"],
                "counted_notes": counted,
                "notes_match": counted == row["notes"],
                "calibration": row["calibration"],
                "fetched_at": fetched_at,
                "file": chart_filename(row),
            }
        )

    for i, row in enumerate(selection, 1):
        path = out_dir / chart_filename(row)
        label = f"[{i}/{len(selection)}] {row['difficulty']} {row['id']} {row['title']}"
        if path.exists():
            try:
                chart = validate_chart(path.read_bytes())
            except FetchError:
                pass  # 已有文件损坏，重新抓
            else:
                old_entry = previous.get((row["id"], row["difficulty"]), {})
                fetched_at = old_entry.get("fetched_at") or date.fromtimestamp(
                    path.stat().st_mtime
                ).isoformat()
                record(row, fetched_at, count_notes(chart))
                stats["skipped_existing"] += 1
                print(f"{label}: skip (already fetched {fetched_at})")
                continue
        url = CHART_URL.format(song_id=row["id"], difficulty=row["difficulty"])
        try:
            limiter.wait()
            raw = fetch_bytes(url)
            chart = validate_chart(raw)
        except BlockedError as exc:
            failures.append({"id": row["id"], "difficulty": row["difficulty"],
                             "url": url, "error": str(exc)})
            stats["failed"] += 1
            write_manifest(out_dir, entries, failures, args.seed, quotas, stats)
            print(f"BLOCKED: {exc}\nStopped immediately; manifest written with "
                  f"{len(entries)} charts. Rerun later to resume.",
                  file=sys.stderr)
            return 2
        except FetchError as exc:
            failures.append({"id": row["id"], "difficulty": row["difficulty"],
                             "url": url, "error": str(exc)})
            stats["failed"] += 1
            print(f"{label}: FAILED {exc}", file=sys.stderr)
            write_manifest(out_dir, entries, failures, args.seed, quotas, stats)
            continue
        tmp = path.with_suffix(".json.tmp")
        tmp.write_bytes(raw)
        tmp.replace(path)
        counted = count_notes(chart)
        record(row, date.today().isoformat(), counted)
        stats["fetched_new"] += 1
        note = "" if counted == row["notes"] else \
            f" (notes mismatch: counted {counted} vs official {row['notes']})"
        print(f"{label}: fetched, {counted} notes{note}")
        write_manifest(out_dir, entries, failures, args.seed, quotas, stats)

    write_manifest(out_dir, entries, failures, args.seed, quotas, stats)
    print(f"done: {stats} -> {manifest_path}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
