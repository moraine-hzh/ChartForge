"""从 Bestdori 公开 API 抓取全曲库 *元数据*（BPM、时长、各难度等级），用于 BPM 先验与密度校准。

只抓元数据（数字），不下载任何谱面或音频。结果缓存在 data/bestdori/（已 gitignore）。
汇总表写到 data/bestdori/meta.json：[{id, title, bandId, bpm, bpm_segments, length, levels}]。

用法：python scripts/fetch_bestdori_meta.py
"""

from __future__ import annotations

import json
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "bestdori"
UA = "ChartForge-calibration/0.1 (metadata only; open-source chart research tool)"


def fetch(url: str, retries: int = 3) -> bytes | None:
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                return resp.read()
        except Exception as exc:  # 网络抖动：退避后重试
            if attempt == retries - 1:
                print(f"fail {url}: {exc}")
                return None
            time.sleep(1.5 * (attempt + 1))
    return None


def main() -> int:
    DATA.mkdir(parents=True, exist_ok=True)
    ids_file = DATA / "songs_all.1.json"
    if not ids_file.exists():
        raw = fetch("https://bestdori.com/api/songs/all.1.json")
        if raw is None:
            return 1
        ids_file.write_bytes(raw)
    ids = json.loads(ids_file.read_text(encoding="utf-8"))
    cache_dir = DATA / "songs"
    cache_dir.mkdir(exist_ok=True)

    rows = []
    fetched = 0
    for i, sid in enumerate(ids):
        cache = cache_dir / f"{sid}.json"
        if cache.exists():
            data = json.loads(cache.read_text(encoding="utf-8"))
        else:
            raw = fetch(f"https://bestdori.com/api/songs/{sid}.json")
            if raw is None:
                continue
            cache.write_bytes(raw)
            data = json.loads(raw)
            fetched += 1
            time.sleep(0.15)  # 限速，礼貌抓取
        if not isinstance(data, dict):
            continue
        bpm_field = data.get("bpm") or {}
        segs = bpm_field.get("0") or bpm_field.get("1") or bpm_field.get("2") or bpm_field.get("3") or []
        bpms = sorted({round(float(s["bpm"]), 2) for s in segs if isinstance(s, dict) and "bpm" in s})
        diff = data.get("difficulty") or {}
        levels = {}
        for key, name in enumerate(["easy", "normal", "hard", "expert", "special"]):
            entry = diff.get(str(key))
            if isinstance(entry, dict) and "playLevel" in entry:
                levels[name] = entry["playLevel"]
        title = (data.get("musicTitle") or [None, None])[1] or (data.get("musicTitle") or [None])[0]
        rows.append(
            {
                "id": int(sid),
                "title": title,
                "bandId": data.get("bandId"),
                "bpm": bpms[0] if bpms else None,
                "bpm_all": bpms,
                "n_bpm_changes": max(len(segs) - 1, 0),
                "length": data.get("length"),
                "levels": levels,
                "tag": data.get("tag"),
            }
        )
        if fetched and fetched % 100 == 0:
            print(f"  fetched {fetched} ... ({i + 1}/{len(ids)})", flush=True)

    (DATA / "meta.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"done: {len(rows)} songs in meta.json ({fetched} fetched this run)")
    return 0


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    raise SystemExit(main())
