"""scripts/fetch_official_charts.py 抽样逻辑单测（不联网）。"""

import importlib.util
import urllib.error
from collections import Counter
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "fetch_official_charts.py"
spec = importlib.util.spec_from_file_location("fetch_official_charts", SCRIPT)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)


def make_song(i, bpm, band=1, special=False, title=None):
    levels = {"0": 7, "1": 13, "2": 20, "3": 25 + (i % 4)}
    if special:
        levels["4"] = 26
    return {
        "bandId": band,
        "musicTitle": [title or f"Song {i}", title or f"Song {i}"],
        "difficulty": {k: {"playLevel": v} for k, v in levels.items()},
        "notes": {k: 100 + i for k in levels},
        "bpm": {k: [{"bpm": bpm, "start": 0, "end": 100}] for k in levels},
        "length": 100.0 + i,
    }


def make_songs(n=80):
    """BPM 四段、多个乐队、部分 SPECIAL 的合成曲库。"""
    bpms = [100, 140, 175, 205]
    songs = {}
    for i in range(1, n + 1):
        songs[str(i)] = make_song(
            i, bpms[i % 4], band=(i % 6) + 1, special=(i % 3 == 0)
        )
    return songs


def test_bpm_bucket_boundaries():
    assert mod.bpm_bucket(119) == "<120"
    assert mod.bpm_bucket(120) == "120-160"
    assert mod.bpm_bucket(159) == "120-160"
    assert mod.bpm_bucket(160) == "160-190"
    assert mod.bpm_bucket(190) == "160-190"
    assert mod.bpm_bucket(191) == ">190"


def test_dominant_bpm_takes_longest_segment():
    segs = [
        {"bpm": 200, "start": 0, "end": 10},
        {"bpm": 150, "start": 10, "end": 100},
    ]
    assert mod.dominant_bpm(segs) == 150
    assert mod.dominant_bpm([]) is None
    assert mod.dominant_bpm(None) is None


def test_select_is_deterministic_and_meets_quotas():
    songs = make_songs()
    quotas = {"expert": 20, "special": 8, "hard": 6, "normal": 4, "easy": 4}
    a = mod.select_sample(songs, quotas=quotas, seed=42, calibration_ids=(1, 2, 3))
    b = mod.select_sample(songs, quotas=quotas, seed=42, calibration_ids=(1, 2, 3))
    assert [(r["id"], r["difficulty"]) for r in a] == [
        (r["id"], r["difficulty"]) for r in b
    ]
    assert Counter(r["difficulty"] for r in a) == quotas


def test_calibration_included_each_available_difficulty():
    songs = make_songs()
    # id 3 有 SPECIAL（3%3==0），id 1 没有
    sel = mod.select_sample(
        songs,
        quotas={"expert": 10, "special": 5, "hard": 5, "normal": 3, "easy": 3},
        seed=1,
        calibration_ids=(1, 3),
    )
    by_id = {}
    for r in sel:
        by_id.setdefault(r["id"], set()).add(r["difficulty"])
    assert by_id[1] == {"easy", "normal", "hard", "expert"}
    assert by_id[3] == {"easy", "normal", "hard", "expert", "special"}
    assert all(r["calibration"] for r in sel if r["id"] in (1, 3))


def test_non_calibration_song_only_in_one_difficulty():
    sel = mod.select_sample(
        make_songs(),
        quotas={"expert": 20, "special": 8, "hard": 6, "normal": 4, "easy": 4},
        seed=7,
        calibration_ids=(1,),
    )
    ids = [r["id"] for r in sel if not r["calibration"]]
    assert len(ids) == len(set(ids))
    pairs = [(r["id"], r["difficulty"]) for r in sel]
    assert len(pairs) == len(set(pairs))


def test_stratification_covers_bpm_bands_levels():
    sel = mod.select_sample(
        make_songs(),
        quotas={"expert": 24, "special": 0, "hard": 0, "normal": 0, "easy": 0},
        seed=3,
        calibration_ids=(),
    )
    assert {r["bpm_bucket"] for r in sel} == set(mod.BPM_BUCKETS)
    assert len({r["bandId"] for r in sel}) >= 4
    assert len({r["level"] for r in sel}) >= 3
    # BPM 四段不应严重失衡（合成库四段等量，目标份额亦等量）
    counts = Counter(r["bpm_bucket"] for r in sel)
    assert max(counts.values()) - min(counts.values()) <= 3


def test_exact_duplicate_entries_excluded():
    songs = make_songs(40)
    songs["999"] = dict(songs["5"])  # 与 id 5 完全相同签名
    sel = mod.select_sample(
        songs,
        quotas={"expert": 15, "special": 0, "hard": 0, "normal": 0, "easy": 0},
        seed=5,
        calibration_ids=(),
    )
    assert 999 not in {r["id"] for r in sel}


def test_quota_exceeding_candidates_raises():
    with pytest.raises(ValueError):
        mod.select_sample(
            make_songs(10),
            quotas={"expert": 50, "special": 0, "hard": 0, "normal": 0, "easy": 0},
            calibration_ids=(),
        )


def test_count_notes_hidden_connections_not_counted():
    chart = [
        {"type": "BPM", "bpm": 180},
        {"type": "Single", "lane": 1},
        {"type": "Directional", "lane": 2},
        {"type": "Long", "connections": [{"lane": 0}, {"lane": 0}]},
        {"type": "Slide", "connections": [
            {"lane": 1.5, "hidden": True}, {"lane": 2}, {"lane": 3},
        ]},
        {"type": "System"},
    ]
    assert mod.count_notes(chart) == 6


def test_validate_chart_rejects_garbage():
    with pytest.raises(mod.FetchError):
        mod.validate_chart(b"not json")
    with pytest.raises(mod.FetchError):
        mod.validate_chart(b"[]")
    with pytest.raises(mod.FetchError):
        mod.validate_chart(b'[{"type": "BPM"}]')


@pytest.mark.parametrize("status", [403, 429])
def test_fetch_blocked_status_raises_immediately(status):
    def opener(req, timeout=None):
        raise urllib.error.HTTPError(req.full_url, status, "blocked", {}, None)

    with pytest.raises(mod.BlockedError) as exc:
        mod.fetch_bytes("https://example.invalid/x.json", opener=opener)
    assert exc.value.status == status


def test_fetch_other_http_error_is_fetch_error():
    def opener(req, timeout=None):
        raise urllib.error.HTTPError(req.full_url, 404, "nope", {}, None)

    with pytest.raises(mod.FetchError):
        mod.fetch_bytes("https://example.invalid/x.json", opener=opener)


def test_rate_limiter_rejects_too_small_interval():
    with pytest.raises(ValueError):
        mod.RateLimiter(0.5)
    mod.RateLimiter(1.2)  # 下限本身合法
