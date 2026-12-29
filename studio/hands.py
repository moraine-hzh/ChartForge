"""Final pass after repeat and slider reshaping. Preserve beats during repairs."""
from __future__ import annotations

from dataclasses import replace
from itertools import groupby

from scripts.two_finger_check import check_chart


def _single_runs(chart):
    """Mirroring a repeated phrase can introduce a chord on a run boundary."""
    groups = [list(g) for _, g in groupby(chart.sorted_notes(), key=lambda n: round(n.time_ms, 1))]
    limit = max(125.01, .251 * 60000 / chart.bpm)
    keep = []
    for i, group in enumerate(groups):
        if len(group) > 1:
            t = group[0].time_ms
            nearby = [groups[j][0] for j in (i-1, i+1) if 0 <= j < len(groups)
                      and abs(groups[j][0].time_ms - t) <= limit]
            if nearby:
                # Retain musical gestures, then prefer the other hand.
                group = [max(group, key=lambda n: (n.type != "tap",
                            sum(n.hand != other.hand for other in nearby)))]
        keep.extend(group)
    return replace(chart, notes=keep)


def _relieve(chart, report):
    """Only change the gestures responsible for a detected hand conflict."""
    notes = chart.sorted_notes()
    beat = 60000 / chart.bpm

    def tap(n):
        return replace(n, type="tap", end_ms=None, end_lane=None,
                       connections=None, direction=None, end_flick=False)

    for f in report["findings"]:
        if f["severity"] == "CAUTION":
            continue
        t = 1000 * f["t_s"]
        if f["rule"] == "P-06":
            # Do not ask a finger to flick and immediately anchor a hold.
            nearby = [i for i,n in enumerate(notes) if n.type in ("slide","flick")
                      and -1 <= t-n.time_ms <= beat+1]
            if nearby:
                i = nearby[-1]
                notes[i] = tap(notes[i])
        if f["rule"] == "P-09":
            # A held finger can force a rapid one-handed triplet. Release that
            # hand and transfer the middle tap, preserving all three onsets.
            recent = [i for i,n in enumerate(notes) if -1 <= t-n.time_ms <= max(260, .7*beat)]
            if len(recent) < 3:
                continue
            i = recent[-2]
            n = notes[i]
            if n.type != "tap" or n.hand not in (0,1):
                continue
            for j,m in enumerate(notes[:i]):
                if m.type == "long" and m.end_ms >= n.time_ms - 48 and m.hand != n.hand:
                    notes[j] = tap(m)
            notes[i] = replace(n, lane=5 if n.hand == 0 else 1, hand=1-n.hand)
    return replace(chart, notes=notes)


def _simplify(chart, strict=False):
    # Each occupied hand stays locked through release. Prefer the original side.
    # Retain the original release times and contour within a safe playing zone.
    kept = []
    free = [-10000., -10000.]
    last = [-1, -1]
    for _, group in groupby(chart.sorted_notes(), key=lambda n: round(n.time_ms, 1)):
        group = list(group)
        t = group[0].time_ms
        available = [h for h in range(2) if t >= free[h] - .001]
        if not available:
            continue
        if len(group) > len(available):
            group = sorted(group, key=lambda n: (n.type == "tap",
                abs(n.lane - (1 if available[0] == 0 else 5))))[:len(available)]
        if len(group) == 1:
            n = group[0]
            preferred = 0 if n.lane < 3 else 1 if n.lane > 3 else min(available,key=free.__getitem__)
            hand = min(available, key=lambda h: (h != preferred, free[h]))
            available = [hand]
        for h, n in zip(available, sorted(group, key=lambda n: n.lane)):
            # Constraints between simultaneous taps and the entire active path
            # are preserved even if a hold node lands between successive taps.
            zone = (0, 2) if h == 0 else (4, 6)
            home = 1 if h == 0 else 5
            single = len(group) == 1 and t >= free[1-h]
            lane = max(zone[0], min(zone[1], int(n.lane)))
            if n.lane == 3 and single and n.type == "tap" and not strict:
                lane = 3
            if abs(lane - last[h]) > 2 and t - free[h] < 100:
                lane = home
            if lane == last[h] and t - free[h] < 95:
                lane = home if lane != home else (2 if h == 0 else 4)
            item = replace(n, lane=lane, hand=h)
            if item.type == "slide":
                item.direction = "left" if h == 0 else "right"
            release = t
            if item.type == "long":
                release = item.end_ms
                # Keep green movement on the assigned side unless a stricter
                # reduction is needed. Hidden control points remain hidden.
                if item.connections and not strict:
                    nodes = [dict(c, lane=max(zone[0], min(zone[1], c["lane"])))
                             for c in item.connections]
                    nodes[0]["lane"] = lane
                    item.connections = nodes
                    item.end_lane = nodes[-1]["lane"]
                else:
                    item.end_lane, item.connections = lane, None
            last[h] = item.end_lane if item.end_lane is not None else lane
            free[h] = release + (96 if item.type in ("slide","flick") or item.end_flick else 48)
            kept.append(item)
    return replace(chart, notes=kept, meta={})


def make_playable(chart):
    source = replace(chart, meta={}, notes=[n for n in chart.notes
                      if 0 <= n.time_ms <= chart.duration_ms and
                      (n.end_ms is None or n.end_ms <= chart.duration_ms)])
    source = _single_runs(source)
    for attempt in range(3):
        test = source if attempt == 0 else _simplify(source, strict=attempt == 2)
        if not test.notes:
            break
        r = check_chart(test.to_dict())
        if r["avoid_count"]:
            edited = _relieve(test, r)
            if edited.notes != test.notes:
                review = check_chart(edited.to_dict())
                if (review["clean_solvable"] and not review["hard_count"]
                        and not review["avoid_plus_count"] and review["avoid_count"] < r["avoid_count"]):
                    test, r = edited, review
        if r["hard_count"] == 0 and r["clean_solvable"] and not r["avoid_plus_count"]:
            return test, dict(solvable=True, repairs=attempt,
                              removed=len(chart.notes)-len(test.notes),
                              avoid=r["avoid_count"], caution=r["caution_count"],
                              verdict=r["verdict"])
    raise ValueError("No validated two-finger path")
