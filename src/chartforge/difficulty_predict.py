#!/usr/bin/env python3
"""ChartForge 小难度预测等级（阶段 6 校准（25 个可比样本同阶段 4：校准 21 档 + embrace-given76
四档，但特征改取阶段 5 生成谱 out/stage5/charts；官方等级为同曲
官方谱等级）。重校准的动因是特征漂移：阶段 5 反哺把双押/交替/
峰值拉回官方分布后，旧常数在阶段 5 谱上系统性报高（25 样本
精确 8/浮动+1 共 3/报高 12/低估≥2 共 2，预测中位数五档
9/15/21/27/29）。只动预测器、不动谱面。

模型简化为两特征（其余特征只报告、权重 0）：
  raw = center[档] + w1·(log2(equiv_speed_p90) − log2(ref)) + w2·(peak_nps_4s − ref)
  - equiv_speed_p90 取代 p95：p95 只要 ≥5% 的事件间隔落在最细
    细分就顶格（短促 16 分爆发即饱和），p90 要求持续细分，
    档内与官方等级相关更高（生成谱 25 样本档内 r=0.83 vs p95
    的 0.65；官方 130 谱两者相近 0.53/0.55）。两阶段生成谱
    （stage4/stage5）留一法方向一致，不是单阶段巧合。
  - special_ratio/mean_displacement 在生成谱里由档位模板决定、
    档内近恒定（r=0.06/−0.15），mean_nps 与 peak4 共线且全长
    口径被完整版稀疏段稀释（五特征拟合时权重翻负 −0.43，
    方向错误），peak_nps_2s 被生成峰值封顶饱和。四者权重归零；
    官方 130 谱上 special 档内 r=0.31，但那是官方谱的自由度，
    生成谱模板不给这个自由度，拟合它只拟合噪声。
  - 权重非负约束（密度特征不许负权重）+ ridge λ=3 收缩 +
    center 二阶差分平滑，缩放/偏置网格同阶段 4 口径
    （精确+0.5·浮动+1−2·报高−2·低估≥2，弱先验贴近 1/0.5）。
    refs 取各档样本中位数。SPECIAL 只有 1 个校准样本：refs 改取
    阶段 5 十二首 SP 谱特征中位数（借 EXPERT refs 会把 SP 本身
    更密的特征再计一遍、系统性报高，旧版 SP 预测中位数 29 vs
    官方 SP 中位 26），center = EXPERT center + 1.1（官方 130 谱
    以本模型权重算的 SP−EX 中心差约 1.0–1.2）。

成绩（25 样本；21 档子集括号内）：
  样本内 精确 12/浮动+1 共 6/报高 4/低估≥2 共 3（11/4/3/3），MAE 0.72；
  留一法（每折重算 refs/center/权重/缩放/偏置）精确 11/6/5/3
  （10/4/4/3），MAE 0.92——阶段 4 方法同口径留一法为 7/6/7/5、
  MAE 1.12。留一歌法（整首留出、更严）8/6/7/4，MAE 1.04
  （旧方法 7/6/7/5、MAE 1.20）。新常数套阶段 4 谱面 11/7/4/3，
  跨生成版本不崩。60 张阶段 5 谱预测中位数 8/14/21/26/27。
  仍非硬验收：残差主要来自生成谱特征不含官方谱密度信息
  （见阶段 4 报告 §7 的可达上限论证），不为凑数逐首拟合。

输入：内部格式 notes 列表，或 {"meta": {...}, "notes": [...]}。
note 字段与 evaluate_chart.py 一致：time_ms/lane/type
（tap/flick/slide=方向滑键/long，长按带 end_ms/end_lane/end_flick/
connections）。

只依赖 numpy + 标准库。
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

# 保守偏置：单向口径（官方≥预测）要求预测宁低勿高。阶段 6 网格选出
# 0.15（见 fit_calibration；权重已含缩放 1.4）；calibrate_bias 可在
# 新校准集上只调此偏置。
CONSERVATIVE_BIAS = 0.15

# 同时音合并容差：双押两键经毫秒取整/格式转换后可能差 1ms，
# 不合并会把等效速度算成 1000 事件/秒、双押占比算成 0。
# 2ms 远小于最密合法间隔（32 分 @300BPM = 62.5ms），不会误并。
SIMULTANEOUS_MS = 2.0

FEATURE_KEYS = ("equiv_speed_p95", "equiv_speed_p90", "peak_nps_2s",
                "peak_nps_4s", "mean_nps", "special_ratio",
                "mean_displacement")

# 参与映射的特征变换：speed 是 BPM×细分阶梯，log2 压阶梯；
# mean_nps 用 √（密度边际递减）。其余恒等。
_TRANSFORMS = {
    "equiv_speed_p95": lambda x: math.log2(max(x, 0.25)),
    "equiv_speed_p90": lambda x: math.log2(max(x, 0.25)),
    "mean_nps": lambda x: math.sqrt(max(x, 0.0)),
}


def _transform(key: str, value: float) -> float:
    fn = _TRANSFORMS.get(key)
    return fn(value) if fn else float(value)


@dataclass(frozen=True)
class TierAnchor:
    """单档映射锚点：level = center + Σ w_i·(t_i(feature_i) − t_i(ref_i))。

    ref 是该档生成谱特征中位数（25 样本校准集，SPECIAL 取十二首 SP 谱）；
    center/weights 为 fit_calibration 拟合结果（权重五档共享）；
    level_lo/hi 是官方等级带，预测钳制在带内且不超过 30 级上限。
    """
    center: float
    level_lo: int
    level_hi: int
    refs: tuple   # 与 FEATURE_KEYS 同序，原始特征空间
    weights: tuple


# 共享权重（已含缩放 1.4）：只有 equiv_speed_p90(log2) 与 peak_nps_4s
# 参与映射，其余特征只报告（理由见模块 docstring）。
_WEIGHTS = (0.0, 1.317, 0.0, 1.112, 0.0, 0.0, 0.0)

TIER_ANCHORS = {
    #          center  lo hi  refs(speed95, speed90, peak2, peak4, mean, special, disp)
    "EASY":    TierAnchor(7.681,  5, 12,
                          (2.5169, 2.5169, 2.25, 1.875, 0.9873, 0.2916, 1.7664), _WEIGHTS),
    "NORMAL":  TierAnchor(13.763, 10, 16,
                          (4.0425, 3.1579, 4.0, 3.625, 1.9951, 0.3796, 2.2057), _WEIGHTS),
    "HARD":    TierAnchor(20.567, 17, 25,
                          (5.0338, 5.0338, 7.0, 6.625, 3.8618, 0.4400, 2.3903), _WEIGHTS),
    "EXPERT":  TierAnchor(25.908, 21, 29,
                          (10.0676, 7.8986, 10.75, 9.75, 5.3779, 0.5704, 2.1804), _WEIGHTS),
    # SPECIAL 仅 1 个校准样本：refs 取阶段 5 十二首 SP 谱中位数，
    # center = EXPERT center + 1.1（官方 130 谱 SP−EX 中心差）
    "SPECIAL": TierAnchor(27.008, 23, 30,
                          (10.4642, 10.4642, 11.5, 10.5, 6.3153, 0.6202, 1.9941), _WEIGHTS),
}

# 五档预测典型落点（校准参照，不是生成目标）
TYPICAL_RANGE = {
    "EASY": (6, 9), "NORMAL": (12, 15), "HARD": (19, 22),
    "EXPERT": (25, 27), "SPECIAL": (26, 29),
}


# ---------------------------------------------------------------- 展开判定点
def _judgement_points(notes: list[dict]) -> list[dict]:
    """notes -> 判定点列表 {time_ms, lane, special: bool}。

    长按头/非 hidden 中间节点/尾各算 1（与官方物量口径一致）；
    尾粉键的尾判定点标 special。粉键/方向滑键标 special；
    双押在 extract_features 里按同时刻判定。
    """
    points = []

    def add(time_ms, lane, special):
        time_ms, lane = float(time_ms), float(lane)
        if not (math.isfinite(time_ms) and math.isfinite(lane)):
            raise ValueError(f"音符 time_ms/lane 非有限: {time_ms}, {lane}")
        points.append({"time_ms": time_ms, "lane": lane,
                       "special": bool(special)})

    for n in notes:
        t = n.get("type", "tap")
        if t == "long":
            # 与 evaluate_chart.note_events 同口径：头=time_ms、
            # 中间节点=connections[1:-1] 非 hidden、尾=end_ms
            # （缺 end_ms 时用 connections 末节点）。首尾节点即使
            # 标 hidden 也算判定（导出层同样剥掉首尾 hidden）。
            conns = sorted(n.get("connections") or [],
                           key=lambda c: float(c["time_ms"]))
            if "end_ms" in n:
                end_ms, end_lane = n["end_ms"], n.get("end_lane", n["lane"])
            elif len(conns) >= 2:
                end_ms, end_lane = conns[-1]["time_ms"], conns[-1]["lane"]
            else:
                raise ValueError("long 缺 end_ms 且 connections 不足 2 个节点")
            add(n["time_ms"], n["lane"], False)
            for c in conns[1:-1]:
                if not c.get("hidden"):
                    add(c["time_ms"], c["lane"], c.get("flick"))
            add(end_ms, end_lane,
                n.get("end_flick", n.get("tail_flick")))
        elif t in ("flick", "slide", "directional"):
            add(n["time_ms"], n["lane"], True)
        else:  # tap 及未知类型按 tap 计，不静默丢弃
            add(n["time_ms"], n["lane"], False)
    points.sort(key=lambda p: p["time_ms"])
    return points


def _events(points: list[dict]) -> list[dict]:
    """同时刻判定点合并为事件（双押=一个事件多键，容差 SIMULTANEOUS_MS）。"""
    events = []
    for p in points:
        if events and p["time_ms"] - events[-1]["time_ms"] <= SIMULTANEOUS_MS:
            events[-1]["lanes"].append(p["lane"])
            events[-1]["specials"] += int(p["special"])
        else:
            events.append({"time_ms": p["time_ms"], "lanes": [p["lane"]],
                           "specials": int(p["special"])})
    return events


# ---------------------------------------------------------------- 特征
def extract_features(notes: list[dict]) -> dict:
    """从谱面本身算特征。空谱面抛 ValueError，不编造。

    equiv_speed_p95  等效细分速度 p95（事件/秒；同时音合并为一个事件）
    equiv_speed_p90  等效细分速度 p90（持续细分口径，预测映射用此特征）
    peak_nps_2s/4s   2/4 秒窗峰值 NPS（判定音符数/窗长）
    mean_nps         全曲平均 NPS（判定点数/首尾判定点时长）
    special_ratio    双押+粉键+方向滑键占比（占判定音符数）
    mean_displacement 平均位移（轨/事件）
    """
    if not notes:
        raise ValueError("空谱面无法预测等级")
    points = _judgement_points(notes)
    events = _events(points)
    n_points = len(points)

    # 1. 等效细分速度 p95：相邻事件间隔的倒数（事件/秒）
    if len(events) >= 2:
        gaps_s = np.diff([e["time_ms"] for e in events]) / 1000.0
        speeds = 1.0 / gaps_s[gaps_s > 0]
        equiv_speed_p95 = float(np.percentile(speeds, 95)) if len(speeds) else 0.0
        equiv_speed_p90 = float(np.percentile(speeds, 90)) if len(speeds) else 0.0
    else:
        equiv_speed_p95 = 0.0
        equiv_speed_p90 = 0.0

    # 2. 窗峰值 NPS：滑窗 [t, t+win) 内判定音符数 / 窗长秒
    times = np.array([p["time_ms"] for p in points])

    def peak_nps(win_ms: float) -> float:
        peak_count = 0
        j = 0
        for i in range(n_points):
            j = max(j, i)
            while j < n_points and times[j] < times[i] + win_ms:
                j += 1
            peak_count = max(peak_count, j - i)
        return peak_count / (win_ms / 1000.0)

    # 3. 全曲平均 NPS
    duration_s = (times[-1] - times[0]) / 1000.0
    mean_nps = n_points / duration_s if duration_s > 0 else float(n_points)

    # 4. 双押+粉键+方向滑键占比：双押每键计入，与粉键/方向键去重
    special_count = 0
    for e in events:
        if len(e["lanes"]) >= 2:
            special_count += len(e["lanes"])       # 双押每键算，双押粉键不重复计
        else:
            special_count += e["specials"]
    special_ratio = special_count / n_points

    # 5. 平均位移：相邻事件平均轨位之差（轨/事件）
    if len(events) >= 2:
        mean_lanes = np.array([np.mean(e["lanes"]) for e in events])
        mean_displacement = float(np.mean(np.abs(np.diff(mean_lanes))))
    else:
        mean_displacement = 0.0

    return {
        "equiv_speed_p95": equiv_speed_p95,
        "equiv_speed_p90": equiv_speed_p90,
        "peak_nps_2s": float(peak_nps(2000.0)),
        "peak_nps_4s": float(peak_nps(4000.0)),
        "mean_nps": float(mean_nps),
        "special_ratio": float(special_ratio),
        "mean_displacement": mean_displacement,
        "n_judgement_points": n_points,
        "n_events": len(events),
    }


def _raw_score(feats: dict, difficulty: str,
               anchors: dict | None = None) -> float:
    anchor = (anchors or TIER_ANCHORS)[difficulty]
    # 缺失特征按 ref 计（偏差 0）；peak_nps_2s 权重 0，校准样本可不带
    return anchor.center + sum(
        w * (_transform(k, feats.get(k, r)) - _transform(k, r))
        for k, r, w in zip(FEATURE_KEYS, anchor.refs, anchor.weights))


def _level_from_raw(raw: float, difficulty: str, bias: float,
                    anchors: dict | None = None) -> int:
    anchor = (anchors or TIER_ANCHORS)[difficulty]
    # 单向口径：减保守偏置后四舍五入（.5 向上），再钳到官方等级带
    level = int(math.floor(raw - bias + 0.5))
    return max(anchor.level_lo, min(anchor.level_hi, level))


# ---------------------------------------------------------------- 预测
def predict_level(notes_or_chart, difficulty: str | None = None) -> dict:
    """预测小难度等级。返回 dict，含特征与系数（随报告给出）。

    notes_or_chart: notes 列表，或 {"meta": {"difficulty": ...}, "notes": [...]}。
    difficulty 缺省时取 meta.difficulty。
    """
    if isinstance(notes_or_chart, dict):
        notes = notes_or_chart.get("notes") or []
        if difficulty is None:
            difficulty = (notes_or_chart.get("meta") or {}).get("difficulty")
    else:
        notes = notes_or_chart
    if difficulty is None:
        raise ValueError("未给出大难度档位 difficulty")
    difficulty = str(difficulty).upper()
    if difficulty not in TIER_ANCHORS:
        raise ValueError(f"未知大难度档位: {difficulty}")

    anchor = TIER_ANCHORS[difficulty]
    feats = extract_features(notes)
    raw = _raw_score(feats, difficulty)
    level = _level_from_raw(raw, difficulty, CONSERVATIVE_BIAS)

    return {
        "difficulty": difficulty,
        "predicted_level": level,
        "raw_score": round(raw, 3),
        "typical_range": TYPICAL_RANGE[difficulty],
        "features": {k: round(feats[k], 4) for k in FEATURE_KEYS},
        "n_judgement_points": feats["n_judgement_points"],
        "n_events": feats["n_events"],
        "coefficients": {
            "center": anchor.center,
            "refs": dict(zip(FEATURE_KEYS, anchor.refs)),
            "weights": dict(zip(FEATURE_KEYS, anchor.weights)),
            "transforms": {"equiv_speed_p90": "log2", "mean_nps": "sqrt"},
            "conservative_bias": CONSERVATIVE_BIAS,
            "note": "阶段6校准：25样本（阶段5谱面）两特征非负ridge拟合，"
                    "refs为各档中位数（SPECIAL为十二首SP谱中位数）；"
                    "其余特征模板决定/饱和/共线，权重0只报告；"
                    "单向口径官方≥预测",
        },
    }


# ---------------------------------------------------------------- 校准
# 拟合只用两特征（其余模板决定/饱和/共线，权重 0，见模块 docstring）。
_FIT_KEYS = ("equiv_speed_p90", "peak_nps_4s")
_SPECIAL_CENTER_DELTA = 1.1   # 官方 130 谱 SP−EX 中心差（本模型权重口径）
_TIERS = ("EASY", "NORMAL", "HARD", "EXPERT")


def _classify_counts(pairs: list[tuple[int, int]]) -> dict:
    counts = {"exact": 0, "official_eq_pred_plus_1": 0,
              "over_predicted": 0, "under_by_2plus": 0}
    for pred, official in pairs:
        diff = official - pred
        if diff == 0:
            counts["exact"] += 1
        elif diff == 1:
            counts["official_eq_pred_plus_1"] += 1
        elif diff < 0:
            counts["over_predicted"] += 1
        else:
            counts["under_by_2plus"] += 1
    return counts


def fit_calibration(samples: list[dict], ridge: float = 3.0,
                    center_smooth: float = 0.5,
                    sp_delta: float = _SPECIAL_CENTER_DELTA,
                    sp_refs: dict | None = None) -> dict:
    """从校准样本拟合锚点（阶段 6 方法，可复现模块常数）。

    samples: [{"difficulty", "official_level", "features": {...}}]，
    features 至少含 _FIT_KEYS。refs 取各档中位数；SPECIAL 的 refs
    优先用 sp_refs（模块常数取阶段 5 十二首 SP 谱中位数，校准集
    只有 1 个 SP 样本、定不了 refs），未给时取 SP 样本中位数、
    无 SP 样本时借 EXPERT；SPECIAL center = EXPERT center + sp_delta。
    4 个 center + 2 个共享权重 ridge 拟合（λ=3、权重非负约束——
    密度特征负权重是共线假象，逐个剔除最负者重拟合；center
    二阶差分平滑）；权重缩放与偏置网格选，目标
    精确+0.5·浮动+1−2·报高−2·低估≥2（带贴近 1/0.5 的弱先验）。
    返回 {"anchors", "bias", "scale", "counts"}，anchors 与
    TIER_ANCHORS 同构。留一法即逐折调用本函数（见测试）。
    """
    if not samples:
        raise ValueError("校准样本为空")
    refs = {}
    for tier in _TIERS:
        tier_samples = [s for s in samples if s["difficulty"] == tier]
        if not tier_samples:
            raise ValueError(f"校准样本缺 {tier} 档")
        refs[tier] = {k: float(np.median([s["features"][k]
                                           for s in tier_samples]))
                      for k in FEATURE_KEYS if k in tier_samples[0]["features"]}
    sp_samples = [s for s in samples if s["difficulty"] == "SPECIAL"]
    if sp_refs is not None:
        refs["SPECIAL"] = dict(sp_refs)
    elif sp_samples:
        refs["SPECIAL"] = {k: float(np.median([s["features"][k]
                                                for s in sp_samples]))
                           for k in FEATURE_KEYS
                           if k in sp_samples[0]["features"]}
    else:
        refs["SPECIAL"] = dict(refs["EXPERT"])

    def design(rows):
        X = []
        for s in rows:
            row = [1.0 if s["difficulty"] == t else 0.0 for t in _TIERS]
            if s["difficulty"] == "SPECIAL":
                row[3] = 1.0
            row += [_transform(k, s["features"][k])
                    - _transform(k, refs[s["difficulty"]][k])
                    for k in _FIT_KEYS]
            X.append(row)
        return np.array(X)

    X = design(samples)
    y = np.array([s["official_level"]
                  - (sp_delta if s["difficulty"] == "SPECIAL" else 0.0)
                  for s in samples], float)
    # 非负约束 active-set：权重为负就剔除最负的一个、固定为 0 重拟合
    active = list(range(len(_FIT_KEYS)))
    beta = np.zeros(4 + len(_FIT_KEYS))
    while True:
        cols = list(range(4)) + [4 + i for i in active]
        Xa = X[:, cols]
        A = Xa.T @ Xa
        b = Xa.T @ y
        for j in range(len(active)):
            A[4 + j, 4 + j] += ridge
        if center_smooth:
            for idx in ((0, 1, 2), (1, 2, 3)):
                v = np.zeros(len(cols))
                v[idx[0]], v[idx[1]], v[idx[2]] = 1.0, -2.0, 1.0
                A += center_smooth * np.outer(v, v)
        ba = np.linalg.solve(A, b)
        beta = np.zeros(4 + len(_FIT_KEYS))
        beta[:4] = ba[:4]
        for j, i in enumerate(active):
            beta[4 + i] = ba[4 + j]
        negative = [i for i in active if beta[4 + i] < 0]
        if not negative:
            break
        active.remove(min(negative, key=lambda i: beta[4 + i]))

    bands = {t: (TIER_ANCHORS[t].level_lo, TIER_ANCHORS[t].level_hi)
             for t in _TIERS + ("SPECIAL",)}

    def raw_scores(scale: float) -> np.ndarray:
        bb = beta.copy()
        bb[4:] *= scale
        return X @ bb + np.array(
            [sp_delta if s["difficulty"] == "SPECIAL" else 0.0
             for s in samples])

    best = None
    for scale in np.arange(0.6, 1.61, 0.1):
        raws = raw_scores(scale)
        for bias in np.arange(-0.5, 2.01, 0.05):
            pairs = []
            for s, raw in zip(samples, raws):
                lo, hi = bands[s["difficulty"]]
                pred = max(lo, min(hi, int(math.floor(raw - bias + 0.5))))
                pairs.append((pred, s["official_level"]))
            c = _classify_counts(pairs)
            score = (c["exact"] + 0.5 * c["official_eq_pred_plus_1"]
                     - 2 * c["over_predicted"] - 2 * c["under_by_2plus"]
                     - 0.01 * abs(bias - 0.5) - 0.05 * abs(scale - 1.0))
            if best is None or score > best[0]:
                best = (score, float(bias), float(scale), c)
    _, bias, scale, counts = best

    weights = {k: 0.0 for k in FEATURE_KEYS}
    for k, w in zip(_FIT_KEYS, beta[4:] * scale):
        weights[k] = float(w)
    anchors = {}
    for i, tier in enumerate(_TIERS + ("SPECIAL",)):
        center = float(beta[3] + sp_delta) \
            if tier == "SPECIAL" else float(beta[i])
        anchors[tier] = TierAnchor(
            center, bands[tier][0], bands[tier][1],
            tuple(refs[tier].get(k, 0.0) for k in FEATURE_KEYS),
            tuple(weights[k] for k in FEATURE_KEYS))
    return {"anchors": anchors, "bias": bias, "scale": scale,
            "counts": counts}


def calibrate_bias(samples: list[tuple[dict, int]]) -> dict:
    """只调保守偏置的轻量校准：samples = [(predict结果, 官方等级)]。

    找最小偏置增量使全部样本官方≥预测（不报高），并报分类计数。
    完整重校准（center/权重）用 fit_calibration。
    """
    if not samples:
        raise ValueError("校准样本为空")
    # 每个样本 raw_score 减去偏置后取整 ≤ 官方等级所需的最小总偏置
    needed = []
    for pred, official in samples:
        # floor(raw - bias + 0.5) <= official  <=>  bias >= raw - official - 0.5 + epsilon
        needed.append(pred["raw_score"] - official - 0.5 + 1e-9)
    bias = max(CONSERVATIVE_BIAS, max(needed))
    pairs = [(_level_from_raw(pred["raw_score"], pred["difficulty"], bias),
              official) for pred, official in samples]
    return {"bias": round(bias, 3), "n": len(samples),
            **_classify_counts(pairs)}
