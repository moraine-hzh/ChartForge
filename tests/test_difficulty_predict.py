"""difficulty_predict 合成测试：可直接运行，也兼容 pytest。

合成谱面只验证特征计算与映射自洽；真实精度靠文末校准集回归
（25 样本特征表 + fit_calibration 留一法，官方等级为同曲官方谱等级）。
"""
from chartforge.difficulty_predict import (CONSERVATIVE_BIAS, FEATURE_KEYS,
                                          TIER_ANCHORS, TYPICAL_RANGE,
                                          _level_from_raw, _raw_score,
                                          calibrate_bias, extract_features,
                                          fit_calibration, predict_level)


def make_chart(interval_ms, n_events, lanes, double_every=0,
               flick_every=0, slide_every=0):
    """等间隔合成谱：lanes 循环取轨，double/flick/slide 按事件序号周期出现。"""
    notes = []
    for i in range(n_events):
        t = i * interval_ms
        lane = lanes[i % len(lanes)]
        if slide_every and i % slide_every == slide_every - 1:
            notes.append({"time_ms": t, "lane": lane, "type": "slide",
                          "direction": "left" if lane <= 2 else "right"})
        elif flick_every and i % flick_every == flick_every - 1:
            notes.append({"time_ms": t, "lane": lane, "type": "flick"})
        else:
            notes.append({"time_ms": t, "lane": lane, "type": "tap"})
        if double_every and i % double_every == double_every - 1:
            other = 6 - lane if lane != 3 else 1
            notes.append({"time_ms": t, "lane": other, "type": "tap"})
    return notes


# 五档典型合成谱：间隔/轨位/特殊键占比按各档参照特征构造
TYPICAL = {
    # 500ms 间隔=2 事件/秒，中间轨小位移，无特殊键
    "EASY": make_chart(500, 200, [2, 3, 4, 3]),
    # 333ms≈3/秒，少量双押
    "NORMAL": make_chart(333, 300, [2, 3, 4, 3, 2, 4], double_every=20),
    # 160ms=6.25/秒（校准集 HARD speed 中位数 6.32），双押约一成、粉键约 5%
    "HARD": make_chart(160, 500, [1, 3, 5, 2, 4, 3], double_every=10,
                       flick_every=20),
    # 125ms=8/秒，双押成规模、粉键一成
    "EXPERT": make_chart(125, 800, [1, 3, 5, 3, 2, 4, 3, 5], double_every=5,
                         flick_every=10),
    # 118ms≈8.5/秒，EXPERT 基础上加方向滑键
    "SPECIAL": make_chart(118, 850, [1, 3, 5, 3, 2, 4, 3, 5], double_every=5,
                          flick_every=16, slide_every=25),
}


def test_typical_charts_land_in_typical_range():
    for diff, notes in TYPICAL.items():
        r = predict_level(notes, diff)
        lo, hi = TYPICAL_RANGE[diff]
        print(f"{diff:8s} 预测={r['predicted_level']} (典型 {lo}-{hi}) "
              f"特征={r['features']}")
        assert lo <= r["predicted_level"] <= hi, (diff, r)


def test_feature_calculation_exact():
    # 4 个事件：双押 + 粉键，间隔 250ms
    notes = [
        {"time_ms": 0, "lane": 1, "type": "tap"},
        {"time_ms": 0, "lane": 5, "type": "tap"},      # 双押
        {"time_ms": 250, "lane": 3, "type": "flick"},  # 粉键
        {"time_ms": 500, "lane": 3, "type": "tap"},
        {"time_ms": 750, "lane": 5, "type": "tap"},
    ]
    f = extract_features(notes)
    assert f["n_judgement_points"] == 5 and f["n_events"] == 4
    assert abs(f["equiv_speed_p95"] - 4.0) < 1e-9      # 250ms 间隔=4/秒
    assert f["peak_nps_2s"] == 2.5                      # 2 秒窗 5 点
    assert f["peak_nps_4s"] == 1.25                     # 4 秒窗 5 点
    assert abs(f["mean_nps"] - 5 / 0.75) < 1e-9         # 5 点 / 0.75 秒
    assert abs(f["special_ratio"] - 3 / 5) < 1e-9       # 双押 2 键+粉键 1
    # 事件平均轨位 3,3,3,5 -> 位移 0,0,2 均值 2/3
    assert abs(f["mean_displacement"] - 2 / 3) < 1e-9


def test_long_notes_expand_judgement_points():
    notes = [
        {"time_ms": 0, "lane": 2, "type": "long", "end_ms": 1000,
         "end_lane": 4, "end_flick": True,
         "connections": [{"time_ms": 0, "lane": 2},
                         {"time_ms": 500, "lane": 3},
                         {"time_ms": 750, "lane": 3, "hidden": True},
                         {"time_ms": 1000, "lane": 4}]},
        {"time_ms": 1500, "lane": 3, "type": "tap"},
    ]
    f = extract_features(notes)
    # 头+中间节点+尾（hidden 不计）+ tap = 4 判定点
    assert f["n_judgement_points"] == 4
    assert abs(f["special_ratio"] - 1 / 4) < 1e-9       # 尾粉键计 1
    # 无 connections 的长按按头尾两点
    f2 = extract_features([{"time_ms": 0, "lane": 2, "type": "long",
                            "end_ms": 500, "end_lane": 2}])
    assert f2["n_judgement_points"] == 2


def test_denser_chart_predicts_higher():
    sparse = make_chart(250, 400, [1, 3, 5, 3], double_every=10)
    dense = make_chart(100, 1000, [0, 3, 6, 2, 4], double_every=4,
                       flick_every=8)
    assert (predict_level(dense, "EXPERT")["predicted_level"] >
            predict_level(sparse, "EXPERT")["predicted_level"])


def test_clamp_to_tier_band_and_cap_30():
    # 极端密集 SPECIAL 不超过 30 级上限（不碰魔王谱）
    monster = make_chart(50, 2000, [0, 6, 0, 6], double_every=2,
                         flick_every=4, slide_every=8)
    r = predict_level(monster, "SPECIAL")
    assert r["predicted_level"] == TIER_ANCHORS["SPECIAL"].level_hi == 30
    # 极端稀疏 EASY 不低于等级带下限
    emptyish = make_chart(2000, 50, [3])
    assert predict_level(emptyish, "EASY")["predicted_level"] == 5


def test_chart_dict_input_and_errors():
    chart = {"meta": {"difficulty": "HARD"}, "notes": TYPICAL["HARD"]}
    assert predict_level(chart)["difficulty"] == "HARD"
    for bad in ([], {"meta": {}, "notes": []}):
        try:
            predict_level(bad, "EXPERT")
            raise AssertionError("空谱面应抛错")
        except ValueError:
            pass
    try:
        predict_level(TYPICAL["HARD"], "MASTER")
        raise AssertionError("未知档位应抛错")
    except ValueError:
        pass


def test_report_carries_features_and_coefficients():
    r = predict_level(TYPICAL["EXPERT"], "EXPERT")
    assert set(r["features"]) == set(FEATURE_KEYS)
    assert r["coefficients"]["weights"]["peak_nps_2s"] == 0.0  # 饱和不用
    assert r["coefficients"]["conservative_bias"] > 0
    assert "官方≥预测" in r["coefficients"]["note"]


def test_calibrate_bias_single_direction():
    # 合成校准：官方 = 预测或预测+1 时偏置不增大；出现报高时偏置抬高消掉
    preds = [predict_level(TYPICAL[d], d) for d in
             ("EASY", "NORMAL", "HARD", "EXPERT", "SPECIAL")]
    ok = [(p, p["predicted_level"] + (i % 2)) for i, p in enumerate(preds)]
    res = calibrate_bias(ok)
    assert res["over_predicted"] == 0 and res["exact"] >= 2
    # 人为报高一档：官方比预测低 1，校准后不许再报高
    bad = [(p, p["predicted_level"] - 1) for p in preds]
    res2 = calibrate_bias(bad)
    assert res2["bias"] > res["bias"] and res2["over_predicted"] == 0


def test_simultaneous_tolerance_and_hidden_connections():
    # 双押两键差 1ms（毫秒取整）仍算双押，等效速度不爆到 1000
    notes = [{"time_ms": i * 250.0, "lane": 3, "type": "tap"}
             for i in range(40)]
    notes += [{"time_ms": i * 250.0 + 1.0, "lane": 1, "type": "tap"}
              for i in range(40)]
    f = extract_features(notes)
    assert f["equiv_speed_p95"] < 10, f
    assert f["special_ratio"] > 0.9, f
    # connections 全 hidden：只算头尾 2 个判定点（与 evaluate 同口径）
    hidden = [{"time_ms": 0, "lane": 3, "type": "long", "end_ms": 1000,
               "connections": [{"time_ms": 0, "lane": 3, "hidden": True},
                               {"time_ms": 500, "lane": 3, "hidden": True},
                               {"time_ms": 1000, "lane": 3, "hidden": True}]}]
    assert extract_features(hidden)["n_judgement_points"] == 2
    # long 缺 end_ms 且无 connections：明确报错而非 KeyError
    try:
        extract_features([{"time_ms": 0, "lane": 3, "type": "long"}])
        raise AssertionError("应报错")
    except ValueError:
        pass



def test_calibrate_bias_only_touches_bias():
    """校准只调偏置：权重/参照/中心固定不动，结果不含新权重。"""
    before = {d: (a.center, a.refs, a.weights)
              for d, a in TIER_ANCHORS.items()}
    preds = [predict_level(TYPICAL[d], d) for d in TYPICAL]
    res = calibrate_bias([(p, p["predicted_level"] - 1) for p in preds])
    after = {d: (a.center, a.refs, a.weights)
             for d, a in TIER_ANCHORS.items()}
    assert before == after
    assert set(res) == {"bias", "n", "exact", "official_eq_pred_plus_1",
                        "over_predicted", "under_by_2plus"}
    assert res["over_predicted"] == 0

# ---------------------------------------------------------- 阶段6校准集回归
# 25 可比样本：校准 21 档（egaku-given88 给定版、outsider/requiem/
# kizuna/masquerade 盲测版）+ embrace-given76 四档。特征由
# out/stage5/charts/<stem>/<DIFF>.json 经 extract_features 提取，
# 官方等级为同曲官方谱等级。列：档位, 官方, speed95, speed90,
# peak4, mean, special, disp。拟合只用 speed90+peak4 两特征，
# 其余列留作对照（模板决定/共线，权重 0）。模型常数应由
# fit_calibration(本表, sp_refs=模块 SPECIAL refs) 复现，不逐首查表。
CALIBRATION_25 = [
    ('EASY', 6, 1.4667, 1.4667, 1.5000, 0.7423, 0.2909, 1.7214),  # egaku-given88
    ('NORMAL', 12, 2.9333, 2.9333, 2.5000, 1.4757, 0.3963, 2.2901),  # egaku-given88
    ('HARD', 18, 2.9333, 2.9333, 4.5000, 2.9514, 0.4417, 2.4266),  # egaku-given88
    ('EXPERT', 24, 5.8667, 5.8667, 6.5000, 4.2868, 0.5681, 2.1755),  # egaku-given88
    ('EASY', 7, 2.4675, 2.4675, 1.7500, 0.9334, 0.3115, 1.8390),  # outsider
    ('NORMAL', 15, 4.9349, 4.9349, 3.7500, 1.9242, 0.3658, 2.2098),  # outsider
    ('HARD', 22, 4.9349, 4.9349, 6.5000, 3.5692, 0.4384, 2.4611),  # outsider
    ('EXPERT', 27, 9.8699, 9.8699, 9.5000, 4.7957, 0.5807, 2.1842),  # outsider
    ('EASY', 9, 2.5663, 2.5663, 2.2500, 1.0412, 0.3071, 1.7931),  # requiem
    ('NORMAL', 14, 5.1327, 5.1327, 3.5000, 2.0660, 0.3800, 2.2016),  # requiem
    ('HARD', 23, 5.1327, 5.1327, 6.7500, 4.1544, 0.4450, 2.3976),  # requiem
    ('EXPERT', 27, 10.2654, 10.2654, 10.2500, 5.9601, 0.5727, 2.2761),  # requiem
    ('EASY', 9, 3.1500, 3.1500, 2.0000, 1.1475, 0.2923, 1.5657),  # kizuna
    ('NORMAL', 14, 3.1500, 3.1500, 3.7500, 2.1731, 0.3828, 2.1838),  # kizuna
    ('HARD', 20, 6.3000, 6.3000, 7.0000, 4.6524, 0.4352, 2.3489),  # kizuna
    ('EXPERT', 24, 12.5999, 6.3000, 10.0000, 7.1672, 0.5308, 2.1765),  # kizuna
    ('SPECIAL', 26, 12.5999, 12.5999, 11.2500, 7.5509, 0.5628, 2.0429),  # kizuna
    ('EASY', 8, 3.1657, 3.1657, 2.2500, 1.1431, 0.2812, 1.7397),  # masquerade
    ('NORMAL', 14, 6.3315, 3.1657, 3.7500, 2.1404, 0.3792, 2.0346),  # masquerade
    ('HARD', 22, 6.3315, 6.3315, 7.2500, 4.7636, 0.4439, 2.2574),  # masquerade
    ('EXPERT', 27, 12.6630, 9.4972, 10.2500, 7.1475, 0.5117, 2.2558),  # masquerade
    ('EASY', 6, 1.2667, 1.2667, 1.0000, 0.5723, 0.1600, 1.8175),  # embrace-given76
    ('NORMAL', 11, 2.5333, 2.5333, 2.0000, 1.2171, 0.3762, 2.4380),  # embrace-given76
    ('HARD', 16, 2.5333, 2.5333, 3.7500, 2.1790, 0.4371, 2.3831),  # embrace-given76
    ('EXPERT', 22, 5.0667, 5.0667, 5.5000, 3.0019, 0.5977, 2.0799),  # embrace-given76
]


def _calibration_samples(rows=CALIBRATION_25):
    return [{"difficulty": d, "official_level": off,
             "features": {"equiv_speed_p95": spd95,
                          "equiv_speed_p90": spd90, "peak_nps_4s": pk4,
                          "mean_nps": mean, "special_ratio": spec,
                          "mean_displacement": disp}}
            for d, off, spd95, spd90, pk4, mean, spec, disp in rows]


def _counts(pairs):
    c = {"exact": 0, "plus1": 0, "over": 0, "under2": 0}
    for pred, off in pairs:
        diff = off - pred
        c["exact" if diff == 0 else "plus1" if diff == 1
          else "over" if diff < 0 else "under2"] += 1
    return c


def test_calibration_25_in_sample_counts():
    samples = _calibration_samples()
    pairs = [(_level_from_raw(_raw_score(s["features"], s["difficulty"]),
                               s["difficulty"], CONSERVATIVE_BIAS),
              s["official_level"]) for s in samples]
    # 样本内：25 样本精确12/浮动+1共6/报高4/低估≥2共3；
    # 校准 21 档子集（去掉 embrace 四档）精确11/浮动+1共4/报高3/低估3。
    # 旧常数（阶段4校准）套阶段5谱面为 8/3/12/2，系统性报高。
    assert _counts(pairs) == {"exact": 12, "plus1": 6, "over": 4,
                              "under2": 3}, _counts(pairs)
    assert _counts(pairs[:21]) == {"exact": 11, "plus1": 4, "over": 3,
                                   "under2": 3}, _counts(pairs[:21])


def test_fit_calibration_reproduces_module_constants():
    # SPECIAL refs 来自十二首 SP 谱中位数（校准集只有 1 个 SP 样本），
    # 复现时显式传入模块常数里的 refs；其余常数全部由本表拟合复现。
    sp_refs = dict(zip(FEATURE_KEYS, TIER_ANCHORS["SPECIAL"].refs))
    fit = fit_calibration(_calibration_samples(), sp_refs=sp_refs)
    assert abs(fit["bias"] - CONSERVATIVE_BIAS) < 0.03, fit["bias"]
    for tier, anchor in TIER_ANCHORS.items():
        fitted = fit["anchors"][tier]
        assert abs(fitted.center - anchor.center) < 0.03, (tier, fitted)
        for fw, w in zip(fitted.weights, anchor.weights):
            assert abs(fw - w) < 0.03, (tier, fitted.weights)
    # 两特征之外权重恒 0（模板决定/饱和/共线，只报告不参与映射）
    weights = dict(zip(FEATURE_KEYS, TIER_ANCHORS["EXPERT"].weights))
    assert weights["equiv_speed_p90"] > 0 and weights["peak_nps_4s"] > 0
    assert all(weights[k] == 0.0 for k in FEATURE_KEYS
               if k not in ("equiv_speed_p90", "peak_nps_4s"))
    assert fit["counts"]["exact"] >= 12 and fit["counts"]["over_predicted"] <= 4


def test_calibration_leave_one_out():
    """留一法：每折重算 refs/center/权重/缩放/偏置，只预测留出样本。

    实测精确11/浮动+1共6/报高5/低估≥2共3（阶段4方法同口径
    7/6/7/5）；仍差于样本内，残差主要来自生成谱特征不含官方谱
    密度信息，不许靠逐首拟合把样本内数字做漂亮。留一歌法
    （整首留出）实测 8/6/7/4，见模块 docstring。阈值留一档
    余量防浮点抖动。
    """
    samples = _calibration_samples()
    # SPECIAL refs 是固定常数（十二首 SP 谱中位数），各折同样传入
    sp_refs = dict(zip(FEATURE_KEYS, TIER_ANCHORS["SPECIAL"].refs))
    pairs = []
    for i, held in enumerate(samples):
        fit = fit_calibration(samples[:i] + samples[i + 1:],
                              sp_refs=sp_refs)
        raw = _raw_score(held["features"], held["difficulty"],
                         anchors=fit["anchors"])
        pred = _level_from_raw(raw, held["difficulty"], fit["bias"],
                               anchors=fit["anchors"])
        pairs.append((pred, held["official_level"]))
    c = _counts(pairs)
    print(f"留一法 25 样本: {c}")
    assert c["exact"] >= 10 and c["over"] <= 6 and c["under2"] <= 4, c
    assert c["exact"] + c["plus1"] >= 16, c


if __name__ == "__main__":
    for fn in [test_typical_charts_land_in_typical_range,
               test_feature_calculation_exact,
               test_long_notes_expand_judgement_points,
               test_denser_chart_predicts_higher,
               test_clamp_to_tier_band_and_cap_30,
               test_chart_dict_input_and_errors,
               test_report_carries_features_and_coefficients,
               test_calibrate_bias_single_direction,
               test_simultaneous_tolerance_and_hidden_connections,
               test_calibrate_bias_only_touches_bias,
               test_calibration_25_in_sample_counts,
               test_fit_calibration_reproduces_module_constants,
               test_calibration_leave_one_out]:
        fn()
        print(f"PASS {fn.__name__}")
    print("全部通过")
