#!/usr/bin/env python3
"""密度目标模型 + 峰值尺单一来源（阶段 6 遗留修复 G）。

背景（阶段 4 报告 §2/§8/§9、阶段 5 报告 §7.1 第 8 项）：
- 目标 NPS 旧模型只吃 (难度锚点区间, BPM, 时长)：锚点中点 ×
  (bpm/160)^0.8 封顶 1.05 × 长歌因子。官方同档跨曲 NPS 差一倍，
  模型解释不了单曲差异，校准 21 档密度比合格阶段 4 为 7/21、
  阶段 5 为 9/21（主口径 0.9–1.1，合格线不放宽）。
- 峰值两把尺：生成侧 cap = min(分难度绝对上限, 目标均值×分难度
  倍率)（阶段 5 反哺轮 O，EX 11.5/SP 13），评估侧 evaluate_chart
  仍用阶段 3 旧尺 min(10, 实际均值×1.8) 全档一刀切。阶段 5 的
  60 张谱在旧评估尺下 46/60「超上限」、生成尺下 0/60，EX/SP
  峰值顶格 10.0 的「饱和」主要是旧尺的绝对上限，不是生成侧。

本模块做两件事，且是这两件事的**单一来源**：

1. 峰值尺：PEAK_ABS_CAP / PEAK_MEAN_MULT / PEAK_WINDOW_S 与
   peak_cap_nps(difficulty, mean_nps)。生成侧（note_select /
   generator_skeleton，目前各有一份同表副本）与评估侧
   （scripts/evaluate_chart.py）都应从这里取，改一处全项目生效。
   均值基数须显式标注：生成侧用目标均值（budget basis，生成前
   实际均值未知），评估侧主判定用谱面 meta 里存的 budget cap
   （同一把尺、同一基数，查的是生成合规）；实际均值基数的 cap
   只作形状诊断双报（peak/mean 比），因为实际均值低于目标
   （供给封顶）时它会把密度不足重复惩罚一次。旧尺
   min(10, 均值×1.8) 保留为 peak_cap_legacy 供追溯旧数字，
   不推荐引用。

2. 歌曲级密度因子：song_features() 从分析结果（候选 onset /
   段落 / diagnostics，生成前可得，不喂官方值）算歌曲级特征
   （段落对比、副歌占比、onset 强度分布、细分占用、持续音/
   有音高占比、质心、活跃段占比等）；density_scale_for() 把
   特征映射成乘在旧目标上的因子（即 ChartConfig.density_scale
   的逐档取值），五档同因子（难度收缩经留一首 CV 否决，见 COEF 注释）。系数由校准五首 21 档拟合、留一首交叉验证选型，
   验收集五首只看因子分布与生成单调性/峰值/违规，不参与
   拟合（防五首过拟合，细节见模块末尾 COEF 注释与阶段 6
   修复 G 回报）。因子钳制在 [0.80, 1.35]，特征缺失/退化时
   返回 1.0（退回旧模型，不编造）。

接线（协调者/E 路，本模块不改 note_select/generator_skeleton）：
chart.generate_chart 里 density_budget 与 _select_params 已吃
cfg.density_scale；只需在生成每档前用 analysis 算
scale = density_scale_for(diff, analysis.bpm, analysis.duration_s,
song_features(analysis.candidates, analysis.sections, bpm=...,
duration_s=..., diagnostics=analysis.diagnostics, offset_s=...))
并以 replace(cfg, density_scale=cfg.density_scale*scale) 传入，
同时把 scale 与 features 写进 chart.meta["density_model"] 供
评估侧双报。note_select/generator_skeleton 的 PEAK_* 副本表
改为 from .density_model import ... 后删除本地定义。

峰值尺与因子部分纯标准库；song_features 惰性 import numpy
（评估脚本不算特征时不必加载 numpy，与 predict_level 同约定）。
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

DIFFICULTIES = ("EASY", "NORMAL", "HARD", "EXPERT", "SPECIAL")

# ---------------------------------------------------------------- 峰值尺
# 分难度 2 秒窗峰值（阶段 5 反哺轮 O 依据：官方 130 张峰值 NPS
# 中位 3/4/7/10.5/12.5、峰值/均值 2.56/2.04/1.64/1.69/1.75；
# 倍率 2.4/2.0/1.8/1.8/1.9，绝对上限 EX 11.5/SP 13、其余 10
# 只作魔王区护栏）。与 note_select/generator_skeleton 现有副本
# 同值；那两处改 import 本模块后，本表为唯一来源。
PEAK_ABS_CAP = {"EASY": 10.0, "NORMAL": 10.0, "HARD": 10.0,
                "EXPERT": 11.5, "SPECIAL": 13.0}
PEAK_MEAN_MULT = {"EASY": 2.4, "NORMAL": 2.0, "HARD": 1.8,
                  "EXPERT": 1.8, "SPECIAL": 1.9}
PEAK_WINDOW_S = 2.0


def peak_cap_nps(difficulty: str, mean_nps: float) -> float:
    """统一峰值尺：2 秒窗峰值 NPS 上限 = min(绝对上限, 均值×倍率)。

    mean_nps 的基数由调用方决定并须标注：生成侧传目标均值
    （budget basis），评估侧形状诊断传实际严格均值
    （actual-mean basis）。未知难度抛 ValueError，不静默套默认值
    （旧代码 .get(diff, 10.0/1.8) 会把拼写错误藏成 EX 档尺子）。
    """
    diff = str(difficulty or "").upper()
    if diff not in PEAK_ABS_CAP:
        raise ValueError(f"未知难度 {difficulty!r}，可选 {DIFFICULTIES}")
    if mean_nps is None or not math.isfinite(mean_nps) or mean_nps < 0:
        raise ValueError(f"mean_nps 须为有限非负数，收到 {mean_nps!r}")
    return float(min(PEAK_ABS_CAP[diff], mean_nps * PEAK_MEAN_MULT[diff]))


def peak_cap_legacy(mean_nps: float) -> float:
    """阶段 3 旧评估尺 min(10, 均值×1.8)，仅供追溯旧数字，不推荐引用。"""
    return float(min(10.0, mean_nps * 1.8))


# NPS 锚点区间（160 BPM 基准，严格口径）：与 note_select.DIFFICULTIES
# 的 nps_lo/nps_hi 同值（阶段 4 重锚 + 阶段 5 EASY 提到 0.8–1.5）。
# evaluate_chart.NPS_TARGET 曾停在阶段 4 的 EASY (0.7, 1.4)，已漂移；
# 评估侧改从这里取。生成侧参数表仍在 note_select（E 路），改锚点
# 须同步本表——tests/test_density_model.py 有一致性断言守着。
NPS_ANCHOR_INTERVAL = {
    "EASY": (0.8, 1.5), "NORMAL": (1.8, 2.8), "HARD": (3.4, 5.4),
    "EXPERT": (5.9, 8.1), "SPECIAL": (6.8, 9.2),
}


# ---------------------------------------------------------------- 歌曲特征
def _get(obj, name, default=None):
    """候选/段落既可能是 dataclass 也可能是 dict，统一取值。"""
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


@dataclass
class SongFeatures:
    """生成前可得的歌曲级特征（全部由分析结果算，不含官方信息）。"""

    bpm: float
    duration_s: float
    n_candidates: int = 0
    cand_per_beat: float = 0.0        # 候选 onset / 拍（质地密度）
    cand_per_sec: float = 0.0
    strong_per_beat: float = 0.0      # strength>=0.7 的候选 / 拍
    strength_mean: float = 0.0
    strength_p75: float = 0.0
    strength_p90: float = 0.0
    strength_cv: float = 0.0          # 强度变异系数（强弱对比）
    frac_on_beat: float = 0.0         # 正拍位候选占比
    frac_offbeat_8th: float = 0.0     # 反拍 8 分位占比
    frac_16th: float = 0.0            # 16 分位（.25/.75）占比
    sustain_share: float = 0.0        # sustain_beats>0 占比
    sustain_beats_mean: float = 0.0
    pitched_share: float = 0.0        # 有音高候选占比
    pitch_jump_per_beat: float = 0.0  # 相邻有音高候选 |Δ|>=4 半音 / 拍
    centroid_mean: float = 0.5        # 谱质心均值（音色硬度）
    chorus_share: float = 0.0         # 能量级>=4 段落时长占比
    low_share: float = 0.0            # 能量级<=2 段落时长占比
    section_contrast: float = 0.0     # 段落倍率时长加权 CV
    active_share: float = 1.0         # 5s 箱密度>=0.75×均值的时长占比
    voiced_ratio: float | None = None     # diagnostics.pitch_voiced_ratio
    low_peaks_per_beat: float | None = None   # 低频通量峰 / 拍
    hcdf_per_beat: float | None = None        # 和声变化峰 / 拍
    extra: dict = field(default_factory=dict)

    def as_dict(self) -> dict:
        d = {k: v for k, v in vars(self).items() if k != "extra"}
        d.update(self.extra)
        return d


def song_features(candidates, sections, *, bpm: float, duration_s: float,
                  diagnostics: dict | None = None,
                  offset_s: float = 0.0) -> SongFeatures:
    """从候选 onset + 段落算歌曲级特征。

    candidates: 含 beat/strength/pitch/sustain_beats/centroid 的
    对象或 dict 列表（chart.AnalysisResult.candidates 即可）。
    sections: 含 start_s/end_s/energy_level/density_multiplier 的
    对象或 dict 列表（analysis.sections / diagnostics["sections"]）。
    diagnostics 可选，给 pitch_voiced_ratio/n_low_peaks/n_hcdf_peaks。
    退化输入（无候选、bpm/duration 非正）返回零特征，density_scale_for
    对其返回 1.0，不抛错打断生成。
    """
    import numpy as np  # 惰性：见模块 docstring
    f = SongFeatures(bpm=float(bpm or 0.0), duration_s=float(duration_s or 0.0))
    cands = list(candidates or [])
    f.n_candidates = len(cands)
    if not cands or f.bpm <= 0 or f.duration_s <= 0:
        return f
    beats_total = f.duration_s * f.bpm / 60.0
    beat = np.array([float(_get(c, "beat", 0.0)) for c in cands])
    strength = np.array([float(_get(c, "strength", 0.5)) for c in cands])
    sustain = np.array([float(_get(c, "sustain_beats", 0.0)) for c in cands])
    centroid = np.array([float(_get(c, "centroid", 0.5)) for c in cands])
    pitches = [_get(c, "pitch") for c in cands]

    f.cand_per_beat = len(cands) / beats_total
    f.cand_per_sec = len(cands) / f.duration_s
    f.strong_per_beat = float((strength >= 0.7).sum()) / beats_total
    f.strength_mean = float(strength.mean())
    f.strength_p75 = float(np.percentile(strength, 75))
    f.strength_p90 = float(np.percentile(strength, 90))
    f.strength_cv = float(strength.std() / strength.mean()) \
        if strength.mean() > 1e-9 else 0.0
    phase = np.mod(beat, 1.0)
    f.frac_on_beat = float((np.minimum(phase, 1.0 - phase) < 0.06).mean())
    f.frac_offbeat_8th = float((np.abs(phase - 0.5) < 0.06).mean())
    f.frac_16th = float(((np.abs(phase - 0.25) < 0.06)
                         | (np.abs(phase - 0.75) < 0.06)).mean())
    f.sustain_share = float((sustain > 0).mean())
    f.sustain_beats_mean = float(sustain.mean())
    pitched = [p for p in pitches if p is not None]
    f.pitched_share = len(pitched) / len(cands)
    if len(pitched) >= 2:
        jumps = sum(1 for a, b in zip(pitched, pitched[1:])
                    if abs(float(b) - float(a)) >= 4.0)
        f.pitch_jump_per_beat = jumps / beats_total
    f.centroid_mean = float(centroid.mean())

    # 活跃段占比：5 秒箱候选密度 >= 0.75×全曲均值的箱时长占比。
    # 完整版前奏/尾奏/间奏稀疏段越多越低；官方 cut 版没有这部分，
    # 是密度比系统性偏低的口径因素之一（阶段 4 活跃段诊断口径）。
    times_s = offset_s + beat * 60.0 / f.bpm
    n_bins = max(1, int(math.ceil(f.duration_s / 5.0)))
    counts, _ = np.histogram(times_s, bins=n_bins,
                             range=(0.0, n_bins * 5.0))
    dens = counts / 5.0
    if dens.mean() > 1e-9:
        f.active_share = float((dens >= 0.75 * dens.mean()).mean())

    secs = list(sections or [])
    if secs:
        durs = np.array([max(0.0, float(_get(s, "end_s", 0.0))
                              - float(_get(s, "start_s", 0.0))) for s in secs])
        levels = np.array([float(_get(s, "energy_level", 3)) for s in secs])
        mults = np.array([float(_get(s, "density_multiplier", 1.0))
                          for s in secs])
        total = durs.sum()
        if total > 0:
            w = durs / total
            f.chorus_share = float(w[levels >= 4].sum())
            f.low_share = float(w[levels <= 2].sum())
            mean_m = float((w * mults).sum())
            if mean_m > 1e-9:
                var_m = float((w * (mults - mean_m) ** 2).sum())
                f.section_contrast = math.sqrt(var_m) / mean_m

    diag = diagnostics or {}
    if diag.get("pitch_voiced_ratio") is not None:
        f.voiced_ratio = float(diag["pitch_voiced_ratio"])
    if diag.get("n_low_peaks") is not None:
        f.low_peaks_per_beat = float(diag["n_low_peaks"]) / beats_total
    if diag.get("n_hcdf_peaks") is not None:
        f.hcdf_per_beat = float(diag["n_hcdf_peaks"]) / beats_total
    return f


# ---------------------------------------------------------------- 密度因子
# 系数拟合记录（阶段 6 修复 G，2026-12-27）：
# 目标不是 log(官方/旧目标)，而是 log(官方/当前生成)——分解
# log(生成/官方) = log(生成/目标) − log(官方/目标) 后发现
# realization 项 log(生成/目标) 本身歌曲相关（校准五首均值
# −0.14..+0.08，供给封顶的 OUTSIDER 全档为负、供给充足的
# エガク全档为正），只修目标模型会漏掉这一半。因子乘在目标上
# 同时补偿两项（生成弹性 <1 的部分靠钳制上限与 A/B 实测兜底）。
# 特征选型：18 个候选特征先看与歌曲级 log(官方/生成) 的相关与
# 机制，再以留一首 CV（LOSO）比子集。入选两项：
# - active_share（5s 箱候选密度 >=0.75×均值的时长占比，corr
#   −0.93）：完整版稀疏段（前奏/间奏/尾奏）越多，官方 cut 版
#   相对完整版生成越密——口径机制直接对应阶段 4 活跃段诊断。
# - strength_cv（onset 强度变异系数，corr −0.89）：强弱对比
#   大的歌（重音骨架清晰）官方谱相对生成偏疏，对比小的歌
#   （质地均匀密集）官方谱偏密。
# 副歌占比 chorus_share（corr +0.56）、段落对比
# section_contrast（−0.82）、质心 centroid_mean（+0.72）单看
# 都有信号，但与入选两项共线，加入后 LOSO 不升反降（过拟合
# 五首），故不入选，只保留在 SongFeatures 供后续大样本重估。
# 拟合：校准五首 21 档逐行 ridge（λ=0.5，截距不惩罚），特征按
# 校准+验证十首（canonical stem）的中位/IQR 标准化；验收集
# 不参与拟合，只看因子分布（0.91–1.33）与生成自洽性。
# LOSO：逐行 RMSE 0.16（截距-only 0.245），预测密度合格
# 12/21（阶段 5 基线 9/21，弹性按 1 估）。
# A/B 重生成实测（2026-12-27，阶段 6 并行代码上同进程对比，
# 数据 out/stage6-g-density/ab_{cal,val}.json）：校准 21 档
# 主口径合格 8/21 -> 12/21（活跃段诊断口径 7/21 -> 4/21，
# 因子本就是为补偿稀疏段而抬目标，活跃段口径会重复计入，
# 双报看主口径）；验收集 Embrace 补充参照 1/4 -> 2/4，
# 其余四首无官方对照只看自洽。弹性分化明显：EASY/NORMAL
# 约 0.6–1.4，HARD/EX/SP 对供给封顶歌（OUTSIDER/Requiem/
# エガク）约 0——目标抬高只涨峰值不涨均值（OUTSIDER EX
# scale 1.35 密度比纹丝不动、峰值 9.5->10.5）。这部分不是
# 目标模型能修的，须生成侧扩供给（合成补点上限/候选池，
# E 路）；因子钳制上限 1.35 已避免更极端。副作用如实记：
# val-slow（BPM 疑翻倍 200）scale 1.325 使 SP 物量低于 EX
# （781<804，五档单调被打破），接线时若 SP<EX 应回退 SP
# 因子或先修 BPM；kizuna EX 本就偏密（1.15）被因子推到
# 1.26，歌曲级因子解不了档内反转。
# 系数跨折稳定：active_share −0.08..−0.14、strength_cv
# −0.06..−0.11，符号不翻。改系数须重跑拟合并更新本注释，
# 不许手调到单首合格。
FEATURE_CENTER = {"active_share": 0.8567708333333333,
                  "strength_cv": 0.2906044245689269}
FEATURE_SCALE = {"active_share": 0.1057832883490778,
                 "strength_cv": 0.07214955420550395}
COEF = {"active_share": -0.12244422, "strength_cv": -0.09469813}
INTERCEPT = 0.09307697641136746
# 难度收缩：原设想低档打折（等级带离散+弹性低），但校准数据
# 不支持——无收缩 LOSO 预测合格 12/21、原收缩
# (0.55/0.75/0.9/1/1) 降到 10/21，难度哑变量/秩交互亦不升
# LOSO。故五档同因子，机制保留供大样本重估时再启用。
DIFF_SHRINK = {"EASY": 1.0, "NORMAL": 1.0, "HARD": 1.0,
               "EXPERT": 1.0, "SPECIAL": 1.0}
SCALE_LO, SCALE_HI = 0.80, 1.35


def density_scale_for(difficulty: str, features: SongFeatures) -> float:
    """歌曲级密度因子：乘在旧目标 NPS 上的倍率（逐档）。

    特征退化（无候选）或系数未拟合（COEF 空）时返回 1.0，
    即退回旧模型。结果钳制 [SCALE_LO, SCALE_HI]。
    """
    diff = str(difficulty or "").upper()
    if diff not in DIFF_SHRINK:
        raise ValueError(f"未知难度 {difficulty!r}，可选 {DIFFICULTIES}")
    if (not COEF or features is None or features.n_candidates <= 0
            or features.bpm <= 0 or features.duration_s <= 0):
        return 1.0
    vals = features.as_dict()
    z = INTERCEPT
    for name, coef in COEF.items():
        v = vals.get(name)
        if v is None or not math.isfinite(v):
            continue  # 缺失特征按中心值计（贡献 0），不编造
        center = FEATURE_CENTER.get(name, 0.0)
        scale = FEATURE_SCALE.get(name, 1.0) or 1.0
        z += coef * (float(v) - center) / scale
    z *= DIFF_SHRINK[diff]
    return float(min(SCALE_HI, max(SCALE_LO, math.exp(z))))


def density_scale_report(difficulty: str, features: SongFeatures) -> dict:
    """因子 + 特征快照（写进 chart.meta / 评估双报用）。"""
    return {
        "difficulty": str(difficulty or "").upper(),
        "scale": density_scale_for(difficulty, features),
        "features": features.as_dict() if features is not None else None,
    }
