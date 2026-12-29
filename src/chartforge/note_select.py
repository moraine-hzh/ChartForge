"""ChartForge onset 取舍与音符类型决策。

上游（onset 检测 + 节拍量化）给出远多于谱面需要的候选 onset，
本模块按难度密度目标选子集，并决定每颗音符的类型：
tap / long（长按）/ flick（粉键）/ slide（方向滑键，SPECIAL 特有），
以及哪些正拍事件升级为双押。输出事件字段与 lane_assign.Event
对齐（time_ms/beat/n_notes/pitches/kinds/ends/directions/end_flicks），
可直接喂给轨道分配器。

参数依据《官方谱密度统计》《官方写谱配置规律》，唯一参数表即下方
DIFFICULTIES（与 lane_assign.DIFFICULTIES 的双押间隔/粉键/方向键开关
逐档对齐，改一处须同步另一处）：
- NPS 目标（全曲平均，160 BPM 锚点）：EASY 0.7-1.4、NORMAL 1.8-2.8、
  HARD 3.4-5.4、EXPERT 5.9-8.1、SPECIAL 6.8-9.2，取区间中点为目标。
  阶段 4 按关卡 3 五首校准歌官方 NPS 中位数重锚（EASY 1.09 / NORMAL
  2.34 / HARD 4.42 / EXPERT 7.35）：低档中心下调（旧目标生成侧偏高
  1.18-1.48 倍）、高档中心上调（旧目标贴供给上限仍偏低）；目标是
  完整版全时长平均、密度比口径分母是首末跨度（跨度/时长约 0.8-1.0，
  低档更短），故中心略低于官方 cut 版中位数。BPM 缩放 (bpm/160)^0.8
  并封顶 1.05：官方每拍音符数跨 BPM 大体守恒（近线性而非 sqrt，
  88 BPM エガク EXPERT 3.96 与 76 BPM 慢歌补验 3.22 都要求慢歌目标
  压得比 sqrt 更低），快歌则饱和（189/190 BPM 两首官方 EXPERT
  5.68/7.35 并不高于 148/154 BPM 的 8.14/8.73，线性外推会 overshoot）。
  官方同档跨曲差一倍，BPM+时长模型只能对齐中位数，不逐首调参。
- 双押占比（事件口径，官方组占比换算）：EASY 约 20%、NORMAL 约 28%、
  HARD 约 32%、EXPERT 约 44%、SPECIAL 约 48%（§16.2 校准），
  只落在正拍、相邻间隔 NORMAL/HARD >=2 拍、EXPERT >=1 拍。
- 粉键占比：EASY/NORMAL 不生成、HARD 约 5%、EXPERT 8-12%；
  SPECIAL 把一部分乐句收尾粉键换成方向滑键。粉键后间隔 >=8 分。
- 细分封顶：EASY 4 分、NORMAL 8 分、HARD 8 分为主+少量 16 分、
  EXPERT/SPECIAL 16 分放开。8 分是骨架，16 分是点缀。
- 段落倍率：主歌 0.6-0.8、副歌 1.0、尾杀 1.1-1.2、前奏尾奏 0.4-0.6，
  以配额形式分配到各段，总量仍锚定全曲目标 NPS。
- 长按：持续音（能量持续 + 音高稳定）生成，尾部在乐句收尾/重音处带粉键；
  长按期间另一只手密度减半（段内候选打分打折实现近似）。
  detect_sustains 给的持续长度是能量帧的任意拍数，定长按时尾部必须
  吸附到 8 分格（0.5 拍），否则尾判不落格、与下一颗音符间隔失控
  （E2E 验证：47/59 条尾偏离 16 分格 >10ms）。吸附后尾与下一事件
  间隔 <16 分时逐格缩短，缩到最短长按仍冲突则与下一事件比
  分数留强者（长按强删下一事件，反之取消长按退回 tap）。
- 长按占比 cap 的分母是事件数（chart_stats.long_ratio），不是判定
  音符数；max_longs 按 notes = events*(1+双押占比+长按占比) 反解，
  选后若实际事件数偏少导致占比超 cap，再把最弱的长按降回 tap。
- 段落配额是形状约束不是软建议：每小节硬封顶 ceil(配额×slack)，
  不给 +1 容差（低难度配额只有 2-4 音符/小节，+1 就是超额 25-50%，
  低倍率段正拍强 onset 先超额填满、抢走总量预算，副歌弱候选还没
  轮到就到目标数，E2E 实测 EASY/NORMAL 主歌比副歌密）。补选时
  slack 对所有小节同步阶梯放宽，低难度只放宽到 1.3（先满足段落
  形状再补总量，宁可总量略低），高难度放宽到 3.0。每小节另有
  局部 NPS 上限（区间上界×1.15）封顶，超额预算按倍率再分配。
  长按同样受小节配额约束（头+尾计 2）。
- 低难度选后形状封顶：高倍率段候选供给不足（副歌 16 分被细分
  封顶过滤）时，光靠配额仍可能低段比高段密。按段落倍率分档，
  以最高倍率档实际密度为锚，低档密度封顶为锚×倍率比×1.15，
  超额从最弱音符开始修剪（长按先降级），但不修到 NPS 区间下界
  以下。
- 滑条节点规则（《制谱知识-滑条判定》第四节核对）：本层长按只有
  头/尾两个可见节点（<=8 上限天然满足，不生成中间/隐藏节点）；
  节点间隔即长按时长，min_long_beats 逐档满足下限（EASY/NORMAL
  1 拍、HARD 8 分、EXPERT/SPECIAL 8 分严于 16 分下限）；长按互不
  重叠，无双绿条并行；尾与下一事件间隔保底 16 分，尾后同手间隔/
  横向速度要等轨道与用手定下后由 lane_assign 的滑条字段与
  slider_report 核；尾带粉键须尾后留 >=8 分（尾粉加一档）。

打分 = 拍位权重（小节头 1.0 / 正拍 0.85 / 8 分 0.6 / 16 分 0.35 /
三连 0.3，与节拍网格原型的层级权重一致）+ onset 强度 + 段落倍率，
贪心按分选，约束为最小间隔、细分封顶、段落配额（软上限）。

阶段 4 取舍层三件（关卡 3 差距清单第 1/2/5 项）：
- 网格补点：onset 供给封顶时 EXPERT/SPECIAL 计数全同、密度比贴
  onset 上限（OUTSIDER/Requiem EXPERT 0.46/0.53）。fill_grid_candidates
  在稳定段（段落倍率与局部真实候选密度都支持处）的 8 分/16 分空格
  补合成候选（Candidate.synthetic=True，强度低于真实 onset、打分
  惩罚、贪心排序真实永远在前），只在真实供给不足以达目标时被选中；
  合成占比逐档封顶（HARD 少量、EXPERT/SPECIAL 成规模且 SPECIAL
  上限与目标都更高，保证供给封顶场景 SPECIAL 真比 EXPERT 密），
  EASY/NORMAL 不补。合成音符只做 tap：不双押、不粉键、不长按。
- 峰值封顶前移：select_notes 取舍配额阶段就约束 2 秒窗峰值
  （peak_cap_nps 入参，默认 min(10, 目标×1.8)，与
  generator_skeleton.density_budget 同口径），长按头尾、双押升级
  都过同一检查；事后 enforce_peak_cap 只作安全网（其后 ensure_long_floor
  转化长按仍可能新增尾判顶破峰值，删除量应大幅下降）。

阶段 5 双押跨度与绿条跨轨（官方 130 张谱 pattern_stats 按下
事件口径中位数校准，阶段 5 整合 F；旧版只用 3 张样本且
EASY/NORMAL/HARD 外推）：
- 双押跨度官方分布（>=4 占比 / 平均跨度）：EASY 47.5%/3.17
  （大跨全为跨度 4，即 1-5 轨）、NORMAL 77.4%/4.13、
  HARD 73.5%/4.06、EXPERT 64.4%/3.93、SPECIAL 55.8%/3.69
  ——低档双押反而更宽。阶段 4 生成跨度>=4 仅约 13%、均值
  2.55（lane_assign 无音高双押只有弱拉开奖励，DP 自然收窄）。
  本层按 SelectParams.double_span_mix 配额给每个双押定目标跨度
  （NoteEvent.double_span），大跨优先落小节头/高倍率段/强 onset；
  双押总量口径不变。目标跨度同时编码进第二颗音高（按候选音高
  分位数映射到目标轨，lane_assign 的音高目标轨代价据此拉开）；
  精确落位与冲突检查在 generator_skeleton.reshape_*，主流水线
  chart.py 在 assign_lanes 后调用它（plans=events）。
- 绿条官方形态：Long 恒直条 2 节点，Slide 才跨轨；Slide 占
  绿条（中位数）EASY/NORMAL 约 0%、HARD 33.8%、EXPERT
  42.4%、SPECIAL 65.4%。Slide 轨迹幅度>=2 轨占 66-75%
  （幅度 1 轨约 24-34%），但头尾净跨>=2 不是常态——折线/
  返回型很多，「轨迹范围>=2」才是。EX Slide 带可见中间
  节点；SP 约半数 Slide 带 hidden 小数轨中间点（1/16 拍
  步进、平滑弧线）。
  本层给长按定轨迹计划（NoteEvent.trajectories：straight /
  slide 斜移 / fold 折线可见中点 / hidden_arc SP 隐藏弧，
  含 excursion 范围、end_delta 净跨、direction 方向偏好），
  实际落位与另一手冲突检查在 generator_skeleton.reshape_*；
  计划本身不改事件数/峰值（fold 可见中点的新增判定由 reshape
  按峰值上限把关）。
只依赖 numpy。
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# ---------------------------------------------------------------- 参数表

@dataclass
class SelectParams:
    name: str
    nps_lo: float
    nps_hi: float
    nps_target: float          # 区间中点，160 BPM 基准
    min_gap_beats: float       # 相邻事件最小间隔（拍）
    allow_16th_frac: float     # 16 分位事件占已选比例上限（0=不许）
    double_ratio: float        # 双押事件占全部事件比例目标
    min_double_gap: float      # 相邻双押最小间隔（拍）
    flick_ratio: float         # 粉键占音符数比例目标
    slide_ratio: float   # 方向滑键占比（仅 SPECIAL）
    long_ratio_cap: float      # 长按占事件比例上限
    min_long_beats: float      # 长按最短持续（拍）
    synthetic_frac: float = 0.0  # 合成补点事件占目标事件数比例上限（0=不补）
    # 阶段 5 双押跨度配比 (跨度<=2, =3, >=4) 与大跨内 (4,5,6)
    # 配比：官方 130 张中位数（>=4 占比与平均跨度，见模块头）
    # 反解，逐档在 DIFFICULTIES 显式给出；默认值 = EXPERT 档。
    # 跨度 1 官方极罕见且 lane_assign 硬禁，不生成。
    double_span_mix: tuple = (0.115, 0.241, 0.644)
    double_big_mix: tuple = (0.58, 0.23, 0.19)
    # 阶段 5 绿条轨迹：slide 占长按比例（官方 Slide/绿条中位数
    # HARD 33.8%/EX 42.4%/SP 65.4%，EASY/NORMAL 约 0，逐档
    # 显式给出；默认值 = EXPERT 档）、fold 占 slide 比例
    # （官方折线/返回 EX 约 39%、SP 非 hidden 部分）、
    # hidden_arc 占 slide 比例（SP 样本约 54%，其余档 0）、
    # excursion>=3 占 slide 比例（官方幅度>=3 HARD 约 5%/
    # EX 约 12-15%，保守取 0.05/0.10；SP 计划封顶 2 轨取 0）。
    green_slide_frac: float = 0.424
    green_fold_frac: float = 0.40
    green_hidden_frac: float = 0.0
    green_excursion3_frac: float = 0.10
    # excursion=1 占 slide 比例（官方 Slide 幅度 1 轨占比中位数
    # HARD 33.7%/EX 28.1%/SP 23.6%，逐档显式给出；幅度>=2
    # 占 66-75% 是常态但不是全部）
    green_excursion1_frac: float = 0.28
    protect_runs: bool = False


# 难度参数表：NPS 区间与 evaluate_chart.NPS_TARGET 一致；双押间隔/粉键开关与 lane_assign.DIFFICULTIES 一致，改一处须同步三处。
# 阶段 5 整合 F 按官方 130 张校准（配置知识体系 §16.2）：
# 反哺轮 O（审计 knowledge_audit + 深化 §16）：double_ratio 是
# 双押事件/全部事件（head 口径），官方双押/head 复算
# 18.3/23.9/27.0/35.0/38.5%，低于组占比 18.4/25.5/28.3/40.0/
# 44.2%（双押两颗 head 共享一个 group，旧换算方向反了、目标
# 过冲靠约束未达标才显得接近）。双押池扩容（绿条头/绿条期间/
# 合成事件可双押）后目标回调到官方 head 值+约 5-9% 达标余量
# 0.19/0.25/0.29/0.38/0.42；60 张 A/B 实测组占比仍低
# 2-4pp（生成绿条尾多为孤立拍组、e 大于官方），回调到
# 0.20/0.27/0.32/0.40/0.44（审计值与旧值之间），验收组
# 占比对官方组占比。
# min_double_gap 按官方双押间隔分布取 2/1/0.5/0.5/0.5（HARD
# 官方间隔 <1 拍占 6.7%，旧 1.0 全禁）。flick/slide 占比按
# 官方按下口径中位数 HARD 粉 3.2%、EX 粉 4.9%、SP 粉 1.6%+
# 方向 7.5%。long_ratio_cap 按官方绿条 head 占比中位数
# 17.1/19.7/18.2/16.5/18.8% +约 2pp 余量取
# 0.18/0.22/0.19/0.18/0.20（A/B 实测绿条 head 0.185-0.20
# 略超官方后各收 1pp；旧 0.10-0.14 把绿条总量压到
# 官方约一半）。allow_16th_frac 按官方十六分 press 占比
# 0/0/0.6/5.8/11.0% 取事件口径 cap 0/0/0.02/0.09/0.15
# （旧 HARD 0.15/EX·SP 1.0 形同虚设，生成细分偏碎）。
# EASY NPS 区间提到 0.8-1.5（中点 1.15=官方中位，旧 1.05
# 且供给封顶只达约八成）。
# NPS 目标 EX 7.0/SP 8.0 略高于加权中位数 6.39/7.64 一项
# 只记录不硬调（完整版 vs cut 版口径差，密度模型排后）。
# synthetic_frac：SPECIAL 目标与补点上限双高，供给封顶时仍真比 EXPERT 密。
# 阶段 6E 双押口径修正（调查结论）：double_ratio 是双押事件/
# 全部事件，即「按下组中双押占比」（press-down 口径，双押两颗
# 都是新按下）。官方 130 张按压口径双押占比中位数
# E12.1/N15.7/H14.2/EX24.6/SP25.3%，旧值 0.20/0.27/0.32/
# 0.40/0.44 是按判定点组占比（EX 40%，含绿条尾/节点与单点
# 同拍的「双押组」，尾是松手不是按下）定的，生成双押全是
# 两颗新按下、按压占比冲到 40%（官方 24.6%）。新值
# 0.13/0.17/0.16/0.25/0.27 = 官方按压中位 +约 1pp 余量，
# SP 仍高于 EX 保身份；省下的第二颗物量由 select_goal 折算
# 自动换成更多单音事件（16 分 cap EX 0.09->0.10/SP
# 0.15->0.16 承接单音流，官方 16 分 head 占比 EX6.7/SP11.1%）。
# min_double_gap H/EX/SP 0.5->1.0（官方双押间隔中位 1.5 拍、
# 间隔<=0.5 拍占比 EX13.0/SP20.2%，生成曾达 21.9/31.6%；
# select 严于 lane_assign 的 0.5 下限是安全的，lane 层只作
# 降级兜底）。双押落点另加正拍配额+乐句重音加分（见升级池）。
DIFFICULTIES = {
    "EASY":    SelectParams("EASY",    0.8, 1.5, 1.15, 1.0,  0.0,  0.13, 2.0, 0.00, 0.00, 0.18, 1.0, 0.00,
                            double_span_mix=(0.305, 0.22, 0.475),
                            double_big_mix=(1.0, 0.0, 0.0),
                            green_slide_frac=0.0, green_fold_frac=0.0,
                            green_excursion3_frac=0.0,
                            green_excursion1_frac=1.0),
    "NORMAL":  SelectParams("NORMAL",  1.8, 2.8, 2.30, 0.5,  0.0,  0.17, 1.0, 0.00, 0.00, 0.22, 1.0, 0.00,
                            double_span_mix=(0.14, 0.086, 0.774),
                            double_big_mix=(0.60, 0.20, 0.20),
                            green_slide_frac=0.0, green_fold_frac=0.20,
                            green_excursion3_frac=0.0,
                            green_excursion1_frac=0.50),
    # 阶段 6E：green_slide_frac 对齐官方 130 张中位数
    # HARD 35.0%/EX 47.6%/SP 68.6%（旧 33.8/42.4/65.4 是审计
    # 子样本值，叠加 reshape 冲突降级后实测再低约 3pp，Slide
    # 被直条稀释）；reshape 另有晋升补偿把实测拉回配额。
    # excursion1 上调（H 0.46/EX 0.34/SP 0.36）：绿条幅度>=2
    # 占比官方 15.5/32.5/44.2%，Slide 变多后不收幅度会过冲；
    # excursion3 EX 0.14/SP 0.12（旧 SP 封顶 2 轨使平均幅度
    # 1.00 vs 官方 1.21）。synthetic_frac EX 0.40->0.32/SP
    # 0.52->0.40 封顶最坏合成依赖（阶段 5 实测中位约 17.5%、
    # 最高 26.3%，新上限在 60 张口径内不 binding、不掉密度，
    # 只挡阶段 4 式 SP 47% 合成的极端供给封顶）。
    "HARD":    SelectParams("HARD",    3.4, 5.4, 4.40, 0.25, 0.02, 0.16, 1.0, 0.032, 0.00, 0.19, 0.5, 0.12,
                            double_span_mix=(0.095, 0.17, 0.735),
                            double_big_mix=(0.61, 0.21, 0.18),
                            green_slide_frac=0.350, green_fold_frac=0.22,
                            green_excursion3_frac=0.05,
                            green_excursion1_frac=0.46),
    "EXPERT":  SelectParams("EXPERT",  5.9, 8.1, 7.00, 0.25, 0.10, 0.25, 1.0, 0.05, 0.00, 0.18, 0.5, 0.32,
                            double_span_mix=(0.115, 0.241, 0.644),
                            double_big_mix=(0.58, 0.23, 0.19),
                            green_slide_frac=0.476, green_fold_frac=0.26,
                            green_excursion3_frac=0.14,
                            green_excursion1_frac=0.34),
    # SP has more single starts after correcting the double-press denominator.
    # Make room for observed sixteenths without adding synthetic events.
    "SPECIAL": SelectParams("SPECIAL", 6.8, 9.2, 8.00, 0.25, 0.22, 0.27, 1.0, 0.016, 0.075, 0.20, 0.5, 0.40,
                            double_span_mix=(0.17, 0.272, 0.558),
                            double_big_mix=(0.62, 0.23, 0.15),
                            green_slide_frac=0.686,
                            green_fold_frac=0.30, green_hidden_frac=0.58,
                            green_excursion3_frac=0.12,
                            green_excursion1_frac=0.36),
}

# 2 秒窗峰值分难度（反哺轮 O）：官方峰值 NPS 中位 3/4/7/10.5/
# 12.5、峰值/均值 2.56/2.04/1.64/1.69/1.75，旧 min(10, 均值
# ×1.8) 对 EX/SP 低于官方中位峰值、E/N 倍率偏低，副歌被压平。
# 倍率取 2.4/2.0/1.8/1.8/1.9，绝对上限 EX 11.5/SP 13（其余档
# 倍率先 binding，上限只作魔王区护栏）。与 generator_skeleton
# 同表，改一处须同步。
PEAK_ABS_CAP = {"EASY": 10.0, "NORMAL": 10.0, "HARD": 10.0,
                "EXPERT": 11.5, "SPECIAL": 13.0}
PEAK_MEAN_MULT = {"EASY": 2.4, "NORMAL": 2.0, "HARD": 1.8,
                  "EXPERT": 1.8, "SPECIAL": 1.9}
PEAK_WINDOW_S = 2.0
_BPM_SCALE_CAP = 1.05   # BPM 缩放饱和上限（快歌 NPS 不再随 BPM 涨）


def long_song_factor(duration_s: float | None) -> float:
    """长歌体力因子：>150s 每多 60s 约降 2%，下限 0.92。

    阶段 4 弱化（旧：每 60s 降 5%、下限 0.80）：完整版的主歌/intro/
    outro 稀疏段已由段落倍率配额在形状上计入（低倍率段少放、总量
    锚定目标），再按全长大幅下调目标是双重计入——关卡 3 完整版
    240-315s 五首因子 0.86-0.90，密度比系统性偏低一到三成与此同向。
    只保留温和的体力项：240s→0.960、315s→0.941、365s→0.922。
    """
    if not duration_s or duration_s <= 150.0:
        return 1.0
    import math
    return float(max(0.92, 0.98 ** math.ceil((duration_s - 150.0) / 60.0)))


def _bpm_scale(bpm: float) -> float:
    """BPM 缩放：(bpm/160)^0.8 封顶 1.05（依据见模块头 NPS 目标条）。"""
    return float(min((max(bpm, 40.0) / 160.0) ** 0.8, _BPM_SCALE_CAP))


def scaled_nps_interval(params: SelectParams, bpm: float,
                        duration_s: float | None = None) -> tuple[float, float]:
    """实际目标区间：锚点区间两端同乘 BPM 缩放与长歌因子。"""
    scale = _bpm_scale(bpm) * long_song_factor(duration_s)
    return float(params.nps_lo * scale), float(params.nps_hi * scale)


def target_nps(params: SelectParams, bpm: float,
               duration_s: float | None = None) -> float:
    """目标 NPS：缩放后区间中点（只吃 bpm/duration，不喂官方值）。"""
    lo, hi = scaled_nps_interval(params, bpm, duration_s)
    return float((lo + hi) / 2.0)


def default_peak_cap_nps(params: SelectParams, bpm: float,
                         duration_s: float | None = None) -> float:
    """默认 2 秒窗峰值上限：分难度 min(绝对上限, 目标 NPS×倍率)。"""
    return float(min(PEAK_ABS_CAP.get(params.name, 10.0),
                     target_nps(params, bpm, duration_s)
                     * PEAK_MEAN_MULT.get(params.name, 1.8)))


# ---------------------------------------------------------------- 数据结构

@dataclass
class Candidate:
    beat: float
    strength: float = 0.5            # onset 强度 0-1
    pitch: float | None = None       # MIDI 音高，可空
    sustain_beats: float = 0.0       # 持续音长度（拍），0=非持续音
    centroid: float = 0.5            # 频谱质心归一化 0-1，越大音色越硬
    section_mult: float = 1.0        # 所在段落密度倍率
    synthetic: bool = False          # 网格补点合成候选（无 onset 证据）


@dataclass
class NoteEvent:
    """与 lane_assign.Event 字段对齐。"""
    time_ms: float
    beat: float
    n_notes: int = 1
    pitches: tuple = ()
    strength: float = 1.0
    kinds: tuple = ("tap",)
    ends: tuple = (None,)            # long: (end_beat, end_lane|None)
    directions: tuple = (None,)
    end_flicks: tuple = (False,)
    synthetic: bool = False          # 来自网格补点（诊断/统计用）
    double_span: int | None = None   # 阶段5 双押目标跨度（轨），单键 None
    # 阶段5 绿条轨迹计划，与 kinds 等长：long 处为 dict
    # {shape: straight|slide|fold|hidden_arc, excursion: 横向范围轨数,
    #  end_delta: 头尾净跨轨数, direction: +1 右移/-1 左移偏好}，
    # 其余 None。实际落位见 generator_skeleton.reshape_*。
    trajectories: tuple = (None,)


# ---------------------------------------------------------------- 持续音检测

def detect_sustains(candidates, frame_beats, energy, pitch_midi,
                    conf=None, energy_ratio=0.45, pitch_tol=1.0):
    """用能量/音高帧给候选标注 sustain_beats（原地修改并返回）。

    从 onset 后逐帧看：能量不低于 onset 处能量的 energy_ratio、
    且音高与 onset 处音高差 <= pitch_tol 半音（有音高帧时），
    持续到条件破坏或下一个更强 onset 出现为止。
    frame_beats/energy/pitch_midi 为等长数组（pitch 可含 nan）。
    """
    fb = np.asarray(frame_beats, dtype=float)
    en = np.asarray(energy, dtype=float)
    pm = np.asarray(pitch_midi, dtype=float)
    if fb.size == 0:
        return candidates
    for cand in candidates:
        i0 = int(np.searchsorted(fb, cand.beat))
        if i0 >= fb.size:
            cand.sustain_beats = 0.0
            continue
        e0 = max(en[i0], 1e-6)
        p0 = pm[i0] if np.isfinite(pm[i0]) else cand.pitch
        end = cand.beat
        for j in range(i0, fb.size):
            if en[j] < energy_ratio * e0:
                break
            if p0 is not None and np.isfinite(pm[j]) and abs(pm[j] - p0) > pitch_tol:
                break
            end = fb[j]
        cand.sustain_beats = max(0.0, float(end - cand.beat))
    return candidates


# ---------------------------------------------------------------- 打分与取舍

def _grid_class(beat: float) -> str:
    """拍位类别：bar/beat/8th/16th/triplet/other。"""
    frac = beat - np.floor(beat)
    for name, step in (("beat", 1.0), ("8th", 0.5), ("16th", 0.25)):
        if abs(frac / step - round(frac / step)) < 1e-6:
            return "bar" if (name == "beat" and int(round(beat)) % 4 == 0) else name
    if abs(frac * 3 - round(frac * 3)) < 1e-6:
        return "triplet"
    return "other"


_POS_W = {"bar": 1.0, "beat": 0.85, "8th": 0.6, "16th": 0.35,
          "triplet": 0.15, "other": 0.15}  # triplet 0.3->0.15（官方三连 press 0/0/0/0.5/1.5%，生成曾达 3%+）


_SYNTHETIC_SCORE_PENALTY = 0.6   # 合成候选打分惩罚（另有排序真实优先兜底）


def _score(cand: Candidate) -> float:
    return (1.2 * _POS_W[_grid_class(cand.beat)]
            + 1.0 * float(np.clip(cand.strength, 0.0, 1.0))
            + 0.65 * (cand.section_mult - 1.0)
            - (_SYNTHETIC_SCORE_PENALTY if cand.synthetic else 0.0))


def _bar_mults(cands, n_bars: int) -> np.ndarray:
    """每小节段落倍率（候选中位数，无候选小节插值沿用相邻）。"""
    bar_mult = np.full(n_bars, np.nan)
    by_bar: dict[int, list[float]] = {}
    for c in cands:
        by_bar.setdefault(min(n_bars - 1, max(0, int(c.beat // 4))),
                          []).append(c.section_mult)
    for b, vals in by_bar.items():
        bar_mult[b] = float(np.median(vals))
    if np.isnan(bar_mult).all():
        bar_mult[:] = 1.0
    else:
        idx = np.arange(n_bars)
        good = ~np.isnan(bar_mult)
        bar_mult = np.interp(idx, idx[good], bar_mult[good])
    return bar_mult


def fill_grid_candidates(candidates, bpm, duration_s, difficulty="EXPERT",
                         *, min_section_mult: float = 0.8,
                         min_local_density: float = 0.75):
    """网格补点：稳定段 8 分/16 分空格补合成候选，返回真实+合成合并列表。

    只补无 onset 证据但大概率有细分脉冲的位置，判据三条全满足：
    - 段落倍率 >= min_section_mult（intro/outro/稀疏段不发明音符；
      HARD 档门槛再抬 0.1，只少量补）；
    - 局部真实候选密度 >= min_local_density 个/拍（±4 拍窗，稳定
      groove 才补，静默/间奏/候选整体稀疏不补）；
    - 格位在首末真实候选之间、且 0.25 拍内无真实候选（不延长跨度、
      不与真实 onset 抢位）。
    格位只取反拍（8 分 .5，EXPERT/SPECIAL 另加 16 分 .25/.75）：
    正拍缺失更像休止/断奏，不发明骨架音。阶段 6E 合成质量：
    每格算支撑分（同小节相位在其他小节有真实 onset 的重复率
    + 前后 0.5 拍邻居 groove 支撑），强度按支撑分缩放
    （8 分 0.21-0.45 / 16 分 0.14-0.32，仍低于真实 onset），
    贪心先选有音乐依据的补点；无支撑 16 分格（相位从不重复
    且邻居不撑）不生成，免得发明 16 分流。音高优先借同相位
    最近小节的真实候选（乐句重复），其次最近候选；质心借
    最近真实候选（旧固定 0.35 与段落音色脱钩）。
    EASY/NORMAL（synthetic_frac=0）原样返回真实候选。选中与否由
    select_notes 的真实优先排序 + 合成占比封顶决定，本函数只供候选。
    """
    params = DIFFICULTIES[difficulty] if isinstance(difficulty, str) else difficulty
    real = sorted((c for c in candidates if not c.synthetic),
                  key=lambda c: c.beat)
    if params.synthetic_frac <= 0 or not real or duration_s <= 0 or bpm <= 0:
        return real
    total_beats = duration_s * bpm / 60.0
    n_bars = max(1, int(np.ceil(total_beats / 4.0)))
    bar_mult = _bar_mults(real, n_bars)
    mult_gate = min_section_mult + (0.1 if params.name == "HARD" else 0.0)
    fracs = (0.5,) if params.name == "HARD" else (0.25, 0.5, 0.75)
    real_beats = np.array([c.beat for c in real])
    pitched = [(c.beat, c.pitch) for c in real if c.pitch is not None]
    pitched_beats = np.array([b for b, _ in pitched]) if pitched else None
    first_beat, last_beat = float(real_beats[0]), float(real_beats[-1])
    # 相位重复表：小节内相位（0.25 拍格）-> 出现过的小节集合与
    # 同相位候选（音高借用）。重复乐句的反拍空格大概率真有细分。
    phase_bars: dict[int, set[int]] = {}
    phase_cands: dict[int, list[Candidate]] = {}
    for c in real:
        key = int(round((c.beat % 4.0) * 4)) % 16
        phase_bars.setdefault(key, set()).add(int(c.beat // 4))
        phase_cands.setdefault(key, []).append(c)
    n_span_bars = max(1, int(last_beat // 4) - int(first_beat // 4) + 1)

    def has_real_near(x: float) -> bool:
        i = int(np.searchsorted(real_beats, x))
        return (i < len(real_beats) and abs(real_beats[i] - x) <= 0.125) \
            or (i > 0 and abs(real_beats[i - 1] - x) <= 0.125)

    synth: list[Candidate] = []
    beat = np.floor(first_beat)
    while beat <= last_beat:
        for frac in fracs:
            slot = float(beat + frac)
            if slot < first_beat or slot > last_beat or slot >= total_beats:
                continue
            bar = min(n_bars - 1, max(0, int(slot // 4)))
            mult = float(bar_mult[bar])
            if mult < mult_gate:
                continue
            # 0.25 拍内有真实候选则格位已被占/太近
            i = int(np.searchsorted(real_beats, slot))
            if (i < len(real_beats) and real_beats[i] - slot < 0.25 - 1e-9) \
                    or (i > 0 and slot - real_beats[i - 1] < 0.25 - 1e-9):
                continue
            lo = int(np.searchsorted(real_beats, slot - 4.0))
            hi = int(np.searchsorted(real_beats, slot + 4.0))
            if (hi - lo) / 8.0 < min_local_density:
                continue
            # 支撑分：相位重复率（本小节除外）+ 邻居 groove
            key = int(round((slot % 4.0) * 4)) % 16
            other_bars = len(phase_bars.get(key, set()) - {bar})
            phase_rep = other_bars / max(1, n_span_bars - 1)
            neigh = (has_real_near(slot - 0.5)
                     + has_real_near(slot + 0.5)) / 2.0
            support = 0.55 * min(1.0, phase_rep * 2.0) + 0.45 * neigh
            if frac != 0.5 and support < 0.10:
                continue    # 无支撑 16 分不发明（8 分骨架细分保留）
            pitch = None
            same_phase = [c for c in phase_cands.get(key, [])
                          if c.pitch is not None
                          and int(c.beat // 4) != bar]
            if same_phase:
                pitch = min(same_phase,
                            key=lambda c: abs(c.beat - slot)).pitch
            elif pitched_beats is not None:
                j = int(np.searchsorted(pitched_beats, slot))
                near = [pitched[k] for k in (j - 1, j)
                        if 0 <= k < len(pitched)
                        and abs(pitched[k][0] - slot) <= 2.0]
                if near:
                    pitch = min(near, key=lambda t: abs(t[0] - slot))[1]
            # 质心借最近真实候选（段落音色延续）
            i_near = min(max(i, 1), len(real) - 1) if len(real) > 1 else 0
            nearest = min((real[i_near - 1], real[i_near]),
                          key=lambda c: abs(c.beat - slot)) \
                if len(real) > 1 else real[0]
            base = 0.30 if frac == 0.5 else 0.20
            synth.append(Candidate(
                beat=slot,
                strength=float(min(0.45, base * (0.7 + 0.9 * support)
                                   * np.clip(mult, 0.8, 1.3))),
                pitch=pitch, sustain_beats=0.0,
                centroid=float(np.clip(nearest.centroid, 0.0, 1.0)),
                section_mult=mult, synthetic=True))
        beat += 1.0
    return sorted(real + synth, key=lambda c: c.beat)


def _quota_counts(n: int, mix) -> list[int]:
    """按配比把 n 分成整数配额（最大余数法，总和恒 n，确定性）。"""
    if n <= 0:
        return [0] * len(mix)
    total = float(sum(mix)) or 1.0
    raw = [n * m / total for m in mix]
    counts = [int(np.floor(r)) for r in raw]
    for i in np.argsort([-(r - c) for r, c in zip(raw, counts)]):
        if sum(counts) >= n:
            break
        counts[int(i)] += 1
    return counts


def _assign_double_spans(chosen, cand_of, params, pitch_lo, pitch_hi):
    """给已选双押定目标跨度并编码第二颗音高（阶段 5）。

    chosen 为双押事件列表（总量已由 double_ratio 定死，这里只分
    跨度不增删）。优先级：小节头 > 段落倍率 > onset 强度——大跨
    落强拍/段落点，近跨落弱处；大跨内跨度 6 同理优先最强处。
    音高编码：按 pitch_lo->lane0、pitch_hi->lane6 的线性映射
    （与 chart.py P10-P90 / lane_assign 自适应范围同量级）算目标
    轨对 (l, l+span)，l 取离原音高估计轨最近者；原音高已接近
    轨对一端时只补另一端音高，否则两颗都写映射音高（第二声部
    无实测音高时的轨道意图编码，不是声称的真实音高）。
    """
    if not chosen:
        return
    def priority(ev):
        c = cand_of[id(ev)]
        bar = 1.0 if abs(ev.beat % 4) < 1e-6 else 0.0
        return (bar, c.section_mult, _score(c))
    ordered = sorted(chosen, key=priority, reverse=True)
    n_near, n_mid, n_big = _quota_counts(len(ordered),
                                         params.double_span_mix)
    n4, n5, n6 = _quota_counts(n_big, params.double_big_mix)
    spans = [6] * n6 + [5] * n5 + [4] * n4 + [3] * n_mid + [2] * n_near
    span_pitch = max(1.0, pitch_hi - pitch_lo)
    def lane_pitch(lane):
        return float(pitch_lo + span_pitch * lane / 6.0)
    for ev, span in zip(ordered, spans):
        ev.double_span = int(span)
        p0 = ev.pitches[0] if ev.pitches else None
        est = 3.0 if p0 is None else float(np.clip(
            6.0 * (p0 - pitch_lo) / span_pitch, 0.0, 6.0))
        # 轨对左端：让轨对覆盖估计轨（原音高落在一端附近），
        # 同距时偏中间（双手不贴边）
        left = min(range(0, 7 - span),
                   key=lambda l: (min(abs(est - l), abs(est - (l + span))),
                                  abs(l + span / 2 - 3.0)))
        if p0 is not None and abs(est - left) <= 1.5:
            ev.pitches = (p0, lane_pitch(left + span))
        elif p0 is not None and abs(est - (left + span)) <= 1.5:
            ev.pitches = (p0, lane_pitch(left))
        else:
            ev.pitches = (lane_pitch(left), lane_pitch(left + span))


def _assign_green_plans(events, cand_of, params, pitch_lo, pitch_hi):
    """给长按定绿条轨迹计划（阶段 5，见模块头样本依据）。

    slide 名额优先给持续久/段落倍率高/强的长按（轨迹需要时间，
    短长按硬跨轨横向速度超限，reshape 也会降级）；形状配额在
    slide 内分 hidden_arc（SP）/ fold / slide。阶段 6E 形态
    丰富：plain slide 中持续 >=1.5 拍者隔一改 step（阶梯
    可见中点）、fold 中持续 >=3 拍者隔一改 zigzag（双折，
    EX/SP）、straight 中持续 >=2 拍者每三改一 relay（同轨
    可见中继节点，HARD 以上；relay 仍是 Long 元素不计 Slide）。
    direction 按音高估计头轨取向内（官方向内/穿越占
    55-70%）：头在左半向右、右半向左，中轨按音高相对中位。
    """
    longs = [ev for ev in events if ev.kinds[0] == "long"]
    if not longs:
        return
    def priority(ev):
        c = cand_of[id(ev)]
        return (ev.ends[0][0] - ev.beat, c.section_mult, _score(c))
    ordered = sorted(longs, key=priority, reverse=True)
    n_slide = _quota_counts(len(ordered),
                            (params.green_slide_frac,
                             1.0 - params.green_slide_frac))[0]
    slides, straights = ordered[:n_slide], ordered[n_slide:]
    n_hidden, n_fold, n_plain = _quota_counts(
        len(slides), (params.green_hidden_frac,
                      (1.0 - params.green_hidden_frac)
                      * params.green_fold_frac,
                      (1.0 - params.green_hidden_frac)
                      * (1.0 - params.green_fold_frac)))
    n_exc3 = _quota_counts(len(slides),
                           (params.green_excursion3_frac,
                            1.0 - params.green_excursion3_frac))[0]
    n_exc1 = _quota_counts(len(slides),
                           (params.green_excursion1_frac,
                            1.0 - params.green_excursion1_frac))[0]
    shapes = (["hidden_arc"] * n_hidden + ["fold"] * n_fold
              + ["slide"] * n_plain)
    # 形态变体（阶段 6E，配额内细分不改 Slide 总量）
    n_step = n_zig = 0
    for i, ev in enumerate(slides):
        dur = ev.ends[0][0] - ev.beat
        if shapes[i] == "slide" and dur >= 1.5:
            n_step += 1
            if n_step % 2 == 1:
                shapes[i] = "step"
        elif shapes[i] == "fold" and dur >= 3.0 \
                and params.name in ("EXPERT", "SPECIAL"):
            n_zig += 1
            if n_zig % 2 == 1:
                shapes[i] = "zigzag"
    span_pitch = max(1.0, pitch_hi - pitch_lo)
    max_exc = 1 if params.name == "EASY" else 2
    for i, ev in enumerate(slides):
        shape = shapes[i]
        # excursion 3 给最长 slide、1 给最短 slide、其余 max_exc
        excursion = 3 if i < n_exc3 else \
            1 if i >= len(slides) - n_exc1 else max_exc
        if shape in ("slide", "step", "zigzag"):
            end_delta = excursion
        elif shape == "fold":
            end_delta = i % 2      # 净跨 0/1 交替（返回/半返回）
        else:                      # hidden_arc 净跨 0/1/2 轮换
            end_delta = (0, 1, 2, 1)[i % 4]
            end_delta = min(end_delta, excursion)
        p0 = ev.pitches[0] if ev.pitches else None
        est = 3.0 if p0 is None else float(np.clip(
            6.0 * (p0 - pitch_lo) / span_pitch, 0.0, 6.0))
        direction = 1 if est <= 3.0 else -1
        ev.trajectories = ({"shape": shape, "excursion": int(excursion),
                            "end_delta": int(end_delta),
                            "direction": int(direction)},
                           ) + (None,) * (ev.n_notes - 1)
    n_relay = 0
    for ev in straights:
        shape = "straight"
        if params.name in ("HARD", "EXPERT", "SPECIAL") \
                and ev.ends[0][0] - ev.beat >= 2.0:
            n_relay += 1
            if n_relay % 3 == 1:
                shape = "relay"
        ev.trajectories = ({"shape": shape, "excursion": 0,
                            "end_delta": 0, "direction": 0},
                           ) + (None,) * (ev.n_notes - 1)


def select_notes(candidates, bpm, duration_s, difficulty="EXPERT",
                 offset_ms=0.0, rng_seed=0, peak_cap_nps=None,
                 fill_grid=True):
    """主入口：候选 onset -> NoteEvent 列表（按拍排序）。

    candidates: Candidate 列表（beat 已量化到细分格）。
    duration_s: 谱面时长（秒），NPS 分母。
    peak_cap_nps: 2 秒窗峰值上限，取舍阶段即约束（长按头尾、双押
        升级同查）；None=默认分难度峰值上限（与 density_budget
        同口径），传 float('inf') 关闭。调用方已有密度账时应把
        budget["peak_cap_nps"] 传进来保持单一来源。
    fill_grid: True 时内部先 fill_grid_candidates 补合成候选（真实
        优先、占比封顶，见该函数）；candidates 已含合成候选时不重复补。
    """
    params = DIFFICULTIES[difficulty] if isinstance(difficulty, str) else difficulty
    cands = sorted(candidates, key=lambda c: c.beat)
    if not cands or duration_s <= 0:
        return []
    if fill_grid and params.synthetic_frac > 0 \
            and not any(c.synthetic for c in cands):
        cands = fill_grid_candidates(cands, bpm, duration_s, params)
    beat_ms = 60000.0 / bpm
    nps_t = target_nps(params, bpm, duration_s)
    if peak_cap_nps is None:
        peak_cap_nps = default_peak_cap_nps(params, bpm, duration_s)
    # 目标音符数（含双押第二颗、长按尾判的近似折算在选后校准）
    target_notes = nps_t * duration_s

    # ---- 1) 段落配额（先算，长按也要受配额约束）：按倍率分预算，总量锚定 target，形状靠配额保持
    # 以 4 拍小节为桶统计倍率；无候选的小节沿用相邻倍率，
    # 不能默认 1.0，否则稀疏段的预算被凭空放大、形状被稀释
    total_beats = duration_s * bpm / 60.0
    n_bars = max(1, int(np.ceil(total_beats / 4.0)))
    # 倍率只看真实候选：合成候选的倍率本就抄自小节，不该反过来投票
    bar_mult = _bar_mults([c for c in cands if not c.synthetic] or cands,
                          n_bars)

    # 选事件账：贪心 note_count = 事件数+长按数（长按头尾计 2），
    # 成品 notes = 事件+双押第二颗+长按尾。设双押比 d、长按比
    # l（供给估计，封顶 cap），note_count 目标 =
    # target*(1+l)/(1+d+l)。旧式 target/(1+d) 漏长按尾、
    # 成品系统性低约 2-4%（审计）；l 用供给估计而非 cap，
    # 持续音供给不足时不虚扣名额。
    _ev_est = target_notes / (1.0 + params.double_ratio
                              + params.long_ratio_cap)
    _long_supply = sum(1 for c in cands
                       if not c.synthetic
                       and c.sustain_beats >= params.min_long_beats
                       and _grid_class(c.beat) in ("bar", "beat", "8th"))
    _exp_long = min(params.long_ratio_cap,
                    _long_supply / max(1.0, _ev_est))
    select_goal = target_notes * (1.0 + _exp_long) / (
        1.0 + params.double_ratio + _exp_long)
    # 供给补偿（A/B：16 分 cap+绿条双锁拒选后 H/EX 成品物量
    # 低约 8%，小节配额/峰值仍守形状与上限）
    select_goal *= {"HARD": 1.05, "EXPERT": 1.05}.get(params.name, 1.0)

    # 每小节预算按倍率分配，但封顶局部 NPS 上限（区间上界×1.15，
    # 副歌可以比全曲平均密，不能爆表）；超额部分按倍率再分配给未封顶小节
    bar_seconds = 4.0 * 60.0 / bpm
    local_cap = params.nps_hi * 1.15 * bar_seconds
    bar_quota = np.zeros(n_bars)
    remaining = select_goal
    open_bars = np.ones(n_bars, dtype=bool)
    for _ in range(n_bars + 1):
        if remaining <= 0 or not open_bars.any():
            break
        w = bar_mult * open_bars
        alloc = remaining * w / w.sum()
        over = open_bars & (bar_quota + alloc > local_cap)
        if not over.any():
            bar_quota += alloc
            remaining = 0.0
            break
        bar_quota[over] = local_cap
        remaining = select_goal - bar_quota.sum()
        open_bars &= ~over

    # ---- 1b) 峰值约束（前移进取舍）：已选判定音符条目（拍, 权重）
    # 2 秒窗内权重和不得超 peak_cap_nps×2。权重口径：tap 计 1，正拍
    # 真实 tap 另预留双押期望（双押正拍占 57-96%，预留 1.0×double_ratio，
    # 升级阶段再用实际计数硬查）；长按头尾各计 1；合成 tap 计 1
    # （永不双押）。下限 2 颗/窗保长按头尾对可入选（极慢低档目标
    # ×1.8×2<2 时 discreteness 下限，事后封顶口径差异见模块头）。
    import bisect as _bisect
    peak_win_beats = PEAK_WINDOW_S * bpm / 60.0
    peak_cap_notes = max(2.0, peak_cap_nps * PEAK_WINDOW_S) \
        if np.isfinite(peak_cap_nps) else float("inf")
    _peak_beats: list[float] = []
    _peak_weights: list[float] = []

    def peak_ok(new_entries) -> bool:
        """new_entries=[(beat,weight)] 原子加入后任一 2 秒窗不超上限。"""
        if not np.isfinite(peak_cap_notes):
            return True
        for b, _w in new_entries:
            starts = [b, b - peak_win_beats + 1e-9]
            i0 = _bisect.bisect_right(_peak_beats, b - peak_win_beats)
            i1 = _bisect.bisect_right(_peak_beats, b)
            starts.extend(_peak_beats[i0:i1])
            starts.extend(nb for nb, _ in new_entries
                          if b - peak_win_beats < nb <= b)
            for s in starts:
                j0 = _bisect.bisect_left(_peak_beats, s)
                j1 = _bisect.bisect_left(_peak_beats, s + peak_win_beats)
                total = sum(_peak_weights[j0:j1]) + sum(
                    w for nb, w in new_entries
                    if s <= nb < s + peak_win_beats)
                if total > peak_cap_notes + 1e-9:
                    return False
        return True

    def peak_add(new_entries) -> None:
        for b, w in new_entries:
            i = _bisect.bisect_right(_peak_beats, b)
            _peak_beats.insert(i, b)
            _peak_weights.insert(i, w)

    def tap_weight(c) -> float:
        if c.synthetic or abs(c.beat - round(c.beat)) > 1e-6:
            return 1.0
        return 1.0 + 1.0 * params.double_ratio

    # ---- 2) 先定长按：持续音候选按强度取，占比封顶，长按占时段内打折
    def snap_long_end(c):
        """长按尾向上吸附到 8 分格（阶段 6E：旧四舍五入把约半数
        绿条缩短，生成时长中位 EX/SP 0.5 拍 vs 官方 1.0/0.875；
        向上取格最多延长 <0.5 拍，尾冲突仍由 3b 缩尾把关）。"""
        end = np.ceil((c.beat + c.sustain_beats) * 2 - 1e-9) / 2
        if end - c.beat < params.min_long_beats - 1e-9:
            end = c.beat + np.ceil(params.min_long_beats * 2) / 2
        return float(end)

    long_cands = [c for c in cands
                  if not c.synthetic
                  and c.sustain_beats >= params.min_long_beats
                  and _grid_class(c.beat) in ("bar", "beat", "8th")]
    # 持续久者优先（长绿条才撑得起 Slide 轨迹/形态变体）
    long_cands.sort(key=lambda c: -(_score(c)
                                    + 0.1 * min(c.sustain_beats, 3.0)))
    # 短绿（<=0.5 拍）占绿条配额（官方 H0/EX15.3/SP32.7%，
    # 审计生成 EX36.7/SP42.2% 过冲）：超额短绿候选退回 tap，
    # 总量由 ensure_long_floor 优先转化长 sustain 补齐
    _SHORT_GREEN_CAP = {"HARD": 0.04, "EXPERT": 0.16, "SPECIAL": 0.36}
    # cap 分母是事件数：notes = events*(1+双押占比+长按占比) 反解，
    # 直接用 cap*target_notes 会把长按数高估（E2E：实际 0.180 > cap 0.14）
    max_longs = int(params.long_ratio_cap * target_notes
                    / (1.0 + params.double_ratio + params.long_ratio_cap))
    longs: list[Candidate] = []
    long_end: dict[int, float] = {}   # id(cand) -> 吸附后的尾拍数
    bar_used = np.zeros(n_bars)
    n_short_long = 0
    short_cap = int(np.ceil(_SHORT_GREEN_CAP.get(params.name, 1.0)
                            * max_longs))
    for c in long_cands:
        if len(longs) >= max_longs:
            break
        bar = min(n_bars - 1, int(c.beat // 4))
        # 长按头+尾计 2 音符占小节配额，不许绕过配额在低倍率段堆长按
        if bar_used[bar] + 2 > max(2, int(np.ceil(bar_quota[bar] * 1.2 - 1e-9))):
            continue
        end = snap_long_end(c)
        if end - c.beat <= 0.5 + 1e-9 and n_short_long >= short_cap:
            continue
        # 异手双绿重叠放行（官方绿条重叠占比 19-41%，旧互不重叠
        # 比官方严得多、直接压绿条总量）：重叠时长 <= 短条 50%、
        # 同时最多 2 条、头不同拍（双绿节点同拍是 slider 违规）。
        # 双锁期间的单键在贪心阶段拒绝（双手都被锁打不了），
        # 见 try_accept 的 double_lock 检查。
        overlaps = [l for l in longs
                    if not (end <= l.beat or c.beat >= long_end[id(l)])]
        if len(overlaps) >= 2:
            continue
        bad = False
        for l in overlaps:
            ov = min(end, long_end[id(l)]) - max(c.beat, l.beat)
            if abs(c.beat - l.beat) < 1e-9 or ov > 0.5 * min(
                    end - c.beat, long_end[id(l)] - l.beat) + 1e-9:
                bad = True
                break
        if bad:
            continue
        if not peak_ok([(c.beat, 1.0), (end, 1.0)]):
            continue  # 头尾两判顶破峰值窗则不做长按（仍可作 tap 入选）
        peak_add([(c.beat, 1.0), (end, 1.0)])
        longs.append(c)
        long_end[id(c)] = end
        bar_used[bar] += 2
        if end - c.beat <= 0.5 + 1e-9:
            n_short_long += 1
    long_ids = {id(c) for c in longs}

    def in_long(beat):
        return any(l.beat < beat <= long_end[id(l)] for l in longs)

    # ---- 3) 贪心选事件
    # 真实候选永远优先于合成候选：分三阶段选（见下方 slack 阶梯处），
    # 合成只在真实供给（配额 slack<=1.5 内）不足以达目标时才入选，
    # 不挤占真实 onset；排序键 synthetic 在前是同阶段内的兜底。
    scored = sorted(cands, key=lambda c: (c.synthetic, -_score(c) *
                    (0.45 if in_long(c.beat) and id(c) not in long_ids else 1.0)))
    selected: list[Candidate] = []
    sel_beats: list[float] = []
    n_16th = 0
    n_triplet = 0
    n_8th_easy = 0
    n_synthetic = 0
    # 三连位占比 cap（官方三连 press 0/0/0/0.5/1.5%）
    _TRIPLET_CAP = {"HARD": 0.005, "EXPERT": 0.01, "SPECIAL": 0.02}
    # 双锁区间（两条绿条重叠段）：期间单键无手可打，贪心拒绝
    _lock_spans = [(l.beat, long_end[id(l)]) for l in longs]

    def double_locked(beat):
        return sum(1 for lo, hi in _lock_spans
                   if lo < beat < hi) >= 2
    # 合成占比分母是事件数，select_goal 含长按尾须折回
    synth_budget = int(params.synthetic_frac * select_goal
                       / (1.0 + _exp_long))
    peak_dead: set[int] = set()   # 峰值拒绝永久有效（条目只增不减）
    # 长按先入选（配额占用已在定长按时计入 bar_used）
    for c in longs:
        selected.append(c)
        sel_beats.append(c.beat)
    note_count = 2 * len(longs)

    synth_beats: list[float] = []

    def try_accept(c, quota_slack):
        nonlocal n_16th, n_triplet, n_8th_easy, note_count, n_synthetic
        if double_locked(c.beat):
            return False
        if c.synthetic and n_synthetic >= synth_budget:
            return False
        # 合成质量门（阶段 6E）：低 slack 先选孤立/绿条外的补点，
        # 合成-合成相邻（发明的连打）与绿条内补点（锁手下发明）
        # 推迟到高 slack 仍缺量时才放行
        if c.synthetic and quota_slack < 2.0 and (
                in_long(c.beat)
                or any(abs(b - c.beat) < 0.5 - 1e-9
                       for b in synth_beats)):
            return False
        if id(c) in peak_dead:
            return False
        cls = _grid_class(c.beat)
        if cls == "16th":
            if params.allow_16th_frac <= 0:
                return False
            if n_16th >= params.allow_16th_frac * max(1, len(selected)):
                return False
        if cls in ("triplet", "other") and params.name in ("EASY", "NORMAL"):
            return False
        if cls == "triplet" and n_triplet >= _TRIPLET_CAP.get(
                params.name, 0.0) * max(1, len(selected)):
            return False
        if cls == "8th" and params.name == "EASY":
            # EASY 少量八分位事件（官方 press 八分位约 4%，多为
            # 绿条尾；事件口径封顶 5% 补密度，不改 4 分骨架）
            if n_8th_easy >= max(2.0, 0.05 * select_goal):
                return False
        for b in sel_beats:
            if abs(b - c.beat) < params.min_gap_beats - 1e-9:
                return False
        bar = min(n_bars - 1, int(c.beat // 4))
        # 配额上限四舍五入而非向上取整：低档小节配额约 1 时
        # ceil 把每小节都放宽到 2，强段先填满、弱段（副歌）
        # 没名额，段落形状反转。低倍率段 slack 封顶 1.15
        # （阶段 6E：双押下调后单音事件变多，副歌峰值/供给
        # 饱和时主歌靠高 slack 超额填满、段落对比被拉平；
        # 形状优先于总量，低段不许借高段的缺口）
        slack_eff = quota_slack
        if bar_mult.max() >= 0.95:
            if bar_mult[bar] < 0.75:
                slack_eff = min(quota_slack, 1.15)
            elif bar_mult[bar] < 0.95:
                slack_eff = min(quota_slack, 1.5)
        if bar_used[bar] + 1 > max(1, int(np.floor(
                bar_quota[bar] * slack_eff + 0.5))):
            return False
        if not peak_ok([(c.beat, tap_weight(c))]):
            peak_dead.add(id(c))
            return False
        peak_add([(c.beat, tap_weight(c))])
        selected.append(c)
        sel_beats.append(c.beat)
        bar_used[bar] += 1
        note_count += 1
        if cls == "16th":
            n_16th += 1
        if cls == "triplet":
            n_triplet += 1
        if cls == "8th" and params.name == "EASY":
            n_8th_easy += 1
        if c.synthetic:
            n_synthetic += 1
            synth_beats.append(c.beat)
        return True

    # 配额上限对所有小节同步阶梯放宽（形状比例不变），绝不放开到
    # 无上限：旧版 slack=99 时贪心先填满高分段，EXPERT 副歌局部
    # NPS 冲到 10.28。低难度只放宽到 1.3：副歌候选被细分封顶过滤
    # 供给不足时，继续放宽只会让低倍率段超额填满、形状反转
    # （E2E：NORMAL 主歌 3.00 > 副歌 2.36），宁可总量略低。
    selected_ids = {id(c) for c in selected}
    slack_ladder = (1.0, 1.15, 1.3, 1.5) if params.name == "EASY" \
        else (1.0, 1.15, 1.3) if params.name == "NORMAL" \
        else (1.0, 1.2, 1.5, 2.0, 2.5, 3.0)

    def run_phase(want_synthetic: bool, slacks) -> None:
        for slack in slacks:
            if note_count >= select_goal * 0.98:
                return
            for c in scored:
                if note_count >= select_goal:
                    return
                if c.synthetic != want_synthetic:
                    continue
                if id(c) in long_ids or id(c) in selected_ids:
                    continue
                if try_accept(c, quota_slack=slack):
                    selected_ids.add(id(c))

    # 三阶段：真实（slack<=2.0）-> 合成（全阶梯）-> 真实高
    # slack 兜底。阶段 6E 真实阶段由 1.5 提到 2.0：双押下调
    # 后单音事件需求变多，真实候选在 slack1.5-2.0 的缺口若先
    # 让合成填，合成占比反升（kizuna EX 合成 239->403 而真实
    # 事件被挤）；低倍率段 slack 封顶（try_accept）守形状，
    # 真实先行到 2.0 不再拉平段落。供给封顶时合成仍补缺口。
    run_phase(False, [s for s in slack_ladder if s <= 2.0])
    if note_count < select_goal * 0.98:
        run_phase(True, slack_ladder)
    if note_count < select_goal * 0.98:
        run_phase(False, [s for s in slack_ladder if s > 2.0])

    selected.sort(key=lambda c: c.beat)
    events: list[NoteEvent] = []
    for c in selected:
        is_long = id(c) in long_ids
        events.append(NoteEvent(
            time_ms=offset_ms + c.beat * beat_ms,
            beat=c.beat,
            pitches=(c.pitch,),
            strength=float(np.clip(c.strength, 0.0, 1.0)),
            kinds=("long",) if is_long else ("tap",),
            ends=((long_end[id(c)], None),) if is_long else (None,),
            synthetic=c.synthetic,
        ))
    cand_of = {id(ev): c for ev, c in zip(events, selected)}

    # ---- 3b) 长按尾与下一事件的间隔：尾判后同轨（轨道未定，按任意
    # 下一事件保守处理）间隔 <16 分会判成同轨过快。逐格（0.5 拍）
    # 缩短尾巴；缩到最短长按仍冲突时与下一事件比分数留强者——
    # 长按强则删下一事件，下一事件强则取消长按退回 tap。
    # （一律取消长按会把占比压到 cap 的一半以下，E2E 实测 0.065/0.14）
    drop_ids = set()
    for i, ev in enumerate(events):
        if ev.kinds[0] != "long":
            continue
        # 只看尾邻接事件（尾前 0.25 拍内到尾后）：绿条内部的
        # 另一手事件是正常写法，旧版拿「下一事件」当尾后事件，
        # 密段长按被逐格缩尾甚至取消，是绿条总量减半的帮凶。
        # 缩尾后须复查：新尾可能正落到更早的事件上（阶段 6E
        # 尾向上吸附暴露的潜伏 bug）
        end = ev.ends[0][0]
        nxt_ev = None
        while True:
            nxt_ev = next((e for e in events[i + 1:]
                           if id(e) not in drop_ids
                           and e.beat >= end - 0.25 + 1e-9
                           and e.beat > ev.beat + 1e-9), None)
            if nxt_ev is None or nxt_ev.beat - end >= 0.25 - 1e-9:
                break
            # 缩尾不缩进短绿区（<=0.5 拍）：长 sustain 被尾邻接
            # 逐格缩成短绿是短绿过冲来源，宁可比分数留强者
            if end - 0.5 - ev.beat < max(params.min_long_beats,
                                         1.0) - 1e-9:
                break
            end -= 0.5
        if nxt_ev is None:
            continue
        nxt = nxt_ev.beat
        if nxt - end < 0.25 - 1e-9:
            if _score(cand_of[id(ev)]) >= _score(cand_of[id(nxt_ev)]):
                drop_ids.add(id(nxt_ev))
                ev.ends = ((end, None),)
            else:
                ev.kinds = ("tap",)
                ev.ends = (None,)
                long_ids.discard(id(cand_of[id(ev)]))
        else:
            ev.ends = ((end, None),)
    if drop_ids:
        events = [ev for ev in events if id(ev) not in drop_ids]

    # ---- 3c) 长按占比 cap 兜底：实际事件数比目标少时（候选稀疏/
    # 配额形状约束），占比仍可能超 cap，把最弱的长按降回 tap
    long_evs = [ev for ev in events if ev.kinds[0] == "long"]
    while long_evs and len(long_evs) > params.long_ratio_cap * len(events):
        weakest = min(long_evs, key=lambda ev: _score(cand_of[id(ev)]))
        weakest.kinds = ("tap",) + weakest.kinds[1:]
        weakest.ends = (None,) + weakest.ends[1:]
        long_evs.remove(weakest)

    # ---- 4) 双押升级：正拍强事件，间隔约束，占比目标
    # 池扩容（反哺轮 O）：官方双押组含绿条头 21-30%、含粉/方向
    # 4-18%，旧池排除长按头/绿条期间/合成事件，三类组合双押
    # 生成为零、SP 达标率低。现池含绿条头（第二颗 tap，另一手）、
    # 合成事件（打分已含合成惩罚、排序自然靠后）；绿条期间的
    # 单键双押需两手而一手被锁，lane 层会降级，故期间事件仍
    # 排除（锁手双押的完整状态建模留进阶），但绿条头本身与
    # 双绿重叠头的升级不受 in_long 限制。
    # 升级前用实际判定计数硬查峰值窗（贪心阶段的预留权重只是期望）。
    if params.double_ratio > 0:
        _peak_beats.clear()
        _peak_weights.clear()
        for ev in events:
            peak_add([(ev.beat, float(ev.n_notes))])
            if ev.kinds[0] == "long" and ev.ends[0]:
                peak_add([(ev.ends[0][0], 1.0)])
        want = int(round(params.double_ratio * len(events)))
        # 双押池：正拍 + 8 分位。阶段 6E 落点收正拍/乐句重音
        # （调查：官方双押正拍约 75.5%，生成阶段 5 约 70% 且
        # 双押接双押偏多）：排序分加小节头/正拍/乐句头尾
        # （前后间隔 >=1 拍）加分，真实事件恒优先于合成事件
        # （双押身份不落无 onset 证据的补点），且第一遍只升
        # 正拍至配额 78%、余量才放 8 分位。
        _ev_index = {id(ev): i for i, ev in enumerate(events)}

        def _double_score(ev):
            c = cand_of[id(ev)]
            s = _score(c)
            if abs(ev.beat % 4) < 1e-6:
                s += 0.6
            elif abs(ev.beat - round(ev.beat)) < 1e-6:
                s += 0.45
            i = _ev_index[id(ev)]
            gap_before = ev.beat - events[i - 1].beat if i > 0 else 4.0
            gap_after = events[i + 1].beat - ev.beat \
                if i + 1 < len(events) else 4.0
            if gap_before >= 1.0 or gap_after >= 1.0:
                s += 0.3          # 乐句头/尾重音
            return s

        def can_accent(i, ev):
            if not params.protect_runs:
                return True
            left = ev.beat - events[i-1].beat if i else 4.
            right = events[i+1].beat - ev.beat if i+1 < len(events) else 4.
            # Keep quick exchanges single, including the notes at both ends.
            if min(left, right) <= max(.251, .125 * bpm / 60):
                return False
            return not ev.synthetic and not in_long(ev.beat)

        pool = [ev for i, ev in enumerate(events)
                if abs(ev.beat * 2 - round(ev.beat * 2)) < 1e-6 and can_accent(i, ev)]
        pool.sort(key=lambda ev: (ev.synthetic, -_double_score(ev)))
        # 双押按段落倍率档配额：只按强度排序会把双押全堆进
        # 强 onset 段（主歌强/副歌弱时形状反转、副歌局部爆密），
        # 配额按各档池内事件数比例分，档内仍按强度取。
        tier_pool: dict[float, int] = {}
        for ev in pool:
            t = round(float(cand_of[id(ev)].section_mult), 2)
            tier_pool[t] = tier_pool.get(t, 0) + 1
        # 段落倾斜（段落与压力 §8.3）：双押组占比低带->爆发
        # 29%->48%，配额按池比例×倍率^0.5 向高倍率段倾斜，
        # 总量不变只改分配
        _tw = {t: c * max(t, 0.05) ** 0.75 for t, c in tier_pool.items()}
        tier_quota = {t: want * w / max(1e-9, sum(_tw.values()))
                      for t, w in _tw.items()}
        tier_used: dict[float, int] = {t: 0 for t in tier_pool}
        # 小节音符封顶与选事件的 local_cap 同口径：双押第二颗
        # 不许把副歌小节顶过局部 NPS 上限
        bar_notes = np.zeros(n_bars)
        for ev in events:
            bar_notes[min(n_bars - 1, int(ev.beat // 4))] += ev.n_notes
            if ev.kinds[0] == "long" and ev.ends[0]:
                bar_notes[min(n_bars - 1,
                              int(ev.ends[0][0] // 4))] += 1
        doubles: list[float] = []
        n_long_doubles = 0
        n_onbeat_doubles = 0
        onbeat_cap = int(np.ceil(0.76 * want))
        # 三遍：正拍至 76% 配额（官方正拍约 75.5%）-> 反拍
        # 补余量 -> 全池放宽档补量（小节封顶/峰值/间隔全守；
        # 绿条头双押上限官方含绿条头 21-30%）。第二遍只取反拍
        # 防正拍高分候选把正拍占比顶到 90%+ 过冲（60 张实测）
        for mode, relax_tier in (("onbeat", False),
                                 ("offbeat", False),
                                 ("all", True)):
          for ev in pool:
            if len(doubles) >= want:
                break
            if mode == "onbeat" and n_onbeat_doubles >= onbeat_cap:
                break
            if ev.n_notes > 1:
                continue
            if params.protect_runs:
                i = _ev_index[id(ev)]
                # Include both neighbours as the pool is ranked by salience, not time.
                if any(events[j].n_notes > 1 for j in (i-1, i+1) if 0 <= j < len(events)):
                    continue
                if sum(abs(ev.beat - d) < 2.-1e-6 for d in doubles) >= 2:
                    continue
            _is_onbeat = abs(ev.beat - round(ev.beat)) < 1e-6
            if mode == "onbeat" and not _is_onbeat:
                continue
            if mode == "offbeat" and _is_onbeat:
                continue
            tier = round(float(cand_of[id(ev)].section_mult), 2)
            if not relax_tier and tier_used[tier] >= tier_quota[tier] + 0.5:
                continue
            if not relax_tier and ev.kinds[0] == "long" and \
                    n_long_doubles >= 0.30 * want:
                continue
            bar = min(n_bars - 1, int(ev.beat // 4))
            if bar_notes[bar] + 1 > local_cap + 0.5:
                continue
            if any(abs(ev.beat - d) < params.min_double_gap - 1e-9
                   for d in doubles):
                continue
            if ev.kinds[0] != "long" and in_long(ev.beat):
                continue  # 绿条期间单键双押一手被锁必降级，不升
            if not peak_ok([(ev.beat, 1.0)]):
                continue
            peak_add([(ev.beat, 1.0)])
            tier_used[tier] += 1
            bar_notes[bar] += 1
            ev.n_notes = 2
            ev.kinds = (ev.kinds[0], "tap")
            ev.pitches = (ev.pitches[0], None)
            ev.ends = (ev.ends[0], None)
            ev.directions = (None, None)
            ev.end_flicks = (ev.end_flicks[0] if ev.end_flicks
                             else False, False)
            doubles.append(ev.beat)
            if abs(ev.beat - round(ev.beat)) < 1e-6:
                n_onbeat_doubles += 1
            if ev.kinds[0] == "long":
                n_long_doubles += 1

    # ---- 4b) 低难度段落形状封顶（双押升级之后做，否则双押会把
    # 低倍率段密度重新顶过副歌，E2E NORMAL intro 实测）：高倍率段供给不足时（副歌候选
    # 多在 16 分位被细分封顶过滤），配额封顶后低段仍可能比高段密。
    # 按小节倍率分档，以最高倍率档的实际密度为锚，低档密度封顶为
    # 锚×(倍率/最高倍率)×1.15，超额从最弱音符修剪；总量不修到
    # NPS 区间下界以下（形状与总量冲突时保下界）。
    if params.name in ("EASY", "NORMAL") and events:
        def ev_notes(ev):
            return ev.n_notes + (1 if ev.kinds[0] == "long" else 0)

        def ev_bar(ev):
            return min(n_bars - 1, int(ev.beat // 4))

        tier_bars: dict[float, list[int]] = {}
        for b in range(n_bars):
            tier_bars.setdefault(round(float(bar_mult[b]), 2), []).append(b)
        # 锚档：倍率最高且覆盖足够小节的档（防尾杀小段供给异常当锚）
        anchor_mult = max(
            (m for m, bs in tier_bars.items()
             if len(bs) >= max(2, 0.1 * n_bars)),
            default=max(tier_bars))
        anchor_bars = set(tier_bars[anchor_mult])
        anchor_notes = sum(ev_notes(ev) for ev in events
                           if ev_bar(ev) in anchor_bars)
        anchor_density = anchor_notes / (len(anchor_bars) * bar_seconds)
        total_notes_now = sum(ev_notes(ev) for ev in events)
        floor_notes = params.nps_lo * duration_s * 1.02
        if anchor_density > 0:
            # 以 4 小节窗口为单位封顶（同倍率档内局部密度也不许
            # 反超高倍率段：E2E intro 与 verse 同属 0.75 档，档均值
            # 达标但 intro 局部仍比 chorus 密）
            for w0 in range(0, n_bars, 4):
                bars = list(range(w0, min(n_bars, w0 + 4)))
                mult = float(np.median(bar_mult[bars]))
                if mult >= anchor_mult:
                    continue
                cap_density = anchor_density * (mult / anchor_mult) * 1.15
                bar_set = set(bars)
                win_notes = sum(ev_notes(ev) for ev in events
                                if ev_bar(ev) in bar_set)
                excess = win_notes - cap_density * len(bars) * bar_seconds
                if excess <= 0:
                    continue
                # 先删最弱 tap（各减 1 音符）
                taps = sorted(
                    (ev for ev in events
                     if ev_bar(ev) in bar_set and ev.kinds[0] != "long"),
                    key=lambda ev: _score(cand_of[id(ev)]))
                drop = set()
                for ev in taps:
                    if excess <= 0 or total_notes_now - 1 < floor_notes:
                        break
                    drop.add(id(ev))
                    excess -= 1
                    total_notes_now -= 1
                if drop:
                    events = [ev for ev in events if id(ev) not in drop]
                # tap 删不够再降级双押（双押占比本来就低，优先保）
                doubles = sorted(
                    (ev for ev in events
                     if ev_bar(ev) in bar_set and ev.n_notes > 1),
                    key=lambda ev: _score(cand_of[id(ev)]))
                for ev in doubles:
                    if excess <= 0 or total_notes_now - 1 < floor_notes:
                        break
                    ev.n_notes = 1
                    ev.kinds = (ev.kinds[0],)
                    ev.pitches = (ev.pitches[0],)
                    ev.ends = (ev.ends[0],)
                    ev.directions = (None,)
                    ev.end_flicks = (ev.end_flicks[0],)
                    excess -= 1
                    total_notes_now -= 1
                if excess > 0:
                    win_longs = sorted(
                        (ev for ev in events
                         if ev_bar(ev) in bar_set and ev.kinds[0] == "long"),
                        key=lambda ev: _score(cand_of[id(ev)]))
                    for ev in win_longs:
                        if excess <= 0 or total_notes_now - 1 < floor_notes:
                            break
                        ev.kinds = ("tap",) + ev.kinds[1:]
                        ev.ends = (None,) + ev.ends[1:]
                        excess -= 1
                        total_notes_now -= 1

    # ---- 4c) 阶段 5：双押目标跨度 + 绿条轨迹计划（形状封顶后
    # 做，降级过的双押/长按不再带过期计划；只定意图不增删事件，
    # 双押总量与峰值口径不变）
    _pitched = [c.pitch for c in cands
                if not c.synthetic and c.pitch is not None]
    if len(_pitched) >= 20:
        _p_lo, _p_hi = (float(v) for v in np.percentile(_pitched, [10, 90]))
        if _p_hi - _p_lo < 6.0:
            _mid = (_p_lo + _p_hi) / 2
            _p_lo, _p_hi = _mid - 3.0, _mid + 3.0
    else:
        _p_lo, _p_hi = 55.0, 79.0
    _assign_double_spans([ev for ev in events if ev.n_notes > 1],
                         cand_of, params, _p_lo, _p_hi)
    _assign_green_plans(events, cand_of, params, _p_lo, _p_hi)

    # ---- 5) 粉键 / 方向键：乐句结尾 + 高音 + 硬音色打分，占比控制
    total_notes = sum(ev.n_notes + (1 if ev.kinds[0] == "long" else 0)
                      for ev in events)
    flick_want = int(round(params.flick_ratio * total_notes))
    dir_want = int(round(params.slide_ratio * total_notes))
    if flick_want + dir_want > 0:
        pitches = [ev.pitches[0] for ev in events if ev.pitches[0] is not None]
        p_hi = np.percentile(pitches, 75) if pitches else None
        scored_ev = []
        for i, ev in enumerate(events):
            # 池扩容（反哺轮 O）：官方双押组含粉/方向 HARD 4.4%/
            # EX 10.9%/SP 18.4%，旧池排除双押/合成/绿条头，SP
            # 方向键合格池太小只达约七成。现双押的 tap 颗（绿条
            # 头的伙伴颗亦可）与合成事件可转粉/方向，合成打分
            # 扣 0.5 排序靠后；纯绿条单键不转（尾粉另有配额）。
            if ev.kinds[0] == "long" and ev.n_notes == 1:
                continue
            if "tap" not in ev.kinds:
                continue
            c = cand_of[id(ev)]
            nxt = events[i + 1].beat if i + 1 < len(events) else ev.beat + 4
            gap_after = nxt - ev.beat
            if params.protect_runs:
                # Keep a real accent with recovery space after the gesture.
                if ev.synthetic or gap_after < max(.5, .115 * bpm / 60) - 1e-6:
                    continue
                if i and ev.beat-events[i-1].beat < .09 * bpm / 60:
                    continue
            s = 0.0
            if gap_after >= 1.0:
                s += 2.0                      # 乐句结尾
            if abs(ev.beat - round(ev.beat)) < 1e-6:
                s += 0.8                      # 正拍收束
            if p_hi is not None and ev.pitches[0] is not None \
                    and ev.pitches[0] >= p_hi:
                s += 1.0                      # 高单音
            s += 0.8 * c.centroid             # 硬音色
            s += 0.5 * c.strength
            if ev.synthetic:
                s -= 0.5
            scored_ev.append((s, ev, gap_after))
        # 真实事件恒优先于合成（阶段 6E：粉/方向身份不落补点，
        # 合成只在真实池不足以填配额时兜底）
        scored_ev.sort(key=lambda t: (t[1].synthetic, -t[0]))
        placed: list[float] = []
        n_dir = 0
        for s, ev, gap_after in scored_ev:
            if len(placed) >= flick_want + dir_want:
                break
            # 粉键间隔 >=0.5 拍（官方间隔 <1 拍占 27-33%，旧
            # >=1 拍过严）；<1 拍的近距粉键靠打分排序自然稀少
            gap = .75 if params.protect_runs else .5
            if any(abs(ev.beat - p) < gap - 1e-9 for p in placed):
                continue
            # SPECIAL：乐句结尾的高分粉键优先换方向键；方向键
            # 配额 7.5%（官方）单靠高分位不够，剩余名额与方向
            # 键欠额相等时强制换方向键保配额
            slots_left = flick_want + dir_want - len(placed)
            will_dir = dir_want > 0 and n_dir < dir_want and \
                (s >= 2.0 or dir_want - n_dir >= slots_left)
            # 粉键后间隔 >=8 分；方向键放宽到 >=16 分（官方
            # SP 粉/方向后间隔 <0.5 拍占 3.4%，方向键可连发）
            if gap_after < (0.25 if will_dir else 0.5) - 1e-9:
                continue
            # 转双押中的 tap 颗（绿条头伙伴颗在 index 1），
            # 其余颗种类/尾/方向原样保留
            j = ev.kinds.index("tap")
            kinds = list(ev.kinds)
            if will_dir:
                kinds[j] = "slide"
                # 方向按音高分侧：高音右滑、低音左滑（轨道分配再校验半区）
                med = np.median(pitches) if pitches else 0
                p0 = ev.pitches[j] if j < len(ev.pitches) else None
                dirs = list(ev.directions) + [None] * (
                    ev.n_notes - len(ev.directions))
                dirs[j] = "right" if (p0 or med) >= med else "left"
                ev.directions = tuple(dirs)
                n_dir += 1
            else:
                kinds[j] = "flick"
            ev.kinds = tuple(kinds)
            placed.append(ev.beat)

    # ---- 6) 长按尾粉键：尾部落在正拍且后面有呼吸/乐句收尾
    # 配额上限（官方尾粉键/press H 0.2%/EX 0.5%/SP 0.3%，旧
    # 条件不设防、合成供给下曾达 13 倍）：合格者按呼吸长度+
    # 硬音色打分取 top，不超配额
    if params.flick_ratio > 0:
        _TAIL_FLICK_CAP = {"HARD": 0.002, "EXPERT": 0.005,
                           "SPECIAL": 0.003}
        tail_cap = int(round(_TAIL_FLICK_CAP.get(params.name, 0.0)
                             * total_notes))
        tail_cands = []
        for i, ev in enumerate(events):
            if ev.kinds[0] != "long":
                continue
            end_beat = ev.ends[0][0]
            # 尾后呼吸看尾时刻之后的首个事件（绿条内部另一手
            # 事件不算尾后，旧版用下一事件会误杀密段尾粉键）
            nxt = next((e.beat for e in events[i + 1:]
                        if e.beat >= end_beat - 1e-9), end_beat + 4)
            # 尾落在正拍附近、尾后留 >=8 分给松手滑动（滑条判定第四节：
            # 尾带粉键尾后间隔再加一档），且是乐句收尾
            # （尾后呼吸 >=1 拍）或硬音色重音，普通长音尾不带
            c = cand_of[id(ev)]
            if abs(end_beat - round(end_beat)) < 0.26 \
                    and nxt - end_beat >= 0.5 \
                    and (nxt - end_beat >= 1.0 or c.centroid >= 0.65):
                tail_cands.append(
                    (min(nxt - end_beat, 4.0) + c.centroid, ev))
        tail_cands.sort(key=lambda t: -t[0])
        for _s, ev in tail_cands[:tail_cap]:
            ev.end_flicks = (True,) + ev.end_flicks[1:]

    if params.protect_runs and params.name == "SPECIAL":
        # Balance changes in pitch with hand recovery. Missing pitch used to
        # resolve to the median and send every percussion accent to the right.
        _orient_flicks(events)
    return events


def _orient_flicks(events):
    accents = [e for e in events if "slide" in e.kinds]
    if not accents:
        return
    pitches = [p for e in events for p in e.pitches if p is not None]
    center = float(np.median(pitches)) if pitches else 0.
    last = None
    for i in range(0, len(accents), 2):
        pair = accents[i:i+2]
        pitch = [next((p for p in e.pitches if p is not None), center) for e in pair]
        delta = pitch[0] - (pitch[1] if len(pair) > 1 else center)
        direction = "right" if delta > 0 else "left"
        if abs(delta) < 1.0 or (i and pair[0].beat - accents[i-1].beat <= 1.0):
            direction = "right" if last == "left" else "left"
        for e in pair:
            dirs = list(e.directions)
            dirs[e.kinds.index("slide")] = direction
            e.directions = tuple(dirs)
            last = direction
            direction = "right" if last == "left" else "left"


def chart_stats(events, duration_s):
    """验收统计：NPS 与类型占比（长按头尾各计 1，与官方计数口径一致）。"""
    notes = sum(ev.n_notes + sum(1 for k in ev.kinds if k == "long")
                for ev in events)
    kinds = [k for ev in events for k in ev.kinds]
    return {
        "events": len(events),
        "notes": notes,
        "nps": notes / duration_s if duration_s else 0.0,
        "double_ratio": (sum(1 for ev in events if ev.n_notes > 1)
                         / max(1, len(events))),
        "flick_ratio": kinds.count("flick") / max(1, notes),
        "slide_ratio": kinds.count("slide") / max(1, notes),
        "long_ratio": kinds.count("long") / max(1, len(events)),
        "end_flicks": sum(1 for ev in events if any(ev.end_flicks)),
        "synthetic_events": sum(1 for ev in events if ev.synthetic),
        "synthetic_ratio": (sum(1 for ev in events if ev.synthetic)
                            / max(1, len(events))),
        # 阶段 5 计划口径（实际落位以 reshape 后谱面为准）
        "double_span_plan": {
            "near": sum(1 for ev in events
                        if ev.double_span is not None and ev.double_span <= 2),
            "mid": sum(1 for ev in events if ev.double_span == 3),
            "big": sum(1 for ev in events
                       if ev.double_span is not None and ev.double_span >= 4),
        },
        "green_plan": {
            shape: sum(1 for ev in events
                       if ev.trajectories and ev.trajectories[0]
                       and ev.trajectories[0].get("shape") == shape)
            for shape in ("straight", "relay", "slide", "step",
                          "fold", "zigzag", "hidden_arc")
        },
    }
