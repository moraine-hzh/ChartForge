"""ChartForge 轨道分配优化器：Viterbi 动态规划。

输入量化后的音符事件（同一时刻 1 个或 2 个音符），输出每个音符的轨道与用手。
状态 = (左手位置, 右手位置, 上一手, 距上次双押拍数, 左手锁, 右手锁)；
手只在击打时移动，位置即上次击打的轨道（-1 表示尚未用过）。
转移枚举本事件的全部合法分配，代价见 CostWeights。

音符种类（Event.kinds，与 pitches 一一对应，缺省全 tap）：
- "tap" 单键；"flick" 粉键（任意方向滑，HARD 起；EASY/NORMAL 降为 tap）；
- "long" 长按/滑条：Event.ends[i] = (end_beat, end_lane 或 None)，
  击打的手被锁定到 end_beat，期间只能另一只手打点（一手锁绿条另一手打点）；
  end_flicks[i]=True 表示尾带粉键，松手后同手立刻再打有回收惩罚；
- "slide" 方向滑键（SPECIAL 特有，与内部 JSON/evaluate/预览器的 type 名一致；
  输入兼容旧名 "directional"，输出 kinds 一律 "slide"）：
  Event.directions[i]="left"/"right"，左滑只能 lane 0-2、右滑只能 lane 4-6
  （中间轨不放），同侧手优先；
  非 SPECIAL 降为 flick（HARD）或 tap（EASY/NORMAL）并标记 demoted。
双押可混合种类（绿条+单点、双绿条、蓝+粉等）；双押期间一只手被长按锁住时
自动降为单键（保留哪颗由 DP 按丢弃代价决定，长按丢弃代价最高）；
双手都被锁时事件无法击打，输出 dropped=True 的空分配（生成器应避免这种谱面）。

硬约束（来自《官方写谱配置规律》）：
- 不交叉手：左手位置恒 <= 右手位置；双押两键不相邻、不交叉。
- EASY 只用 lane 1-5（官方 0/6 轨 0%、中轨约 1%，目标分布
  压到 1/2/4/5 轨）、无双押、无粉键；NORMAL 不生成粉键。
- 双押只在正拍（beat 为整数）；非正拍双押自动降为单键（除非参数放行）。
- 长按锁定期间另一只手不打长按头所在轨（与 evaluate_chart 的
  「长按未结束同轨来音」违规判定对齐；官方谱一手锁绿条时另一手同轨
  打点不常见。滑条中途轨迹未建模，两边都不查）。
- 长按尾邻接（重罚，见 CostWeights.tail_*）：尾是判定事件，尾时刻
  同轨/相邻轨来音会被 evaluate 判「同轨同时两个音符」/「双押相邻轨」
  （松手再按不可打），尾前/尾后 <8 分同轨来音判纵连。状态里保留
  尾记忆（tail = (until_q, end_lane)）到尾后 8 分，释放锁手不丢；
  用重罚而非硬禁，方向滑键等无合法轨时不至于整颗丢弃。
- 同轨纵连硬禁（口径与 evaluate_chart.playability_checks 对齐）：
  状态带最近按下历史 recent=((lane, beat, run), ...)，转移时按
  档位过滤候选——EASY/NORMAL/HARD 同轨按下间隔 <0.5 拍（8 分）
  一律禁止；EXPERT/SPECIAL 间隔 <0.25 拍（16 分）禁止、间隔
  <0.5 拍的同轨连打最多 3 连（run<=3）。长按尾带粉键是按下事件，
  尾前（锁未到期）与尾后（到期并入 recent）同等受禁。硬禁只改轨
  不删音：候选全被禁时才逐级降双押/丢弃（数学上不可行密度才发生，
  如 0.5 拍内 8 颗单键挤 7 轨），丢弃代价已抬高保事件数。
- EASY/NORMAL 轨道分布均衡：单轨占比上限约 35%、无空洞轨。
  主机制是音高分位数映射：音高先过全曲经验 CDF 再按目标分布
  的逆 CDF 落到目标轨，纯排名（alpha=1，不与线性映射混合）——
  混合时双峰音高（质心伪音高低/高两簇）在中位排名处线性目标
  从最左跳到最右，混合目标整段跳过中间轨；音高集中时线性项
  又把目标收缩到中轨堆积。纯排名下目标轨分布恒贴目标分布，
  只保留音高先后次序。目标分布按官方 130 张中位数（阶段 5
  整合校准）：EASY 只用 1/2/4/5 轨各约 25%、中轨约 1%
  （0/6 轨 0%），即 lanes=(1..5) 上 (24.5,24.5,1,25,25)%；
  NORMAL 7 轨 (14.1,17.9,17.2,1,16.6,18,15.2)%——低档中轨
  目标约 1%，不是阶段 4 的中轨堆积分布。
  目标轨代价不按音高可靠性打折（pitch_scale 固定约 1.3）：
  旧版伪音高时打折到约 0.4/轨，弱于左右交替奖励（0.8）与
  位移代价，DP 退化为双手各守一轨交替打（左手守 <=2、右手
  守 >=4），中间轨无人守形成空洞（实测 lane3=0），或双手
  同守中轨堆到 42%。无音高音符跟随正弦游走中心铺开（有
  分位数目标时也作无音高音符的后备偏好）。分位数/游走后
  仍超上限或有空洞（占比 < 目标一半）才跑小步长偏置迭代
  重跑 DP（占比超目标的轨变贵、空洞轨变便宜，步长小防
  bang-bang 双手整体翻家造新空洞，最多 balance_iters 轮，
  按「超限+空洞缺口、与目标 MSE」保留最优）。伪音高靠
  DifficultyParams.pitch_reliability 显式告知，或在非自适应
  映射下按「音高恰等于映射上下界的堆积比例」自动识别
  （chart.py 质心映射把伪音高 clip 到 [lo,hi]，约两成恰落
  边界；真实 pyin 音高不会恰等于分位数边界），可靠性只
  微调偏置步长。EXPERT/SPECIAL/HARD 不做均衡，分布不受影响。
滑条节点规则（《制谱知识-滑条判定》第四节核对回填，参数在
DIFFICULTIES 唯一参数表的 DifficultyParams 滑条字段，均为推论值留开关）：
- 节点最小间隔：EASY/NORMAL >=1 拍、HARD >=8 分、EXPERT/SPECIAL >=16 分
  （24 分节点只许少量点缀、32 分不碰）。本层长按只有头/尾两个可见
  节点，间隔即长按时长，生成层 min_long_beats 已逐档满足；外部输入
  的过短长按 lane 选择改不了，由 slider_report 报违规。
- 横向速度：|Δ轨| 先扣 1 轨 hitbox 缓冲再除以 Δ拍，中段上限
  HARD <=2、EXPERT <=4、SPECIAL <=6 轨/拍（EASY/NORMAL 文档未给，
  按单调补 1.0/1.5）；尾段再收一档（tail_slide_speed）。本层只有
  头->尾一段、即尾段，超限按 CostWeights.slide_speed 重罚，DP 会把
  头轨挪近尾轨；end_lane=None（直条）速度为 0。
- 尾后同手首音间隔 >=8 分（EXPERT/SPECIAL 可放宽到 16 分、同轨除外
  仍 >=8 分），绿条首尾同手相接 >=16 分（EASY/NORMAL >=8 分），
  尾带粉键再加 16 分一档。尾记忆带手与 end_flick，超限重罚；
  双押紧跟尾时同手那颗不可避免，只罚不降级。
- 单条可见节点数 <=8（SPECIAL <=12）：本层恒为 2，slider_report 核。
- 双绿条并行节点时刻尽量错开、曲线隐藏节点只磨圆不改道：本层不生成
  中间/隐藏节点，双绿条同拍头/尾由 slider_report 报同步警告；
  生成层长按互不重叠，正常管线不产生双绿条。
软代价：音高映射偏好（高音靠右；映射范围默认按全曲音高 5/95 分位数
自适应，避免音域整体偏高/偏低时轨道挤到一侧饱和）、左右手交替奖励、同轨连打惩罚
（间隔 < 8 分时）、大跳惩罚（位移平方 + 超速惩罚）、粉键后同手回收惩罚、
长按期间另一手快打的密度惩罚。音高缺失（pitches 为空或含 None）时退化为
中间偏好 + 避免同轨重复 + 轻微游走奖励，不会塌缩到同一轨反复打。
只依赖 numpy（核心是纯 Python 字典 DP，numpy 用于音高归一化等辅助）。

阶段 5 轨道写法改造（HARD/EXPERT/SPECIAL，强度见 _STAGE5_STRENGTH；
EASY/NORMAL 强度 0，分布改由官方目标分布的均衡机制定，见上）：
用户实测问题是右半边压力大、单手闲置、纵连太多、交互/位移没学到。
官方 130 张中位数：左右比 EX 0.995/SP 0.990 近均衡，中轨占比
EASY/NORMAL/HARD 约 1%、EX 4.8%/SP 4.3%，两侧单轨各约
14-18% 近均匀，EASY 只用 1/2/4/5 轨；同轨 <=0.5 拍对占比
HARD 3.8%/EX 7.9%/SP 10.6%、<=0.25 拍约 0，4 拍窗单侧独占
EX 0.4%/SP 0.2%，交替率约 73-75%。
阶段 4 生成谱（60 张）对照：右三轨约 49%、左三轨约 33%、中轨约
19%、0.5 拍同轨重复 23%–25%、平均位移约 1.6、侧互换约 23%。
即手数本身均衡（交替奖励已生效），偏的是空间分布：音高线性映射
把音符堆在中右、双手守家小步挪。改造四项（参数集中在 CostWeights
新增字段与 _STAGE5_* 常量，按官方 130 张中位数校准（整合 F）；
新字段全置 0 即逐音复现阶段 4 行为，可作 A/B 基线）：
1) 双手/侧负载均衡：状态带衰减侧负载差 load_q（左三轨记左负载、
   右三轨记右负载、中轨不记，事件级泄漏积分、量化步 4 钳 ±8
   共 5 档以控状态数），超出死区后按平方惩罚（滑动窗口左右
   负载差）；
   另静态先验：中轨代价按档（HARD 中轨目标约 1% 故代价高于
   EX/SP 的约 4.5% 目标）+ 内侧轨加价/边轨补贴（左侧补贴
   更大，补音高映射右偏造成的 lane0 偏低）+ 手侧亲和
   （左手打右半/右手打左半按越界轨数罚），把分布拉向官方
   「两侧均匀、中轨少用、左手守左右手守右」。
2) 交互奖励：状态带左右交替连段 streak，连续交替的额外奖励
   递减封顶（不强迫全程交替）；跨手位移奖励（位移 >1 轨部分）
   与左右侧互换奖励，按密度缩放（稀疏段弱、密段强）。
3) 纵连配额（软，远低于硬禁上限）：recent 历史保留窗扩到含
   恰 0.5 拍，同轨重复按间隔分级罚——<0.5 拍 1.4、恰 0.5 拍
   1.15，连打链越长罚越重（升级借硬禁 run 计数近似，省状态）；
   相邻单键同轨且间隔 >0.5 拍另罚 0.25–0.3（同音高重复减半）。
   硬禁口径不变。
4) 位移分级：同手位移 ≥3 轨在原平方项外再加分级惩罚
   （(dist-2)^2，密段全额、稀疏段打折）；跨手大位移不罚反奖
   （见 2），与官方「交互大位移、同手小步」写法对齐。

阶段 6 轨道质量修复（遗留 D，60 张生成谱中位数对官方 130 张）：
诊断发现纵连/左右偏的主因不在配额强度而在记账口径——纵连
指标按全部按下计，旧 DP 只记事件头：非粉尾压不入纵连历史
（尾后/尾前恰 0.5 拍同轨来音免费，尾->单纵连约官方 10 倍）、
严格档 run 恒 1 使 0.5 拍纵连链永不升级、绿条尾压不入侧
负载（绿条约 75% 锁左手、尾压不入账，左右比左偏 1.06-1.12）、
双押 delta=0 时负载泄漏擦除记忆。修复：尾压全部进 recent
（配额加倍、硬禁仍只认头/尾粉）、run05/run_fast 双计数、
绿条侧负载头尾各计 4、双押不泄漏、交替奖励分档缩放
（_ALT_SCALE：NORMAL 加强、H/EX/SP 收）、同手回原轨罚 +
位移恰 2 轨奖（位移 0 占比曾 25-59% vs 官方 16-35%）、
H+ 轨道先验与 E/N 分开、近同时事件（<0.05 拍）按双押口径
守卫。结果：纵连五档 0/0/1.8/3.8/4.9%（官方 0/0/3.7/7.7/
10.5%，阶段 5 为 0/0.5/10.7/10.8/9.7%，含上游短绿/双押
修复的共同作用）、交替 0.70/0.78/0.74/0.74/0.73（官方
0.68/0.81/0.75/0.74/0.73）、左右比 0.998-1.023、位移
0.57/0.86/1.00/1.14/1.11（官方 0.68/0.98/1.05/1.19/1.19）。
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from itertools import permutations

import numpy as np

LANES = 7
HAND_L, HAND_R, HAND_BOTH, HAND_NONE = 0, 1, 2, 3
KINDS = ("tap", "flick", "long", "slide")
KIND_ALIASES = {"directional": "slide"}   # 旧名（note_select 等上游）-> 内部格式名
# 丢弃/降级代价抬高：纵连硬禁下宁可改远轨也不丢音（保事件数），
# 只有候选全被硬禁/锁手时 tier 机制才被迫降级/丢弃。
_DROP_COST = {"long": 20.0, "slide": 12.0, "flick": 12.0, "tap": 8.0}
_BEAM_MARGIN = 4.0   # DP 每步保留距最优代价此裕度内的状态（阶段6：5.0->4.0，尾压入账后状态变多，裕度收一档保性能，900 事件代价涨幅 <2%）
_SOFT_STATE_KEEP = 3  # 同位置/锁/尾保留的 recent/load/streak 组合数（阶段 5）


@dataclass
class Event:
    time_ms: float
    beat: float                      # 拍数，正拍为整数
    n_notes: int = 1                 # 1 单键 / 2 双押（上游决定，优化器只分配轨道）
    pitches: tuple = ()              # MIDI 音高，长度 = n_notes，可空、可含 None
    strength: float = 1.0            # onset 强度 0-1（暂未进代价，保留接口）
    kinds: tuple = ()                # 每颗音符种类，缺省全 "tap"
    ends: tuple = ()                 # long 的 (end_beat, end_lane|None)，其余 None
    directions: tuple = ()           # slide 的 "left"/"right"，其余 None
    end_flicks: tuple = ()           # long 尾是否带粉键
    # 阶段 5 计划透传（note_select 定，reshape 落位；本层 DP 不读，
    # 只保证 adapters/编排层不丢字段）：双押目标跨度 + 绿条轨迹计划
    double_span: int | None = None
    trajectories: tuple = ()         # 与 kinds 等长，long 处计划 dict/None


@dataclass
class DifficultyParams:
    # Set by public Studio/MCP. Legacy library mode releases on the tail beat.
    tail_inclusive: bool = field(default=False, kw_only=True)
    name: str = "EXPERT"
    lanes: tuple = (0, 1, 2, 3, 4, 5, 6)
    allow_double: bool = True
    allow_offbeat_double: bool = False
    allow_flick: bool = True
    allow_directional: bool = False
    min_double_gap_beats: float = 1.0   # 相邻双押最小间隔（拍）
    pitch_midi_lo: float = 55.0         # 音高映射范围：lo->最左允许轨
    pitch_midi_hi: float = 79.0         # hi->最右允许轨
    adaptive_pitch: bool = True         # 按全曲音高分位数重定 lo/hi（样本够时）
    # 滑条节点规则（制谱知识-滑条判定第四节，推论值留开关；默认 EXPERT 档）
    min_node_gap_beats: float = 0.25    # 相邻可见节点/头尾最小间隔（拍）
    max_slide_speed: float = 4.0        # 中段横向速度上限（轨/拍，扣 1 轨缓冲后）
    tail_slide_speed: float = 2.0       # 尾段横向速度上限（比中段收一档）
    tail_gap_beats: float = 0.25        # 尾后同手首音最小间隔（拍，同轨另按 8 分）
    green_gap_beats: float = 0.25       # 绿条首尾同手相接最小间隔（拍）
    max_visible_nodes: int = 8          # 单条绿条可见节点数上限
    pitch_reliability: float = 1.0      # 1=真实音高；0=质心伪音高/缺席（均衡加大）
    balance_targets: tuple = ()         # 各轨目标占比（与 lanes 等长）；空=按档位默认

    @property
    def allow_slide(self) -> bool:      # allow_directional 的新名别名
        return self.allow_directional


@dataclass
class CostWeights:
    w_pitch: float = 0.85       # |lane - 音高目标轨|（反哺 O：1.0->0.85，与交替奖励联动，音高序列同侧连段不再压死交替）
    w_move: float = 0.12        # 手位移（每轨）（阶段6：0.20->0.12，位移均值仍全档低 14-38%；大跳尾部由 w_jump/w_same_jump 压）
    w_jump: float = 0.38        # 位移平方项，大跳额外惩罚（阶段6：0.55->0.38，官方位移>=3 占 3-4%、生成仅 1-3%）
    w_speed: float = 2.0        # 超过舒适手速（轨/秒）的部分
    comfy_speed: float = 14.0   # 舒适手速 轨/秒
    alternation_bonus: float = 1.0    # 与上一手不同（交替）奖励（反哺 O：0.8->1.0）
    w_side_alt: float = 1.0     # 相邻单键轨道侧别交替奖励（反哺 O 新增：交替率指标按轨道侧别算而非手别，旧奖励只奖换手；同侧另罚 0.5×）
    same_hand_fast: float = 1.2       # 同手连打且间隔 <8 分的惩罚
    same_lane_fast: float = 2.5       # 同轨连打且间隔 <8 分的惩罚（纵连）
    center_bias: float = 0.05   # 无音高时轻微偏好中间轨
    double_gap_penalty: float = 3.0   # 双押间隔不足最小拍数
    repeat_lane_no_pitch: float = 0.6  # 无音高时同轨重复惩罚（防塌缩）
    repeat_hand_lane_no_pitch: float = 0.5  # 无音高时同手回自己上次轨道惩罚（防两轨摆动）
    walk_bonus_no_pitch: float = 0.15  # 无音高时相邻轨游走奖励
    flick_recovery: float = 1.0       # 粉键/方向键后 <8 分同手再打惩罚
    tail_flick_recovery: float = 1.0  # 长按尾粉键松手后同手立刻再打惩罚
    tail_adjacent: float = 20.0       # 长按尾时刻同轨/相邻轨来音（evaluate 违规，重罚）
    tail_same_lane: float = 20.0      # 长按尾前/尾后 <8 分同轨来音（纵连，重罚）
    lock_density: float = 0.5         # 一手锁长按时另一手 <8 分快打惩罚
    wrong_side_hand: float = 1.0      # 方向滑键用异侧手惩罚
    slide_cross: float = 1.5          # 滑条尾轨越过另一手当前位置惩罚
    slide_speed: float = 20.0         # 滑条尾段横向速度超限（每超 1 轨/拍，重罚）
    # 尾后同手首音/绿条相接间隔不足：重罚但低于 tail_adjacent/
    # tail_same_lane——尾时刻双押同手那颗不可避免，宁可远轨同手
    # 也不许落到尾轨±1 造成判定冲突
    tail_gap: float = 10.0
    balance_iters: int = 8          # EASY/NORMAL 分布均衡迭代轮数（0=关）
    balance_step: float = 2.0       # 均衡偏置更新步长（占比差 -> 代价）（反哺 O 试过 3.5：bang-bang 振荡，回调）
    balance_max_share: float = 0.35  # 单轨占比上限，达标即停迭代
    # 阶段 5 轨道写法（HARD/EX/SP，见模块 docstring；全置 0 复现阶段 4）
    w_side_load: float = 1.0        # 滑动窗口左右侧负载差惩罚倍率
    w_alt_streak: float = 0.7       # 左右交替连段额外奖励（递减封顶）（反哺 O：0.5->0.7）
    w_same_lane_quota: float = 1.0  # 纵连软配额惩罚倍率（分级见 _QUOTA_*）
    w_same_jump: float = 0.18       # 同手位移 >=3 轨分级惩罚（(dist-2)^2 系数）
    w_same_hand_repeat: float = 0.55  # 同手回自己上次轨道惩罚（阶段6：生成同手位移0占比 25-59% vs 官方 16-35%，守家是位移偏低主因）
    w_same_hand_disp2: float = 0.12   # 同手位移恰 2 轨奖励（官方位移>=2 占 23-33%，生成 15-24%）
    w_cross_disp: float = 0.40      # 跨手位移 >1 轨部分每轨奖励（上限 3 轨）（反哺 O：0.18->0.30）
    w_side_switch: float = 0.35     # 相邻单键左右侧互换奖励（反哺 O：0.25->0.35）
    w_center_lane: float = 1.0      # 轨道分布先验倍率（中轨/内侧/边轨，见 _CENTER_LANE_COST/_LANE_PRIOR）
    w_hand_side: float = 0.28       # 手打对侧半区每越界 1 轨惩罚


# 阶段 5 参数（130 张官方谱中位数校准，阶段 5 整合 F）。
# 强度逐档缩放全部新项；EASY/NORMAL 分布由均衡目标分布定
# （见 _BALANCE_TARGETS，中轨目标约 1%），但侧负载/交替连段/
# 纵连配额仍须开（强度 0 时实测交替率仅约 0.32-0.41，官方
# 0.68-0.81），取 0.6 不压过均衡偏置。
_STAGE5_STRENGTH = {"EASY": 0.9, "NORMAL": 1.0, "HARD": 0.9,
                    "EXPERT": 1.0, "SPECIAL": 1.0}  # 反哺 O：E/N 0.6 时交替率仅 0.44/0.40（官方 0.68/0.81），提到 0.9/1.0
# 中轨静态代价：官方中轨占比 HARD 1.4%、EXPERT 4.8%、
# SPECIAL 4.3%——低档中轨目标约 1%、EX/SP 约 4.5%，故 HARD
# 代价须高于 EX/SP（旧值按难度单调外推把方向弄反了）。
_CENTER_LANE_COST = {"EASY": 1.90, "NORMAL": 1.90, "HARD": 2.80,
                     "EXPERT": 1.80, "SPECIAL": 2.00}  # 阶段6再上调（同手重复罚把音符推向中轨，子集实测中轨 H 3.8%/EX 6.0%/SP 6.0% vs 官方 1.4/4.8/4.3%）
# 两侧单轨先验偏移（官方各轨近均匀：边轨约 14%、1/5 轨约
# 17%、2/4 轨约 16%，中轨代价单独见上）：内侧加价、边轨补贴。
# 左侧补贴大于右侧：音高映射整体偏右，C 版实测 lane0 占比
# 仅约 8.7%（官方约 14.5%），对称先验补不回左边缘轨。
# 整合 F 首轮 60 张实测 EX lane0 17.5%/lane2 12.2%/左右比
# 1.034、SP lane1 19.1%，补贴过头，左三轨整体回调一档；
# HARD 中轨实测 3.3%（目标 1.4%）、SP 5.8%（目标 4.3%），
# 中轨代价相应上调。
_LANE_PRIOR = {0: -0.12, 1: -0.05, 2: 0.18, 4: 0.25, 5: -0.08, 6: -0.25}  # 反哺 O A/B：lane0 冲到 20%+、左右比 1.11-1.15，左补贴回调（E/N 用，均衡目标另行兜底）
# 阶段 6：H/EX/SP 实测 lane0 15.7-18.8%（官方约 14.5%）、lane6
# 10.9-12.9%（官方约 14.5%）、lane2 13.7-16.6%（官方约 16%）——
# 双押左端锚低轨 + 绿条锁左手把左边缘顶高，旧补贴方向反了：
# H+ lane0 改加价、lane2 降价、lane6 加大补贴。E/N 分布由均衡
# 目标定且实测近官方，不动（prior_scale 放大下改动会造空洞）。
_LANE_PRIOR_HARD = {0: 0.04, 1: -0.16, 2: 0.16, 4: 0.28, 5: -0.08, 6: -0.40}
# 交替奖励分档缩放（阶段 6）：H/EX 交替率 0.79 过冲官方 0.74-0.75，
# NORMAL 0.67 低于官方 0.81（分位数音高目标强、侧别奖励被减半）——
# 一刀切权重必然一头过冲一头不足，按档缩放 alternation/streak/侧别。
_ALT_SCALE = {"EASY": 1.30, "NORMAL": 2.30, "HARD": 0.40,
              "EXPERT": 0.05, "SPECIAL": 0.15}  # 60张实测 EX/SP 交替仍过冲 0.02-0.03，再收一档
_SIDE_ALT_FACTOR = {"EASY": 0.75, "NORMAL": 1.0, "HARD": 0.45,
                    "EXPERT": 0.35, "SPECIAL": 0.35}
# 同手重复罚分档（E/N 位移偏低最甚、守家最重）
_REPEAT_SCALE = {"EASY": 1.9, "NORMAL": 1.35, "HARD": 1.0,
                 "EXPERT": 1.0, "SPECIAL": 1.0}
# 纵连配额分档倍率（官方纵连 H 3.8%/EX 7.9%/SP 10.6%，HARD 最严）
_QUOTA_MULT = {"HARD": 1.2, "EXPERT": 0.85, "SPECIAL": 0.75}  # 阶段6：尾压入账+上游短绿修复后纵连降到官方以下，放松配额让同音纵连回到官方量级
# 侧负载：左/右三轨记 ∓4，中轨不记；事件级泄漏积分
# load' = 量化步4(0.85*load + delta)，稀疏段再按拍衰减。
# 只留 -8/-4/0/4/8 五档：状态数实测细量化会让 DP 慢 7 倍。
_LOAD_CLAMP = 8
_LOAD_DEADBAND = 4  # 阶段6：死区 4（约一音负载差不罚，孤立绿条 delta=8 不被推去中轨；试过量化步2，DP 慢 2.3 倍）
_LOAD_PHI = 0.050       # 惩罚系数（阶段6：尾压计入+双押不泄漏+死区4）：负载差 8 -> 0.80/音，死区内不罚
_LOAD_LEAK = 0.90       # 每事件泄漏因子（阶段6：0.85->0.90 拉长窗口，左右比是全谱量、短窗纠不了系统性左偏；双押/中轨 delta=0 不泄漏，见转移处）
_LOAD_DECAY = 0.7       # 间隔超过 0.5 拍部分每拍再衰减
# 纵连软配额分级（官方：<0.5 拍重复 0%–2.6%、0.5 拍 6%–9%）：
# 每颗重复音都付费，占比自然被压到配额量级；连打链越长越贵。
_QUOTA_FAST = 2.2       # 同轨间隔 <0.5 拍（仅 EX/SP 合法区）（反哺 O：1.4->2.2，生成纵连约官方 1.4-2 倍）
_QUOTA_GAP05 = 1.4      # 同轨间隔恰 0.5 拍（反哺 O 1.15->1.8，阶段6回落 1.4：配额完整入账后 1.8 过压）
_QUOTA_GAP1 = 0.3       # 相邻单键同轨且间隔 (0.5, 1] 拍
_QUOTA_RUN_ESC = 1.2    # 连打链每多一连的追加惩罚（借硬禁 run 近似）（反哺 O：0.9->1.2）
_QUOTA_CONSEC_SPARSE = 0.25  # 相邻单键同轨且间隔 >1 拍（同音高减半）


# 难度参数表（本层唯一参数表）：与 note_select.DIFFICULTIES（占比/NPS）
# 逐档对应（双押间隔/粉键/方向键开关一致），改一处须同步另一处。
# 滑条字段按制谱知识-滑条判定第四节：节点间隔 E/N>=1 拍、H>=8 分、
# EX/SP>=16 分；中段速度 H<=2、EX<=4、SP<=6 轨/拍（E/N 单调补齐），
# 尾段收一档；尾后同手间隔 E/N/H>=8 分、EX/SP>=16 分；绿条相接
# E/N>=8 分、其余 >=16 分；可见节点 <=8（SP<=12）。
DIFFICULTIES = {
    "EASY": DifficultyParams(
        "EASY", lanes=(1, 2, 3, 4, 5), allow_double=True,
        allow_offbeat_double=True,
        allow_flick=False, min_double_gap_beats=2.0,
        min_node_gap_beats=1.0, max_slide_speed=1.0, tail_slide_speed=0.75,
        tail_gap_beats=0.5, green_gap_beats=0.5),
    "NORMAL": DifficultyParams(
        "NORMAL", allow_offbeat_double=True,
        allow_flick=False, min_double_gap_beats=1.0,
        min_node_gap_beats=1.0, max_slide_speed=1.5, tail_slide_speed=1.0,
        tail_gap_beats=0.5, green_gap_beats=0.5),
    "HARD": DifficultyParams(
        "HARD", allow_offbeat_double=True, min_double_gap_beats=0.5,
        min_node_gap_beats=0.5, max_slide_speed=2.0, tail_slide_speed=1.5,
        tail_gap_beats=0.5, green_gap_beats=0.25),
    "EXPERT": DifficultyParams(
        "EXPERT", allow_offbeat_double=True, min_double_gap_beats=0.5,
        min_node_gap_beats=0.25, max_slide_speed=4.0, tail_slide_speed=2.0,
        tail_gap_beats=0.25, green_gap_beats=0.25),
    "SPECIAL": DifficultyParams(
        "SPECIAL", allow_directional=True, allow_offbeat_double=True,
        min_double_gap_beats=0.5,
        min_node_gap_beats=0.25, max_slide_speed=6.0, tail_slide_speed=4.0,
        tail_gap_beats=0.25, green_gap_beats=0.25, max_visible_nodes=12),
}


@dataclass
class Assigned:
    time_ms: float
    beat: float
    lanes: tuple        # 长度 0/1/2，升序（0 = dropped）
    hands: tuple        # 与 lanes 对应，HAND_L/HAND_R
    demoted: bool = False   # 双押被降为单键，或种类被降级
    kinds: tuple = ()       # 与 lanes 对应（降级后的实际种类，方向滑键为 "slide"）
    directions: tuple = ()
    ends: tuple = ()
    end_flicks: tuple = ()  # 与 lanes 对应，long 尾是否带粉键（其余 False）
    dropped: bool = False   # 双手都被长按锁住，整事件无法击打
    # 阶段 5 reshape 落位后的绿条轨迹，与 lanes 等长：long 处
    # {shape, nodes=[(beat, lane, hidden), ...]}（lane 可为小数、
    # 中间节点可 hidden），其余 None；assign_lanes 本身不产轨迹，
    # 由 generator_skeleton.reshape_doubles_and_greens 写入
    trajectories: tuple = ()


def _adaptive_pitch_range(events, params: DifficultyParams) -> DifficultyParams:
    """按全曲音高 5/95 分位数重定映射范围，避免音域整体偏高/偏低时
    固定 55-79 映射饱和、轨道挤到一侧（E2E 实测 lane6 占 36-43%）。
    样本 <8 个音高时保持固定范围；跨度至少 12 半音防窄音域过度放大。"""
    if not params.adaptive_pitch:
        return params
    pitches = [p for ev in events for p in ev.pitches if p is not None]
    if len(pitches) < 8:
        return params
    lo, hi = np.percentile(pitches, [5, 95])
    span = max(float(hi - lo), 12.0)
    center = (float(lo) + float(hi)) / 2.0
    return replace(params, pitch_midi_lo=center - span / 2.0,
                   pitch_midi_hi=center + span / 2.0)


def _pitch_target(pitch, params: DifficultyParams) -> float:
    lo, hi = params.lanes[0], params.lanes[-1]
    t = (pitch - params.pitch_midi_lo) / max(1e-6, params.pitch_midi_hi - params.pitch_midi_lo)
    t = 0.0 if t < 0.0 else 1.0 if t > 1.0 else t
    return lo + t * (hi - lo)


def _notes(ev: Event, params: DifficultyParams):
    """规范化本事件音符：返回 (notes, forced_demoted)。
    note = dict(kind, pitch, end, direction, end_flick)。"""
    n = max(1, min(2, ev.n_notes))
    forced = ev.n_notes > 2
    def pick(seq, i, default=None):
        return seq[i] if i < len(seq) else default
    notes = []
    for i in range(n):
        kind = pick(ev.kinds, i, "tap") or "tap"
        kind = KIND_ALIASES.get(kind, kind)
        if kind not in KINDS:
            raise ValueError(f"未知音符种类 {kind!r}")
        direction = pick(ev.directions, i)
        if kind == "slide":
            if direction not in ("left", "right"):
                raise ValueError("slide 必须给 directions left/right")
            if not params.allow_directional:
                kind = "flick" if params.allow_flick else "tap"
                direction = None
                forced = True
        if kind == "flick" and not params.allow_flick:
            kind = "tap"
            forced = True
        end = pick(ev.ends, i)
        if kind == "long":
            if end is None or end[0] <= ev.beat:
                raise ValueError("long 必须给 ends=(end_beat>beat, end_lane|None)")
            if end[1] is not None and end[1] not in params.lanes:
                raise ValueError(f"end_lane {end[1]} 不在允许轨 {params.lanes}")
        notes.append({"kind": kind, "pitch": pick(ev.pitches, i),
                      "end": end if kind == "long" else None,
                      "direction": direction,
                      "end_flick": bool(pick(ev.end_flicks, i, False))})
    return notes, forced


def _lane_allowed(note, lane, params):
    if note["kind"] == "slide":
        return lane <= 2 if note["direction"] == "left" else lane >= 4
    return lane in params.lanes


def _static_cost(note, lane, hand, params, w: CostWeights,
                 lane_bias=None, pitch_scale: float = 1.0,
                 wander_center=None):
    """与状态无关的代价：音高映射/中间偏好/方向键异侧手/均衡偏置。
    note 带 target 时音高目标轨由它决定（逐音符分位数映射，见
    assign_lanes）；wander_center 给定时无音高音符偏好游走中心。"""
    cost = lane_bias[lane] if lane_bias is not None else 0.0
    if note["pitch"] is not None:
        target = note["target"] if note.get("target") is not None \
            else _pitch_target(note["pitch"], params)
        cost += pitch_scale * w.w_pitch * abs(lane - target)
    elif wander_center is not None:
        cost += 0.6 * abs(lane - wander_center)
    else:
        center = (params.lanes[0] + params.lanes[-1]) / 2.0
        cost += w.center_bias * abs(lane - center)
    if note["kind"] == "slide":
        same_side = (note["direction"] == "left") == (hand == HAND_L)
        if not same_side:
            cost += w.wrong_side_hand
    # 阶段 5 静态先验：中轨少用 +
    # 手侧亲和（左手守左半、右手守右半，中轨两手皆可）
    strength = _STAGE5_STRENGTH.get(params.name, 1.0)
    if strength > 0:
        if lane == 3:
            cost += strength * w.w_center_lane * \
                _CENTER_LANE_COST.get(params.name, 1.05)
        else:
            # E/N 外侧轨先验放大：侧别交替最便宜的循环是 2<->4，
            # 不放大先验外侧轨 1/5 会被饿死（官方四轨各约 25%）
            prior_scale = 2.5 if params.name in ("EASY", "NORMAL") else 1.0
            prior = _LANE_PRIOR if params.name in ("EASY", "NORMAL") \
                else _LANE_PRIOR_HARD
            cost += strength * w.w_center_lane * prior_scale * prior[lane]
        if w.w_hand_side:
            over = (lane - 3) if hand == HAND_L else (3 - lane)
            if over > 0:
                cost += strength * w.w_hand_side * over
    return cost


class _Opt:
    """一个候选分配，字段预计算好供 DP 内层直接用。"""
    __slots__ = ("tier", "lanes", "hands", "kinds", "directions", "ends",
                 "end_flicks", "demoted", "static", "mask", "lane_mask",
                 "nl", "nr", "nlast", "is_double", "has_pitch", "locks",
                 "lock_l", "lock_r", "side_delta")
    def __init__(self, tier, placed, demoted, static):
        # placed: [(note, lane, hand), ...] 已按 lane 升序
        self.tier = tier
        self.lanes = tuple(p[1] for p in placed)
        self.hands = tuple(p[2] for p in placed)
        self.kinds = tuple(p[0]["kind"] for p in placed)
        self.directions = tuple(p[0]["direction"] for p in placed)
        self.ends = tuple(p[0]["end"] for p in placed)
        self.end_flicks = tuple(p[0]["end_flick"] for p in placed)
        self.demoted = demoted
        self.static = static
        self.mask = 0
        self.lane_mask = 0
        for lane in self.lanes:
            self.lane_mask |= 1 << lane
        self.nl = self.nr = -1
        self.locks = {}     # hand -> (until_q, end_lane, end_flick)
        for note, lane, hand in placed:
            self.mask |= 1 << hand
            if hand == HAND_L:
                self.nl = lane
            else:
                self.nr = lane
            if note["kind"] == "long":
                end_beat, end_lane = note["end"]
                self.locks[hand] = (round(end_beat * 4),
                                    lane if end_lane is None else end_lane,
                                    note["end_flick"])
        self.lock_l = self.locks.get(HAND_L)
        self.lock_r = self.locks.get(HAND_R)
        # 侧负载按按下计数：绿条头+尾两压同侧（阶段6：旧版只计头，
        # 绿条 75% 锁左手时尾压不入账，负载均衡看不见左偏主因；
        # 头尾各计 4，合计 8；量化步 4 保状态数）
        self.side_delta = sum(
            (0 if lane == 3 else -1 if lane < 3 else 1)
            * (8 if kind == "long" else 4)
            for lane, kind in zip(self.lanes, self.kinds))
        self.is_double = len(placed) == 2
        self.nlast = HAND_BOTH if self.is_double else self.hands[0]
        self.has_pitch = tuple(p[0]["pitch"] is not None for p in placed)


def _options(ev: Event, params: DifficultyParams, w: CostWeights,
             lane_bias=None, pitch_scale: float = 1.0,
             pitch_targets=None, wander_center=None):
    """本事件全部候选，按 tier 分组：0 完整 / 1 降单键 / 2 整事件丢弃。
    DP 每状态只用能打的最高 tier（长按锁手时自动降级）。"""
    notes, forced = _notes(ev, params)
    if pitch_targets is not None:
        for i, note in enumerate(notes):
            note["target"] = pitch_targets[i] if i < len(pitch_targets) \
                else None
    on_beat = abs(ev.beat - round(ev.beat)) < 1e-6
    want_double = len(notes) == 2 and params.allow_double and \
        (on_beat or params.allow_offbeat_double)
    tiers = [[], [], []]
    if want_double:
        seen = set()
        for perm in permutations(notes):     # 哪颗音符去左手（音高/种类对应）
            for l in params.lanes:
                if not _lane_allowed(perm[0], l, params):
                    continue
                for r in params.lanes:
                    if r - l < 2 or not _lane_allowed(perm[1], r, params):
                        continue
                    key = (l, r, perm[0]["kind"], perm[1]["kind"],
                           perm[0]["pitch"], perm[1]["pitch"])
                    if key in seen:
                        continue
                    seen.add(key)
                    static = _static_cost(perm[0], l, HAND_L, params, w, lane_bias, pitch_scale, wander_center) + \
                        _static_cost(perm[1], r, HAND_R, params, w, lane_bias, pitch_scale, wander_center)
                    if perm[0]["pitch"] is None and perm[1]["pitch"] is None:
                        static -= 0.1 * min(r - l, 4)   # 无音高双押偏好拉开
                    if ev.double_span:
                        # 计划目标跨度进 DP 静态代价：双押量到官方
                        # 组占比后，只靠 reshape 后处理改轨会破坏
                        # 分布均衡与交替（EASY span4 只能 (1,5)，
                        # 单键须在 DP 内提前让出 lane5 份额）
                        static += 2.0 * abs((r - l) - ev.double_span)
                    tiers[0].append(_Opt(0, [(perm[0], l, HAND_L),
                                             (perm[1], r, HAND_R)], forced, static))
    if not tiers[0]:
        # 单键事件，或双押被难度/非正拍强制降级（tier 0 即降级后形态）
        for note in notes:
            for lane in params.lanes:
                if not _lane_allowed(note, lane, params):
                    continue
                for hand in (HAND_L, HAND_R):
                    tiers[0].append(_Opt(0, [(note, lane, hand)],
                                         forced or len(notes) == 2,
                                         _static_cost(note, lane, hand, params, w, lane_bias, pitch_scale, wander_center)))
    else:
        # 完整双押存在时备好降单键候选（锁手时用），含丢弃另一颗的代价
        for keep in notes:
            drop = notes[1] if keep is notes[0] else notes[0]
            for lane in params.lanes:
                if not _lane_allowed(keep, lane, params):
                    continue
                for hand in (HAND_L, HAND_R):
                    tiers[1].append(_Opt(1, [(keep, lane, hand)], True,
                                         _static_cost(keep, lane, hand, params, w, lane_bias, pitch_scale, wander_center)
                                         + _DROP_COST[drop["kind"]]))
    tiers[2].append(_dropped_opt(notes))
    return tiers


def _dropped_opt(notes):
    opt = _Opt.__new__(_Opt)
    opt.tier, opt.lanes, opt.hands = 2, (), ()
    opt.kinds = opt.directions = opt.ends = opt.end_flicks = ()
    opt.demoted, opt.mask, opt.lane_mask, opt.nl, opt.nr = True, 0, 0, -1, -1
    opt.static = 40.0 + sum(_DROP_COST[n["kind"]] for n in notes)
    opt.locks, opt.is_double, opt.nlast, opt.has_pitch = {}, False, HAND_NONE, ()
    opt.lock_l = opt.lock_r = None
    opt.side_delta = 0
    return opt


def _assign_once(events, params: DifficultyParams, w: CostWeights,
                 beam: int, lane_bias=None, pitch_scale: float = 1.0,
                 pitch_targets=None, wander=None):
    """单轮 Viterbi 分配（params 已做自适应音高范围）。"""
    # 纵连硬禁口径（playability_checks）：E/N/H 同轨间隔 <0.5 拍禁；
    # EX/SP <0.25 拍禁、<0.5 拍连打 run<=3。未知档名按严格口径。
    strict = params.name not in ("EXPERT", "SPECIAL")
    # EASY/NORMAL 同轨 <=0.5 拍一律禁（官方纵连 <=0.5 为 0，
    # 旧 <0.5 放行恰 0.5 拍，NORMAL 生成纵连 2.7%）；HARD
    # <0.5 禁（恰 0.5 是官方纵连主体、靠软配额压量）；EX/SP
    # <0.25 禁 + run<=3
    min_gap = 0.500001 if params.name in ("EASY", "NORMAL") \
        else 0.5 if strict else 0.25
    # 阶段 5 开关：强度 0（EASY/NORMAL）或权重 0 时对应状态量恒 0、
    # recent 窗口回 0.5 拍，逐音复现阶段 4（A/B 基线与 E/N 保分布）
    strength = _STAGE5_STRENGTH.get(params.name, 1.0)
    use_load = strength > 0 and w.w_side_load > 0
    use_streak = strength > 0 and w.w_alt_streak > 0
    use_quota = strength > 0 and w.w_same_lane_quota > 0
    # recent 保留窗：配额开启时含恰 0.5 拍（gap05 配额），否则与
    # 阶段 4 一致只留 <0.5 拍。keep_gap 为保留的最大按下间隔。
    keep_gap = 0.5

    cap = params.min_double_gap_beats
    cap_q = round(cap * 4) if cap < 90 else 10 ** 9
    # 尾记忆保留时长（16 分单位）：尾邻接查尾后 8 分，尾后同手间隔
    # 查到 tail_gap/green_gap + 尾粉加一档，取较大者
    tail_keep_q = max(2, int(np.ceil(
        (max(params.tail_gap_beats, params.green_gap_beats) + 0.25) * 4)))
    # 状态: (lpos, rpos, last_hand, since_double_q, l_lock, r_lock, l_tail,
    # r_tail, recent, load_q, streak)。lock/tail = None 或
    # (until_q, end_lane, end_flick)，尾记忆在锁手释放后保留（手可能
    # 立刻移走，尾轨/尾粉不能只靠手位置记）。
    # recent = ((lane, beat, run), ...) 最近按下历史：每轨只留最近
    # 一次按下及其 <0.5 拍连打计数（纵连硬禁口径不变，软配额升级
    # 借同一计数近似）；保留窗 keep_gap 拍，过期在转移时剪掉。
    # load_q = 侧负载差（右-左，五档），streak = 左右交替连段长
    # （封顶 2）；阶段 5 关闭时恒 0，不影响状态合并。
    dp = {(-1, -1, HAND_NONE, cap_q, None, None, None, None, (), 0, 0): 0.0}
    back = []
    options_cache = {}   # 同签名事件复用候选（音高/种类重复多）
    prev_ev = None
    prev_kinds = ()
    for ev_idx, ev in enumerate(events):
        wander_c = wander[ev_idx] if wander is not None else None
        ev_targets = pitch_targets[ev_idx] if pitch_targets else None
        cache_key = (ev.n_notes, ev.kinds, ev.pitches, ev.ends,
                     ev.directions, ev.end_flicks, ev_targets,
                     ev.beat if "long" in ev.kinds else
                     abs(ev.beat - round(ev.beat)) < 1e-6,
                     None if wander_c is None else round(wander_c, 3))
        tiers = options_cache.get(cache_key)
        if tiers is None:
            tiers = _options(ev, params, w, lane_bias, pitch_scale,
                             ev_targets, wander_c)
            options_cache[cache_key] = tiers
        beat_r = round(ev.beat, 6)
        next_beat = events[ev_idx + 1].beat if ev_idx + 1 < len(events) \
            else ev.beat + 99.0
        beat_q = round(ev.beat * 4)
        dt = max(1e-3, (ev.time_ms - prev_ev.time_ms) / 1000.0) if prev_ev else 1.0
        dbeat = (ev.beat - prev_ev.beat) if prev_ev else 99.0
        fast = dbeat < 0.5 - 1e-9
        dbeat_q = round(dbeat * 4)
        # 位移代价表（只依赖 dist 与 dt，每事件算一次）；阶段 5 同手
        # 大跳分级：dist>=3 再加 (dist-2)^2 项，密段全额、稀疏打折
        # （跨手大位移走交互奖励，不在此罚）
        jump_scale = strength * w.w_same_jump * (
            1.0 if dbeat <= 0.5 else 0.6 if dbeat <= 1.0 else 0.3)
        move = [0.0] * 7
        for dist in range(1, 7):
            c = w.w_move * dist + w.w_jump * max(0, dist - 2) ** 2
            c += jump_scale * max(0, dist - 2) ** 2
            speed = dist / dt
            if speed > w.comfy_speed:
                c += w.w_speed * (speed - w.comfy_speed) * dt
            move[dist] = c
        # 交互奖励密度缩放：密段强、稀疏段弱（不强迫慢段 zigzag）
        interact_scale = strength * (
            1.0 if dbeat <= 0.5 else 0.7 if dbeat <= 1.0 else 0.35)
        prev_single_flick = prev_ev is not None and len(prev_kinds) == 1 and \
            prev_kinds[0] in ("flick", "slide")
        alt_scale = _ALT_SCALE.get(params.name, 1.0)
        rep_scale = strength * _REPEAT_SCALE.get(params.name, 1.0) * (
            1.0 if dbeat <= 0.5 else 0.8 if dbeat <= 1.0 else 0.5) \
            if strength > 0 and prev_ev is not None else 0.0
        ndp, nback = {}, {}
        feasible_cache = {}   # (tier, free_mask, locked_lanes) -> 可行选项
        for state, base in dp.items():
            (lpos, rpos, last_hand, since_q, l_lock, r_lock,
             l_tail, r_tail, recent, load_q, streak) = state
            if use_load and prev_ev is not None and dbeat > 0.5:
                # 稀疏段侧负载额外衰减（密段靠事件级泄漏，见转移处）
                load_q = int(round(load_q * _LOAD_DECAY
                                   ** min(dbeat - 0.5, 8.0) / 4.0) * 4)
            # 长按到期：手释放，位置落到尾轨；尾粉键记回收惩罚手；
            # 尾转入尾记忆。未到期但尾在 8 分内的锁、未过期的尾记忆
            # 都进 tail_refs，本事件来音按尾邻接重罚。
            tail_flick_hand = -1
            tail_refs = []   # (hand, until_q, end_lane, end_flick)
            expired_tails = []   # (end_lane, until_beat, end_flick) 本步到期尾压
            new_tails = []
            for hand, lock, tail in ((HAND_L, l_lock, l_tail),
                                     (HAND_R, r_lock, r_tail)):
                # The tail itself still occupies its hand, including a non-flick tail.
                if lock is not None and (lock[0] < beat_q or
                        (lock[0] == beat_q and not params.tail_inclusive)):
                    # 尾是按下事件（pattern_stats 口径）：全部尾压进
                    # 纵连配额历史，尾粉另记回收惩罚手（阶段6：旧版
                    # 非粉尾不入账，尾后 0.5 拍同轨来音免费，实测
                    # 尾->单/尾->头纵连 1.5% vs 官方 0.1%）
                    expired_tails.append((lock[1], lock[0] / 4.0, lock[2]))
                    if lock[2] and fast:
                        tail_flick_hand = hand
                    if hand == HAND_L:
                        lpos, l_lock = lock[1], None
                    else:
                        rpos, r_lock = lock[1], None
                    if tail is not None and beat_q < tail[0] + tail_keep_q:
                        # 上一条尾记忆未过期，别覆盖丢
                        tail_refs.append((hand, tail[0], tail[1], tail[2]))
                    tail = (lock[0], lock[1], lock[2])
                elif lock is not None and lock[0] - beat_q <= 2:
                    # 尾前 <=8 分（until 在未来：<8 分邻接约束，
                    # 恰 8 分同轨来音与尾构成纵连对、走配额）
                    tail_refs.append((hand, lock[0], lock[1], lock[2]))
                if tail is not None and beat_q < tail[0] + tail_keep_q:
                    tail_refs.append((hand, tail[0], tail[1], tail[2]))
                    new_tails.append(tail)
                else:
                    new_tails.append(None)
            l_tail, r_tail = new_tails
            # 纵连硬禁：剪掉 keep_gap 拍前的按下（硬禁只看 <0.5 拍，
            # 间隔恰 0.5 合法、run 断开；含 0.5 只为软配额），
            # 本步到期的尾粉键是按下事件，并入历史；未到期的尾粉在未来
            # min_gap 内同样禁同轨来音（尾前纵连）。forbidden_mask 为本
            # 事件不可落的轨集合，候选按 lane_mask 一票否决。
            # recent 条目 (lane, beat, run05, run_fast, press_hard)：
            # run05 = <=0.5 拍同轨链长（配额升级用；旧版严格档恒 1、
            # EX/SP 恰 0.5 拍断链，0.5 拍纵连链永不升级，run 中位
            # 4 vs 官方 2）；run_fast = <0.5 拍链长（硬禁口径）；
            # press_hard=False 为非粉尾压（只进配额、不硬禁，
            # <0.5 拍已由 tail_same_lane 重罚）
            if use_quota:
                recent_map = {lane: (beat, r05, rfast, hard)
                              for lane, beat, r05, rfast, hard in recent
                              if beat >= ev.beat - keep_gap - 1e-9}
            else:
                recent_map = {lane: (beat, r05, rfast, hard)
                              for lane, beat, r05, rfast, hard in recent
                              if beat > ev.beat - keep_gap + 1e-9}
            for f_lane, f_beat, f_flick in expired_tails:
                old = recent_map.get(f_lane)
                if old and f_beat - old[0] <= 0.5 + 1e-9:
                    r05 = min(old[1] + 1, 3)
                    rfast = min(old[2] + 1, 3) \
                        if f_beat - old[0] < 0.5 - 1e-9 else 1
                else:
                    r05 = rfast = 1
                keep = f_beat >= ev.beat - keep_gap - 1e-9 if use_quota \
                    else f_beat > ev.beat - keep_gap + 1e-9
                if keep and (old is None or f_beat >= old[0]):
                    recent_map[f_lane] = (round(f_beat, 6), r05, rfast,
                                          bool(f_flick))
            forbidden_mask = 0
            for lane, (beat, _r05, rfast, hard) in recent_map.items():
                if not hard:
                    continue
                gap = ev.beat - beat
                if gap < min_gap - 1e-9 or (not strict and rfast >= 3
                                            and gap < 0.5 - 1e-9):
                    forbidden_mask |= 1 << lane
            for _hand, until_q, tail_lane, t_flick in tail_refs:
                if t_flick and until_q > beat_q and \
                        until_q / 4.0 - ev.beat < min_gap - 1e-9:
                    forbidden_mask |= 1 << tail_lane
            # 带入下一状态的历史：到下一事件已过期的条目现在就剪，
            # 促进状态合并。严格档 run 无意义，恒记 1。
            if use_quota:
                base_t = tuple(sorted(
                    (lane, beat, r05, rfast, hard)
                    for lane, (beat, r05, rfast, hard) in recent_map.items()
                    if beat >= next_beat - keep_gap - 1e-9))
            else:
                base_t = tuple(sorted(
                    (lane, beat, r05, rfast, hard)
                    for lane, (beat, r05, rfast, hard) in recent_map.items()
                    if beat > next_beat - keep_gap + 1e-9))
            free_mask = (0 if l_lock else 1) | (0 if r_lock else 2)
            locked = l_lock is not None or r_lock is not None
            # 长按头所在轨被占：另一手不打该轨（与 evaluate 违规判定对齐）。
            # 锁定手位置即长按头轨（到期才落到尾轨）；尾轨/轨迹不查。
            locked_lanes = tuple(pos for pos, lock in
                                 ((lpos, l_lock), (rpos, r_lock))
                                 if lock is not None and pos >= 0)
            prev_lanes = (lpos,) if last_hand == HAND_L else \
                (rpos,) if last_hand == HAND_R else (lpos, rpos)
            # 阶段 5 每状态预计算：各轨配额代价、负载转移/nrecent 缓存
            # （同落点多手/种类候选共用，内层只查表）
            quota_cost = None
            if use_quota:
                quota_cost = [0.0] * LANES
                # HARD 纵连官方仅 3.8%（EX 7.9%），配额须更严；
                # A/B 实测 HARD 纵连 12.0% 反超 EX，单独加压
                qw = strength * w.w_same_lane_quota * \
                    _QUOTA_MULT.get(params.name, 1.0)
                for lane, (beat, r05, _rfast, _hard) in recent_map.items():
                    gap = ev.beat - beat
                    esc = _QUOTA_RUN_ESC * max(0, r05 - 1)
                    # 非粉尾压构成的纵连对加倍：尾压无同音音乐依据，
                    # 官方尾->单纵连仅约 0.1%（阶段6）
                    _tf = 1.0 if _hard else 2.0
                    if gap < 0.5 - 1e-9:
                        quota_cost[lane] = _tf * qw * (_QUOTA_FAST + esc)
                    elif gap <= 0.5 + 1e-9:
                        quota_cost[lane] = _tf * qw * (_QUOTA_GAP05 + esc)
            load_cache = {}
            nrecent_cache = {}
            for tier_idx, tier_opts in enumerate(tiers):
                if prev_ev is not None and dbeat < 0.05 and tier_opts \
                        and last_hand != HAND_NONE:
                    _max_notes = 2 - (2 if last_hand == HAND_BOTH else 1)
                    if len(tier_opts[0].lanes) > _max_notes:
                        continue
                cache_key = (tier_idx, free_mask, locked_lanes, forbidden_mask)
                feasible = feasible_cache.get(cache_key)
                if feasible is None:
                    feasible = [o for o in tier_opts
                                if o.mask & ~free_mask == 0
                                and not o.lane_mask & forbidden_mask
                                and not any(lane in locked_lanes
                                            for lane in o.lanes)]
                    feasible_cache[cache_key] = feasible
                if not feasible:
                    continue
                for o in feasible:
                    nl = o.nl if o.nl >= 0 else lpos
                    nr = o.nr if o.nr >= 0 else rpos
                    if nl >= 0 and nr >= 0 and nl > nr:
                        continue    # 交叉手，硬禁止
                    c = base + o.static
                    if o.nl >= 0 and lpos >= 0:
                        c += move[abs(o.nl - lpos)]
                    if o.nr >= 0 and rpos >= 0:
                        c += move[abs(o.nr - rpos)]
                    # 同手位移形态（阶段6）：回自己上次轨道罚、位移
                    # 恰 2 轨奖。官方同手位移 0 占比 16-35%、>=2 占
                    # 23-33%；生成位移 0 占 25-59%（双手各守一轨），
                    # 只降 w_move 放不开守家吸引子，须直接给形态价。
                    # 稀疏段打折（长间隔回原轨是自然写法）
                    if rep_scale and (
                            w.w_same_hand_repeat or w.w_same_hand_disp2):
                        for _lane, _hand in zip(o.lanes, o.hands):
                            _own = lpos if _hand == HAND_L else rpos
                            if _own < 0:
                                continue
                            _d = abs(_lane - _own)
                            if _d == 0:
                                c += rep_scale * w.w_same_hand_repeat
                            elif _d == 2:
                                c -= rep_scale * w.w_same_hand_disp2
                    if prev_ev is not None and o.lanes:
                        if not o.is_double:
                            hand = o.hands[0]
                            if last_hand in (HAND_L, HAND_R):
                                if hand != last_hand:
                                    c -= alt_scale * w.alternation_bonus
                                    # 阶段 5 交互：交替连段额外奖励递减
                                    # 封顶（连段越长每步多奖越少，不强迫
                                    # 全程交替）；跨手位移/侧互换奖励
                                    if use_streak:
                                        c -= strength * alt_scale \
                                            * w.w_alt_streak \
                                            * (1.0 - 0.5 ** streak)
                                    if interact_scale and \
                                            len(prev_lanes) == 1 and \
                                            prev_lanes[0] >= 0:
                                        d = abs(o.lanes[0] - prev_lanes[0])
                                        c -= interact_scale * (
                                            w.w_cross_disp
                                            * min(max(d - 1, 0), 3)
                                            + (alt_scale
                                               * w.w_side_switch
                                               if (prev_lanes[0] < 3
                                                   < o.lanes[0])
                                               or (o.lanes[0] < 3
                                                   < prev_lanes[0])
                                               else 0.0))
                                elif fast:
                                    c += w.same_hand_fast
                                    if prev_single_flick:
                                        c += w.flick_recovery
                            # 侧别交替（反哺 O）：交替率指标按轨道
                            # 侧别（左三/右三，中轨中立）算，换手
                            # 奖励不保证换侧（双手各守一侧同侧连打
                            # 照样发生）。相邻单键换侧奖、同侧罚，
                            # 稀疏段不打折太多（官方低难稀疏仍交替）
                            if strength > 0 and w.w_side_alt and \
                                    len(prev_lanes) == 1 and \
                                    prev_lanes[0] >= 0 and \
                                    prev_lanes[0] != 3 and o.lanes[0] != 3:
                                # 分档系数见 _SIDE_ALT_FACTOR/_ALT_SCALE
                                # （NORMAL 全额：交替率低官方 0.14；
                                # EASY 降档防 2<->4 循环饿死外侧轨）
                                _sa = strength * w.w_side_alt \
                                    * alt_scale \
                                    * _SIDE_ALT_FACTOR.get(params.name, 0.55) \
                                    * (1.0 if dbeat <= 1.0 else 0.7)
                                if (prev_lanes[0] < 3) != (o.lanes[0] < 3):
                                    c -= _sa
                                else:
                                    c += 0.5 * _sa
                            if fast and o.lanes[0] in prev_lanes:
                                c += w.same_lane_fast
                            # 阶段 5：相邻单键同轨且间隔 >0.5 拍（软配额
                            # 窗外）小罚，官方相邻同轨仅约 5%；同音高
                            # 重复是合理写法，减半
                            if use_quota and dbeat > 0.5 + 1e-9 and \
                                    len(prev_lanes) == 1 and \
                                    o.lanes[0] == prev_lanes[0]:
                                same_pitch = prev_ev.pitches and \
                                    ev.pitches and \
                                    prev_ev.pitches[0] is not None and \
                                    prev_ev.pitches[0] == ev.pitches[0]
                                q = _QUOTA_GAP1 if dbeat <= 1.0 + 1e-9 \
                                    else _QUOTA_CONSEC_SPARSE
                                c += strength * w.w_same_lane_quota * q * \
                                    (0.5 if same_pitch else 1.0)
                            if not o.has_pitch[0] and len(prev_lanes) == 1 \
                                    and prev_lanes[0] >= 0:
                                d = abs(o.lanes[0] - prev_lanes[0])
                                if d == 0:
                                    c += w.repeat_lane_no_pitch
                                elif d <= 2:
                                    c -= w.walk_bonus_no_pitch
                            if not o.has_pitch[0]:
                                own = lpos if hand == HAND_L else rpos
                                if own >= 0 and o.lanes[0] == own:
                                    c += w.repeat_hand_lane_no_pitch
                            if locked and fast:
                                c += w.lock_density
                            if hand == tail_flick_hand:
                                c += w.tail_flick_recovery
                        elif since_q / 4 + dbeat < cap - 1e-9:
                            c += w.double_gap_penalty
                    # 近同时事件守卫（阶段6）：上游偶发两事件间隔
                    # <0.05 拍（实测 <1ms），evaluate 按同一时刻判
                    # 双押相邻/>2 押违规；DP 按双押口径重罚相邻轨
                    # 与总押数 >2（宁可降级一颗也不产违规）
                    if prev_ev is not None and dbeat < 0.05 and o.lanes \
                            and last_hand != HAND_NONE:
                        _prev_n = 2 if last_hand == HAND_BOTH else 1
                        if _prev_n + len(o.lanes) > 2:
                            c += 20.0
                        for _lane in o.lanes:
                            if any(pl >= 0 and abs(_lane - pl) <= 1
                                   for pl in prev_lanes):
                                c += 20.0
                    # 阶段 5 纵连软配额：同轨重复按间隔分级罚（双押同查），
                    # 连打链越长越贵；硬禁口径不变，此处只压占比
                    if use_quota:
                        for lane in o.lanes:
                            c += quota_cost[lane]
                    # 阶段 5 侧负载均衡：本事件落点更新衰减负载差，
                    # 超死区平方罚（每音付费，窗口内持续失衡持续付）
                    nload = 0
                    if use_load:
                        got = load_cache.get(o.side_delta)
                        if got is None:
                            # delta=0（双押一左一右/中轨）不泄漏：
                            # 旧版双押段负载记忆被泄漏擦除，系统性
                            # 偏差在双押密集段无人纠（阶段6）
                            _raw = load_q if o.side_delta == 0 else \
                                _LOAD_LEAK * load_q + o.side_delta
                            nload = int(round(_raw / 4.0) * 4)
                            nload = max(-_LOAD_CLAMP,
                                        min(_LOAD_CLAMP, nload))
                            over = abs(nload) - _LOAD_DEADBAND
                            got = (nload, strength * w.w_side_load
                                   * _LOAD_PHI * over * over
                                   if over > 0 else 0.0)
                            load_cache[o.side_delta] = got
                        nload, load_cost = got
                        c += load_cost
                    # 长按尾邻接：尾时刻同轨/相邻轨、尾前/尾后 <8 分同轨
                    for t_hand, until_q, tail_lane, t_flick in tail_refs:
                        for lane, hand, kind in zip(o.lanes, o.hands, o.kinds):
                            if use_quota and lane == tail_lane and \
                                    until_q - beat_q == 2:
                                # 尾前恰 0.5 拍同轨来音与尾压构成
                                # 纵连对（旧版尾前只查 <0.5 拍免费）
                                c += 2.0 * strength * w.w_same_lane_quota * \
                                    _QUOTA_MULT.get(params.name, 1.0) \
                                    * _QUOTA_GAP05
                            if beat_q == until_q:
                                if abs(lane - tail_lane) <= 1:
                                    c += w.tail_adjacent
                            elif lane == tail_lane and abs(beat_q - until_q) < 2:
                                c += w.tail_same_lane
                            # 尾后同手首音间隔（滑条判定第四节第 3 条）：
                            # 同轨要求 8 分（与 tail_same_lane 叠加），异轨
                            # 按 tail_gap；绿条相接取 green_gap 较大者；
                            # 尾带粉键再加 16 分一档。尾时刻同轨/相邻轨
                            # 已由 tail_adjacent 重罚，不再叠 tail_gap，
                            # 免得尾时刻双押远轨同手与相邻轨同价。
                            if hand == t_hand and beat_q >= until_q and not (
                                    beat_q == until_q
                                    and abs(lane - tail_lane) <= 1):
                                req = params.tail_gap_beats
                                if lane == tail_lane:
                                    req = max(req, 0.5)
                                if kind == "long":
                                    req = max(req, params.green_gap_beats)
                                if t_flick:
                                    req += 0.25
                                if (beat_q - until_q) / 4.0 < req - 1e-9:
                                    c += w.tail_gap
                    # 滑条尾轨越过另一手当前位置 + 尾段横向速度封顶
                    # （第四节第 2 条：|Δ轨| 扣 1 轨缓冲 / Δ拍，尾段收一档）
                    for hand, lock in o.locks.items():
                        other = rpos if hand == HAND_L else lpos
                        if other >= 0 and ((hand == HAND_L and lock[1] > other)
                                           or (hand == HAND_R and lock[1] < other)):
                            c += w.slide_cross
                        head_lane = o.lanes[o.hands.index(hand)]
                        dur_beats = lock[0] / 4.0 - ev.beat
                        if dur_beats > 1e-9:
                            speed = max(0, abs(lock[1] - head_lane) - 1) \
                                / dur_beats
                            if speed > params.tail_slide_speed + 1e-9:
                                c += w.slide_speed * (
                                    speed - params.tail_slide_speed)
                    nsince = 0 if o.is_double else \
                        (cap_q if since_q + dbeat_q > cap_q
                         else since_q + dbeat_q)
                    if o.lanes and o.lanes in nrecent_cache:
                        nrecent_t = nrecent_cache[o.lanes]
                    elif o.lanes and (beat_r >= next_beat - keep_gap - 1e-9
                                    if use_quota else
                                    beat_r > next_beat - keep_gap + 1e-9):
                        items = list(base_t)
                        for lane in o.lanes:
                            old = recent_map.get(lane)
                            if old and ev.beat - old[0] <= 0.5 + 1e-9:
                                r05 = min(old[1] + 1, 3)
                                rfast = min(old[2] + 1, 3) \
                                    if ev.beat - old[0] < 0.5 - 1e-9 else 1
                            else:
                                r05 = rfast = 1
                            entry = (lane, beat_r, r05, rfast, True)
                            for idx, item in enumerate(items):
                                if item[0] == lane:
                                    items[idx] = entry
                                    break
                                if item[0] > lane:
                                    items.insert(idx, entry)
                                    break
                            else:
                                items.append(entry)
                        nrecent_t = tuple(items)
                        nrecent_cache[o.lanes] = nrecent_t
                    else:
                        nrecent_t = base_t
                    # 交替连段：单键与上一单键换手才续，双押/同手/丢弃断开
                    if use_streak and not o.is_double and o.lanes and \
                            last_hand in (HAND_L, HAND_R) and \
                            o.hands[0] != last_hand:
                        nstreak = min(streak + 1, 2)
                    else:
                        nstreak = 0
                    nstate = (nl, nr, o.nlast if o.lanes else last_hand, nsince,
                              o.lock_l if o.lock_l is not None else l_lock,
                              o.lock_r if o.lock_r is not None else r_lock,
                              l_tail, r_tail, nrecent_t, nload, nstreak)
                    if nstate not in ndp or c < ndp[nstate]:
                        ndp[nstate] = c
                        nback[nstate] = (state, o)
                break   # 只用能打的最高 tier
        # 软状态支配剪枝：recent/load/streak 只影响近未来软代价与
        # 纵连硬禁，同位置/锁/尾（状态前 8 元）只保留代价最低的
        # _SOFT_STATE_KEEP 个组合，控阶段 5 状态膨胀（实测不剪
        # 900 事件约 5–6 秒，剪后约 2.5 秒、总代价涨幅 <1%）
        if (use_load or use_streak) and len(ndp) > 64:
            groups = {}
            for s, c in ndp.items():
                groups.setdefault(s[:8], []).append((c, s))
            ndp = {s: c for g in groups.values()
                   for c, s in sorted(g)[:_SOFT_STATE_KEEP]}
            nback = {s: nback[s] for s in ndp}
        # 代价裕度剪枝：只留距本步最优 _BEAM_MARGIN 内的状态（recent
        # 历史使状态数常顶满 beam，其中多数是明显劣势路径）；beam
        # 数量上限作后备。裕度远大于单音代价量级、小于丢弃代价，
        # 丢过音的路径在有替代时自然被剪。
        if len(ndp) > 64:
            cutoff = min(ndp.values()) + _BEAM_MARGIN
            ndp = {s: c for s, c in ndp.items() if c <= cutoff}
            nback = {s: nback[s] for s in ndp}
        if beam and len(ndp) > beam:
            keep = sorted(ndp, key=ndp.get)[:beam]
            ndp = {s: ndp[s] for s in keep}
            nback = {s: nback[s] for s in keep}
        dp, prev_ev = ndp, ev
        # 上一事件实际种类取最优路径不可知，用 tier0 种类近似（种类由上游定，
        # 降级只发生在锁手/难度，粉键回收判断足够）
        prev_kinds = tiers[0][0].kinds if tiers[0] else ()
        back.append(nback)

    state = min(dp, key=dp.get)
    total = dp[state]
    out = []
    for i in range(len(events) - 1, -1, -1):
        prev_state, o = back[i][state]
        ev = events[i]
        out.append(Assigned(ev.time_ms, ev.beat, o.lanes, o.hands, o.demoted,
                            o.kinds, o.directions, o.ends, o.end_flicks,
                            o.tier == 2))
        state = prev_state
    out.reverse()
    return out, total


# EASY/NORMAL 目标轨道分布（与 params.lanes 对应，官方 130 张
# 中位数）：EASY 只用 1/2/4/5 轨各约 25%、中轨约 1%（0/6 轨
# 不用，lanes=(1,2,3,4,5) 中 lane3 只留约 1%）；NORMAL 边轨
# 约 14%、中轨约 1%。单轨上限 balance_max_share 约 35%。
_BALANCE_TARGETS = {
    "EASY": (0.245, 0.245, 0.01, 0.25, 0.25),
    "NORMAL": (0.141, 0.179, 0.172, 0.01, 0.166, 0.180, 0.152),
}
_BALANCE_STRENGTH = {"EASY": 1.0, "NORMAL": 0.75}


def _effective_reliability(events, params: DifficultyParams) -> float:
    """音高可靠性 0..1：显式 pitch_reliability<1 直接用；否则按
    None 占比与质心伪音高边界堆积估计。伪音高识别只在非自适应
    映射下做（chart.py 路径）：质心映射把伪音高 clip 到 [lo,hi]，
    约两成恰等于边界，真实 pyin 音高恰等于分位数边界的概率近 0；
    边界堆积比例 /0.18 估计伪音高占比。自适应路径下边界已被
    重定，识别不了，须调用方显式给 pitch_reliability。"""
    if params.pitch_reliability < 0.999:
        return min(1.0, max(0.0, params.pitch_reliability))
    pitches, n_notes = [], 0
    for ev in events:
        n = max(1, min(2, ev.n_notes))
        n_notes += n
        pitches.extend(p for p in ev.pitches[:n] if p is not None)
    if not pitches:
        return 0.0
    rel = len(pitches) / max(1, n_notes)
    if not params.adaptive_pitch and len(pitches) >= 20:
        lo, hi = params.pitch_midi_lo, params.pitch_midi_hi
        bound = sum(1 for p in pitches
                    if abs(p - lo) < 1e-9 or abs(p - hi) < 1e-9)
        pseudo = min(1.0, bound / len(pitches) / 0.18)
        rel = min(rel, 1.0 - 0.9 * pseudo)
    return min(1.0, max(0.0, rel))


def _quantile_pitch_targets(events, params: DifficultyParams, targets,
                            alpha: float):
    """逐音符音高目标轨：alpha*分位数映射 + (1-alpha)*线性映射。
    分位数映射按全曲音高排名（同音高按出现顺序展开排名，不堆在
    同一目标轨）后接目标分布逆 CDF。alpha>=1 时用阶梯逆 CDF
    （排名分位落在哪个目标区间就给哪条轨）：旧版累积中点线性
    插值在目标分布极不均匀时失效——EASY/NORMAL 中轨目标约 1%
    时，插值仍把约 13% 的排名的目标轨放在中轨最近处，中轨
    实际占比压不到目标量级。阶梯版目标轨分布恒等于 targets。
    返回与 events 对齐的 tuple 列表（无音高处 None），音高
    样本 <20 返回 None。"""
    ranked = []   # (pitch, ev_idx, note_idx)
    for ev_idx, ev in enumerate(events):
        for note_idx, pitch in enumerate(
                ev.pitches[:max(1, min(2, ev.n_notes))]):
            if pitch is not None:
                ranked.append((pitch, ev_idx, note_idx))
    if len(ranked) < 20:
        return None
    ranked.sort(key=lambda x: (x[0], x[1], x[2]))
    total_t = float(sum(targets)) or 1.0
    edges, acc = [], 0.0
    for t in targets:
        acc += t / total_t
        edges.append(acc)
    out = [[None, None] for _ in events]
    n = len(ranked)
    for pos, (pitch, ev_idx, note_idx) in enumerate(ranked):
        u = (pos + 0.5) / n
        lane = params.lanes[-1]
        for edge, cand in zip(edges, params.lanes):
            if u <= edge:
                lane = cand
                break
        q = float(lane)
        out[ev_idx][note_idx] = q if alpha >= 1.0 else \
            alpha * q + (1.0 - alpha) * _pitch_target(pitch, params)
    return [tuple(t) for t in out]


def assign_lanes(events, difficulty="EXPERT", weights: CostWeights | None = None,
                 beam: int = 320):
    """Viterbi 分配。events 须按时间升序。返回 (list[Assigned], 总代价)。
    beam 为每步保留状态上限（0/None = 不剪枝，全状态 DP）。
    EASY/NORMAL 额外做轨道分布均衡（见模块 docstring），其余档单轮 DP。"""
    params = DIFFICULTIES[difficulty] if isinstance(difficulty, str) else difficulty
    w = weights or CostWeights()
    if not events:
        return [], 0.0
    for a, b in zip(events, events[1:]):
        if b.beat < a.beat - 1e-9:
            raise ValueError("events 须按 beat 升序")
    reliability = _effective_reliability(events, params)
    params = _adaptive_pitch_range(events, params)
    strength = _BALANCE_STRENGTH.get(params.name, 0.0)
    n_notes = sum(max(1, min(2, ev.n_notes)) for ev in events)
    if strength <= 0 or w.balance_iters < 0 or n_notes < 40:
        return _assign_once(events, params, w, beam)
    targets = params.balance_targets or _BALANCE_TARGETS.get(params.name, ())
    if len(targets) != len(params.lanes):
        return _assign_once(events, params, w, beam)
    # 纯排名分位数目标（alpha=1，理由见模块 docstring）+ 不打折的
    # 目标轨代价：pitch_scale 须压过交替奖励与守家位移，否则双手
    # 各守一轨交替、中间轨成空洞。可靠性只微调偏置步长。
    # 步长须能压过 pitch_scale=1.3 的逐轨代价差：旧系数
    # (0.28-0.08r) 时每轮 bias 只动约 0.03，8 轮也修正不了
    # 6% 的占比偏差（实测 EASY lane5 31% vs 目标 25%）；
    # 振荡由 best-of-iterations 按 violation+SSE 兜底
    step = w.balance_step * strength * (1.2 - 0.4 * reliability)
    # 反哺 O：w_pitch 降到 0.85 后乘积须保持约 1.3/轨（旧 1.3×1.0），
    # 否则 E/N 分布被 2<->4 交替循环吸住、外侧轨饿死。阶段6：NORMAL
    # 交替率 0.67 vs 官方 0.81、位移 0.67 vs 0.98，分位数目标过强
    # 压死交替，降到 1.30（分布由均衡迭代+目标偏置兜底）
    pitch_scale = 1.30 if params.name == "NORMAL" else 1.55
    n_pitched = sum(1 for ev in events
                    for p in ev.pitches[:max(1, min(2, ev.n_notes))]
                    if p is not None)
    pitch_targets = None
    if n_pitched >= 0.3 * n_notes:
        pitch_targets = _quantile_pitch_targets(
            events, params, targets, alpha=1.0)
    # 游走中心正弦扫过允许轨：音高基本缺席时是主偏好，有分位数
    # 目标时作无音高音符的后备偏好（否则无音高音符只剩中轨偏好，
    # 会被守家吸引子吸走）
    center = (params.lanes[0] + params.lanes[-1]) / 2.0
    amp = (params.lanes[-1] - params.lanes[0]) / 2.0 * 0.85
    wander = [center + amp * np.sin(2.0 * np.pi * i / 24.0)
              for i in range(len(events))]
    # 均衡路径可能重跑 DP，beam 封顶 192 控制总时长（质量实测无差）
    beam_b = min(beam, 192) if beam else beam
    # 目标分布先验偏置：-0.3*log(target)（居中后入 bias）。
    # 中轨目标约 1% 时光靠分位数目标压不住无音高音符的游走
    # 中心与守家吸引子，先验给中轨约 +0.8 的静态代价差；
    # 其余轨目标相近，偏置差小。迭代在此基础上微调。
    bias = [0.0] * LANES
    prior = [-0.3 * math.log(max(t, 1e-6)) for t in targets]
    mean_prior = sum(prior) / len(prior)
    for lane, v in zip(params.lanes, prior):
        bias[lane] = v - mean_prior
    best = None   # (score, out, cost)
    for _ in range(w.balance_iters + 1):
        out, cost = _assign_once(events, params, w, beam_b, lane_bias=bias,
                                 pitch_scale=pitch_scale, pitch_targets=pitch_targets,
                                 wander=wander)
        counts = [0] * LANES
        for a in out:
            for lane in a.lanes:
                counts[lane] += 1
        total = sum(counts)
        if total == 0:
            return out, cost
        shares = [counts[lane] / total for lane in params.lanes]
        # 违规 = 单轨超上限 + 空洞缺口（占比低于目标一半的部分）
        # + 低目标轨超标（占比超过 max(2*目标, 目标+3%) 的部分，
        # 中轨目标约 1% 时占比 7% 必须触发修正，旧定义只看
        # 上限/空洞会直接放行）：只盯超上限时 max<=35% 的空洞
        # 分布（如 30/18/0/32/20）不触发修正，迭代中翻家造出
        # 的新空洞还会被误判为改善
        # 容差带 ±3%：旧定义 excess 用 max(2t, t+3%)，大目标轨
        # 占比 32%（目标 25%）也不算违规、迭代永不触发，分布
        # 偏差全靠第一轮（实测 EASY lane5 32%/lane2 15%）
        violation = max(0.0, max(shares) - w.balance_max_share) + sum(
            max(0.0, (t - 0.03) - s) + max(0.0, s - (t + 0.03))
            for s, t in zip(shares, targets))
        score = (violation,
                 sum((s - t) ** 2 for s, t in zip(shares, targets)))
        if best is None or score < best[0]:
            best = (score, out, cost)
        if violation <= 0.005:
            return out, cost
        for lane, share, target in zip(params.lanes, shares, targets):
            bias[lane] = max(-1.5, min(1.5,
                                       bias[lane] + step * (share - target)))
        mean = sum(bias[lane] for lane in params.lanes) / len(params.lanes)
        for lane in params.lanes:
            bias[lane] -= mean
    return best[1], best[2]


def slider_report(assigned, difficulty="EXPERT") -> dict:
    """滑条判定第四节验收四项 + 违规清单（生成报告逐档报）。

    assigned: assign_lanes 输出（dropped 事件跳过）。本层绿条只有
    头/尾两个可见节点：节点间隔=长按时长，横向速度=头->尾段
    （|Δ轨| 扣 1 轨 hitbox 缓冲 / Δ拍），尾后间隔=同手首音与尾的
    拍差。无长按时对应指标为 None，不编造。
    """
    params = DIFFICULTIES[difficulty] if isinstance(difficulty, str) \
        else difficulty
    longs = []   # (head_beat, head_lane, end_beat, end_lane, hand, end_flick)
    notes = []   # (beat, lane, hand, kind) 全部判定头音符
    for a in assigned:
        if a.dropped:
            continue
        for i, (lane, hand) in enumerate(zip(a.lanes, a.hands)):
            kind = a.kinds[i] if i < len(a.kinds) else "tap"
            notes.append((a.beat, lane, hand, kind))
            if kind == "long" and i < len(a.ends) and a.ends[i]:
                end_beat, end_lane = a.ends[i]
                longs.append((a.beat, lane, end_beat,
                              lane if end_lane is None else end_lane, hand,
                              bool(a.end_flicks[i])
                              if i < len(a.end_flicks) else False))
    violations = []
    min_node_gap = None
    max_speed = None
    min_tail_gap = None
    for head, h_lane, end, e_lane, hand, e_flick in longs:
        dur = end - head
        min_node_gap = dur if min_node_gap is None else min(min_node_gap, dur)
        if dur < params.min_node_gap_beats - 1e-9:
            violations.append(
                f"节点间隔 {dur:.2f} 拍 < {params.name} 下限 "
                f"{params.min_node_gap_beats} 拍（头 @{head}）")
        if dur > 1e-9:
            speed = max(0, abs(e_lane - h_lane) - 1) / dur
            max_speed = speed if max_speed is None else max(max_speed, speed)
            if speed > params.tail_slide_speed + 1e-9:
                violations.append(
                    f"尾段横向速度 {speed:.2f} 轨/拍 > {params.name} 上限 "
                    f"{params.tail_slide_speed}（头 @{head} lane{h_lane}"
                    f"->尾 lane{e_lane}）")
        # 尾后同手首音（尾时刻及以后；同轨按 8 分、异轨按 tail_gap，
        # 绿条相接取 green_gap，尾带粉键再加 16 分一档）
        later = [(b, lane, kind) for b, lane, h, kind in notes
                 if h == hand and b >= end - 1e-9]
        if later:
            b, lane, kind = min(later)
            gap = b - end
            min_tail_gap = gap if min_tail_gap is None \
                else min(min_tail_gap, gap)
            req = 0.5 if lane == e_lane else params.tail_gap_beats
            if kind == "long":
                req = max(req, params.green_gap_beats)
            if e_flick:
                req += 0.25
            if gap < req - 1e-9:
                violations.append(
                    f"尾后同手间隔 {gap:.2f} 拍 < 要求 {req} 拍"
                    f"（尾 @{end} lane{e_lane}，下一音 @{b} lane{lane}）")
    # 双绿条并行节点同步（第四节第 5 条）：重叠绿条头/尾同拍
    for i in range(len(longs)):
        for j in range(i + 1, len(longs)):
            a, b = longs[i], longs[j]
            if a[0] < b[2] and b[0] < a[2] and (
                    abs(a[0] - b[0]) < 1e-9 or abs(a[2] - b[2]) < 1e-9):
                violations.append(
                    f"双绿条节点同拍（头 @{a[0]}/@{b[0]}，尾 @{a[2]}/@{b[2]}）")
    max_nodes = 2 if longs else 0
    if max_nodes > params.max_visible_nodes:
        violations.append(
            f"单条可见节点 {max_nodes} > {params.name} 上限 "
            f"{params.max_visible_nodes}")
    return {
        "n_longs": len(longs),
        "min_node_gap_beats": min_node_gap,
        "max_slide_speed": max_speed,
        "min_tail_gap_beats": min_tail_gap,
        "max_visible_nodes": max_nodes,
        "violations": violations,
    }
