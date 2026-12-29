"""谱面生成管线：音频 → 分析（整首歌一次）→ 五档取舍 + 轨道分配 → Chart。

流程
----
1. analyze()：onset（onset_impl 开关：glm 全频带谱通量 / band 分频带 /
   superflux，adapters 分发）→ BPM（恒速，tempo.py；或 ChartConfig.bpm
   显式给定，慢歌如エガクミライ的入口，meta 标注 bpm_source）→ 拍相位 /
   小节相位（beat.py + fusion.py）→ onset 量化到细分格 → 音高
   （pitch.py，pitch_backend 默认 pyin、无 librosa 时显式报错不 fallback
   到 yin）→ 段落（section.py，吸附到小节线）→ 候选池。
   band/superflux 不产 flux/flux_low 证据曲线，tempo/fusion 证据显式
   另跑 glm 取得并在 diagnostics 标注 evidence_impl，不冒充。
2. generate_chart()：五档（EASY/NORMAL/HARD/EXPERT/SPECIAL）等价编排
   generator_skeleton 的裁决层——密度账（density_budget：段落倍率
   归一封峰、2 秒窗峰值上限）→ note_select.select_notes 取舍与音符
   类型（粉键/双押/方向滑键按难度表默认开，EASY/NORMAL 无粉键、
   方向滑键仅 SPECIAL，ChartConfig.allow_* 可显式关）→ 长按保底
   （ensure_long_floor）→ 峰值封顶（enforce_peak_cap）→
   lane_assign.assign_lanes Viterbi 轨道分配（硬约束在该层）→
   reshape_doubles_and_greens 阶段 5 双押跨度/绿条跨轨落位
   （plans=events，轨迹经 adapters 写进 ChartNote.connections，
   内部 dict 与 Bestdori 导出都带 hidden/小数轨节点）→
   difficulty_predict 预测小难度等级（只预测不生成）。
   声部仲裁（阶段 6 遗留 F 接线）：分析层仍不产真实
   drum/vocal/melody 标签，主线用粗代理标签喂骨架
   apply_voice_arbitration——有频带向量（band/superflux）时按
   频带占比+音高派生，没有时按「有音高→旋律/人声、无音高→鼓、
   低音高短音→贝斯骨架」派生，人声段用段内有音高候选占比作
   vocal_proxy（知识体系 §1/R3/R7，vocal 与 melody 不细分）。
   代理标签有噪声，仲裁强度按 voice_arbitration_strength
   （默认 0.5）与原强度混合，不把骨架的硬降权（如 HARD 弱层
   ×0.3）原样压到代理标签上。无音高且无频带时优雅降级跳过
   （meta voice_arbitration="skipped_no_source_labels"），不崩、
   不冒充。ChartConfig.voice_arbitration=False 可关。
   重复段复现（同轮接线）：段落检测不产 repeat_group_id 时，
   主线用候选指纹（相对拍位强度/音高/质心）算段落两两相似度
   派生重复组（长度差 ≤20%、能量级差 ≤1、相似度 ≥
   repeat_min_similarity）；检测器将来产出 repeat_group_id 时
   优先用检测器的。复现形态按知识体系 §13.4：EASY/NORMAL
   exact 同轨复现，HARD 起镜像复现（节奏/种类不变、轨道
   6-lane、方向键翻向，复用骨架 mirror_assigned）；组内 ≥3 次
   时末次不复现（最后副歌应升级不是复现）。复现带守卫：
   目标段与首次段事件数比 0.75–1.33、长按尾不越段界、与段外
   事件同拍/同轨长按重叠的复现事件丢弃、复现后 2 秒峰值不超
   复现前与峰值上限的较大者（超了整段回滚）——骨架
   apply_repeat_mirror 只查同拍冲突、docstring 明示正式启用前
   要补这些检查，故主线用带守卫的复现实现、只复用其镜像核心。
   无重复段时 meta repeat_mirror="no_repeat_detected"。
   ChartConfig.repeat_mirror=False 可关。
   模块间结构翻译全走 adapters.py（不藏阈值、不填默认值）。

候选池（_build_candidates）
--------------------------
- 量化吸附误差超过 tolerance 的 onset 丢掉；落在同一格的多个 onset 合并，取最强者
  （同一击被检成双峰很常见，强度相加会虚高）。
- pitch：onset 时刻的音高（midi_at），无音高为 None。真实混音里音高只能覆盖
  10%~35% 的帧（见 scripts/pitch_check.py），所以它只是轨道分配的软目标。
- 持续音 → 长按候选，两条证据：
  (a) 稳定音高段（note_segments，≥ min_long_beats 拍）：最可靠，不要求中间没有
      别的 onset（人声延音时鼓点照打，官方谱就是"一手绿条一手打点"）；
  (b) 能量持续（_build_candidates 内双判据：击打抬升 + 间隙末端维持）且到下一个候选之前没有别的 onset：
      留给没有音高的歌。两条都要求至少 1 拍，免得 8 分连奏里塞满半拍长按。
- section_mult：所在段落的密度倍率（主歌 0.6~0.8、副歌 1.0 …）。

拍相位不可靠时的降级（rival_ratio 接近 1，整拍位和 8 分位强度相当）：
正拍 / 8 分 / 小节头权重拉平，让 onset 强度而不是拍位决定取舍；
小节相位不可靠时小节头权重 = 正拍权重。

难度 = 配置（ChartConfig）：BPM（None 自动估计）、onset 实现与音高后端开关、
各分析器参数、允许的音符类型、取舍参数覆盖、轨道代价权重、DP 束宽。
note_select / lane_assign 的小节桶写死 4 拍小节：beats_per_bar != 4 时
generate_chart 显式抛错（analyze 本身不受影响），不静默按 4/4 生成。
"""

from __future__ import annotations

import importlib.util
import math
from dataclasses import asdict, dataclass, field, replace

import numpy as np

from . import adapters
from .beat import BeatGrid
from .difficulty_predict import predict_level
from .fusion import (
    chroma_from_signal, curve_peaks, fuse_grid, hcdf_from_chroma, octave_candidates,
)
from .lane_assign import DIFFICULTIES as LANE_DIFFICULTIES
from .lane_assign import CostWeights, assign_lanes
from .note_select import DIFFICULTIES as SELECT_DIFFICULTIES
from .note_select import select_notes
from .pitch import PitchResult, estimate_pitches, note_segments
from .section import detect_sections, snap_to_bars
from .select import Candidate
from .stft import frame_times, freqs, hann, magnitude_spectrogram
from .tempo import estimate_tempo

# 长窗 chroma 的帧移（样本）；与 fusion.chroma_from_signal 的默认 hop 一致
CHROMA_HOP = 1024

__all__ = [
    "DIFFICULTIES",
    "ChartConfig",
    "ChartNote",
    "Chart",
    "AnalysisResult",
    "analyze",
    "generate_chart",
    "generate_chart_from_audio",
    "analyze_and_generate",
]

DIFFICULTIES = ("EASY", "NORMAL", "HARD", "EXPERT", "SPECIAL")

# 拍位权重（与 select/note_select 参数表同口径）：note_select 打分里
# 写死这一组，rival 拉平靠逐候选强度偏移 1.2*(拉平权重-原权重) 实现
# （打分 = 1.2*拍位权重 + clip(强度) + 段落项，偏移后等价于换权重；
# 强度贴近 0/1 时 clip 会让拉平不完全，属已知近似）。
_POS_W = {"bar": 1.0, "beat": 0.85, "8th": 0.6, "16th": 0.35,
          "triplet": 0.3, "other": 0.15}


# ---------------------------------------------------------------- 配置


@dataclass
class ChartConfig:
    """难度与分析参数都是配置。默认值：五档按难度表出全音符类型。"""

    bpm: float | None = None              # None → estimate_tempo；给定值跳过估计（慢歌入口），meta 标注 bpm_source='given'
    beats_per_bar: int = 4                # 生成层小节桶写死 4，!=4 时 generate_chart 抛错
    onset_impl: str = "glm"               # 'glm' | 'band' | 'superflux'（adapters 分发）
    onset_kw: dict = field(default_factory=dict)   # 透传给所选 onset 实现，语义不跨实现通用
    # 校准结论（calibration/）：中心 130、σ=2 个八度的近平先验 + 低频带 ACF 融合
    tempo_kw: dict = field(default_factory=lambda: dict(prior_bpm=130.0, prior_sigma=2.0, low_weight=1.0))
    # 融合模块参数（fusion.fuse_grid）：prior_centers 双先验中心，prior_centers[0] 为主线
    fusion_kw: dict = field(default_factory=lambda: dict(prior_centers=(120.0, 150.0)))
    pitch_kw: dict | None = field(default_factory=lambda: dict(fmin=150.0, fmax=1600.0, pre_emphasis=0.97))
    # 默认 pyin；本机无 librosa 时 analyze 显式抛 ImportError，不 fallback 到 yin
    # （要用 yin 须显式 pitch_backend='yin'，测试即如此）
    pitch_backend: str = "pyin"
    tolerance_ms: float = 60.0            # 量化吸附容差，超过则丢弃该 onset
    # 音符类型开关：None = 按难度表默认开（EASY/NORMAL 无粉键、方向滑键仅
    # SPECIAL；表里没有的不因 True 凭空生成）；False = 显式关
    # （比例清零 + 轨道层禁用）；True = 显式开（仍受难度表上限约束）
    allow_flick: bool | None = None
    allow_double: bool | None = None
    allow_directional: bool | None = None
    select_overrides: dict = field(default_factory=dict)   # {难度: {note_select.SelectParams 字段: 值}}，旧名 directional_ratio 自动译为 slide_ratio
    # 密度微调（可复用，非单曲硬编码）：density_scale 整体缩放目标
    # NPS 区间/中点（如 1.05 = 稍微加难）；section_mult_floor 给
    # 归一后段落倍率设下限，专门抬低能量段密度（配额重分配 +
    # 越过合成补点 0.8 门槛），高能量段靠 density_scale 补偿不降。
    # 默认 1.0/None = 阶段 5 校准原样。
    density_scale: float = 1.0
    # Optional section weights in absolute seconds. Shared by Studio and MCP.
    phrase_density: list[tuple[float, float, float]] = field(default_factory=list)
    tail_inclusive: bool = False
    section_mult_floor: float | None = None
    # 声部仲裁 / 重复段复现（阶段 6 遗留 F）：默认开（代理标签 +
    # 软混合、重复组派生 + 守卫复现，见模块 docstring）；关掉即
    # 回到阶段 5 主线行为。strength 是仲裁混合系数 0~1（0=不调、
    # 1=骨架硬仲裁原样），代理标签噪声下默认 0.5。
    # repeat_min_similarity 是段落指纹相似度门槛（0~1）。
    voice_arbitration: bool = True
    voice_arbitration_strength: float = 0.5
    repeat_mirror: bool = True
    repeat_min_similarity: float = 0.60
    # 长按
    min_long_beats: float = 1.0
    max_long_beats: float = 8.0
    sustain_gate: float = 1.15         # 能量持续判据 ①：击打后峰值 / 击打前能量 的门槛
    sustain_floor: float = 0.45        # 能量持续判据 ②：间隙末端能量 / 击打后峰值 的下限
    # 拍相位不可靠的降级阈值（rival_ratio 高于此值就拉平正拍/8 分权重）
    rival_degrade: float = 0.9
    # 轨道分配
    centroid_fallback: bool = True     # 无音高的 onset 用谱质心做"高音靠右"的弱目标
    lane_weights: dict = field(default_factory=dict)       # CostWeights 字段覆盖
    beam: int = 320


# ---------------------------------------------------------------- 谱面数据结构


@dataclass
class ChartNote:
    time_ms: float
    lane: int                       # 0 左 ~ 6 右
    type: str = "tap"               # tap / long / flick / slide
    end_ms: float | None = None     # long / slide 的结束时刻
    end_lane: int | None = None     # slide 的尾轨；long 与 lane 相同
    end_flick: bool = False
    direction: str | None = None    # flick / slide 的方向："left" / "right" / "up"
    hand: int | None = None         # 0 左手 / 1 右手（分配结果，仅供分析）
    # long 轨迹节点（含头尾）：[{"time_ms", "lane", "hidden"?}, ...]，
    # lane 可为小数（SP hidden_arc）；None = 无轨迹信息（头尾直条）
    connections: list | None = None


@dataclass
class Chart:
    title: str
    difficulty: str
    bpm: float
    offset_ms: float                # 网格第一拍的时刻（音频时间 0 起算）
    bar_start_mod: int
    duration_ms: float
    notes: list[ChartNote] = field(default_factory=list)
    meta: dict = field(default_factory=dict)

    def sorted_notes(self) -> list[ChartNote]:
        return sorted(self.notes, key=lambda n: (n.time_ms, n.lane))

    def stats(self, window_s: float = 10.0) -> dict:
        """音符数（官方口径：长按非 hidden 节点各计 1，fold 可见
        中点计 1、hidden 不计；方向滑键计 1）、NPS、类型占比、
        轨道分布（头轨）、每 window_s 秒密度（判定点口径）。"""
        heads = len(self.notes)
        press_times = []
        for n in self.notes:
            if n.type == "long" and n.connections:
                press_times.extend(c["time_ms"] for c in n.connections
                                   if not c.get("hidden"))
            else:
                press_times.append(n.time_ms)
                if n.type == "long" and n.end_ms is not None:
                    press_times.append(n.end_ms)
        notes = len(press_times)
        tails = notes - heads
        dur_s = self.duration_ms / 1000.0
        lanes = np.zeros(7, dtype=int)
        types: dict[str, int] = {}
        for n in self.notes:
            lanes[n.lane] += 1
            types[n.type] = types.get(n.type, 0) + 1
        n_win = max(1, int(np.ceil(dur_s / window_s)))
        press_per_win, _ = np.histogram(
            [t / 1000.0 for t in press_times], bins=n_win,
            range=(0, n_win * window_s))
        return {
            "events": heads,
            "notes": notes,
            "nps": notes / dur_s if dur_s > 0 else 0.0,
            "types": types,
            "long_ratio": tails / max(1, heads),
            "lanes": lanes.tolist(),
            "duration_s": dur_s,
            "density_window_s": window_s,
            "density": press_per_win.tolist(),
        }

    def to_dict(self) -> dict:
        """内部 JSON 的 dict。不适用的字段不出现（end_ms / end_lane / direction / hand / connections），与评估器口径一致。"""
        return {
            "meta": {
                "title": self.title,
                "difficulty": self.difficulty,
                "bpm": self.bpm,
                "offset_ms": self.offset_ms,
                "bar_start_mod": self.bar_start_mod,
                "duration_ms": self.duration_ms,
                **self.meta,
            },
            "notes": [_note_dict(n) for n in self.sorted_notes()],
        }

    @classmethod
    def from_dict(cls, data: dict) -> "Chart":
        meta = dict(data["meta"])
        core = {k: meta.pop(k) for k in ("title", "difficulty", "bpm", "offset_ms", "bar_start_mod", "duration_ms") if k in meta}
        notes = [ChartNote(**{k: v for k, v in n.items() if k in ChartNote.__dataclass_fields__}) for n in data["notes"]]
        return cls(notes=notes, meta=meta, **core)


def _note_dict(n: ChartNote) -> dict:
    d = {"time_ms": n.time_ms, "lane": n.lane, "type": n.type}
    if n.end_ms is not None:
        d["end_ms"] = n.end_ms
    if n.end_lane is not None:
        d["end_lane"] = n.end_lane
    if n.end_flick:
        d["end_flick"] = True
    if n.direction is not None:
        d["direction"] = n.direction
    if n.hand is not None:
        d["hand"] = n.hand
    if n.connections is not None:
        d["connections"] = [dict(c) for c in n.connections]
    return d


# ---------------------------------------------------------------- 分析


@dataclass
class AnalysisResult:
    """整首歌分析一次的结果；generate_chart 对每个难度各跑一遍取舍 + 轨道。"""

    bpm: float
    grid: BeatGrid
    duration_s: float
    onset_times: np.ndarray
    onset_strengths: np.ndarray
    beats: np.ndarray                 # 每个 onset 量化后的拍数（相对网格第一拍）
    grid_types: list
    candidates: list   # list[Candidate]，按拍升序
    pitch: PitchResult | None
    pitch_segments: list
    sections: list
    diagnostics: dict
    # 融合模块消费的特征（报告 / 人工核对用）：低频通量峰、HCDF 峰
    low_times: np.ndarray | None = None
    low_strengths: np.ndarray | None = None
    hcdf_times: np.ndarray | None = None
    hcdf_values: np.ndarray | None = None
    # 来源标注：bpm 是给定还是估计、onset 用哪套实现（band/superflux
    # 的频带标注在 onset_sources，glm 为 None）、音高后端（pitch_kw=None 时为 None）
    bpm_source: str = "estimated"     # 'given' | 'estimated'
    onset_impl: str = "glm"
    onset_sources: np.ndarray | None = None
    pitch_backend: str | None = None
    # 候选级频带标注（band/superflux 才有，与 candidates 等长对齐，
    # 同格合并时跟随留下的最强 onset）；glm 为 None。声部仲裁的
    # 粗标签派生用它，没有时退到音高代理（见模块 docstring）。
    candidate_sources: list | None = None        # list[str] low/mid/high
    candidate_band_strengths: np.ndarray | None = None  # (N, 3) low/mid/high


def _energy_envelope(y: np.ndarray, sr: int, n_fft: int = 1024, hop_length: int = 256):
    """帧 RMS（Parseval：Σ(w·x)² = (|X0|² + 2Σ|Xk|² + |X_{N/2}|²)/N，再除以窗能量 Σw²）
    与归一化谱质心（0~1，越大越"硬"）。"""
    mag = magnitude_spectrogram(y, n_fft, hop_length)
    power = mag**2
    n = mag.shape[1]
    total = power[:, 0] + 2.0 * power[:, 1:-1].sum(axis=1) + power[:, -1] if n > 2 else power.sum(axis=1)
    w = hann(n_fft)
    rms = np.sqrt(np.maximum(total, 0.0) / (n_fft * np.sum(w**2)))
    f = freqs(n_fft, sr)
    amp = mag[:, 1:]
    centroid = (amp * f[1:]).sum(axis=1) / np.maximum(amp.sum(axis=1), 1e-12)
    t = frame_times(mag.shape[0], sr, hop_length)
    return t, rms, np.clip(centroid / (sr / 2.0), 0.0, 1.0)


def _section_multiplier(t: float, sections: list) -> float:
    for s in sections:
        if s["start_s"] <= t < s["end_s"]:
            return float(s.get("density_multiplier", 1.0))
    return 1.0


def _build_candidates(
    times, strengths, beats, grid_types, grid: BeatGrid, energy_t, energy, centroid,
    pitch: PitchResult | None, segments: list, sections: list, cfg: ChartConfig,
    duration_s: float = 0.0, sources=None, band_strengths=None,
    labels_out: dict | None = None,
) -> tuple[list, dict]:
    """量化 onset → 合并同格 → 音高 / 持续音 / 段落倍率 → Candidate 列表。

    sources / band_strengths（band/superflux 的频带标注，与 times
    等长）随同格合并跟随留下的最强 onset，逐候选对齐后写进
    labels_out["candidate_sources" / "candidate_band_strengths"]
    （没给标注时写 None）；不进 Candidate 本身（select.Candidate
    无此字段，声部派生在 generate_chart 侧读平行数组）。
    """
    times = np.asarray(times, dtype=float)
    beats = np.asarray(beats, dtype=float)
    keep = np.array([g != "off" for g in grid_types], dtype=bool) & (times >= 0.0)
    info = {"n_onsets": int(len(times)), "n_off_grid": int((~keep).sum())}
    idx = np.argsort(beats[keep], kind="stable")
    src_times, src_beats, src_str = times[keep][idx], beats[keep][idx], strengths[keep][idx]
    src_sources = (np.asarray(sources, dtype=object)[keep][idx]
                   if sources is not None else None)
    src_bands = (np.asarray(band_strengths, dtype=float)[keep][idx]
                 if band_strengths is not None else None)

    midi = pitch.midi_at(src_times) if pitch is not None else np.full(len(src_times), np.nan)
    cent = np.interp(src_times, energy_t, centroid)
    cands: list[Candidate] = []
    cand_times: list[float] = []
    cand_sources: list = []
    cand_bands: list = []
    for i in range(len(src_times)):
        if cands and abs(src_beats[i] - cands[-1].beat) < 1e-6:
            if src_str[i] > cands[-1].strength:  # 同格合并：留最强的那一个
                cands[-1].strength = float(src_str[i])
                cands[-1].pitch = float(midi[i]) if np.isfinite(midi[i]) else cands[-1].pitch
                cands[-1].centroid = float(cent[i])
                cand_times[-1] = float(src_times[i])
                if src_sources is not None:
                    cand_sources[-1] = str(src_sources[i])
                if src_bands is not None:
                    cand_bands[-1] = src_bands[i]
            continue
        cands.append(Candidate(
            beat=float(round(src_beats[i] * 12) / 12),   # 拍数取整到 1/12（含三连），去掉浮点毛刺
            strength=float(src_str[i]),
            pitch=float(midi[i]) if np.isfinite(midi[i]) else None,
            centroid=float(cent[i]),
            section_mult=_section_multiplier(float(src_times[i]), sections),
        ))
        cand_times.append(float(src_times[i]))
        if src_sources is not None:
            cand_sources.append(str(src_sources[i]))
        if src_bands is not None:
            cand_bands.append(src_bands[i])
    if labels_out is not None:
        labels_out["candidate_sources"] = cand_sources if src_sources is not None else None
        labels_out["candidate_band_strengths"] = (
            np.asarray(cand_bands, dtype=float).reshape(-1, 3)
            if src_bands is not None else None)
    cand_times_a = np.array(cand_times)
    info["n_candidates"] = len(cands)
    info["n_pitched"] = sum(1 for c in cands if c.pitch is not None)

    # 持续音 (a)：稳定音高段。证据分档（反哺轮 O，R11）：>=1 拍
    # 长绿证据；0.5-1 拍保留为短绿证据（note_select 按档
    # min_long_beats 消费，E/N 仍只用 >=1 拍），旧版一刀切
    # >=1 拍使短绿无采音来源、绿条供给被压
    beat_sec = grid.beat_sec
    n_seg = 0
    for seg in segments:
        dur_beats = (seg["end_s"] - seg["start_s"]) / beat_sec
        if dur_beats < min(cfg.min_long_beats, 0.5) or not cands:
            continue
        j = int(np.argmin(np.abs(cand_times_a - seg["start_s"])))
        if abs(cand_times_a[j] - seg["start_s"]) > 0.25:
            continue
        s = min(dur_beats, cfg.max_long_beats)
        if s > cands[j].sustain_beats:
            cands[j].sustain_beats = float(s)
            if cands[j].pitch is None:
                cands[j].pitch = float(seg["midi_median"])
            n_seg += 1
    # 持续音 (b)：没有稳定音高时看能量。到下一个候选前没有 onset，且
    #   ① 这一击确实把能量抬起来了（击打后 100 ms 内峰值 ≥ gate × 击打前），
    #   ② 到间隙末尾能量还维持在峰值的 floor 以上。
    # 鼓点打完会衰减回背景（② 不过），响段里的弱 onset 抬不起能量（① 不过）。
    # 以击打帧能量为基准的判据在响段里会失灵：弱 onset 之后背景一直高于它的
    # 45 %，快歌里 30% 的候选都被判成持续音。能量帧长 46 ms，击打前 / 间隙末
    # 的窗口都避开相邻 onset 的攻击沿 60 ms，否则窗口糊进邻击、判据对每一击都成立。
    n_energy = 0
    guard_s = 0.06
    for i, c in enumerate(cands):
        if c.sustain_beats > 0.0:
            continue
        nxt = cands[i + 1].beat if i + 1 < len(cands) else np.inf
        gap = min(nxt - c.beat, cfg.max_long_beats)
        if gap < 0.5 - 1e-9:
            continue  # 0.5-1 拍短绿证据分档（见 (a) 注），<0.5 不判
        t0 = cand_times[i]
        t1 = min(t0 + gap * beat_sec, duration_s)
        before = _mean_energy(energy_t, energy, t0 - 0.20, t0 - guard_s)
        peak = _max_energy(energy_t, energy, t0, t0 + 0.10)
        end_w = min(0.15, (t1 - t0) / 3.0)
        after = _mean_energy(energy_t, energy, t1 - guard_s - end_w, t1 - guard_s)
        # 短间隙（0.5-1 拍）能量判据收紧一档：间隙短时背景能量
        # 本就没衰减完，floor 抬高防把普通八分连打判成持续音
        floor = cfg.sustain_floor if gap >= 1.0 else max(
            cfg.sustain_floor, 0.65)
        if peak >= cfg.sustain_gate * before and after >= floor * peak:
            c.sustain_beats = float(gap)
            n_energy += 1
    for c in cands:
        if c.sustain_beats < 0.5 - 1e-9:
            c.sustain_beats = 0.0
    info["n_sustain"] = sum(1 for c in cands if c.sustain_beats > 0.0)
    info["n_sustain_pitch"] = n_seg
    info["n_sustain_energy"] = n_energy
    return cands, info


def _window(energy_t: np.ndarray, t_a: float, t_b: float) -> slice:
    """[t_a, t_b) 覆盖的帧范围；窗内不足一帧时取 t_a 处最近的一帧。"""
    if len(energy_t) == 0:
        return slice(0, 0)
    i0, i1 = int(np.searchsorted(energy_t, t_a)), int(np.searchsorted(energy_t, t_b))
    if i1 <= i0:
        i0 = min(i0, len(energy_t) - 1)
        return slice(i0, i0 + 1)
    return slice(i0, i1)


def _mean_energy(energy_t: np.ndarray, energy: np.ndarray, t_a: float, t_b: float) -> float:
    """[t_a, t_b) 内各帧能量的均值。"""
    w = _window(energy_t, t_a, t_b)
    return float(np.mean(energy[w])) if len(energy[w]) else 0.0


def _max_energy(energy_t: np.ndarray, energy: np.ndarray, t_a: float, t_b: float) -> float:
    """[t_a, t_b) 内各帧能量的最大值。"""
    w = _window(energy_t, t_a, t_b)
    return float(np.max(energy[w])) if len(energy[w]) else 0.0


def _validate_config(cfg: ChartConfig) -> None:
    """开关取值先验：未知实现/后端、给定 BPM 非正都在跑分析前抛错。"""
    if cfg.onset_impl not in adapters.ONSET_IMPLS:
        raise ValueError(f"未知 onset_impl {cfg.onset_impl!r}，可选 {adapters.ONSET_IMPLS}")
    if cfg.pitch_backend not in ("yin", "pyin"):
        raise ValueError(f"未知 pitch_backend {cfg.pitch_backend!r}，可选 'yin' / 'pyin'")
    if cfg.pitch_kw is not None and cfg.pitch_backend == "pyin" \
            and importlib.util.find_spec("librosa") is None:
        raise ImportError(
            "pitch_backend='pyin' 需要 librosa（pip install 'chartforge[pyin]'）；"
            "本机无 librosa 时显式报错，不 fallback 到 yin——"
            "要用 yin 请显式设 ChartConfig(pitch_backend='yin')")
    if cfg.bpm is not None and not (math.isfinite(cfg.bpm) and cfg.bpm > 0):
        raise ValueError(f"给定 bpm 须为正有限数，收到 {cfg.bpm!r}")
    for name in ("allow_flick", "allow_double", "allow_directional"):
        value = getattr(cfg, name)
        if value is not None and not isinstance(value, bool):
            raise ValueError(f"{name} 须为 None/True/False，收到 {value!r}")


def analyze(y: np.ndarray, sr: int, config: ChartConfig | None = None) -> AnalysisResult:
    """整首歌分析一次：onset、BPM、拍格、量化、音高、段落 → 候选池。

    BPM 来源二选一并标注 bpm_source：ChartConfig.bpm 显式给定
    （'given'，跳过估计——エガクミライ这类慢歌估计易翻倍时的入口，
    给定值仍过 fusion 定相位/小节相位）或 estimate_tempo 估计
    （'estimated'）。校准与盲测不得把官方 BPM 经 ChartConfig.bpm
    喂回来冒充估计，bpm_source 就是为此留的审计标注。

    onset_impl='band'/'superflux' 时，候选 onset 来自所选实现，
    但 tempo/fusion 的 flux/flux_low 证据曲线那两套不产，显式另跑
    glm（默认参数）取得，diagnostics['evidence_impl']='glm' 标注；
    onset_kw 只透传给所选实现。
    """
    cfg = config or ChartConfig()
    y = np.asarray(y, dtype=np.float64)
    if y.ndim != 1 or len(y) < 1024:
        raise ValueError("analyze 需要一维、至少 1024 样本的音频")
    _validate_config(cfg)
    duration_s = len(y) / sr

    track = adapters.detect_onsets(y, sr, cfg.onset_impl, cfg.onset_kw)
    if cfg.onset_impl == "glm":
        evidence = track
    else:
        evidence = adapters.detect_onsets(y, sr, "glm")
    flux, flux_low, fps, hop = adapters.require_flux_evidence(evidence)
    # 段落检测与 BPM 无关，先于拍格做：未吸附的段落边界只作融合证据（已吸附的边界作相位证据是循环论证）
    sections_raw = detect_sections(y, sr)
    if cfg.bpm is not None:
        bpm_source = "given"
        tempo_top, candidates_bpm = float(cfg.bpm), []
        bpm_candidates = [float(cfg.bpm)]
    else:
        bpm_source = "estimated"
        tempo = estimate_tempo(flux, fps, odf_low=flux_low, **cfg.tempo_kw)
        candidates_bpm = [(float(b), float(s)) for b, s in tempo.candidates]
        tempo_top = candidates_bpm[0][0]
        bpm_candidates = octave_candidates(candidates_bpm, min_bpm=cfg.tempo_kw.get("min_bpm", 60.0),
                                           max_bpm=cfg.tempo_kw.get("max_bpm", 250.0))
    # 融合证据：低频通量峰（low 族）、长窗 STFT 的 chroma → HCDF 峰（hcdf 族）、未吸附段落边界（section 族）
    low_times, low_strengths = curve_peaks(flux_low, fps, hop, sr)
    chroma, chroma_fps = chroma_from_signal(y, sr)
    hcdf_times, hcdf_values = curve_peaks(hcdf_from_chroma(chroma), chroma_fps, CHROMA_HOP, sr, min_interval=0.25)
    fused = fuse_grid(
        track.times, track.strengths, bpm_candidates, acf_scores=candidates_bpm or None,
        low_times=low_times, low_strengths=low_strengths, hcdf_times=hcdf_times, hcdf_values=hcdf_values,
        section_boundaries=[s["start_s"] for s in sections_raw[1:]],
        beats_per_bar=cfg.beats_per_bar, **cfg.fusion_kw,
    )
    bpm = fused["bpm"]
    grid = BeatGrid(
        bpm=bpm, offset=fused["offset"], bar_start_mod=fused["bar_start_mod"], beats_per_bar=cfg.beats_per_bar,
        rival_ratio=fused["rival_ratio"], bar_scores=tuple(fused["bar_scores"]),
        bar_confidence=fused["bar_confidence"], bar_ambiguous=fused["bar_ambiguous"], fusion=fused,
    )
    q = grid.quantize(track.times, tolerance_ms=cfg.tolerance_ms)

    pitch, segments = None, []
    if cfg.pitch_kw is not None:
        try:
            pitch = estimate_pitches(y, sr, backend=cfg.pitch_backend, **cfg.pitch_kw)
        except ImportError as exc:  # find_spec 预检与实际 import 之间的竞态兜底，仍不 fallback
            raise ImportError(
                f"pitch_backend={cfg.pitch_backend!r} 不可用：{exc}；"
                "不 fallback 到其他后端") from exc
        segments = note_segments(pitch)

    energy_t, energy, centroid = _energy_envelope(y, sr)
    sections = snap_to_bars(sections_raw, bpm, grid.first_barline, beats_per_bar=cfg.beats_per_bar)
    labels_out: dict = {}
    cands, info = _build_candidates(
        track.times, track.strengths, q["beats"], q["grid_types"], grid,
        energy_t, energy, centroid, pitch, segments, sections, cfg, duration_s,
        sources=track.sources, band_strengths=track.band_strengths,
        labels_out=labels_out,
    )
    diag = {
        **info,
        "bpm_source": bpm_source,
        "onset_impl": cfg.onset_impl,
        "evidence_impl": evidence.impl,
        **(pitch.diagnostics if pitch is not None else {"pitch_backend": None}),
        "bpm_candidates": candidates_bpm,
        "bpm_tempo_top": tempo_top,
        "rival_ratio": grid.rival_ratio,
        "bar_reliable": grid.bar_reliable() and not grid.bar_ambiguous,
        "bar_ambiguous": grid.bar_ambiguous,
        "bar_confidence": grid.bar_confidence,
        "octave_agree": fused["octave_agree"],
        "octave_ambiguity": fused.get("octave_ambiguity"),
        "bar_scores": list(grid.bar_scores),
        "n_low_peaks": int(len(low_times)),
        "n_hcdf_peaks": int(len(hcdf_times)),
        "sections": [{k: v for k, v in s.items() if k in ("start_s", "end_s", "energy_level", "density_multiplier")} for s in sections],
        "sections_raw": [s["start_s"] for s in sections_raw],
        "n_pitch_segments": len(segments),
    }
    return AnalysisResult(
        bpm=bpm, grid=grid, duration_s=duration_s,
        onset_times=track.times, onset_strengths=track.strengths,
        beats=q["beats"], grid_types=q["grid_types"], candidates=cands,
        pitch=pitch, pitch_segments=segments, sections=sections, diagnostics=diag,
        low_times=low_times, low_strengths=low_strengths, hcdf_times=hcdf_times, hcdf_values=hcdf_values,
        bpm_source=bpm_source, onset_impl=cfg.onset_impl,
        onset_sources=track.sources,
        pitch_backend=(pitch.backend if pitch is not None else None),
        candidate_sources=labels_out.get("candidate_sources"),
        candidate_band_strengths=labels_out.get("candidate_band_strengths"),
    )


# ---------------------------------------------------------------- 生成


def _effective_allows(difficulty: str, cfg: ChartConfig) -> dict:
    """音符类型有效开关 = 难度表上限 AND 配置未显式关。

    表上限：粉键 HARD 起（EASY/NORMAL 无粉键）、方向滑键仅 SPECIAL、
    双押五档皆有（官方 EASY 组占比 18.4%）。allow_*=True 不突破表上限（不凭空
     编造比例），=False 显式关，=None 按表默认开。
    """
    table = SELECT_DIFFICULTIES[difficulty]
    lane = LANE_DIFFICULTIES[difficulty]
    return {
        "flick": table.flick_ratio > 0 and lane.allow_flick and cfg.allow_flick is not False,
        "double": table.double_ratio > 0 and lane.allow_double and cfg.allow_double is not False,
        "directional": table.slide_ratio > 0 and lane.allow_directional
        and cfg.allow_directional is not False,
    }


def _select_params(difficulty: str, cfg: ChartConfig):
    """note_select 参数：难度表 → select_overrides → allow 开关清零（开关最后生效）。"""
    if difficulty not in SELECT_DIFFICULTIES:
        raise ValueError(f"未知难度 {difficulty!r}，可选 {DIFFICULTIES}")
    params = SELECT_DIFFICULTIES[difficulty]
    overrides = dict(cfg.select_overrides.get(difficulty, {}))
    if "directional_ratio" in overrides:   # 阶段 2 select.py 的旧字段名
        if "slide_ratio" in overrides:
            raise ValueError("select_overrides 同时给了 directional_ratio 与 slide_ratio")
        overrides["slide_ratio"] = overrides.pop("directional_ratio")
    if overrides:
        params = replace(params, **overrides)   # 未知字段由 dataclass 抛 TypeError
    allows = _effective_allows(difficulty, cfg)
    if cfg.density_scale <= 0:
        raise ValueError(f"density_scale 须为正: {cfg.density_scale}")
    if cfg.density_scale != 1.0:
        s = cfg.density_scale
        params = replace(params, nps_lo=params.nps_lo * s,
                         nps_hi=params.nps_hi * s,
                         nps_target=params.nps_target * s)
    return replace(
        params,
        double_ratio=params.double_ratio if allows["double"] else 0.0,
        flick_ratio=params.flick_ratio if allows["flick"] else 0.0,
        slide_ratio=params.slide_ratio if allows["directional"] else 0.0,
    )


def _position_weights(grid: BeatGrid, cfg: ChartConfig) -> tuple[dict, bool]:
    """拍相位不可靠（rival_ratio 高）→ 拉平正拍/8 分；小节相位不可靠 → 小节头 = 正拍。"""
    pos_w = dict(_POS_W)
    flat = grid.rival_ratio >= cfg.rival_degrade
    if flat:
        pos_w["bar"] = pos_w["beat"] = pos_w["8th"] = 0.8
    elif not grid.bar_reliable():
        pos_w["bar"] = pos_w["beat"]
    return pos_w, flat


# ---------------------------------------------------------------- 声部仲裁（代理标签）

# 人声段代理（知识体系 R7 的弱版）：段内有音高候选占比达到此值
# 判人声段，vocal 与 melody 不细分（VOICE_TABLE 两者权重本就
# 相同，差别只在人声段/间奏修正项）。D 级起始值。
_VOCAL_PROXY_MIN_RATIO = 0.30
_VOCAL_PROXY_MIN_CANDS = 8
# 低音高短音按贝斯骨架（drum 层）处理：贝斯基频多在音高检测
# 下限附近，检出的低音高短促 onset 更像骨架而非主旋律。
_BASS_MIDI_MAX = 55.0


def _candidate_section_index(analysis: AnalysisResult, cand) -> int | None:
    t = analysis.grid.offset + cand.beat * analysis.grid.beat_sec
    for i, s in enumerate(analysis.sections):
        if s["start_s"] <= t < s["end_s"]:
            return i
    return None


def _derive_voice_labels(analysis: AnalysisResult):
    """候选粗声部标签（drum/vocal/melody/other）+ 人声段标记。

    返回 (labels | None, vocal_flags, detail)。labels 为 None 表示
    无源可派生（候选全无音高且无频带向量），调用方优雅降级跳过
    仲裁。派生规则（知识体系 §1/R3）：频带向量在时 low 占优→
    drum、mid+有音高→melody/vocal、high 占优且无音高→drum
    （镲/军鼓 crack）、其余无音高→other；无频带时有音高→
    melody/vocal（低音高短音→drum 贝斯骨架）、无音高→drum。
    这是粗代理不是分类器，detail 里如实标 source=band/proxy。
    """
    cands = analysis.candidates
    # getattr 兜底：旧版 pickle 的 AnalysisResult 没有这两个字段
    bands = getattr(analysis, "candidate_band_strengths", None)
    if bands is not None and len(bands) != len(cands):
        bands = None
    has_pitch = any(c.pitch is not None for c in cands)
    detail = {"label_source": "band" if bands is not None else "proxy",
              "n_candidates": len(cands),
              "n_pitched": sum(1 for c in cands if c.pitch is not None)}
    if not cands or (not has_pitch and bands is None):
        return None, [False] * len(cands), detail
    # 人声段：检测器给了 vocal 就用检测器的，否则段内有音高占比代理
    sec_idx = [_candidate_section_index(analysis, c) for c in cands]
    vocal_sections: list[int] = []
    for i, s in enumerate(analysis.sections):
        if isinstance(s.get("vocal"), bool):
            if s["vocal"]:
                vocal_sections.append(i)
            continue
        members = [c for c, j in zip(cands, sec_idx) if j == i]
        if len(members) >= _VOCAL_PROXY_MIN_CANDS:
            ratio = sum(1 for c in members if c.pitch is not None) / len(members)
            if ratio >= _VOCAL_PROXY_MIN_RATIO:
                vocal_sections.append(i)
    vocal_set = set(vocal_sections)
    vocal_flags = [j in vocal_set for j in sec_idx]
    labels: list[str] = []
    for i, c in enumerate(cands):
        melodic = "vocal" if vocal_flags[i] else "melody"
        if bands is not None:
            row = np.asarray(bands[i], dtype=float)
            total = float(row.sum())
            low, mid, high = (row / total).tolist() if total > 0 else (0.0, 0.0, 0.0)
            if low >= 0.5 and (c.pitch is None or c.pitch < 58.0):
                labels.append("drum")
            elif c.pitch is not None and mid >= 0.35:
                labels.append(melodic)
            elif c.pitch is None and high >= 0.5:
                labels.append("drum")
            elif c.pitch is not None:
                labels.append(melodic)
            else:
                labels.append("other")
        elif c.pitch is None:
            labels.append("drum")
        elif c.pitch < _BASS_MIDI_MAX and c.sustain_beats < 1.0:
            labels.append("drum")
        else:
            labels.append(melodic)
    counts: dict[str, int] = {}
    for lab in labels:
        counts[lab] = counts.get(lab, 0) + 1
    detail.update({"label_counts": counts, "vocal_sections": vocal_sections})
    return labels, vocal_flags, detail


def _voice_strength_offsets(analysis: AnalysisResult, difficulty: str,
                            beat_shift: float, cfg: ChartConfig):
    """声部仲裁的逐候选强度偏移（加到 rival 拉平偏移上一起喂 adapters）。

    骨架 apply_voice_arbitration 按 VOICE_TABLE + HARD 逐小节单层
    + 人声段/间奏修正算硬仲裁强度，再按
    voice_arbitration_strength 与原强度混合（代理标签软仲裁）。
    返回 (offsets, status, detail)；不改 analysis.candidates
    （多难度复用同一次分析）。
    """
    n = len(analysis.candidates)
    if not cfg.voice_arbitration:
        return [0.0] * n, "disabled", {"label_source": None}
    labels, vocal_flags, detail = _derive_voice_labels(analysis)
    if labels is None:
        status = ("skipped_no_candidates" if n == 0
                  else "skipped_no_source_labels")
        return [0.0] * n, status, detail
    from .generator_skeleton import GenCandidate, apply_voice_arbitration

    gen = [GenCandidate(beat=c.beat + beat_shift, strength=c.strength,
                        pitch=c.pitch, sustain_beats=c.sustain_beats,
                        centroid=c.centroid, source=lab, vocal=voc)
           for c, lab, voc in zip(analysis.candidates, labels, vocal_flags)]
    arbitrated = apply_voice_arbitration(gen, difficulty, analysis.bpm)
    alpha = float(cfg.voice_arbitration_strength)
    offsets = [alpha * (a.strength - c.strength)
               for a, c in zip(arbitrated, analysis.candidates)]
    detail = {**detail, "strength": alpha,
              "mean_abs_offset": float(np.mean(np.abs(offsets))) if offsets else 0.0,
              "n_adjusted": sum(1 for o in offsets if abs(o) > 1e-9)}
    return offsets, f"applied_{detail['label_source']}", detail


# ---------------------------------------------------------------- 重复段复现

def _section_beat_range(analysis: AnalysisResult, section: dict) -> tuple[float, float]:
    beat_s = analysis.grid.beat_sec
    offset = analysis.grid.offset
    return ((section["start_s"] - offset) / beat_s,
            (section["end_s"] - offset) / beat_s)


def _section_fingerprint(analysis: AnalysisResult, section: dict):
    """段落候选指纹：0.5 拍 bin 的 (强度, 音高, 有音高, 质心, 持续) 矩阵。

    每 bin 取最强候选；音高归一 (midi-65)/12 截断 [-1, 1]。
    段长 <8 拍返回 None（太短，指纹不可靠不参与重复判定）。
    """
    lo, hi = _section_beat_range(analysis, section)
    n_bins = int(round((hi - lo) / 0.5))
    if n_bins < 16:
        return None
    mat = np.zeros((n_bins, 5), dtype=float)
    for c in analysis.candidates:
        if not (lo <= c.beat < hi):
            continue
        b = int((c.beat - lo) // 0.5)
        if b >= n_bins or c.strength <= mat[b, 0]:
            continue
        mat[b, 0] = c.strength
        if c.pitch is not None:
            mat[b, 1] = float(np.clip((c.pitch - 65.0) / 12.0, -1.0, 1.0))
            mat[b, 2] = 1.0
        else:
            mat[b, 1] = 0.0
            mat[b, 2] = 0.0
        mat[b, 3] = c.centroid
        mat[b, 4] = 1.0 if c.sustain_beats >= 0.5 else 0.0
    weights = np.array([1.0, 0.7, 0.5, 0.3, 0.3])
    return mat * weights


def _fingerprint_similarity(a, b) -> float:
    """两段指纹相似度 0~1：0.6×加权余弦 + 0.4×占位 Jaccard。

    长度不等时按较短段对齐比较（调用方已限长度差 ≤20%）。
    """
    n = min(len(a), len(b))
    va, vb = a[:n].ravel(), b[:n].ravel()
    denom = float(np.linalg.norm(va) * np.linalg.norm(vb))
    cos = float(np.dot(va, vb) / denom) if denom > 0 else 0.0
    occ_a = set(np.nonzero(a[:n, 0] > 0)[0].tolist())
    occ_b = set(np.nonzero(b[:n, 0] > 0)[0].tolist())
    jac = len(occ_a & occ_b) / len(occ_a | occ_b) if (occ_a | occ_b) else 0.0
    return 0.6 * max(0.0, cos) + 0.4 * jac


def _derive_repeat_groups(analysis: AnalysisResult, min_similarity: float):
    """重复段分组：返回 (groups, detail)，groups 为段落下标列表的列表。

    检测器产出 repeat_group_id 时优先用检测器的（只用检测器分组，
    不与派生组混）；否则指纹派生：长度差 ≤20%、能量级差 ≤1
    （有 energy_level 时）、相似度 ≥ min_similarity、与组首次段
    不重叠，才并入该组（与组首次段比，不链式漂移）。
    """
    sections = analysis.sections
    explicit: dict[int, list[int]] = {}
    for i, s in enumerate(sections):
        gid = s.get("repeat_group_id")
        if gid is not None:
            explicit.setdefault(int(gid), []).append(i)
    explicit_groups = [g for g in explicit.values() if len(g) >= 2]
    if explicit_groups:
        return explicit_groups, {"group_source": "detector",
                                 "groups": explicit_groups}
    fps = [_section_fingerprint(analysis, s) for s in sections]
    groups: list[list[int]] = []
    pair_sims: dict[str, float] = {}
    for j, sec in enumerate(sections):
        if fps[j] is None:
            continue
        len_j = sec["end_s"] - sec["start_s"]
        best_group, best_sim = None, -1.0
        for group in groups:
            i = group[0]
            first = sections[i]
            len_i = first["end_s"] - first["start_s"]
            if min(len_i, len_j) / max(len_i, len_j) < 0.8:
                continue
            li, lj = first.get("energy_level"), sec.get("energy_level")
            if li is not None and lj is not None and abs(int(li) - int(lj)) > 1:
                continue
            if sec["start_s"] < first["end_s"]:
                continue
            if any(abs(j - m) < 2 for m in group):
                continue
            sim = _fingerprint_similarity(fps[i], fps[j])
            if sim >= min_similarity and sim > best_sim:
                best_group, best_sim = group, sim
        if best_group is not None:
            pair_sims[f"{best_group[0]}->{j}"] = round(float(best_sim), 4)
            best_group.append(j)
        else:
            groups.append([j])
    groups = [g for g in groups if len(g) >= 2]
    return groups, {"group_source": "fingerprint", "groups": groups,
                    "pair_similarities": pair_sims,
                    "min_similarity": float(min_similarity)}


def _pattern_sets(events, lo_beat: float, mode: str):
    """段内事件的节奏集与轨道集（相对拍），相似度可测口径。

    mode='mirror' 时轨道集按镜像变换（lane→6-lane）后与目标段
    直接比；mode='exact' 时原样比。节奏集只看 (相对拍, 种类)。
    段界拍数带小数毛刺（吸附小节线不保证整数拍），相对拍以
    段界量化到 0.5 拍格为原点，否则两段相对拍整体错位、
    相似度恒为 0（阶段 6 F 首轮 A/B 实测）。
    """
    lo_q = round(lo_beat * 2) / 2
    rhythm, lanes = set(), set()
    for a in events:
        rel = round(a.beat - lo_q, 6)
        for lane, kind in zip(a.lanes, a.kinds):
            rhythm.add((rel, kind))
            lanes.add((rel, kind, 6 - lane if mode == "mirror" else lane))
    return rhythm, lanes


def _jaccard(a: set, b: set) -> float:
    return len(a & b) / len(a | b) if (a | b) else 1.0


def _apply_repeat_reuse(assigned, analysis: AnalysisResult, groups: list,
                        difficulty: str, peak_cap_nps: float):
    """重复段复现（带守卫）：EASY/NORMAL exact、HARD 起镜像。

    返回 (assigned, status, detail)。守卫见模块 docstring；任一
    守卫不过只跳过该目标段，不整谱回滚、不崩。组内 ≥3 次时
    末次不复现（最后副歌升级）。相似度在 detail 里逐段报
    复现前/后的节奏 Jaccard 与轨道 Jaccard（镜像口径）。
    """
    import copy as _copy

    from .generator_skeleton import assigned_peak_nps, mirror_assigned

    mode = "exact" if difficulty in ("EASY", "NORMAL") else "mirror"
    detail: dict = {"mode": mode, "replaced": [], "skipped": []}
    if not groups:
        return assigned, "no_repeat_detected", detail
    offset_ms = analysis.grid.offset * 1000.0
    result = list(assigned)
    for group in groups:
        first_i = group[0]
        f_lo, f_hi = _section_beat_range(analysis, analysis.sections[first_i])
        pattern = [a for a in result
                   if f_lo <= a.beat < f_hi and not a.dropped]
        targets = group[1:]
        if len(group) >= 3:
            detail["skipped"].append({"section": group[-1],
                                      "reason": "last_occurrence_upgrade"})
            targets = targets[:-1]
        if not pattern:
            for j in targets:
                detail["skipped"].append({"section": j, "reason": "empty_pattern"})
            continue
        p_rhythm, p_lanes = _pattern_sets(pattern, f_lo, mode)
        for j in targets:
            lo, hi = _section_beat_range(analysis, analysis.sections[j])
            original = [a for a in result if lo <= a.beat < hi and not a.dropped]
            if not original:
                detail["skipped"].append({"section": j, "reason": "empty_target"})
                continue
            ratio = len(pattern) / len(original)
            if not (0.75 <= ratio <= 1.33):
                detail["skipped"].append(
                    {"section": j, "reason": "density_ratio",
                     "ratio": round(float(ratio), 3)})
                continue
            # 平移量量化到 0.5 拍格：段界小数毛刺直接平移会把
            # 复现事件推离细分格、与段外事件近同拍叠成 >2 颗
            # （阶段 6 F 首轮 A/B 实测 3 处可玩性违规）
            shift_beats = round((lo - f_lo) * 2) / 2
            if mode == "mirror":
                reused = mirror_assigned(pattern, shift_beats)
            else:
                reused = []
                for a in pattern:
                    b = _copy.deepcopy(a)
                    b.beat = a.beat + shift_beats
                    b.ends = tuple(
                        None if e is None else (e[0] + shift_beats, e[1])
                        for e in a.ends)
                    if getattr(a, "trajectories", None):
                        b.trajectories = tuple(
                            None if t is None else {
                                "shape": t["shape"],
                                "nodes": [(nb + shift_beats, nl, nh)
                                          for nb, nl, nh in t["nodes"]]}
                            for t in a.trajectories)
                    reused.append(b)
            outside = [a for a in result if not (lo <= a.beat < hi)]
            # 段外长按的可见中继节点也是按下事件，冲突检查一并算
            outside_nodes = [
                (node[0], int(round(node[1])), "node")
                for a in outside if not a.dropped
                for traj in (getattr(a, "trajectories", None) or ())
                if traj
                for node in traj["nodes"][1:-1] if not node[2]]
            outside_beats = {round(a.beat, 6) for a in outside if not a.dropped}
            outside_beats |= {round(b, 6) for b, _, _ in outside_nodes}
            outside_longs = [(a.lanes[k], a.beat, a.ends[k][0])
                             for a in outside if not a.dropped
                             for k, kind in enumerate(a.kinds)
                             if kind == "long" and a.ends[k] is not None]
            outside_presses = [(a.beat, a.lanes[k], a.kinds[k])
                               for a in outside if not a.dropped
                               for k in range(len(a.lanes))] + outside_nodes
            kept, n_conflict = [], 0
            for a in reused:
                if not (lo <= a.beat < hi) or round(a.beat, 6) in outside_beats:
                    n_conflict += 1
                    continue
                # 长按尾/轨迹越出目标段界：丢弃该事件（不截尾改形）
                if any(kind == "long" and a.ends[k] is not None
                       and a.ends[k][0] > hi + 1e-6
                       for k, kind in enumerate(a.kinds)):
                    n_conflict += 1
                    continue
                # 与段外长按同轨重叠（按下落在段外长按同轨区间内）丢弃
                bad = False
                for k, lane in enumerate(a.lanes):
                    end = a.ends[k][0] if (a.kinds[k] == "long"
                                           and a.ends[k] is not None) else a.beat
                    for l_lane, l_lo, l_hi in outside_longs:
                        if lane == l_lane and a.beat < l_hi and end > l_lo:
                            bad = True
                            break
                    if bad:
                        break
                if bad:
                    n_conflict += 1
                    continue
                # 段界衔接守卫：与段外按下同轨间隔 <0.5 拍（纵连）、
                # 段外粉键后 0.5 拍内、复现粉键后 0.5 拍内有段外
                # 音符、段外按下落在复现长按同轨区间内 → 丢弃
                for k, lane in enumerate(a.lanes):
                    end = a.ends[k][0] if (a.kinds[k] == "long"
                                           and a.ends[k] is not None) else a.beat
                    for p_beat, p_lane, p_kind in outside_presses:
                        if p_lane == lane and 0 < abs(p_beat - a.beat) < 0.5:
                            bad = True
                        elif p_kind == "flick" and 0 < a.beat - p_beat < 0.5:
                            bad = True
                        elif a.kinds[k] == "flick" and 0 < p_beat - a.beat < 0.5:
                            bad = True
                        elif (a.kinds[k] == "long" and p_lane == lane
                              and a.beat < p_beat < end):
                            bad = True
                        if bad:
                            break
                    if bad:
                        break
                # 复现长按可见中继节点与段外按下同拍/同轨近距丢弃
                if not bad:
                    for traj in (getattr(a, "trajectories", None) or ()):
                        if not traj:
                            continue
                        for node in traj["nodes"][1:-1]:
                            if node[2]:
                                continue
                            n_lane = int(round(node[1]))
                            if any(abs(p_beat - node[0]) < 1e-6
                                   or (p_lane == n_lane
                                       and 0 < abs(p_beat - node[0]) < 0.5)
                                   for p_beat, p_lane, _ in outside_presses):
                                bad = True
                                break
                        if bad:
                            break
                if bad:
                    n_conflict += 1
                    continue
                kept.append(a)
            if not kept:
                detail["skipped"].append({"section": j, "reason": "all_conflict"})
                continue
            trial = sorted(outside + kept, key=lambda a: a.beat)
            peak_before = assigned_peak_nps(result, analysis.bpm, offset_ms)
            peak_after = assigned_peak_nps(trial, analysis.bpm, offset_ms)
            if peak_after > max(peak_before, peak_cap_nps) + 1e-9:
                detail["skipped"].append(
                    {"section": j, "reason": "peak_cap",
                     "peak_before": peak_before, "peak_after": peak_after})
                continue
            o_rhythm, o_lanes = _pattern_sets(original, lo, "exact")
            k_rhythm, k_lanes = _pattern_sets(kept, lo, "exact")
            detail["replaced"].append({
                "section": j, "from_section": first_i,
                "n_pattern": len(pattern), "n_original": len(original),
                "n_reused": len(kept), "n_conflict_dropped": n_conflict,
                "rhythm_similarity_before": round(_jaccard(p_rhythm, o_rhythm), 4),
                "rhythm_similarity_after": round(_jaccard(p_rhythm, k_rhythm), 4),
                "lane_similarity_before": round(_jaccard(p_lanes, o_lanes), 4),
                "lane_similarity_after": round(_jaccard(p_lanes, k_lanes), 4),
            })
            result = trial
    status = "applied" if detail["replaced"] else "no_repeat_applied"
    return result, status, detail


def generate_chart(analysis: AnalysisResult, difficulty: str, config: ChartConfig | None = None,
                   title: str = "") -> Chart:
    """从分析结果生成一个难度的谱面（五档等价编排，见模块 docstring）。

    阶段 2 校准保留项：小节桶按 bar_start_mod 对齐（候选拍平移
    -bar_start_mod 后 note_select 的 beat%4 小节头与 int(beat//4)
    分桶才对齐真实小节线，弱起再 +4k 保最小拍非负，事件平移回来）；
    rival 拉平（强度偏移实现，见 _POS_W 注释）；持续音双判据 ≥1 拍
    （候选池 sustain_beats 只在证据 ≥1 拍时非零，见 _build_candidates）；
    lane 硬约束（lane_assign 参数表 + allow 开关）；音高 P10-P90
    自适应（关掉 lane_assign 内部 P5-P95 自适应，避免覆盖）；无音高
    质心兜底。
    """
    cfg = config or ChartConfig()
    # 只校验生成层用到的开关：onset/pitch 后端在 analyze 已定，
    # 默认 pyin 无 librosa 不应拦住已完成分析的生成
    for name in ("allow_flick", "allow_double", "allow_directional"):
        value = getattr(cfg, name)
        if value is not None and not isinstance(value, bool):
            raise ValueError(f"{name} 须为 None/True/False，收到 {value!r}")
    for name in ("voice_arbitration", "repeat_mirror"):
        value = getattr(cfg, name)
        if not isinstance(value, bool):
            raise ValueError(f"{name} 须为 True/False，收到 {value!r}")
    if not (0.0 <= cfg.voice_arbitration_strength <= 1.0):
        raise ValueError(
            f"voice_arbitration_strength 须在 [0, 1]，收到 {cfg.voice_arbitration_strength!r}")
    if not (0.0 <= cfg.repeat_min_similarity <= 1.0):
        raise ValueError(
            f"repeat_min_similarity 须在 [0, 1]，收到 {cfg.repeat_min_similarity!r}")
    if difficulty not in DIFFICULTIES:
        raise ValueError(f"未知难度 {difficulty!r}，可选 {DIFFICULTIES}")
    grid = analysis.grid
    if grid.beats_per_bar != 4:
        raise ValueError(
            f"生成层（note_select/lane_assign）小节桶写死 4 拍小节，"
            f"beats_per_bar={grid.beats_per_bar} 不支持，不静默按 4/4 生成")
    # 骨架裁决层延迟 import：generator_skeleton 反过来 import chart，顶层会循环
    from .generator_skeleton import (
        assigned_peak_nps, density_budget, enforce_peak_cap,
        ensure_long_floor, reshape_doubles_and_greens, slider_with_reshape,
    )

    params = _select_params(difficulty, cfg)
    allows = _effective_allows(difficulty, cfg)
    pos_w, flat = _position_weights(grid, cfg)
    beat_ms = grid.beat_sec * 1000.0
    offset_ms = grid.offset * 1000.0

    # 密度账：段落倍率时长加权归一 + 封峰（骨架裁决），逐候选注入
    skeleton_sections = adapters.sections_to_skeleton(analysis.sections)
    budget = density_budget(difficulty, analysis.bpm, analysis.duration_s,
                            skeleton_sections or None,
                            density_scale=cfg.density_scale,
                            section_mult_floor=cfg.section_mult_floor)
    section_mults = None
    if skeleton_sections:
        section_mults = []
        for c in analysis.candidates:
            t = grid.offset + c.beat * grid.beat_sec
            idx = next((i for i, s in enumerate(skeleton_sections)
                        if s.start_s <= t < s.end_s), None)
            weight = budget["section_mults"][idx] if idx is not None else 1.0
            if cfg.phrase_density:
                weight *= next((m for lo, hi, m in cfg.phrase_density if lo <= t < hi), 1.0)
            section_mults.append(weight)

    # 小节桶对齐平移 + rival 拉平强度偏移（裁决在本层，翻译走 adapters）
    shift = -float(grid.bar_start_mod)
    if analysis.candidates:
        min_shifted = min(c.beat + shift for c in analysis.candidates)
        if min_shifted < 0:
            shift += 4.0 * math.ceil(-min_shifted / 4.0)
    strength_offsets = [
        1.2 * (pos_w[adapters.grid_class(c.beat, grid.bar_start_mod, grid.beats_per_bar)]
               - _POS_W[adapters.grid_class(c.beat, grid.bar_start_mod, grid.beats_per_bar)])
        for c in analysis.candidates
    ]
    # 声部仲裁（代理标签软混合）：偏移与 rival 拉平偏移叠加，
    # 不改候选池本身（多难度复用）；无源标签时偏移全 0 跳过
    voice_offsets, voice_status, voice_detail = _voice_strength_offsets(
        analysis, difficulty, shift, cfg)
    strength_offsets = [s + v for s, v in zip(strength_offsets, voice_offsets)]
    note_cands = adapters.to_note_select_candidates(
        analysis.candidates, beat_shift=shift,
        strength_offsets=strength_offsets, section_mults=section_mults)
    events = select_notes(
        note_cands, analysis.bpm, analysis.duration_s, difficulty=params,
        offset_ms=offset_ms + shift * beat_ms,
        peak_cap_nps=budget["peak_cap_nps"],
    )
    events = adapters.shift_note_events(
        events, beat_shift=-shift, offset_ms=offset_ms, bpm=analysis.bpm)

    # 长按保底（HARD 及以上，骨架裁决；只转化已有 sustain 证据的 tap）
    sustain_by_beat: dict = {}
    for c in analysis.candidates:
        key = round(c.beat, 6)
        sustain_by_beat[key] = max(sustain_by_beat.get(key, 0.0), c.sustain_beats)
    long_converted = ensure_long_floor(events, sustain_by_beat, difficulty)
    # 2 秒窗峰值封顶（局部硬约束 > 平均落点，骨架裁决）
    events, peak_removed = enforce_peak_cap(
        events, analysis.bpm, budget["peak_cap_nps"], offset_ms)

    # 轨道映射音高范围按歌曲自身 P10-P90 自适应：真实歌曲检出 MIDI 中位
    # 在 65~68，固定 55~79 会把中位压到 2.75 轨、最右轨几乎不用。
    lane_params = replace(LANE_DIFFICULTIES[difficulty], adaptive_pitch=False,
                          tail_inclusive=cfg.tail_inclusive)
    pitches = [c.pitch for c in analysis.candidates if c.pitch is not None]
    if len(pitches) >= 20:
        lo, hi = (float(v) for v in np.percentile(pitches, [10, 90]))
        if hi - lo >= 3.0:
            lane_params = replace(lane_params, pitch_midi_lo=lo, pitch_midi_hi=hi)
    lane_params = replace(
        lane_params,
        allow_flick=lane_params.allow_flick and allows["flick"],
        allow_double=lane_params.allow_double and allows["double"],
        allow_directional=lane_params.allow_directional and allows["directional"],
    )
    n_pseudo = 0
    if cfg.centroid_fallback:
        # 无音高的 onset（多为鼓点）：谱质心是"高音/低音"的天然类比——镲片/军鼓偏高，
        # 底鼓/贝斯偏低——按歌曲自身的质心分位数映射到音高范围，作弱目标。
        by_beat = {c.beat: c for c in analysis.candidates}
        cents = [c.centroid for c in analysis.candidates]
        c10, c90 = (float(v) for v in np.percentile(cents, [10, 90])) if cents else (0.0, 1.0)
        for ev in events:
            c = by_beat.get(ev.beat)
            if c is None or not ev.pitches or ev.pitches[0] is not None:
                continue
            z = 0.5 if c90 - c10 < 1e-9 else float(np.clip((c.centroid - c10) / (c90 - c10), 0.0, 1.0))
            ev.pitches = (lane_params.pitch_midi_lo + z * (lane_params.pitch_midi_hi - lane_params.pitch_midi_lo),) + ev.pitches[1:]
            n_pseudo += 1
    weights = CostWeights(**{**asdict(CostWeights()), **cfg.lane_weights}) if cfg.lane_weights else None
    assigned, cost = assign_lanes(
        adapters.to_lane_events(events), difficulty=lane_params,
        weights=weights, beam=cfg.beam)
    # 阶段 5 双押跨度 + 绿条跨轨落位：计划与 events 等长对齐
    # （note_select 的 double_span/trajectories，ensure_long_floor
    # 转化出的长按无计划、reshape 按难度配额兜底），fold 可见
    # 中点过同一峰值上限。轨迹经 adapters 写进 connections。
    assigned, reshape_report = reshape_doubles_and_greens(
        assigned, difficulty, plans=events, bpm=analysis.bpm,
        peak_cap_nps=budget["peak_cap_nps"])

    # 重复段复现（reshape 后，轨迹随镜像同步翻转）：重复组优先
    # 检测器 repeat_group_id、否则候选指纹派生；守卫不过逐段跳过
    if cfg.repeat_mirror:
        repeat_groups, repeat_detail = _derive_repeat_groups(
            analysis, cfg.repeat_min_similarity)
        assigned, repeat_status, reuse_detail = _apply_repeat_reuse(
            assigned, analysis, repeat_groups, difficulty,
            budget["peak_cap_nps"])
        repeat_detail = {**repeat_detail, **reuse_detail}
    else:
        repeat_status = "disabled"
        repeat_detail = {"mode": None, "replaced": [], "skipped": []}

    notes: list[ChartNote] = []
    for d in adapters.assigned_to_note_dicts(assigned, offset_ms=offset_ms, bpm=analysis.bpm):
        notes.append(ChartNote(
            time_ms=d["time_ms"], lane=d["lane"], type=d["type"],
            end_ms=d.get("end_ms"), end_lane=d.get("end_lane"),
            end_flick=bool(d.get("end_flick", False)),
            # 粉键方向记 'up'（内部格式约定，导出为 Single+flick 不带方向）
            direction=d.get("direction", "up" if d["type"] == "flick" else None),
            hand=d["hand"],
            connections=d.get("connections"),
        ))
    n_dropped = sum(1 for a in assigned if a.dropped)
    chart = Chart(title, difficulty, analysis.bpm, offset_ms, grid.bar_start_mod,
                  analysis.duration_s * 1000.0, notes)
    stats = chart.stats()
    predict = (predict_level(adapters.chart_dict_for_predict(chart.to_dict()))
               if notes else None)
    if predict is not None:
        predict = {**predict, "typical_range": list(predict["typical_range"])}  # meta 须 JSON 往返一致
    chart.meta = {
        "stats": stats,
        "bpm_source": analysis.bpm_source,
        "onset_impl": analysis.onset_impl,
        "pitch_backend": analysis.pitch_backend,
        "predicted_level": predict["predicted_level"] if predict else None,
        "difficulty_predict": predict,
        "budget": {**{k: v for k, v in budget.items() if k != "section_mults"},
                   "nps_interval": list(budget["nps_interval"])},
        "section_mults": budget["section_mults"],
        # 成品峰值含 reshape 新增的 fold 可见中点（events 口径不含）
        "peak_nps_2s": assigned_peak_nps(assigned, analysis.bpm, offset_ms),
        "reshape": reshape_report,
        "long_converted": long_converted,
        "peak_removed": peak_removed,
        "octave_ambiguity": (grid.fusion or {}).get("octave_ambiguity"),
        "pitch_voiced_ratio": (analysis.pitch.voiced_ratio if analysis.pitch is not None else None),
        "synthetic_events": sum(1 for e in events if getattr(e, "synthetic", False)),
        "demoted": sum(1 for a in assigned if a.demoted),
        "voice_arbitration": voice_status,
        "voice_arbitration_detail": voice_detail,
        "repeat_mirror": repeat_status,
        "repeat_mirror_detail": repeat_detail,
        "lane_cost": float(cost),
        "n_dropped": n_dropped,
        "n_pseudo_pitch": n_pseudo,
        "pitch_midi_range": [lane_params.pitch_midi_lo, lane_params.pitch_midi_hi],
        "rival_ratio": grid.rival_ratio,
        "pos_weights_flattened": flat,
        "slider": slider_with_reshape(assigned, difficulty, reshape_report),
        # meta 须 JSON 往返一致：tuple 字段（double_span_mix 等）
        # 转 list，否则 from_dict(to_dict) 后 tuple 变 list 对不上
        "select_params": {k: (list(v) if isinstance(v, tuple) else v)
                          for k, v in asdict(params).items()},
        "config": {
            "allow_flick": allows["flick"], "allow_double": allows["double"],
            "allow_directional": allows["directional"],
            "onset_impl": analysis.onset_impl, "pitch_backend": analysis.pitch_backend,
            "tolerance_ms": cfg.tolerance_ms,
            "density_scale": cfg.density_scale,
            "section_mult_floor": cfg.section_mult_floor,
            "min_long_beats": cfg.min_long_beats, "max_long_beats": cfg.max_long_beats,
            "voice_arbitration": cfg.voice_arbitration,
            "voice_arbitration_strength": cfg.voice_arbitration_strength,
            "repeat_mirror": cfg.repeat_mirror,
            "repeat_min_similarity": cfg.repeat_min_similarity,
        },
    }
    return chart


def generate_chart_from_audio(y: np.ndarray, sr: int, difficulty: str, config: ChartConfig | None = None,
                              title: str = "") -> Chart:
    """便捷入口：分析 + 生成一次完成。多个难度请用 analyze() + generate_chart() 复用分析。"""
    return generate_chart(analyze(y, sr, config), difficulty, config, title)


def analyze_and_generate(y: np.ndarray, sr: int, difficulties=("NORMAL", "HARD"),
                         config: ChartConfig | None = None, title: str = "") -> tuple[AnalysisResult, dict]:
    """一次分析，多难度生成。返回 (analysis, {difficulty: Chart})。"""
    analysis = analyze(y, sr, config)
    return analysis, {d: generate_chart(analysis, d, config, title) for d in difficulties}
