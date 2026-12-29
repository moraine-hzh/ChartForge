"""不支持项检测：变速 / rubato / swing / 非 4/4 / 三连网格。

定位（关卡 2 收尾，P0-12/30 的落地件）
--------------------------------------
生成管线目前假设「恒速 + 4/4 + 直八分/十六分网格」。不符合假设的歌
如果直接送进量化，onset 会被**静默吸附**到错误格点上，谱面看起来
能生成、实际整段错位。本模块只做一件事：**检测并报告**，把
「不支持」显式标出来交给调用方决定（拒绝生成 / 人工处理 / 降级），
绝不修改、吸附或丢弃任何 onset，也不替调用方做生成决定。

输入是 onset 时间 + 强度（秒，任意来源：onset.py / onset_band /
superflux 都行），可选给已知 BPM / offset（给了更准；不给则内部
估计名义 BPM 与拍相位，估计值只用于检测、不回写任何状态）。
音频入口 `detect_unsupported_from_audio` 走 onset.detect_onsets。

方法（全部只依赖 numpy；阈值集中在 UnsupportedConfig，可调）
------------------------------------------------------------
1. 名义网格：BPM 缺省时把 onset 打成 100 fps 事件包络喂
   tempo.estimate_tempo；offset 缺省时在整拍相位上做强度加权搜索。
2. 拍跟踪：一张 DAG 上的最长路径——节点是「上一拍 onset → 本拍
   onset」的边，边间隔允许 0.62–1.45 倍名义拍长（容忍变速/rubato
   的逐拍漂移），允许跳过 1–2 个缺拍；得分 = 强度奖励 − 间隔偏离
   名义拍长的弱先验 − 相邻间隔突变惩罚 − 相对名义网格的相位惩罚。
   跟踪出的逐拍时刻是后面所有判定的坐标系：变速时相位相对**实际
   拍间隔**算，不相对恒速网格算，否则变速段的直八分会被误判 swing。
3. 变速 / rubato：逐拍间隔平滑后看三件事——最佳分段点前后中位
   BPM 差（阶跃变速）、log 间隔对拍号的线性趋势总量（渐快/渐慢）、
   局部 BPM 的 p10–p90 跨度与去趋势残差的平滑游走（rubato）。
   阶跃/趋势优先于 rubato 命名；证据都弱则不报（宁可漏报弱证据，
   不把正常抖动标成不支持）。
4. swing / 三连：把每个 onset 折算成所在拍内的相位（0=拍点），
   统计直八分位（0.5）、三连位（1/3、2/3）、十六分位（0.25、0.75）
   的加权占用与覆盖拍数。swing = 延迟八分簇（相位 0.56–0.72）占
   主导、直八分位空、三连第一位空；三连网格 = 1/3 与 2/3 两位都
   持续占用。只出现少量三连填充报 warning，不整曲标不支持。
5. 非 4/4：逐拍强度序列上比较每小节拍数 m=3/5/6/7 与 m=4 的
   重音剖面（小节头均值/其余均值比、效应量、剖面解释方差）。
   m=2 不判：2/4 与「4/4 且第 3 拍有次重音」仅靠 onset 强度
   不可区分，报了就是假阳性。6/8 在四分音符拍层面上表现为
   每 3 拍一个重音，会以 m=3 报出（证据里注明这一等价关系）。

报告语义
--------
- status="unsupported"：至少一项 severity="unsupported" 的发现；
  supported=False。调用方不应静默吸附生成。
- status="supported"：证据足够且未检出不支持项；supported=True。
  这是「未检出」，不是「保证是恒速 4/4」——弱 swing、弱重音的
  3/4、幅度很小的 rubato 可能低于阈值。
- status="inconclusive"：onset/拍数太少，证据不足；supported=None。
  不许把 inconclusive 当 supported 用。
- severity="warning" 的发现（如偶发三连填充）不改变 status，
  但会出现在 findings 里，生成时应知情（那些 onset 会被吸附或丢弃）。

本模块不做：tempo map 生成、变速量化、swing 量化、三连生成、
拍号推断后的小节重排。beat.py 里已有 tempo map 量化工具，但
生成管线尚未接通变速，所以检测到仍标不支持。
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field

import numpy as np

__all__ = [
    "UnsupportedConfig",
    "UnsupportedFinding",
    "UnsupportedReport",
    "UnsupportedMusicError",
    "detect_unsupported",
    "detect_unsupported_from_audio",
    "raise_if_unsupported",
]


# ------------------------------------------------------------------ 配置

@dataclass
class UnsupportedConfig:
    """检测阈值。默认值偏保守：只标证据明确的不支持项。"""

    min_onsets: int = 24            # 少于此 onset 数证据不足
    min_beats: int = 16             # 少于此跟踪拍数证据不足
    # 变速 / rubato（相对量，0.06 = 6%）
    tempo_step_ratio: float = 0.06      # 分段前后中位 BPM 差
    tempo_drift_ratio: float = 0.06     # 全曲趋势总量（渐快/渐慢）
    rubato_range_ratio: float = 0.09    # 局部 BPM p10-p90 跨度
    rubato_residual_beats: float = 0.045  # 去趋势残差 RMS（拍）
    # swing / 三连（加权占用占全部 onset 权重比例）
    swing_min_phase: float = 0.57       # 延迟八分簇中心下限
    swing_min_delayed_frac: float = 0.12
    swing_min_delayed_share: float = 0.65  # 延迟/(延迟+直八分)
    swing_min_coverage: float = 0.35    # 含延迟八分的拍占比
    triplet_min_frac_each: float = 0.07   # 1/3、2/3 各自占用下限
    triplet_min_frac_total: float = 0.16
    triplet_min_coverage: float = 0.25    # 每位覆盖拍占比下限
    triplet_warn_frac_total: float = 0.05  # 偶发三连 warning 下限
    # 非 4/4
    meter_min_ratio: float = 1.35       # 小节头/其余强度比
    meter_min_contrast: float = 3.0     # 效应量（近似 t 统计量）
    meter_min_eta2: float = 0.25        # 重音剖面解释方差


@dataclass
class UnsupportedFinding:
    code: str                # tempo_change / rubato / swing / non_4_4 / triplet_grid / triplet_occasional
    label_zh: str
    severity: str            # "unsupported" | "warning"
    confidence: float        # 0-1，证据强度（非校准概率）
    message_zh: str
    evidence: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class UnsupportedReport:
    status: str                      # unsupported / supported / inconclusive
    supported: bool | None
    findings: list[UnsupportedFinding]
    n_onsets: int
    n_beats_tracked: int
    bpm_used: float | None           # 检测用名义 BPM（给定或估计）
    bpm_source: str                  # given / estimated / none
    offset_used_s: float | None
    offset_source: str               # given / estimated / none
    diagnostics: dict = field(default_factory=dict)

    @property
    def codes(self) -> list[str]:
        return [f.code for f in self.findings]

    def summary_zh(self) -> str:
        if self.status == "unsupported":
            names = "、".join(f.label_zh for f in self.findings
                               if f.severity == "unsupported")
            return f"不支持：检出{names}，不应静默吸附到恒速 4/4 网格生成"
        if self.status == "inconclusive":
            return (f"证据不足（onset {self.n_onsets} 个、跟踪拍 "
                    f"{self.n_beats_tracked} 拍），不能判定是否支持")
        warn = [f.label_zh for f in self.findings if f.severity == "warning"]
        base = "未检出不支持项（恒速 / 4/4 / 直网格假设下可继续）"
        return base + (f"；另有提醒：{'、'.join(warn)}" if warn else "")

    def to_dict(self) -> dict:
        return {
            "status": self.status,
            "supported": self.supported,
            "summary_zh": self.summary_zh(),
            "findings": [f.to_dict() for f in self.findings],
            "n_onsets": self.n_onsets,
            "n_beats_tracked": self.n_beats_tracked,
            "bpm_used": self.bpm_used,
            "bpm_source": self.bpm_source,
            "offset_used_s": self.offset_used_s,
            "offset_source": self.offset_source,
            "diagnostics": _jsonable(self.diagnostics),
        }



class UnsupportedMusicError(ValueError):
    """raise_if_unsupported 抛出；.report 带完整检测报告。"""

    def __init__(self, report: UnsupportedReport):
        self.report = report
        super().__init__(report.summary_zh())


def raise_if_unsupported(report: UnsupportedReport) -> UnsupportedReport:
    """status=unsupported 时抛错（防静默吸附）；其余原样返回报告。"""
    if report.status == "unsupported":
        raise UnsupportedMusicError(report)
    return report


def _jsonable(obj):
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, (np.floating, np.integer)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return [float(v) for v in obj.ravel()]
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    return obj


# ------------------------------------------------------------------ 输入清洗

def _clean(times, strengths):
    t = np.asarray(times, dtype=float).ravel().copy()
    if strengths is None:
        w = np.full(t.shape, 0.6)
    else:
        w = np.asarray(strengths, dtype=float).ravel().copy()
        if w.size != t.size:
            raise ValueError("onset_times 与 strengths 长度不一致")
    ok = np.isfinite(t) & np.isfinite(w) & (t >= 0.0)
    t, w = t[ok], np.clip(w[ok], 0.0, None)
    order = np.argsort(t, kind="stable")
    t, w = t[order], w[order]
    if t.size == 0:
        return t, w
    # 20 ms 内重复 onset（同一次击打的双峰）合并留最强，避免相位统计双计
    keep_t, keep_w = [t[0]], [w[0]]
    for ti, wi in zip(t[1:], w[1:]):
        if ti - keep_t[-1] < 0.020:
            if wi > keep_w[-1]:
                keep_t[-1], keep_w[-1] = ti, wi
        else:
            keep_t.append(ti)
            keep_w.append(wi)
    t = np.asarray(keep_t)
    w = np.asarray(keep_w)
    scale = np.percentile(w, 95) if w.size >= 8 else (w.max() if w.size else 1.0)
    if scale > 0:
        w = np.clip(w / scale, 0.0, 1.0)
    return t, w


def _estimate_bpm(t: np.ndarray, w: np.ndarray) -> float | None:
    """事件包络 → tempo.estimate_tempo；失败返回 None。"""
    if t.size < 8 or t[-1] - t[0] < 4.0:
        return None
    try:
        from .tempo import estimate_tempo

        fps = 100.0
        n = int(np.ceil((t[-1] + 0.5) * fps)) + 1
        env = np.zeros(n)
        idx = np.clip(np.round(t * fps).astype(int), 0, n - 1)
        np.maximum.at(env, idx, 0.25 + w)
        # 轻平滑成脉冲串，避免单帧尖峰的自相关锯齿
        env = np.convolve(env, np.array([0.25, 0.5, 0.25]), mode="same")
        result = estimate_tempo(env, fps)
        bpm = float(result.bpm)
        return bpm if 40.0 <= bpm <= 260.0 else None
    except Exception:
        return None


def _estimate_offset(t: np.ndarray, w: np.ndarray, beat_s: float) -> float:
    """整拍相位搜索：强 onset 落拍点的加权得分最高处。"""
    phase = np.mod(t, beat_s)
    weight = w ** 2 + 0.05
    sigma = 0.07 * beat_s
    cands = np.linspace(0.0, beat_s, max(64, int(beat_s / 0.002)), endpoint=False)
    d = np.abs(phase[None, :] - cands[:, None])
    d = np.minimum(d, beat_s - d)
    scores = np.exp(-0.5 * (d / sigma) ** 2) @ weight
    return float(cands[int(np.argmax(scores))])


# ------------------------------------------------------------------ 拍跟踪

def _track_beats(t, w, beat_s, offset):
    """DAG 最长路径逐拍跟踪。返回 (beat_times, beat_strengths, beat_index)。

    beat_index 是拍号（含缺拍跳过的号），beat_times/strengths 与之等长；
    缺拍不出现在数组里，间隔分析时用拍号差折算每拍时长。
    """
    n = t.size
    if n == 0:
        return np.zeros(0), np.zeros(0), np.zeros(0, dtype=int)
    # 相位惩罚：相对名义网格的环形距离（恒速时压 offbeat 路径，
    # 变速漂移时各路径同受影响，不改变相对优劣太多）
    phase_frac = np.mod(t - offset, beat_s) / beat_s
    phase_pen = 0.10 * np.sin(np.pi * phase_frac) ** 2
    reward = 0.55 + w - phase_pen

    # 边 j->i：间隔 dt 跨 g 拍，每拍时长在 [0.62, 1.45]*beat_s
    # 节点 = 边 (j, i, g)；另有虚拟起点边 (-1, i, 1)
    # DP 值 = 到达该边（含 i 的 reward）的最优总分；回溯指针存前驱边 id
    edges = []          # (j, i, g, per_beat_s)
    edge_score = []
    edge_prev = []
    edge_beats = []     # 该边终点 i 的拍号
    by_end: dict[int, list[int]] = {}

    def add_edge(j, i, g, per_beat):
        eid = len(edges)
        edges.append((j, i, g, per_beat))
        by_end.setdefault(i, []).append(eid)
        return eid

    # 先建全部边（j<i，时间递增，天然 DAG）
    lo, hi = 0.62 * beat_s, 1.45 * beat_s
    for i in range(n):
        # j 的时间窗：dt 最长 3*hi
        j0 = int(np.searchsorted(t, t[i] - 3.0 * hi - 1e-9))
        for j in range(j0, i):
            dt = t[i] - t[j]
            for g in (1, 2, 3):
                per = dt / g
                if lo <= per <= hi:
                    add_edge(j, i, g, per)
                    break  # 同一对 (j,i) 只取最小 g（最密解释优先由得分再筛）

    # 按终点时间顺序处理边；起点边单独初始化
    order = sorted(range(len(edges)), key=lambda e: (edges[e][1], edges[e][0]))
    score = np.full(len(edges), -np.inf)
    prev = np.full(len(edges), -1, dtype=int)
    beats_at = np.zeros(len(edges), dtype=int)
    # 起点候选：每个 onset 都可作第一拍，得分带相位惩罚（已在 reward 里）
    start_score = reward - 0.02 * np.minimum(t, 4.0 * beat_s) / beat_s
    for eid in order:
        j, i, g, per = edges[eid]
        prior_pen = 3.5 * ((per - beat_s) / beat_s) ** 2 + 0.35 * (g - 1)
        # 从 j 作为起点
        best = start_score[j] + reward[i] - prior_pen
        best_prev, best_beats = -1, g
        for peid in by_end.get(j, ()):  # 前驱边以 j 结尾
            if not np.isfinite(score[peid]):
                continue
            p_per = edges[peid][3]
            smooth_pen = 2.5 * ((per - p_per) / beat_s) ** 2
            cand = score[peid] + reward[i] - prior_pen - smooth_pen
            if cand > best:
                best, best_prev = cand, peid
                best_beats = beats_at[peid] + g
        score[eid], prev[eid], beats_at[eid] = best, best_prev, best_beats

    if not edges or not np.isfinite(score).any():
        return np.zeros(0), np.zeros(0), np.zeros(0, dtype=int)
    eid = int(np.argmax(score))
    path = []
    while eid >= 0:
        path.append(eid)
        eid = int(prev[eid])
    path.reverse()
    idx = [edges[path[0]][0]] + [edges[e][1] for e in path]
    beat_idx = [0]
    for e in path:
        beat_idx.append(beat_idx[-1] + edges[e][2])
    idx = np.asarray(idx, dtype=int)
    return t[idx], w[idx], np.asarray(beat_idx, dtype=int)


# ------------------------------------------------------------------ 变速/rubato

def _median_smooth(x: np.ndarray, k: int = 5) -> np.ndarray:
    if x.size < 3:
        return x.copy()
    half = k // 2
    out = np.empty_like(x)
    for i in range(x.size):
        out[i] = np.median(x[max(0, i - half): i + half + 1])
    return out


def _tempo_findings(beat_times, beat_idx, beat_s, cfg):
    """逐拍间隔 → 变速/rubato 发现 + 诊断。"""
    findings = []
    diag = {}
    if beat_times.size < 8:
        return findings, diag
    d_idx = np.diff(beat_idx).astype(float)
    per_beat = np.diff(beat_times) / np.maximum(d_idx, 1.0)
    # 只留合理间隔（跟踪偶发错拍产生的离群间隔不进统计）
    ok = (per_beat > 0.55 * beat_s) & (per_beat < 1.6 * beat_s)
    if ok.sum() < 8:
        return findings, diag
    per_beat = per_beat[ok]
    centers = (beat_idx[:-1][ok] + beat_idx[1:][ok]) / 2.0
    local_bpm = 60.0 / _median_smooth(per_beat, 5)
    diag["local_bpm_p10"] = round(float(np.percentile(local_bpm, 10)), 2)
    diag["local_bpm_p50"] = round(float(np.percentile(local_bpm, 50)), 2)
    diag["local_bpm_p90"] = round(float(np.percentile(local_bpm, 90)), 2)
    diag["local_bpm_series"] = [round(float(v), 1) for v in local_bpm]

    log_bpm = np.log(local_bpm)
    n = local_bpm.size

    # --- 阶跃：最佳分段点前后中位差，且段内比全曲更稳
    step = None
    if n >= 16:
        total_mad = np.median(np.abs(log_bpm - np.median(log_bpm))) + 1e-9
        for s in range(8, n - 7):
            a, b = log_bpm[:s], log_bpm[s:]
            ratio = abs(float(np.median(b) - np.median(a)))
            within = (np.median(np.abs(a - np.median(a)))
                      + np.median(np.abs(b - np.median(b)))) / 2.0
            gain = ratio - 2.0 * max(0.0, within - 0.35 * total_mad)
            if step is None or gain > step[0]:
                step = (gain, s, ratio, within, total_mad)
    step_ratio = math.exp(step[2]) - 1.0 if step else 0.0
    # 阶跃须是「跳变」而非渐变：分段点紧邻窗口（各 6 拍）的中位差
    # 应占段间差的大部分。渐快/rubato 的段间差是慢慢累积的，紧邻
    # 窗口差远小于段间差，据此把它们留给 drift/rubato 命名。
    jump_ratio = 0.0
    if step:
        s = step[1]
        win = 6
        before = np.median(log_bpm[max(0, s - win):s])
        after = np.median(log_bpm[s:s + win])
        jump_ratio = abs(float(after - before))
    is_step = bool(step and step_ratio >= cfg.tempo_step_ratio
                   and step[3] <= 0.6 * step[4] + 0.01
                   and jump_ratio >= 0.65 * step[2])

    # --- 趋势：log BPM 对拍号线性回归的总量与相关
    x = centers - centers.mean()
    denom = float(x @ x)
    slope = float(x @ (log_bpm - log_bpm.mean()) / denom) if denom > 0 else 0.0
    trend_total = math.exp(slope * (centers[-1] - centers[0])) - 1.0
    corr = float(np.corrcoef(centers, log_bpm)[0, 1]) if np.std(log_bpm) > 1e-9 else 0.0
    is_drift = abs(trend_total) >= cfg.tempo_drift_ratio and abs(corr) >= 0.65
    diag["tempo_trend_pct"] = round(100.0 * trend_total, 2)
    diag["tempo_trend_corr"] = round(corr, 3)
    if step:
        diag["tempo_step_pct"] = round(100.0 * step_ratio, 2)
        diag["tempo_step_at_beat"] = float(centers[step[1]])

    # --- rubato：局部跨度 + 去趋势残差的平滑游走
    p10, p90 = np.percentile(local_bpm, [10, 90])
    range_ratio = float(p90 / max(p10, 1e-9) - 1.0)
    # 拍时刻对最佳恒速直线的残差（去线性趋势后）
    k = beat_idx.astype(float)
    coef = np.polyfit(k, beat_times, 1)
    resid = beat_times - np.polyval(coef, k)
    resid_rms_beats = float(np.sqrt(np.mean(resid ** 2)) / beat_s)
    if resid.size >= 8 and np.std(resid) > 1e-9:
        lag1 = float(np.corrcoef(resid[:-1], resid[1:])[0, 1])
    else:
        lag1 = 0.0
    diag["rubato_range_pct"] = round(100.0 * range_ratio, 2)
    diag["beat_residual_rms_ms"] = round(1000.0 * resid_rms_beats * beat_s, 1)
    diag["beat_residual_lag1"] = round(lag1, 3)
    is_rubato = (range_ratio >= cfg.rubato_range_ratio
                 and resid_rms_beats >= cfg.rubato_residual_beats
                 and lag1 >= 0.35)
    # rubato 与变速的区分：rubato 的局部 BPM 来回游走（多个显著极值、
    # 首尾回到相近速度），变速是单向搬家。游走型 rubato 即使被分段
    # 统计看成「阶跃」，也优先按 rubato 命名。
    third = max(4, n // 3)
    early_late = abs(float(np.median(log_bpm[-third:])
                           - np.median(log_bpm[:third])))
    smooth = np.convolve(log_bpm, np.ones(5) / 5.0, mode="same") \
        if n >= 5 else log_bpm
    extrema, last_extremum, direction = 0, smooth[0], 0
    for v in smooth[1:]:
        d = v - last_extremum
        if abs(d) > 0.03:
            new_dir = 1 if d > 0 else -1
            if direction and new_dir != direction:
                extrema += 1
            direction, last_extremum = new_dir, v
    diag["tempo_extrema"] = int(extrema)
    diag["tempo_early_late_pct"] = round(100.0 * (math.exp(early_late) - 1.0), 2)
    rubato_oscillatory = bool(is_rubato and extrema >= 2
                              and early_late < 0.5 * math.log1p(range_ratio))
    if rubato_oscillatory:
        is_step = is_drift = False

    if is_step:
        s = step[1]
        bpm_a = float(np.median(local_bpm[:s]))
        bpm_b = float(np.median(local_bpm[s:]))
        findings.append(UnsupportedFinding(
            code="tempo_change", label_zh="变速", severity="unsupported",
            confidence=float(min(0.95, 0.55 + 4.0 * step_ratio)),
            message_zh=(f"检出阶跃变速：约第 {centers[s]:.0f} 拍起局部 BPM "
                        f"由 {bpm_a:.1f} 变为 {bpm_b:.1f}（差 {100*step_ratio:.1f}%），"
                        "恒速网格吸附会整段错位"),
            evidence={"kind": "step", "bpm_before": round(bpm_a, 2),
                      "bpm_after": round(bpm_b, 2),
                      "change_pct": round(100.0 * (bpm_b / bpm_a - 1.0), 2),
                      "at_beat": float(centers[s])}))
    elif is_drift:
        direction = "渐快" if trend_total > 0 else "渐慢"
        findings.append(UnsupportedFinding(
            code="tempo_change", label_zh="变速", severity="unsupported",
            confidence=float(min(0.95, 0.5 + 3.0 * abs(trend_total))),
            message_zh=(f"检出{direction}：局部 BPM 全曲趋势变化 "
                        f"{100*trend_total:+.1f}%，恒速网格吸附会逐渐错位"),
            evidence={"kind": "drift", "trend_pct": round(100.0 * trend_total, 2),
                      "corr": round(corr, 3),
                      "bpm_start": round(float(np.median(local_bpm[:max(4, n//5)])), 2),
                      "bpm_end": round(float(np.median(local_bpm[-max(4, n//5):])), 2)}))
    if is_rubato and not (is_step or is_drift):
        findings.append(UnsupportedFinding(
            code="rubato", label_zh="rubato（自由速度）", severity="unsupported",
            confidence=float(min(0.9, 0.5 + 2.5 * range_ratio)),
            message_zh=(f"检出 rubato：局部 BPM 在 {p10:.1f}–{p90:.1f} 间游走"
                        f"（跨度 {100*range_ratio:.1f}%），拍时刻残差 RMS "
                        f"{1000*resid_rms_beats*beat_s:.0f} ms 且平滑相关，"
                        "恒速网格吸附会逐拍错位"),
            evidence={"local_bpm_p10": round(float(p10), 2),
                      "local_bpm_p90": round(float(p90), 2),
                      "range_pct": round(100.0 * range_ratio, 2),
                      "residual_rms_ms": round(1000.0 * resid_rms_beats * beat_s, 1),
                      "residual_lag1": round(lag1, 3)}))
    return findings, diag


# ------------------------------------------------------------------ swing/三连

def _phase_findings(t, w, beat_times, beat_idx, cfg):
    """拍内相位占用 → swing / 三连发现 + 诊断。"""
    findings = []
    diag = {}
    if beat_times.size < 8 or t.size == 0:
        return findings, diag
    # 每个 onset 归入相邻跟踪拍之间；首拍前/末拍后不计（相位不可靠）
    seg = np.searchsorted(beat_times, t, side="right") - 1
    valid = (seg >= 0) & (seg < beat_times.size - 1)
    # 只用相邻拍号差为 1 的段（缺拍段的相位分母不可信）
    gap1 = np.zeros(beat_times.size - 1, dtype=bool)
    gap1[:] = np.diff(beat_idx) == 1
    valid &= gap1[np.clip(seg, 0, gap1.size - 1)]
    if valid.sum() < 16:
        return findings, diag
    seg = seg[valid]
    tt, ww = t[valid], w[valid]
    span = beat_times[seg + 1] - beat_times[seg]
    phase = (tt - beat_times[seg]) / np.maximum(span, 1e-9)
    total_w = float(ww.sum()) or 1.0
    n_beats = int(gap1.sum())

    positions = {"beat": 0.0, "sixteenth_1": 0.25, "triplet_1": 1.0 / 3.0,
                 "eighth": 0.5, "triplet_2": 2.0 / 3.0, "sixteenth_3": 0.75}
    names = list(positions)
    centers = np.array([positions[k] for k in names])
    # 环形距离到各候选位，归到最近位（容差 0.07 拍）
    d = np.abs(phase[:, None] - centers[None, :])
    d = np.minimum(d, 1.0 - d)
    nearest = np.argmin(d, axis=1)
    near = d[np.arange(phase.size), nearest] <= 0.07
    occ, cover = {}, {}
    for ci, name in enumerate(names):
        sel = near & (nearest == ci)
        occ[name] = float(ww[sel].sum() / total_w)
        cover[name] = float(len(np.unique(seg[sel])) / max(n_beats, 1))
    diag["phase_occupancy"] = {k: round(v, 3) for k, v in occ.items()}
    diag["phase_coverage"] = {k: round(v, 3) for k, v in cover.items()}

    # 延迟八分簇：相位 0.56-0.72（swing 的 offbeat 所在区，含三连 2/3 位）
    delayed = (phase >= 0.56) & (phase <= 0.72)
    delayed_frac = float(ww[delayed].sum() / total_w)
    delayed_cover = float(len(np.unique(seg[delayed])) / max(n_beats, 1))
    if delayed.any():
        order = np.argsort(phase[delayed])
        ph = phase[delayed][order]
        cw = np.cumsum(ww[delayed][order])
        delayed_center = float(ph[np.searchsorted(cw, 0.5 * cw[-1])])
    else:
        delayed_center = float("nan")
    diag["delayed_offbeat_frac"] = round(delayed_frac, 3)
    diag["delayed_offbeat_center"] = (None if not math.isfinite(delayed_center)
                                      else round(delayed_center, 3))
    diag["delayed_offbeat_coverage"] = round(delayed_cover, 3)

    trip_total = occ["triplet_1"] + occ["triplet_2"]
    is_triplet = (occ["triplet_1"] >= cfg.triplet_min_frac_each
                  and occ["triplet_2"] >= cfg.triplet_min_frac_each
                  and trip_total >= cfg.triplet_min_frac_total
                  and cover["triplet_1"] >= cfg.triplet_min_coverage
                  and cover["triplet_2"] >= cfg.triplet_min_coverage)
    if is_triplet:
        findings.append(UnsupportedFinding(
            code="triplet_grid", label_zh="三连网格", severity="unsupported",
            confidence=float(min(0.95, 0.55 + trip_total)),
            message_zh=(f"检出三连网格：1/3 与 2/3 拍位占用 "
                        f"{100*occ['triplet_1']:.0f}% / {100*occ['triplet_2']:.0f}%，"
                        "直网格吸附会把三连音吸到八分/十六分位"),
            evidence={"triplet_1_frac": round(occ["triplet_1"], 3),
                      "triplet_2_frac": round(occ["triplet_2"], 3),
                      "triplet_1_coverage": round(cover["triplet_1"], 3),
                      "triplet_2_coverage": round(cover["triplet_2"], 3),
                      "eighth_frac": round(occ["eighth"], 3)}))
        return findings, diag

    straight_frac = occ["eighth"]
    share = delayed_frac / max(delayed_frac + straight_frac, 1e-9)
    is_swing = (delayed_frac >= cfg.swing_min_delayed_frac
                and share >= cfg.swing_min_delayed_share
                and delayed_cover >= cfg.swing_min_coverage
                and math.isfinite(delayed_center)
                and cfg.swing_min_phase <= delayed_center <= 0.72
                and occ["triplet_1"] <= 0.35 * max(delayed_frac, 1e-9))
    if is_swing:
        ratio = delayed_center / max(1.0 - delayed_center, 1e-9)
        findings.append(UnsupportedFinding(
            code="swing", label_zh="swing", severity="unsupported",
            confidence=float(min(0.95, 0.5 + share * 0.4)),
            message_zh=(f"检出 swing：八分 offbeat 中位相位 {delayed_center:.2f} 拍"
                        f"（长短比约 {ratio:.1f}:1），直八分位占用仅 "
                        f"{100*straight_frac:.0f}%，吸附到直网格会把 offbeat 提前"),
            evidence={"offbeat_phase_median": round(delayed_center, 3),
                      "swing_ratio": round(float(ratio), 2),
                      "delayed_frac": round(delayed_frac, 3),
                      "straight_eighth_frac": round(straight_frac, 3),
                      "delayed_coverage": round(delayed_cover, 3),
                      "triplet_1_frac": round(occ["triplet_1"], 3)}))
    elif trip_total >= cfg.triplet_warn_frac_total \
            and occ["triplet_1"] >= 0.02 and occ["triplet_2"] >= 0.02:
        findings.append(UnsupportedFinding(
            code="triplet_occasional", label_zh="偶发三连填充",
            severity="warning", confidence=0.6,
            message_zh=(f"检出偶发三连填充（三连位占用合计 {100*trip_total:.0f}%），"
                        "未达整曲三连网格；生成时这些 onset 会被吸附或丢弃，需知情"),
            evidence={"triplet_1_frac": round(occ["triplet_1"], 3),
                      "triplet_2_frac": round(occ["triplet_2"], 3)}))
    return findings, diag


# ------------------------------------------------------------------ 非 4/4

def _meter_scores(beat_strengths, beat_idx):
    """各每小节拍数 m 的重音剖面得分。返回 {m: dict}。"""
    out = {}
    # 补齐缺拍为 NaN，按拍号对齐
    if beat_idx.size == 0:
        return out
    full = np.full(int(beat_idx.max()) + 1, np.nan)
    full[beat_idx] = beat_strengths
    known = np.isfinite(full)
    if known.sum() < 16:
        return out
    for m in (3, 4, 5, 6, 7):
        if known.sum() < max(18, 4 * m):
            continue
        best = None
        for p in range(m):
            down_mask = known & ((np.arange(full.size) % m) == p)
            other_mask = known & ~down_mask
            if down_mask.sum() < 4 or other_mask.sum() < 8:
                continue
            down, other = full[down_mask], full[other_mask]
            ratio = float(down.mean() / max(other.mean(), 1e-9))
            pooled = math.sqrt(down.var() / len(down) + other.var() / len(other) + 0.02 ** 2)
            contrast = float((down.mean() - other.mean()) / pooled)
            # 剖面解释方差 eta2：按 m 相位分组
            vals = full[known]
            grand = vals.mean()
            ss_tot = float(((vals - grand) ** 2).sum()) or 1e-9
            ss_between = 0.0
            for q in range(m):
                grp = full[known & ((np.arange(full.size) % m) == q)]
                if grp.size:
                    ss_between += grp.size * (grp.mean() - grand) ** 2
            eta2 = float(ss_between / ss_tot)
            score = math.log(max(ratio, 1e-9)) + eta2
            cand = {"phase": p, "ratio": ratio, "contrast": contrast,
                    "eta2": eta2, "score": score,
                    "down_mean": float(down.mean()),
                    "other_mean": float(other.mean()),
                    "n_down": int(down_mask.sum())}
            if best is None or score > best["score"]:
                best = cand
        if best is not None:
            out[m] = best
    return out


def _meter_findings(beat_strengths, beat_idx, cfg):
    findings = []
    scores = _meter_scores(beat_strengths, beat_idx)
    diag = {"meter_scores": {str(m): {k: (round(v, 3) if isinstance(v, float) else v)
                                       for k, v in s.items()}
                              for m, s in scores.items()}}
    if 4 not in scores:
        return findings, diag
    base = scores[4]
    cands = [(m, s) for m, s in scores.items() if m != 4]
    if not cands:
        return findings, diag
    m_best, s_best = max(cands, key=lambda kv: kv[1]["score"])
    # m=6 若同时被 m=3 解释（每 3 拍重音），归 m=3（3/4 或 6/8）
    if m_best == 6 and 3 in scores and scores[3]["score"] >= s_best["score"] - 0.05:
        m_best, s_best = 3, scores[3]
    if (s_best["ratio"] >= cfg.meter_min_ratio
            and s_best["contrast"] >= cfg.meter_min_contrast
            and s_best["eta2"] >= cfg.meter_min_eta2
            and s_best["score"] > base["score"] + 0.08):
        note = "（四分音符拍层面每 3 拍一重音，3/4 与 6/8 等价）" if m_best == 3 else ""
        findings.append(UnsupportedFinding(
            code="non_4_4", label_zh=f"非 4/4（疑似每小节 {m_best} 拍）",
            severity="unsupported",
            confidence=float(min(0.92, 0.45 + 0.35 * s_best["eta2"]
                                 + 0.15 * math.log(max(s_best["ratio"], 1.0)))),
            message_zh=(f"检出非 4/4 重音周期：每 {m_best} 拍的小节头强度为其余拍的 "
                        f"{s_best['ratio']:.2f} 倍{note}，按 4/4 分小节会错位配额与小节头权重"),
            evidence={"beats_per_bar_candidate": m_best,
                      "downbeat_ratio": round(s_best["ratio"], 3),
                      "contrast": round(s_best["contrast"], 2),
                      "eta2": round(s_best["eta2"], 3),
                      "score": round(s_best["score"], 3),
                      "score_4_4": round(base["score"], 3),
                      "ratio_4_4": round(base["ratio"], 3)}))
    return findings, diag


# ------------------------------------------------------------------ 主入口

def detect_unsupported(onset_times, strengths=None, *, bpm=None, offset_s=None,
                       config: UnsupportedConfig | None = None) -> UnsupportedReport:
    """检测变速/rubato/swing/非 4/4/三连网格，只报告、不吸附。

    onset_times: onset 时刻（秒）；strengths: 对应强度（缺省等强）。
    bpm / offset_s: 已知恒速假设下的名义 BPM 与第一拍时刻（秒），
    给了检测更准；不给则内部估计（只用于检测）。
    输入数组不会被修改。
    """
    cfg = config or UnsupportedConfig()
    if bpm is not None and not (math.isfinite(bpm) and bpm > 0):
        raise ValueError(f"bpm 须为正数，收到 {bpm!r}")
    t, w = _clean(onset_times, strengths)
    diag: dict = {"quantized": False, "note": "只检测报告，未吸附/未修改 onset"}

    bpm_used, bpm_source = (float(bpm), "given") if bpm is not None else (None, "none")
    if bpm_used is None:
        est = _estimate_bpm(t, w)
        if est is not None:
            bpm_used, bpm_source = est, "estimated"
    if bpm_used is None or t.size < 8:
        return UnsupportedReport(
            status="inconclusive", supported=None, findings=[],
            n_onsets=int(t.size), n_beats_tracked=0,
            bpm_used=bpm_used, bpm_source=bpm_source,
            offset_used_s=None, offset_source="none",
            diagnostics={**diag, "reason": "onset 太少或名义 BPM 无法估计"})

    beat_s = 60.0 / bpm_used
    if offset_s is not None:
        offset_used, offset_source = float(offset_s), "given"
    else:
        offset_used = _estimate_offset(t, w, beat_s)
        offset_source = "estimated"

    beat_times, beat_strengths, beat_idx = _track_beats(t, w, beat_s, offset_used)
    n_beats = int(beat_times.size)
    diag["beat_coverage"] = (round(n_beats / max(int(beat_idx.max()) + 1, 1), 3)
                             if n_beats else 0.0)

    findings: list[UnsupportedFinding] = []
    for finder, args in (
        (_tempo_findings, (beat_times, beat_idx, beat_s, cfg)),
        (_phase_findings, (t, w, beat_times, beat_idx, cfg)),
        (_meter_findings, (beat_strengths, beat_idx, cfg)),
    ):
        found, extra = finder(*args)
        findings.extend(found)
        diag.update(extra)

    if any(f.severity == "unsupported" for f in findings):
        status, supported = "unsupported", False
    elif t.size < cfg.min_onsets or n_beats < cfg.min_beats:
        status, supported = "inconclusive", None
        diag["reason"] = (f"证据不足：onset {t.size}（需 {cfg.min_onsets}）、"
                          f"跟踪拍 {n_beats}（需 {cfg.min_beats}）")
    else:
        status, supported = "supported", True
    return UnsupportedReport(
        status=status, supported=supported, findings=findings,
        n_onsets=int(t.size), n_beats_tracked=n_beats,
        bpm_used=round(float(bpm_used), 3), bpm_source=bpm_source,
        offset_used_s=round(float(offset_used), 4), offset_source=offset_source,
        diagnostics=diag)


def detect_unsupported_from_audio(y, sr, *, bpm=None, offset_s=None,
                                  config: UnsupportedConfig | None = None,
                                  onset_kwargs: dict | None = None) -> UnsupportedReport:
    """音频入口：onset.detect_onsets 后做不支持检测（不生成谱面）。"""
    from .onset import detect_onsets

    result = detect_onsets(np.asarray(y, dtype=float), int(sr),
                           **(onset_kwargs or {}))
    report = detect_unsupported(result.times, result.strengths, bpm=bpm,
                                offset_s=offset_s, config=config)
    report.diagnostics["onset_detector"] = "chartforge.onset.detect_onsets"
    return report
