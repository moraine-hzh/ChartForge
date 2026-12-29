"""Audio → compact section brief → model arrangement → playable 7-lane chart.

No provider credentials or model-generated code enter this module.
"""
from __future__ import annotations

import math
import os
import subprocess
from dataclasses import replace
from pathlib import Path
from typing import Literal

import imageio_ffmpeg
import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator

from chartforge.chart import ChartConfig, analyze, generate_chart
from chartforge.density_model import song_features, density_scale_for
from chartforge.export import export_bestdori, roundtrip_check
from chartforge.difficulty_predict import predict_level
from chartforge.adapters import chart_dict_for_predict
from .hands import make_playable
from .gestures import phrase_weights, phrase_score, pair_accents, shape_holds, shape_voices
from .gesture_weights import MODEL

SR = 22050
MAX_BYTES = 40 * 1024 * 1024
MAX_SECONDS = 480
MIN_SECONDS = 5
EXT = (".mp3", ".wav", ".ogg", ".flac", ".m4a", ".aac")
Difficulty = Literal["EASY", "NORMAL", "HARD", "EXPERT", "SPECIAL"]
Tier = Literal["low", "mid", "high"]
Focus = Literal["rhythm", "melody", "sustain", "balanced"]


class AudioProblem(ValueError):
    """Safe for display, never include raw ffmpeg errors."""


class Phrase(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    id: int = Field(ge=0, le=63, strict=True)
    focus: Focus
    density: float = Field(default=1, ge=0.75, le=1.25)
    pattern: str = Field(default="10101010", pattern="^[01]{8}$")


class Recipe(BaseModel):
    model_config = ConfigDict(extra="forbid")
    difficulty: Difficulty
    tier: Tier | None = None
    sections: list[Phrase] = Field(default_factory=list, max_length=64)

    @model_validator(mode="after")
    def correct_tier(self):
        if (self.difficulty in ("EXPERT", "SPECIAL")) != (self.tier is not None):
            raise ValueError("只有红谱和粉谱需要选择低、中、高档。")
        if len({p.id for p in self.sections}) != len(self.sections):
            raise ValueError("编排中的段落不能重复。")
        return self


def _format(header: bytes) -> str:
    if header[:4] in (b"RIFF", b"RF64") and header[8:12] == b"WAVE":
        return "wav"
    if header.startswith(b"fLaC"):
        return "flac"
    if header.startswith(b"OggS"):
        return "ogg"
    if header[4:8] == b"ftyp":
        return "mov"
    if header.startswith(b"ID3"):
        return "mp3"
    if len(header) >= 2 and header[0] == 255 and header[1] & 224 == 224:
        return "aac" if header[1] & 6 == 0 else "mp3"
    raise AudioProblem("无法识别音频，请使用 MP3、WAV、FLAC、OGG、AAC 或 M4A。")


def decode(path: Path) -> np.ndarray:
    if not 0 < path.stat().st_size <= MAX_BYTES:
        raise AudioProblem("请选择 40 MB 以内的非空音频。")
    with path.open("rb") as f:
        fmt = _format(f.read(16))
    # Force a single demuxer, no playlists, no network or MOV external tracks.
    inp = ["-nostdin", "-v", "error", "-max_alloc", "134217728", "-threads", "1",
           "-protocol_whitelist", "file", "-f", fmt]
    if fmt == "mov":
        inp += ["-enable_drefs", "0"]
    args = [imageio_ffmpeg.get_ffmpeg_exe(), *inp, "-i", str(path.resolve()),
            "-map", "0:a:0", "-vn", "-sn", "-dn", "-t", str(MAX_SECONDS + 1),
            "-ac", "1", "-ar", str(SR), "-f", "f32le", "pipe:1"]
    try:
        result = subprocess.run(args, capture_output=True, check=True, timeout=45)
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
        raise AudioProblem("音频解码失败，请检查文件是否损坏或转成 WAV 再试。") from exc
    signal = np.frombuffer(result.stdout, dtype="<f4")
    if not MIN_SECONDS * SR <= signal.size <= MAX_SECONDS * SR:
        raise AudioProblem("请使用 5 秒至 8 分钟的音频。")
    if not np.isfinite(signal).all() or np.max(np.abs(signal)) < 1e-5:
        raise AudioProblem("没有检测到有效声音，请换一段有节奏的音频。")
    return np.clip(signal, -1, 1)


def analyze_file(path: Path, bpm=None, progress=lambda s: None, on_pcm=None):
    progress("decode")
    samples = decode(path)
    if on_pcm:
        on_pcm(samples)
    progress("analyze")
    config = ChartConfig(bpm=bpm, pitch_backend=os.getenv("CHARTFORGE_PITCH", "pyin"))
    try:
        track = analyze(samples, SR, config)
    except (ValueError, IndexError, FloatingPointError) as exc:
        raise AudioProblem("没能确定稳定的节拍，可手动设置 BPM 再试。") from exc
    if len(track.candidates) < 4:
        raise AudioProblem("可用的节奏点太少，请换一段节奏更清楚的音频。")
    # Preserve short, quieter attacks for advanced tiers without retaining
    # PCM or adding anything to the brief sent to the user's model.
    track.diagnostics["subdivisions"]=_measure_subdivisions(track,samples)
    return track


def _measure_subdivisions(track,samples):
    hop=round(.01*SR)
    blocks=samples[:len(samples)//hop*hop].reshape(-1,hop)
    rms=np.sqrt(np.mean(blocks**2,axis=1))
    treble=np.sqrt(np.mean(np.diff(blocks,axis=1)**2,axis=1))
    def attack(x):
        return np.maximum(0,np.diff(x,prepend=x[0]))/max(.00001,np.quantile(x,.85))
    evidence=.4*attack(rms)+.6*attack(treble)
    threshold=max(.012,float(np.quantile(evidence,.62)))
    level=np.quantile(rms,.85)
    results=[]
    step=track.grid.beat_sec/4
    radius=max(1,round(min(.036,step*.34)*SR/hop))
    for tick in range(-3,round(track.duration_s/step),2):
        sec=track.grid.offset+tick*step
        if sec<.06 or sec>=track.duration_s-.075:continue
        index=round(sec*SR/hop)
        area=slice(index-radius,index+radius+1)
        v=float(np.max(evidence[area]))
        if v>=threshold and np.max(rms[area])>.19*level:
            results.append((tick,min(1.,v/(4*threshold))))
    return results


def _secondary_attacks(track,weighted,plan):
    tier=plan.tier
    if not tier or track.bpm>214:return weighted
    by_tick={round(c.beat*4):c for c in weighted}
    down=round(track.grid.bar_start_mod*4)
    marked={t-down for t,c in by_tick.items() if c.strength>=.25}
    # Let a sustained voice resolve without inserting a fast pickup on
    # either side of the release. Keep other parts of the phrase eligible.
    reserved=set()
    for t,c in by_tick.items():
        if c.sustain_beats>=.75:
            reserved.update(range(t-1,t+min(16,round(c.sustain_beats*4))+2))
    groups={}
    for tick,weight in track.diagnostics.get('subdivisions',[]):
        a,b=by_tick.get(tick-1),by_tick.get(tick+1)
        if not a or not b or tick in by_tick or tick in reserved:continue
        if min(a.section_mult,b.section_mult)<.8 or a.sustain_beats>=.5:continue
        if max(abs(a.beat*4-tick+1),abs(b.beat*4-tick-1))>.01:continue
        if weight<{'low':.78,'mid':.48,'high':.25}[tier]:continue
        probability=phrase_score(tick-down,marked,plan.difficulty,tier,track.bpm,'pickup')
        if tier=='low' and probability<.4:continue
        groups.setdefault((tick-down)//16,[]).append((weight+.38*probability,tick,a,weight))
    extra=[]
    for group in groups.values():
        cap={'low':1,'mid':2,'high':3}[tier]
        for value,tick,c,weight in sorted(group,reverse=True)[:cap]:
            extra.append(replace(c,beat=tick/4,strength=.13+.2*weight+.08*value,pitch=None,sustain_beats=0.))
    return sorted([*weighted,*extra],key=lambda p:p.beat)


def _parts(track):
    # Prefer detected phrase boundaries. Limit token cost for long or busy tracks.
    boundaries = [0.]
    for s in track.sections:
        t = float(s["end_s"])
        if t - boundaries[-1] >= 8 and t < track.duration_s - 4:
            boundaries.append(t)
    boundaries.append(track.duration_s)
    spans = []
    for a, b in zip(boundaries, boundaries[1:]):
        count = max(1, math.ceil((b - a) / 20))
        spans.extend((a + (b-a)*i/count, a + (b-a)*(i+1)/count) for i in range(count))
    return spans


def _index(track, spans, c):
    t = track.grid.offset + c.beat * track.grid.beat_sec
    return next((idx for idx, (_, end) in enumerate(spans) if t < end), len(spans)-1)


def _phase(track, c):
    return round((c.beat - track.grid.bar_start_mod) * 2) % 8


def brief(track):
    spans = _parts(track)
    groups = [[] for _ in spans]
    for c in track.candidates:
        groups[_index(track, spans, c)].append(c)
    rows = []
    for idx, ((a, b), data) in enumerate(zip(spans, groups)):
        accents = [0.] * 8
        for c in data:
            accents[_phase(track, c)] += float(c.strength)
        size = max(1, len(data))
        rows.append(dict(id=idx, start=round(a, 2), end=round(b, 2),
                         onsets_per_s=round(len(data) / (b-a), 2),
                         pitched=round(sum(c.pitch is not None for c in data) / size, 2),
                         sustained=round(sum(c.sustain_beats >= 0.5 for c in data) / size, 2),
                         accents=[round(9*x/max(0.01, max(accents))) for x in accents]))
    return {"bpm": round(float(track.bpm), 3), "duration": round(float(track.duration_s), 3),
            "sections": rows, "ambiguous": bool(track.diagnostics.get("octave_ambiguity") and
            track.diagnostics["octave_ambiguity"].get("ambiguous"))}


# density, 16th share, double share, minimum gap between doubles, sliding hold share
PROFILES = {
    ("EXPERT","low"):  (.90, .085, .155, 2., .42),
    ("EXPERT","mid"):  (1.20,.215, .20, 1.5, .56),
    ("EXPERT","high"): (1.48,.345, .22, 1.25,.68),
    ("SPECIAL","low"): (.84, .095, .145, 2.,.53),
    ("SPECIAL","mid"): (1.09,.235, .188, 1.5, .68),
    ("SPECIAL","high"):(1.36,.365, .214, 1.25,.81),
}


def arrange(track, plan: Recipe):
    """Score only music-supported candidates. Never interpret AI output as a chart."""
    spans = _parts(track)
    proposals = {p.id: p for p in plan.sections}
    if any(i >= len(spans) for i in proposals):
        raise AudioProblem("模型返回了不存在的段落，请重新编排。")
    weighted = []
    for c in track.candidates:
        p = proposals.get(_index(track, spans, c))
        if p is None:
            weighted.append(c)
            continue
        accent = 1 if p.pattern[_phase(track, c)] == "1" else -1
        focus = {"rhythm": 1 if c.pitch is None else -0.5,
                 "melody": 1 if c.pitch is not None else -0.5,
                 "sustain": 1 if c.sustain_beats >= .5 else -0.35,
                 "balanced": 0}[p.focus]
        weight = .24 * accent + .33 * focus + .65 * (p.density - 1)
        weighted.append(replace(c, strength=max(.005, float(c.strength) + weight)))
    features = song_features(track.candidates, track.sections, bpm=track.bpm,
                             duration_s=track.duration_s, diagnostics=track.diagnostics,
                             offset_s=track.grid.offset)
    base = max(.91, min(1.12, density_scale_for(plan.difficulty, features)))
    factor = sum((b-a) * (proposals[i].density if i in proposals else 1.)
                 for i, (a,b) in enumerate(spans)) / track.duration_s
    profile = PROFILES.get((plan.difficulty, plan.tier))
    overrides = {}
    if profile:
        scale, fine, doubles, gap, slide = profile
        learned=MODEL['voices'][plan.difficulty+plan.tier]
        fine=min(fine,{'low':.07,'mid':.145,'high':.21}[plan.tier]+.095*learned['rapid'])
        # Give pitched entries priority over repeated unpitched backing.
        pulses={round(c.beat*4):c for c in weighted}
        down=round(track.grid.bar_start_mod*4)
        last_rest=-100
        kept=[]
        for c in weighted:
            t=round(4*c.beat)
            unpitched=c.pitch is None and c.sustain_beats<.5
            if unpitched and t-last_rest>=26 and (t-down)%16 and c.strength<.58:
                repeat=sum(t+j in pulses and pulses[t+j].pitch is None for j in (-16,-8,8,16))
                line=any(t+j in pulses and pulses[t+j].pitch is not None for j in (-2,2))
                if repeat>=2 and line and len(weighted)>12:
                    last_rest=t
                    continue
            kept.append(c)
        if len(kept)>=4:weighted=kept
        priors=MODEL['motion']
        slope=max(.45,min(.8,(priors[plan.difficulty+'high']['nps']-
                               priors[plan.difficulty+'low']['nps'])/4.5))
        base *= scale+.75*slope/(7 if plan.difficulty=='EXPERT' else 8)
        overrides = dict(allow_16th_frac=fine, double_ratio=doubles, min_double_gap=gap,
                         green_slide_frac=slide, min_long_beats=.75 if plan.tier == "low" else .5)
        if plan.difficulty == "SPECIAL":
            overrides["slide_ratio"] = {"low": .045, "mid": .075, "high": .095}[plan.tier]
    overrides["protect_runs"] = True
    style = MODEL["style"][plan.difficulty]
    weighted = _secondary_attacks(track,weighted,plan)
    weighted = phrase_weights(weighted, plan.difficulty, track.bpm, track.grid.bar_start_mod)
    if plan.difficulty in ("HARD","EXPERT","SPECIAL"):
        overrides["green_slide_frac"] = .52*overrides.get("green_slide_frac",style["bend"]) + .48*style["bend"]
        overrides["green_fold_frac"] = style["turn"]*{None:1,'low':.8,'mid':1.1,'high':1.32}[plan.tier]
        overrides["long_ratio_cap"] = min(.205, .91*style["holdRate"])
    # An AI may arrange contrasts within a tier, not silently change the tier itself.
    cfg = ChartConfig(beam=64, tail_inclusive=True, density_scale=float(base * max(.91, min(factor, 1.09))),
                      select_overrides={plan.difficulty:overrides},
                      phrase_density=[(a,b,proposals[i].density / factor if i in proposals else 1./factor)
                                      for i,(a,b) in enumerate(spans)] if proposals else [],
                      repeat_mirror=not proposals)
    return replace(track, candidates=weighted), cfg


def create_chart(track, plan: Recipe, progress=lambda s: None):
    progress("mapping")
    prepared, cfg = arrange(track, plan)
    chart = generate_chart(prepared, plan.difficulty, cfg)
    progress("check")
    if not chart.notes:
        raise AudioProblem("没有生成有效音符，请更换音频或手动指定 BPM。")
    clean, hand_report = make_playable(chart)
    clean, hand_report = shape_holds(clean, prepared, plan.tier, hand_report)
    clean, hand_report = pair_accents(clean, prepared, hand_report, plan.tier)
    clean, hand_report = shape_voices(clean, prepared, plan.tier, hand_report)
    # A constant tempo needs just one BPM marker at audio time zero. Store
    # absolute beats so players that anchor to the first marker also align.
    absolute = replace(clean, offset_ms=0.)
    elements, warnings = export_bestdori(absolute, snap=False)
    if warnings or len(elements) < 2 or roundtrip_check(absolute, snap=False):
        raise AudioProblem("谱面未通过导出检查，请更换设置。")
    data = clean.to_dict()
    # Return only required fields. No raw feature vectors or recorded filenames.
    meta = {k:data["meta"][k] for k in ("bpm","offset_ms","bar_start_mod","duration_ms","difficulty")}
    stats = clean.stats()
    starts={}
    for n in clean.notes:
        if n.type=='long':starts[round(n.time_ms,2)]=starts.get(round(n.time_ms,2),0)+1
    meta.update(tier=plan.tier, judgement_points=stats["notes"],duets=sum(v==2 for v in starts.values()),
                objects=len(clean.notes), model_phrases=len(plan.sections),
                level=predict_level(chart_dict_for_predict(data))["predicted_level"],
                hands=hand_report)
    return {"meta":meta, "notes":data["notes"], "bestdori": elements}
