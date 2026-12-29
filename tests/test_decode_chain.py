"""click 全链路回归（关卡 1 前置检查：offset 符号约定 + 各格式整谱平移）。

合成 click 轨（已知采样位置）→ 分别编码成 WAV / FLAC / OGG / MP3（有 / 无 LAME 标签）/ M4A（ffmpeg aac）
→ ChartForge 输入层解码 → onset → 拍格 → Bestdori 导出 → 预览器 beat→ms 换算（复刻 preview-prototype.html
convertBestdori 的 beatToMs：按 BPM 线分段累计，beat 0 锚定在 0 ms）。逐格式报偏差与符号。

符号约定（本测试实测后写死，全项目统一）：
- 解码时间轴 t=0 = 解码输出的第一个采样（裁剪之后）。
- offset_ms = 网格第一拍在解码时间轴上的时刻；正值 = 第一拍在音频 t=0 之后。
- 偏差 = 链路输出时刻 − 真值 click 时刻；正值 = 谱面音符比音频晚（拖拍），负值 = 抢拍。
换 libsndfile / FFmpeg 版本后重跑（解码链漂移在这里暴露）。需要 ffmpeg 编码 m4a/mp3，没有就跳过那两行。
"""

from __future__ import annotations

import shutil
import subprocess

import numpy as np
import pytest
import soundfile as sf

from chartforge.audio import BASE_SR, PRIMING_EDIT_LIST, PRIMING_TAG, PRIMING_UNKNOWN, load_audio_info
from chartforge.beat import build_beat_grid
from chartforge.chart import Chart, ChartNote
from chartforge.export import bestdori_to_chart, to_bestdori
from chartforge.onset import detect_onsets
from tests.synth import click_train

SR = BASE_SR
BPM = 120.0
T0 = 1.1          # 第一个 click 的真值时刻（秒）：1.1 mod 0.5 = 0.1，拍相位真值 0.100 s
BEAT = 60.0 / BPM
ACCENTS = (1.0, 0.5, 0.8, 0.5)  # 4/4 重音：第一个 click 是小节头


def _signal():
    y, times = click_train(BPM, 10.0, SR, start=T0, accents=ACCENTS)
    stereo = np.stack([y, 0.8 * y], axis=1)  # 左右不同幅度：顺带验证算术平均单声道
    return stereo, times


def _ffmpeg() -> str | None:
    import os
    return shutil.which(os.environ.get("CHARTFORGE_FFMPEG") or "ffmpeg")


def previewer_beat_to_ms(bpm_lines, beat: float) -> float:
    """复刻预览器 convertBestdori.beatToMs：segMs[0] = segs[0].beat * 60000 / bpm（beat 0 锚定 0 ms）。"""
    segs = sorted((float(b), float(bpm)) for b, bpm in bpm_lines)
    seg_ms = [segs[0][0] * 60000 / segs[0][1]]
    for i in range(1, len(segs)):
        seg_ms.append(seg_ms[i - 1] + (segs[i][0] - segs[i - 1][0]) * 60000 / segs[i - 1][1])
    lo = 0
    for i in range(len(segs)):
        if segs[i][0] <= beat:
            lo = i
    return round((seg_ms[lo] + (beat - segs[lo][0]) * 60000 / segs[lo][1]) * 1000) / 1000


def measure(path, truth: np.ndarray) -> dict:
    """走完整链路，返回各环节相对真值的偏差（毫秒）。"""
    audio, info = load_audio_info(path, sr=22050)
    onsets = detect_onsets(audio.y, audio.sr)
    strong = onsets.times[onsets.strengths >= 0.3]
    errs = []
    for t in truth:
        d = np.abs(strong - t)
        j = int(d.argmin())
        if d[j] <= 0.06:
            errs.append((strong[j] - t) * 1000.0)
    grid = build_beat_grid(onsets.times, onsets.strengths, BPM)
    offset_err = (grid.offset - 0.1) * 1000.0
    # 拍格上的全部 click 拍 → 音符 → Bestdori → 预览器换算
    n_beats = int((truth[-1] + 1.0 - grid.offset) / BEAT) + 1
    notes = [ChartNote((grid.offset + k * BEAT) * 1000.0, 3, "tap") for k in range(n_beats)]
    chart = Chart(title="click", difficulty="NORMAL", bpm=BPM, offset_ms=grid.offset * 1000.0, bar_start_mod=grid.bar_start_mod,
                  duration_ms=audio.duration * 1000.0, notes=notes)
    data = to_bestdori(chart)
    bpm_lines = [(e["beat"], e["bpm"]) for e in data if e["type"] == "BPM"]
    prev = np.array([previewer_beat_to_ms(bpm_lines, e["beat"]) for e in data if e["type"] == "Single"])
    j = int(np.abs(prev - truth[0] * 1000.0).argmin())
    m = min(len(prev) - j, len(truth))
    prev_err = prev[j:j + m] - truth[:m] * 1000.0
    read = bestdori_to_chart(data, offset_ms=0.0).sorted_notes()[j].time_ms - truth[0] * 1000.0
    return {
        "priming": info.priming, "samples": info.samples, "sr": info.sample_rate,
        "onset_mean": float(np.mean(errs)), "onset_max": float(np.max(np.abs(errs))), "n_onset": len(errs),
        "offset_err": offset_err, "bar_start_mod": grid.bar_start_mod,
        "preview_first": float(prev_err[0]), "preview_max": float(np.max(np.abs(prev_err))), "readback_first": float(read),
        "chain": info.chain,
    }


@pytest.fixture(scope="module")
def encoded(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("clickchain")
    stereo, times = _signal()
    wav = tmp / "click.wav"
    sf.write(wav, stereo, SR, subtype="PCM_16")
    flac = tmp / "click.flac"
    sf.write(flac, stereo, SR, format="FLAC")
    ogg = tmp / "click.ogg"
    sf.write(ogg, stereo, SR, format="OGG", subtype="VORBIS")
    files = {"wav": wav, "flac": flac, "ogg": ogg}
    ff = _ffmpeg()
    if ff is not None:
        m4a = tmp / "click.m4a"
        subprocess.run([ff, "-v", "error", "-y", "-i", str(wav), "-c:a", "aac", "-b:a", "192k", str(m4a)], check=True)
        mp3 = tmp / "click.mp3"
        subprocess.run([ff, "-v", "error", "-y", "-i", str(wav), "-c:a", "libmp3lame", "-b:a", "192k", str(mp3)], check=True)
        noxing = tmp / "click_noxing.mp3"
        subprocess.run([ff, "-v", "error", "-y", "-i", str(wav), "-c:a", "libmp3lame", "-b:a", "192k", "-write_xing", "0",
                        str(noxing)], check=True)
        files.update({"m4a": m4a, "mp3": mp3, "mp3_noxing": noxing})
    return files, times


def _report(encoded):
    files, times = encoded
    rows = {name: measure(p, times) for name, p in files.items()}
    print("\n格式          priming               解码样本   onset均/最大ms   offset偏差ms  预览器首音/最大ms   读回首音ms")
    for name, r in rows.items():
        print(f"{name:<13}{r['priming']:<22}{r['samples']:>9}  {r['onset_mean']:+6.1f}/{r['onset_max']:4.1f}   "
              f"{r['offset_err']:+7.1f}       {r['preview_first']:+6.1f}/{r['preview_max']:4.1f}      {r['readback_first']:+6.1f}")
    for name, r in rows.items():
        print(f"[{name}] " + " | ".join(r["chain"]))
    return rows


def test_click_chain_offset_sign_and_format_shifts(encoded, capsys):
    with capsys.disabled():
        rows = _report(encoded)
    lossless = ("wav", "flac", "ogg")
    for name in lossless:
        r = rows[name]
        assert r["onset_max"] <= 15.0, (name, r)
        assert abs(r["offset_err"]) <= 15.0 and abs(r["preview_first"]) <= 15.0, (name, r)
    ref = rows["wav"]["preview_first"]
    if "m4a" in rows:
        r = rows["m4a"]
        # ffmpeg 的 mp4 封装写 edit list 裁掉 AAC priming：解码链记录须是 edit list 已裁，且相对 WAV 无整谱平移
        assert r["priming"] in (PRIMING_EDIT_LIST, PRIMING_TAG), (r["priming"], r["chain"])
        assert abs(r["preview_first"] - ref) <= 15.0, (r["preview_first"], ref)
    for name in ("mp3", "mp3_noxing"):
        if name not in rows:
            continue
        r = rows[name]
        if name == "mp3":
            assert r["priming"] == PRIMING_TAG, (r["priming"], r["chain"])
            assert abs(r["preview_first"] - ref) <= 15.0, (r["preview_first"], ref)
        else:
            # 无 Xing/LAME 标签：延迟无处声明 → 状态未知，链路里就是未裁的编码延迟（合成信号实测 +23.6 ms）
            assert r["priming"] == PRIMING_UNKNOWN, (r["priming"], r["chain"])
            assert 15.0 <= r["preview_first"] - ref <= 40.0, (r["preview_first"], ref)


def test_container_metadata_parsers(encoded):
    """MP4 edit list 与 MP3 LAME 标签解析：读出的是文件里声明的值，并与解码长度核对一致（合成信号）。"""
    from chartforge.audio import probe_mp3_lame, probe_mp4

    files, truth = encoded
    if "m4a" in files:
        box = probe_mp4(files["m4a"])
        tr = box["audio_tracks"][0]
        assert tr["format"] == "mp4a" and tr["object_type"] == "AAC" and tr["timescale"] == SR
        assert tr["elst"] and tr["elst"][0][1] > 0, tr["elst"]  # ffmpeg 封装声明了 priming（media_time > 0）
    if "mp3" in files:
        tag = probe_mp3_lame(files["mp3"])
        assert tag["encoder"].startswith("Lavc") and tag["frames"] > 0 and tag["delay"] > 0 and tag["padding"] >= 0, tag
        # 声明的 gapless 长度 = 原始样本数 10 s × 44100；libsndfile 的解码长度与之一致（它按标签裁了）
        assert tag["frames"] * tag["samples_per_frame"] - tag["delay"] - tag["padding"] == 10 * SR
        import soundfile as sf
        assert sf.info(str(files["mp3"])).frames == 10 * SR
        assert probe_mp3_lame(files["mp3_noxing"])["delay"] is None
