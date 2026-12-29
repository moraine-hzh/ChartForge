"""音频读取、解码链记录与预处理。

职责
----
1. 解码：WAV / FLAC / OGG / MP3 先试 soundfile（libsndfile 后端）；AAC / m4a / MP4 等 libsndfile
   不支持的格式回退到 FFmpeg 子进程（允许的外部解码依赖，命令模板写死在本模块）。
2. 解码链记录（DecodeInfo）：容器 / 编码、采样率、声道、解码器名称与版本、解码样本数、容器声明时长、
   priming 处理方式（edit list 已裁 / 标签已裁 / 未裁 / 未知）。offset 的任何报告都要带这条链——
   分析时间轴定义为 t=0 = 解码输出的第一个采样，priming 裁不裁直接决定整谱平移 23~48 ms。
3. 时间轴基准：解码后统一 44.1 kHz（BASE_SR，decode_base）；分析分支从原生采样率一级 resample_poly
   到 22050 Hz（原生即目标时不重采样，不绕经基准再回来——两级滤波会叠加通带误差）。
   两级映射都记录在 chain 里，任一分支的时间都能映射回基准时间
   （resample_poly 零相位、输出首样本与输入首样本对齐，不引入系统性时移）。

priming 不硬编码
----------------
有损编码（AAC / MP3）的文件里写着编码延迟，但裁不裁取决于解码链。本模块只读文件里声明的值
（MP4 edit list 的 media_time、iTunSMPB 标签、MP3 LAME 标签的 delay / padding），据此核对解码器
是否已裁，未裁时按声明裁；读不到就标「未知」，交给拍格 offset 吸收并在报告里注明。
不会出现「m4a 就裁 2112」这类写死的裁剪量。

单声道与重采样
--------------
多声道 → 单声道取各声道算术平均 x[n] = (1 / C) · Σ_c x_c[n]（立体声声像对 onset / 音高估计没有帮助）。
重采样用 scipy.signal.resample_poly 多相 FIR：采样率之比化简为最简分数 L / M，L 倍插值、M 倍抽取，
凯泽窗线性相位 FIR 抗混叠，零相位。分析采样率默认 22050 Hz：乐音基频 < 2 kHz、鼓 / 镲片泛音到 ~10 kHz，
奈奎斯特 11025 Hz 全部覆盖；onset 的时间精度只取决于帧移与窗长（秒），与采样率无关。

本模块只做 I/O、解码链记录与重采样，不包含任何音乐分析（那些在 stft / onset / tempo / pitch 中）。
"""

from __future__ import annotations

import json
import math
import os
import re
import shutil
import subprocess
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

DEFAULT_SR = 22050
BASE_SR = 44100

# priming 状态码（报告用 PRIMING_LABELS 转中文）
PRIMING_EDIT_LIST = "edit_list_trimmed"    # 文件有 edit list，解码器或本模块已按它裁掉头部 priming
PRIMING_TAG = "tag_trimmed"                # 无 edit list，按 iTunSMPB / LAME 标签裁
PRIMING_NOT_TRIMMED = "not_trimmed"        # 文件声明了延迟但没裁（报告必须带这一条）
PRIMING_UNKNOWN = "unknown"                # 有损编码但文件里读不到延迟声明
PRIMING_NONE = "none"                      # 无损 / 无需裁剪
PRIMING_LABELS = {
    PRIMING_EDIT_LIST: "edit list 已裁",
    PRIMING_TAG: "标签已裁",
    PRIMING_NOT_TRIMMED: "未裁",
    PRIMING_UNKNOWN: "未知",
    PRIMING_NONE: "无 priming（无损）",
}
# 有损编码：没有延迟声明时状态是「未知」而不是「无」
_LOSSY_CODECS = {"aac", "mp3", "opus"}

# 各编码一包的样本数：解码样本数与声明时长差在这一包以内属 padding 残留，不报警
_PACKET_SAMPLES = {"aac": 1024, "mp3": 1152, "alac": 4096}

__all__ = [
    "Audio", "DecodeInfo", "DEFAULT_SR", "BASE_SR", "PRIMING_LABELS",
    "load_audio", "load_audio_info", "decode_base", "decode_native", "analysis_branch", "to_mono", "resample",
    "write_wav", "decode_with_ffmpeg", "ffmpeg_version", "ffmpeg_decode_cmd", "probe_mp4", "probe_mp3_lame",
]


@dataclass(frozen=True)
class Audio:
    """一段音频。y 形状为 (n,)（单声道）或 (n, channels)。通常在 [-1, 1] 内；响度很大的母带解码后可能略超 1。"""

    y: np.ndarray
    sr: int

    @property
    def duration(self) -> float:
        """时长（秒）。"""
        return len(self.y) / self.sr

    @property
    def channels(self) -> int:
        return 1 if self.y.ndim == 1 else self.y.shape[1]


@dataclass(frozen=True)
class DecodeInfo:
    """解码链记录。时间轴约定：t=0 = 解码输出的第一个采样（裁剪之后）。

    samples / duration_s 描述原生采样率下的解码输出；base_sr 是时间轴基准（44100 Hz）。
    chain 是按顺序的人类可读步骤，报告 offset 时整条附上。
    """

    path: str
    container: str
    container_detail: str
    codec: str
    profile: str | None
    sample_rate: int
    channels: int
    decoder: str
    encoder_tag: str | None
    samples: int
    duration_s: float
    declared_duration_s: float | None
    priming: str
    priming_samples: int | None
    padding_samples: int | None
    priming_note: str
    base_sr: int = BASE_SR
    chain: tuple[str, ...] = ()

    @property
    def priming_label(self) -> str:
        return PRIMING_LABELS.get(self.priming, self.priming)

    def duration_check(self) -> dict:
        """解码时长 vs 容器声明时长：样本差、是否 ≤ 一包（padding 残留，不报警）。"""
        if self.declared_duration_s is None:
            return {"diff_samples": None, "within_packet": None, "packet": _PACKET_SAMPLES.get(self.codec)}
        diff = self.samples - int(round(self.declared_duration_s * self.sample_rate))
        packet = _PACKET_SAMPLES.get(self.codec)
        return {"diff_samples": diff, "within_packet": (abs(diff) <= packet) if packet else None, "packet": packet}


def to_mono(y: np.ndarray) -> np.ndarray:
    """多声道 → 单声道（各声道算术平均）。一维输入原样返回。"""
    y = np.asarray(y)
    if y.ndim == 1:
        return y
    if y.ndim != 2:
        raise ValueError(f"expected 1-D or 2-D (n, channels) audio, got shape {y.shape}")
    return y.mean(axis=1)


def resample(y: np.ndarray, sr_in: int, sr_out: int) -> np.ndarray:
    """多相 FIR 重采样：sr_in → sr_out。输出长度 = ceil(len(y) · sr_out / sr_in)。"""
    y = np.asarray(y)
    if sr_in == sr_out:
        return y
    g = math.gcd(int(sr_in), int(sr_out))
    out = resample_poly(y, int(sr_out) // g, int(sr_in) // g, axis=0)
    return out.astype(y.dtype, copy=False)


# ---------------------------------------------------------------- FFmpeg（外部解码依赖）

def _find_ffmpeg(ffmpeg: str | None) -> str:
    candidate = ffmpeg or os.environ.get("CHARTFORGE_FFMPEG") or "ffmpeg"
    found = shutil.which(candidate)
    if found is None:
        raise RuntimeError(
            "soundfile cannot read this file and ffmpeg was not found. "
            "Install ffmpeg and put it on PATH, or set CHARTFORGE_FFMPEG to its full path."
        )
    return found


def _find_ffprobe(ffmpeg: str) -> str | None:
    """ffprobe 优先取 ffmpeg 同目录的可执行文件，其次 PATH；都没有返回 None（退回解析 ffmpeg -i 的输出）。"""
    exe = Path(ffmpeg)
    sibling = exe.with_name("ffprobe" + exe.suffix)
    if sibling.exists():
        return str(sibling)
    return shutil.which("ffprobe")


def ffmpeg_version(ffmpeg: str | None = None) -> str | None:
    """ffmpeg -version 的第一行（如 "ffmpeg version 2025-08-20-git-..."）；找不到返回 None。"""
    try:
        exe = _find_ffmpeg(ffmpeg)
    except RuntimeError:
        return None
    out = subprocess.run([exe, "-version"], capture_output=True, text=True, encoding="utf-8", errors="replace").stdout
    return out.splitlines()[0] if out else ""


def _decoder_name(ffmpeg: str) -> str:
    ver = ffmpeg_version(ffmpeg) or "ffmpeg"
    return ver.replace("ffmpeg version ", "ffmpeg ", 1) if ver.startswith("ffmpeg version ") else f"ffmpeg ({ver})"


def ffmpeg_decode_cmd(ffmpeg: str, path, channels: int, ignore_editlist: bool = False) -> list[str]:
    """解码命令模板（写死）：原始 float32 PCM 经管道读入，不产生临时文件。

    按探测到的原生声道数原样解码（-ac N），混单声道交给 to_mono 做算术平均——ffmpeg 自己的下混系数是
    每声道 1/√2 而非 1/2，立体声会比 soundfile 路径响 3 dB。采样率不指定（原生），重采样交给 resample_poly。
    ignore_editlist=True 只用于核对 edit list 是否被裁（-ignore_editlist 1 让 ffmpeg 保留 priming）。
    """
    cmd = [ffmpeg, "-nostdin"]
    if ignore_editlist:
        cmd += ["-ignore_editlist", "1"]
    cmd += ["-v", "error", "-i", str(path), "-map", "0:a:0", "-vn", "-sn", "-dn",
            "-f", "f32le", "-acodec", "pcm_f32le", "-ac", str(channels), "-"]
    return cmd


def _run_capture(cmd: list[str]) -> bytes:
    return subprocess.run(cmd, capture_output=True, check=True).stdout


def _probe_with_ffprobe(ffprobe: str, path) -> dict | None:
    """ffprobe -show_format -show_streams → 取第一条音频流 + 容器信息；失败返回 None。"""
    cmd = [ffprobe, "-v", "error", "-print_format", "json", "-show_format", "-show_streams", str(path)]
    try:
        out = _run_capture(cmd).decode("utf-8", errors="replace")
        data = json.loads(out)
    except (subprocess.CalledProcessError, json.JSONDecodeError, OSError):
        return None
    streams = [s for s in data.get("streams", []) if s.get("codec_type") == "audio"]
    fmt = data.get("format", {})
    if not streams:
        return None
    s = streams[0]
    tags = fmt.get("tags") or {}
    stags = s.get("tags") or {}
    return {
        "format_name": fmt.get("format_name"),
        "duration": float(fmt["duration"]) if fmt.get("duration") not in (None, "N/A") else None,
        "start_time": fmt.get("start_time"),
        "codec_name": s.get("codec_name"),
        "profile": s.get("profile"),
        "codec_long_name": s.get("codec_long_name"),
        "sample_rate": int(s["sample_rate"]) if s.get("sample_rate") else None,
        "channels": int(s["channels"]) if s.get("channels") else None,
        "channel_layout": s.get("channel_layout"),
        "stream_duration": s.get("duration"),
        "encoder": tags.get("encoder") or stags.get("encoder") or stags.get("handler_name"),
        "n_streams": len(data.get("streams", [])),
    }


_PROBE_FALLBACK = re.compile(
    r"Duration: (?P<d>\d+:\d+:\d+\.\d+).*?Stream #.*?: Audio: (?P<codec>\w+)(?: \((?P<profile>[^),]+)\))?"
    r".*?, (?P<sr>\d{4,6}) Hz(?:, (?P<layout>mono|stereo|[\d.]+))?",
    re.S,
)
_LAYOUT_CHANNELS = {"mono": 1, "stereo": 2, "2.1": 3, "3.0": 3, "5.0": 5, "5.1": 6, "7.1": 8}


def _probe_with_ffmpeg(ffmpeg: str, path) -> dict | None:
    """没有 ffprobe 时退回解析 `ffmpeg -i` 的 stderr 提示。"""
    proc = subprocess.run([ffmpeg, "-hide_banner", "-nostdin", "-i", str(path)],
                          capture_output=True, text=True, encoding="utf-8", errors="replace")
    m = _PROBE_FALLBACK.search(proc.stderr)
    if m is None:
        return None
    h, mn, sec = m.group("d").split(":")
    layout = m.group("layout") or ""
    channels = _LAYOUT_CHANNELS.get(layout, 0) or (int(float(layout)) if layout else 0)
    return {
        "format_name": None,
        "duration": int(h) * 3600 + int(mn) * 60 + float(sec),
        "start_time": None,
        "codec_name": m.group("codec"),
        "profile": m.group("profile"),
        "codec_long_name": None,
        "sample_rate": int(m.group("sr")),
        "channels": channels or None,
        "channel_layout": layout or None,
        "stream_duration": None,
        "encoder": None,
        "n_streams": None,
    }


def _probe_stream(ffmpeg: str, path) -> dict | None:
    ffprobe = _find_ffprobe(ffmpeg)
    return _probe_with_ffprobe(ffprobe, path) if ffprobe else _probe_with_ffmpeg(ffmpeg, path)


def _decode_pcm(ffmpeg: str, path, channels: int, ignore_editlist: bool = False) -> np.ndarray:
    raw = _run_capture(ffmpeg_decode_cmd(ffmpeg, path, channels, ignore_editlist))
    y = np.frombuffer(raw, dtype="<f4").astype(np.float32)
    return y[: len(y) // channels * channels].reshape(-1, channels)


# ---------------------------------------------------------------- 容器探测

def _sniff_container(head: bytes, suffix: str) -> tuple[str, str]:
    """按文件头判断容器（不靠扩展名）。返回 (container, detail)。"""
    if len(head) >= 12 and head[4:8] == b"ftyp":
        return "mp4", f"ftyp brand {head[8:12].decode('latin-1')!r}"
    if len(head) >= 12 and head[:4] == b"RIFF" and head[8:12] == b"WAVE":
        return "wav", "RIFF/WAVE"
    if head[:4] == b"fLaC":
        return "flac", "fLaC"
    if head[:4] == b"OggS":
        return "ogg", "Ogg"
    if head[:3] == b"ID3" or (len(head) >= 2 and head[0] == 0xFF and (head[1] & 0xE0) == 0xE0):
        return "mp3", "MPEG audio"
    return "unknown", f"后缀 {suffix!r}，文件头 {head[:8].hex()}"


# ---------------------------------------------------------------- MP4 盒子解析（纯标准库）

_MP4_CONTAINERS = {b"moov", b"trak", b"mdia", b"minf", b"stbl", b"edts", b"udta", b"ilst", b"mvex", b"moof", b"traf", b"dinf"}
_MP4_FULLBOX_CONTAINERS = {b"meta"}  # 版本/标志 4 字节之后才是子盒


def _iter_boxes(data: bytes, start: int, end: int):
    pos = start
    while pos + 8 <= end:
        size = int.from_bytes(data[pos:pos + 4], "big")
        typ = data[pos + 4:pos + 8]
        header = 8
        if size == 1 and pos + 16 <= end:
            size = int.from_bytes(data[pos + 8:pos + 16], "big")
            header = 16
        elif size == 0:
            size = end - pos
        if size < header or pos + size > end:
            return
        yield typ, pos + header, pos + size
        pos += size


def _walk_boxes(data: bytes, start: int, end: int, prefix: tuple = ()):
    for typ, body_start, body_end in _iter_boxes(data, start, end):
        path = prefix + (typ,)
        yield path, body_start, body_end
        if typ in _MP4_CONTAINERS:
            yield from _walk_boxes(data, body_start, body_end, path)
        elif typ in _MP4_FULLBOX_CONTAINERS and body_end - body_start >= 4:
            yield from _walk_boxes(data, body_start + 4, body_end, path)


def _decode_object_type(code: int) -> str:
    return {0x40: "AAC", 0x66: "AAC (MPEG-2)", 0x67: "MPEG-2 LC", 0x6B: "MP3", 0xE1: "QCELP"}.get(code, f"0x{code:02X}")


def _read_descriptor(data: bytes, pos: int, end: int) -> tuple[int, int, int] | None:
    """MPEG-4 descriptor：tag 1 字节 + 变长长度（高位续接），返回 (tag, body_start, body_end)。"""
    if pos + 2 > end:
        return None
    tag = data[pos]
    pos += 1
    length = 0
    for _ in range(4):
        if pos >= end:
            return None
        b = data[pos]
        pos += 1
        length = (length << 7) | (b & 0x7F)
        if not (b & 0x80):
            break
    return tag, pos, min(end, pos + length)


def _parse_esds(payload: bytes, start: int, end: int) -> tuple[str | None, int | None]:
    """esds 盒子负载 → (objectTypeIndication 名称, AudioSpecificConfig 的 audioObjectType)。

    ES_Descriptor(0x03) → DecoderConfigDescriptor(0x04) → objectTypeIndication 1 字节
    → DecoderSpecificInfo(0x05) → AudioSpecificConfig 前 5 位 audioObjectType（2 = AAC LC，5 = SBR/HE-AAC）。
    """
    d = _read_descriptor(payload, start, end)
    if not d or d[0] != 0x03 or d[2] - d[1] < 3:
        return None, None
    pos = d[1] + 3  # ES_ID(2) + flags(1)
    flags = payload[d[1] + 2]
    if flags & 0x80:  # streamDependenceFlag
        pos += 2
    if flags & 0x40:  # URL_Flag
        pos += 1 + payload[pos]
    if flags & 0x20:  # OCRstreamFlag
        pos += 2
    dc = _read_descriptor(payload, pos, d[2])
    if not dc or dc[0] != 0x04 or dc[2] - dc[1] < 13:
        return None, None
    oti = payload[dc[1]]
    aot = None
    dsi = _read_descriptor(payload, dc[1] + 13, dc[2])
    if dsi and dsi[0] == 0x05 and dsi[2] - dsi[1] >= 1:
        aot = payload[dsi[1]] >> 3
    return _decode_object_type(oti), aot


def _parse_trak(data: bytes, start: int, end: int) -> dict:
    track = {"handler": None, "format": None, "object_type": None, "audio_object_type": None,
             "timescale": None, "duration": None, "channels": None, "sample_rate": None, "elst": []}
    for path, bs, be in _walk_boxes(data, start, end):
        leaf = path[-1]
        if leaf == b"hdlr" and be - bs >= 12:
            track["handler"] = data[bs + 8:bs + 12].decode("latin-1")
        elif leaf == b"mdhd" and be - bs >= 24:
            if data[bs] == 1 and be - bs >= 36:
                track["timescale"] = int.from_bytes(data[bs + 20:bs + 24], "big")
                track["duration"] = int.from_bytes(data[bs + 24:bs + 32], "big")
            else:
                track["timescale"] = int.from_bytes(data[bs + 12:bs + 16], "big")
                track["duration"] = int.from_bytes(data[bs + 16:bs + 20], "big")
        elif leaf == b"stsd" and be - bs >= 16:
            entry = bs + 8  # version/flags(4) + entry_count(4)
            if entry + 36 <= be:
                track["format"] = data[entry + 4:entry + 8].decode("latin-1")
                track["channels"] = int.from_bytes(data[entry + 24:entry + 26], "big")
                track["sample_rate"] = int.from_bytes(data[entry + 32:entry + 36], "big") >> 16
                if track["format"] == "mp4a":
                    for p2, s2, e2 in _walk_boxes(data, entry + 36, be):
                        if p2[-1] == b"esds":
                            track["object_type"], track["audio_object_type"] = _parse_esds(data, s2 + 4, e2)
        elif leaf == b"elst" and be - bs >= 8:
            version = data[bs]
            count = int.from_bytes(data[bs + 4:bs + 8], "big")
            pos = bs + 8
            for _ in range(count):
                if version == 1:
                    if pos + 20 > be:
                        break
                    seg = int.from_bytes(data[pos:pos + 8], "big")
                    media = int.from_bytes(data[pos + 8:pos + 16], "big", signed=True)
                    rate = int.from_bytes(data[pos + 16:pos + 20], "big") / 65536
                    pos += 20
                else:
                    if pos + 12 > be:
                        break
                    seg = int.from_bytes(data[pos:pos + 4], "big")
                    media = int.from_bytes(data[pos + 4:pos + 8], "big", signed=True)
                    rate = int.from_bytes(data[pos + 8:pos + 12], "big") / 65536
                    pos += 12
                track["elst"].append((seg, media, rate))
    return track


def _parse_itunsmpb(data: bytes) -> dict | None:
    """iTunSMPB 形如 " 00000000 00000840 00000C0D ..."：三个十六进制字段 = ?、priming、padding（样本数）。"""
    idx = data.find(b"iTunSMPB")
    if idx < 0 or data[idx + 13:idx + 17] != b"data":
        return None
    size = int.from_bytes(data[idx + 9:idx + 13], "big")
    payload = data[idx + 25:idx + 9 + size].decode("latin-1", errors="replace").strip("\x00 ")
    fields = payload.split()
    if len(fields) < 3:
        return None
    try:
        return {"priming": int(fields[1], 16), "padding": int(fields[2], 16), "raw": payload}
    except ValueError:
        return None


def probe_mp4(path) -> dict:
    """解析 MP4/M4A 的结构：ftyp 品牌、每条音轨的编码 / 时基 / edit list、iTunSMPB 标签、是否 fragmented、roll 组。只读不解码。"""
    data = Path(path).read_bytes()
    out = {"brand": None, "movie_timescale": None, "movie_duration": None, "tracks": [], "itunsmpb": None,
           "fragmented": False, "roll_groups": False, "first_tfdt": None}
    if len(data) >= 12 and data[4:8] == b"ftyp":
        out["brand"] = data[8:12].decode("latin-1")
    for path_, bs, be in _walk_boxes(data, 0, len(data)):
        leaf = path_[-1]
        if leaf == b"trak":
            out["tracks"].append(_parse_trak(data, bs, be))
        elif leaf == b"mvhd" and be - bs >= 24:
            if data[bs] == 1 and be - bs >= 40:
                out["movie_timescale"] = int.from_bytes(data[bs + 20:bs + 24], "big")
                out["movie_duration"] = int.from_bytes(data[bs + 24:bs + 32], "big")
            else:
                out["movie_timescale"] = int.from_bytes(data[bs + 12:bs + 16], "big")
                out["movie_duration"] = int.from_bytes(data[bs + 16:bs + 20], "big")
        elif leaf == b"moof":
            out["fragmented"] = True
        elif leaf == b"sgpd" and b"roll" in data[bs:be]:
            out["roll_groups"] = True
        elif leaf == b"tfdt" and out["first_tfdt"] is None and be - bs >= 8:
            v1 = data[bs] == 1
            out["first_tfdt"] = int.from_bytes(data[bs + (8 if v1 else 4):bs + (16 if v1 else 8)], "big")
    out["itunsmpb"] = _parse_itunsmpb(data)
    out["audio_tracks"] = [t for t in out["tracks"] if t["handler"] == "soun"]
    return out


def first_nonsilent(y: np.ndarray, rel_db: float = -60.0) -> int:
    """首个非静音样本下标（阈值 = 峰值以下 rel_db）。诊断量：有损编码 priming 是静音，源音频若从非静音开始，
    这个下标就是 baked-in priming 的上界；源音频本身以静音开头时则无法区分，只报数值不下结论。"""
    peak = float(np.max(np.abs(y))) if len(y) else 0.0
    thr = max(1e-5, peak * 10 ** (rel_db / 20))
    idx = np.flatnonzero(np.max(np.abs(y), axis=1) > thr)
    return int(idx[0]) if len(idx) else len(y)


# ---------------------------------------------------------------- MP3 LAME 标签（纯标准库）

_MP3_SAMPLE_RATES = {(3, 0): 44100, (3, 1): 48000, (3, 2): 32000, (2, 0): 22050, (2, 1): 24000, (2, 2): 16000,
                     (0, 0): 11025, (0, 1): 12000, (0, 2): 8000}


def probe_mp3_lame(path) -> dict | None:
    """读 MP3 的 Xing/Info 帧与 LAME 扩展标签（encoder delay 12 bit + padding 12 bit）。读不到返回 None。

    LAME 标签是非标准约定：Xing/Info 标识后的可选字段（frames / bytes / TOC / quality）之后是 9 字节编码器
    版本串（"LAME3.100" / "Lavc59.37"），版本串起第 21~23 字节是 3 字节的 delay / padding（12 bit + 12 bit；
    中间 12 字节是 revision / 低通 / 编码标志 / ABR 码率，布局按 LAME 与 ffmpeg 实际写出的字节核对过）。
    这里只读声明，不假设常数。
    """
    with open(path, "rb") as f:
        data = f.read(4 * 1024 * 1024)
    base = {"xing": None, "frames": None, "sample_rate": None, "encoder": None, "delay": None, "padding": None,
            "samples_per_frame": None, "note": None}
    pos = 0
    if data[:3] == b"ID3" and len(data) >= 10:
        size = ((data[6] & 0x7F) << 21) | ((data[7] & 0x7F) << 14) | ((data[8] & 0x7F) << 7) | (data[9] & 0x7F)
        pos = 10 + size
    if pos + 4 > len(data) or data[pos] != 0xFF or (data[pos + 1] & 0xE0) != 0xE0:
        return {**base, "note": "未找到 MPEG 帧同步"}
    version_bits = (data[pos + 1] >> 3) & 0x3
    sr_idx = (data[pos + 2] >> 2) & 0x3
    sr = _MP3_SAMPLE_RATES.get((version_bits, sr_idx))
    if sr is None:
        return {**base, "note": "采样率索引非法"}
    mpeg1 = version_bits == 3
    mono = ((data[pos + 3] >> 6) & 0x3) == 3
    side = (17 if mono else 32) if mpeg1 else (9 if mono else 17)
    xing_off = pos + 4 + side
    tag = data[xing_off:xing_off + 4]
    base["sample_rate"] = sr
    base["samples_per_frame"] = 1152 if mpeg1 else 576
    if tag not in (b"Xing", b"Info"):
        return {**base, "note": "无 Xing/Info 头，延迟无处声明"}
    flags = int.from_bytes(data[xing_off + 4:xing_off + 8], "big")
    p = xing_off + 8
    if flags & 0x1:
        base["frames"] = int.from_bytes(data[p:p + 4], "big")
        p += 4
    if flags & 0x2:
        p += 4
    if flags & 0x4:
        p += 100
    if flags & 0x8:
        p += 4
    base["xing"] = tag.decode()
    enc = data[p:p + 9]
    if not re.match(rb"(LAME|Lavc|Lavf|Lavs)", enc):
        return {**base, "note": "Xing 头后无 LAME 扩展标签，延迟未知"}
    b = data[p:p + 24]
    base["encoder"] = enc.rstrip(b"\x00 ").decode("latin-1")
    base["delay"] = (b[21] << 4) | (b[22] >> 4)
    base["padding"] = ((b[22] & 0xF) << 8) | b[23]
    return base


# ---------------------------------------------------------------- 解码主流程

def _finish(y: np.ndarray, sr_in: int, **fields) -> tuple[Audio, DecodeInfo]:
    """原生采样率的解码结果 + DecodeInfo（samples / duration_s 按原生计）。基准重采样另见 to_base。"""
    samples = len(y)
    channels = fields["channels"]
    chain = list(fields.pop("chain"))
    chain.append(f"原生 {sr_in} Hz / {channels} 声道，解码 {samples} 样本 = {samples / sr_in:.3f} s")
    info = DecodeInfo(samples=samples, duration_s=samples / sr_in, base_sr=BASE_SR, chain=tuple(chain), **fields)
    return Audio(np.ascontiguousarray(y), sr_in), info


def _to_base(native: Audio, info: DecodeInfo) -> tuple[Audio, DecodeInfo]:
    """原生采样率 → 时间轴基准 44.1 kHz（原生即 44.1 kHz 时不重采样）。零相位、首样本对齐。"""
    if native.sr == BASE_SR:
        return native, replace(info, chain=info.chain + (f"原生即 {BASE_SR} Hz，基准不重采样",))
    g = math.gcd(native.sr, BASE_SR)
    y = resample_poly(native.y, BASE_SR // g, native.sr // g, axis=0).astype(np.float32)
    step = f"resample_poly({BASE_SR // g}/{native.sr // g}) {native.sr} → {BASE_SR} Hz 立体声基准（零相位，首样本对齐）"
    return Audio(np.ascontiguousarray(y), BASE_SR), replace(info, chain=info.chain + (step,))


def _lame_status(samples: int, tag: dict, who: str) -> tuple[str, str, int, int]:
    """按 LAME 标签核对解码长度：返回 (状态, 说明, 头部裁剪, 尾部裁剪)。"""
    priming, padding, frames = tag.get("delay"), tag.get("padding"), tag.get("frames")
    if not frames or priming is None:
        return PRIMING_UNKNOWN, f"{tag.get('note') or '无 LAME 标签'}：延迟未知", 0, 0
    spf = tag["samples_per_frame"]
    full = frames * spf
    gapless = full - priming - padding
    enc = tag.get("encoder")
    if abs(samples - gapless) <= 1:
        return PRIMING_TAG, f"LAME 标签（{enc}）delay {priming} / padding {padding}；{who} 解码长度 {samples} = 帧数×{spf} − delay − padding，已按标签裁", 0, 0
    if abs(samples - full) <= 1:
        return PRIMING_TAG, f"LAME 标签（{enc}）delay {priming} / padding {padding}；{who} 解码长度 {samples} = 完整帧数×{spf}，未裁，本模块按标签裁", priming, padding
    return PRIMING_UNKNOWN, f"LAME 标签（{enc}）delay {priming} / padding {padding}，但 {who} 解码长度 {samples} 与完整 {full} / gapless {gapless} 都不符", 0, 0


def _decode_mp4(path: str, ffmpeg: str | None, verify_editlist: bool) -> tuple[Audio, DecodeInfo]:
    ff = _find_ffmpeg(ffmpeg)
    box = probe_mp4(path)
    probe = _probe_stream(ff, path)
    tracks = box["audio_tracks"]
    tr = tracks[0] if tracks else {}
    ot = tr.get("object_type")
    codec = (probe or {}).get("codec_name") or ({"AAC": "aac", "MP3": "mp3"}.get(ot)) or (tr.get("format") or "").lower()
    profile = (probe or {}).get("profile") or ({"AAC": "LC" if tr.get("audio_object_type") in (None, 2) else f"AOT {tr.get('audio_object_type')}"}.get(ot))
    sr_in = int((probe or {}).get("sample_rate") or tr.get("sample_rate") or 0)
    channels = int((probe or {}).get("channels") or tr.get("channels") or 0)
    if sr_in <= 0 or channels <= 0:
        raise RuntimeError(f"无法确定 {path} 的采样率 / 声道数（ffprobe 与 MP4 盒子都没给出）")
    declared = (probe or {}).get("duration")
    if declared is None and box["movie_timescale"]:
        declared = box["movie_duration"] / box["movie_timescale"]
    encoder = (probe or {}).get("encoder")

    y = _decode_pcm(ff, path, channels)
    samples = len(y)
    frag = (f"fragmented MP4（moof/mvex，首 fragment baseMediaDecodeTime {box['first_tfdt']}）"
            if box["fragmented"] else "普通 MP4")
    chain = [
        f"容器 mp4（{box['brand']!r}，{frag}），编码 {codec}" + (f" {profile}" if profile else "")
        + (f"，编码器标签 {encoder}" if encoder else ""),
        f"{_decoder_name(ff)} 解码（-map 0:a:0，原生采样率，{channels} 声道原样）",
    ]

    # priming：edit list → iTunSMPB → 未知；按声明裁，不写死
    priming = padding = None
    elst = tr.get("elst") or []
    tag = box["itunsmpb"]
    status, note = PRIMING_UNKNOWN, ""
    head_trim = tail_trim = 0
    elst_desc = (f"edit list {len(elst)} 条，media_time {elst[0][1]}（时基 {tr.get('timescale')}）" if elst
                 else "无 edit list")
    if elst and elst[0][1] > 0 and tr.get("timescale"):
        priming = round(elst[0][1] / tr["timescale"] * sr_in)
        status, note = PRIMING_EDIT_LIST, f"{elst_desc} ≈ {priming} 样本；ffmpeg 默认遵循 edit list"
        if verify_editlist:
            y2 = _decode_pcm(ff, path, channels, ignore_editlist=True)
            diff = len(y2) - samples
            note += f"；实测 -ignore_editlist 1 多解出 {diff} 样本（头部 priming {priming}，其余 {diff - priming} 为尾部 padding）"
            if diff < priming // 2:
                head_trim = priming
                note += "；解码器未裁，本模块按 edit list 裁头部"
    elif tag is not None:
        priming, padding = tag["priming"], tag["padding"]
        status, note = PRIMING_TAG, f"iTunSMPB 声明 priming {priming} / padding {padding} 样本；ffmpeg 不读该标签，本模块裁头部"
        head_trim = priming
    elif codec in _LOSSY_CODECS:
        status = PRIMING_UNKNOWN
        note = (f"{elst_desc}，未声明 priming；无 iTunSMPB"
                + ("；有 sgpd roll 组（预滚信息，不是裁剪声明）" if box["roll_groups"] else "")
                + "：编码器延迟 baked in，解码输出未裁。分析时间轴 = 本文件的解码时间轴，用同一文件播放则对齐；"
                  "换其它版本音频可能整体偏 20~50 ms")
        if verify_editlist:
            y2 = _decode_pcm(ff, path, channels, ignore_editlist=True)
            note += f"；实测 -ignore_editlist 1 解码样本差 {len(y2) - samples}（确认 edit list 未参与裁剪）"
    else:
        status, note = PRIMING_NONE, f"{elst_desc}；无损编码，无 priming"
    if head_trim or tail_trim:
        y = y[head_trim: len(y) - tail_trim if tail_trim else None]
        chain.append(f"本模块裁剪：头部 {head_trim} 样本" + (f"、尾部 {tail_trim} 样本" if tail_trim else ""))
    chain.append(f"priming：{PRIMING_LABELS[status]}（{note}）")
    ns = first_nonsilent(y)
    chain.append(f"首个非静音样本（峰值 −60 dB）：{ns} 样本 = {ns / sr_in * 1000:.1f} ms（源音频从非静音开始时即 priming 上界，"
                 f"否则只是曲头静音）")

    return _finish(
        y, sr_in, path=path, container="mp4", container_detail=f"ftyp {box['brand']!r}",
        codec=codec, profile=profile, sample_rate=sr_in, channels=channels, decoder=_decoder_name(ff), encoder_tag=encoder,
        declared_duration_s=declared, priming=status, priming_samples=priming, padding_samples=padding, priming_note=note,
        chain=chain,
    )


def _decode_soundfile(path: str, container: str, detail: str, info: sf.Info) -> tuple[Audio, DecodeInfo]:
    y, sr_in = sf.read(path, dtype="float32", always_2d=True)
    decoder = f"libsndfile {sf.__libsndfile_version__}（soundfile {sf.__version__}）"
    codec = info.subtype.lower()
    container = info.format.lower()
    chain = [f"容器 {container}（{detail}），编码 {codec}", f"{decoder} 解码（soundfile 直读）"]
    priming = padding = None
    head_trim = tail_trim = 0
    if container == "mp3":
        tag = probe_mp3_lame(path) or {}
        priming, padding = tag.get("delay"), tag.get("padding")
        status, note, head_trim, tail_trim = _lame_status(len(y), tag, "libsndfile")
    elif container == "ogg" and "opus" in codec:
        status, note = PRIMING_UNKNOWN, "Opus pre-skip 由 libsndfile 处理，本模块未实测"
    else:
        status, note = PRIMING_NONE, "无损格式，无 priming"
    if head_trim or tail_trim:
        y = y[head_trim: len(y) - tail_trim if tail_trim else None]
        chain.append(f"本模块裁剪：头部 {head_trim} 样本" + (f"、尾部 {tail_trim} 样本" if tail_trim else ""))
    chain.append(f"priming：{PRIMING_LABELS[status]}（{note}）")
    return _finish(
        y, sr_in, path=path, container=container, container_detail=detail, codec=codec, profile=None,
        sample_rate=sr_in, channels=info.channels, decoder=decoder, encoder_tag=None,
        declared_duration_s=info.frames / info.samplerate, priming=status, priming_samples=priming,
        padding_samples=padding, priming_note=note, chain=chain,
    )


def _decode_ffmpeg_other(path: str, container: str, detail: str, ffmpeg: str | None) -> tuple[Audio, DecodeInfo]:
    """非 MP4 且 soundfile 读不了的格式（ADTS aac、wma 等）：ffmpeg 兜底。"""
    ff = _find_ffmpeg(ffmpeg)
    probe = _probe_stream(ff, path)
    if not probe or not probe.get("sample_rate") or not probe.get("channels"):
        raise RuntimeError(f"ffmpeg 在 {path} 里找不到音频流")
    channels = _LAYOUT_CHANNELS.get(probe.get("channel_layout") or "", 0) or probe["channels"]
    codec = probe["codec_name"]
    y = _decode_pcm(ff, path, channels)
    chain = [f"容器 {container}（{detail}），编码 {codec}" + (f" {probe['profile']}" if probe.get("profile") else ""),
             f"{_decoder_name(ff)} 解码（-map 0:a:0，原生采样率，{channels} 声道原样）"]
    priming = padding = None
    if codec == "mp3":
        tag = probe_mp3_lame(path) or {}
        priming, padding = tag.get("delay"), tag.get("padding")
        status, note, head_trim, tail_trim = _lame_status(len(y), tag, "ffmpeg")
        if head_trim:
            y = y[head_trim: len(y) - tail_trim if tail_trim else None]
            chain.append(f"本模块裁剪：头部 {head_trim} 样本" + (f"、尾部 {tail_trim} 样本" if tail_trim else ""))
    elif container == "aac" or codec == "aac":
        status, note = PRIMING_NOT_TRIMMED, "裸 AAC（ADTS）无处存延迟，priming 必然 baked in"
    elif codec in _LOSSY_CODECS:
        status, note = PRIMING_UNKNOWN, "有损编码，延迟声明未解析"
    else:
        status, note = PRIMING_NONE, "无损格式，无 priming"
    chain.append(f"priming：{PRIMING_LABELS[status]}（{note}）")
    return _finish(
        y, probe["sample_rate"], path=path, container=container, container_detail=probe.get("format_name") or "",
        codec=codec, profile=probe.get("profile"), sample_rate=probe["sample_rate"], channels=channels,
        decoder=_decoder_name(ff), encoder_tag=probe.get("encoder"), declared_duration_s=probe.get("duration"),
        priming=status, priming_samples=priming, padding_samples=padding, priming_note=note, chain=chain,
    )


def decode_native(path, ffmpeg: str | None = None, verify_editlist: bool = False) -> tuple[Audio, DecodeInfo]:
    """按原生采样率解码（裁剪之后），并返回解码链记录。t=0 = 解码输出的第一个采样。

    verify_editlist=True 时对 MP4 多解一次（-ignore_editlist 1）核对 edit list 是否真被裁掉；
    预检查用，日常解码不开。
    """
    path = str(path)
    with open(path, "rb") as f:
        head = f.read(64)
    container, detail = _sniff_container(head, Path(path).suffix)
    if container == "mp4":
        return _decode_mp4(path, ffmpeg, verify_editlist)
    try:
        info = sf.info(path)
    except (sf.LibsndfileError, RuntimeError):
        info = None
    if info is not None:
        return _decode_soundfile(path, info.format.lower(), detail, info)
    return _decode_ffmpeg_other(path, container, detail, ffmpeg)


def decode_base(path, ffmpeg: str | None = None, verify_editlist: bool = False) -> tuple[Audio, DecodeInfo]:
    """解码到时间轴基准：44.1 kHz（原生声道数）。"""
    native, info = decode_native(path, ffmpeg=ffmpeg, verify_editlist=verify_editlist)
    return _to_base(native, info)


def decode_with_ffmpeg(path, sr: int = DEFAULT_SR, ffmpeg: str | None = None) -> Audio:
    """用 ffmpeg 解码并混单声道、重采样到 sr（旧接口，保留给现有调用方）。"""
    base, _ = decode_base(path, ffmpeg=ffmpeg)
    return analysis_branch(base, sr)


def analysis_branch(base: Audio, sr: int = DEFAULT_SR) -> Audio:
    """基准（44.1 kHz）→ 分析分支：算术平均单声道 → resample_poly 到 sr。时间映射恒等（首样本对齐）。"""
    y = to_mono(base.y)
    return Audio(np.ascontiguousarray(resample(y, base.sr, int(sr))), sr=int(sr))


def load_audio_info(path, sr: int = DEFAULT_SR, mono: bool = True, ffmpeg: str | None = None,
                    verify_editlist: bool = False) -> tuple[Audio, DecodeInfo]:
    """读取音频 + 返回解码链记录。默认给分析分支（单声道 22050 Hz）；mono=False 保留全部声道。

    分析分支从原生采样率一级重采样到 sr（原生即 sr 时不重采样），不绕经 44.1 kHz 基准再回来——
    两级滤波会叠加通带误差。resample_poly 零相位、首样本对齐，分支时间与基准时间的映射恒等。
    """
    native, info = decode_native(path, ffmpeg=ffmpeg, verify_editlist=verify_editlist)
    y = to_mono(native.y) if mono else native.y
    sr = int(sr)
    if native.sr == sr:
        branch = f"分析分支：{'算术平均单声道，' if mono else ''}原生即 {sr} Hz 不重采样（时间映射恒等）"
    else:
        g = math.gcd(native.sr, sr)
        y = resample_poly(y, sr // g, native.sr // g, axis=0).astype(np.float32)
        branch = (f"分析分支：{'算术平均单声道 → ' if mono else ''}resample_poly({sr // g}/{native.sr // g}) "
                  f"{native.sr} → {sr} Hz（零相位，首样本对齐，与 {BASE_SR} Hz 基准时间映射恒等）")
    return Audio(np.ascontiguousarray(y), sr=sr), replace(info, chain=info.chain + (branch,))


def load_audio(path, sr: int = DEFAULT_SR, mono: bool = True, ffmpeg: str | None = None) -> Audio:
    """读取音频文件，按需混单声道并重采样到 sr（不需要解码链记录时用这个）。

    path : wav / flac / ogg / mp3 由 soundfile 读取；其它格式（m4a / aac 等）自动回退到 ffmpeg。
    ffmpeg : ffmpeg 可执行文件路径；None 时依次查环境变量 CHARTFORGE_FFMPEG、PATH。
    """
    return load_audio_info(path, sr=sr, mono=mono, ffmpeg=ffmpeg)[0]


def write_wav(path, y: np.ndarray, sr: int, subtype: str = "PCM_16") -> None:
    """把数组写成 wav（测试 / 导出预览用）。y 形状 (n,) 或 (n, channels)。"""
    sf.write(str(path), np.asarray(y), int(sr), subtype=subtype)
