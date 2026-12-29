"""ChartForge HPSS 谐波/打击分离——可选前处理，默认关（只依赖 numpy/scipy）。

状态（关卡 2 子任务 D）：本模块不接入 chart/onset/pitch 管线，
默认关闭；调用方须显式传 enabled=True（apply_hpss）或直接调
hpss()/split_for_analysis() 才启用。是否默认开靠真实歌曲 A/B
收益决定（见文末速度/限制说明），不在本任务范围内改管线。

背景：源分离调研（《制谱知识-源分离》）结论是先拿 HPSS 这档免费的：
纯 DSP 中值滤波、零模型零下载。打击份（percussive）喂 onset 检测，
谐波份（harmonic）喂 YIN 音高；Demucs 等神经分离只作可选增强，
不在本原型范围。

原理（Fitzgerald 2010 中值滤波 HPSS）：
谐波声（持续音、人声、弦乐、和弦垫）在谱图上是水平条纹——
同一频率 bin 随时间变化慢；打击声（鼓、镲、拨弦音头）是垂直
条纹——同一时刻横跨很多频率、持续时间短。于是对幅度谱做两个
方向的中值滤波：
  H = 沿时间轴中值（每 bin 取邻近帧中位数）-> 保留水平条纹
  P = 沿频率轴中值（每帧取邻近 bin 中位数）-> 保留垂直条纹
再用软掩码按 H、P 的相对大小把复数谱分给两份：
  M_h = (margin·H)^power / ((margin·H)^power + P^power)
  M_p = 1 - M_h
M_h + M_p = 1 恒成立，所以 harmonic + percussive 逐样本还原
原信号（ISTFT 数值误差内），分离不会凭空造能量或吞能量；
margin > 1 偏向谐波份、< 1 偏向打击份，默认 1.0 中立。

接口：
    hpss(audio, sr) -> HPSSResult
        harmonic    与输入同形状（单声道一维 / 立体声 (样本, 声道)）
        percussive  同上
        harmonic_energy_ratio / percussive_energy_ratio
                    两份能量占总能量比例（诊断用：打击份占比异常高
                    说明素材本身瞬态多或谐波核太长把短音吃进打击份）
        harmonic_mask / percussive_mask
                    仅 return_masks=True 时给出 (频率 bin, 帧)，
                    立体声时为 (声道, bin, 帧)；默认 None 省内存
    hpss_masks(magnitude) -> (M_h, M_p)
        只算掩码，供已有 STFT 的管线复用，避免重复变换
    split_for_analysis(audio, sr) -> (percussive, harmonic)
        语义别名：第一个喂 onset_prototype.detect_onsets，
        第二个喂 yin_prototype.yin_pitch

参数（默认按 sr=22050 调）：
    n_fft=2048（约 93ms 窗）、hop=512（约 23ms）。
    kernel_harmonic=None 时按时间跨度自动取：约 0.35 秒的奇数帧数
    （hop=512 时 15 帧）。比 librosa 默认 31 帧（约 0.72 秒）短，
    因为邦多利旋律 8 分音符在 180 BPM 只有 0.167 秒，核太长会把
    短旋律音整段判进打击份、谐波份只剩垫音；代价是持续音的
    谐波提取不如长核干净。hop 改小（如 onset 的 128）时自动核
    按比例放大，保持时间跨度不变。
    kernel_percussive=None 时按频率跨度自动取：约 350 Hz 的奇数
    bin 数（n_fft=2048 时 33 bin）。

已知限制（合成测试覆盖不到的，真实歌曲 A/B 时盯）：
- HPSS 分的是"持续 vs 瞬态"，不是乐器：拨弦/钢琴的音头进打击份、
  延音进谐波份；人声齿音（s/sh）是宽带噪声，进打击份——打击份
  onset 会多报齿音事件，融合打分时要压，见源分离文档的融合原则。
- 合唱/和声仍在谐波份里，YIN 锁和声的问题 HPSS 救不了。
- 混响尾巴是持续能量，会留在谐波份；强混响现场版谐波份偏脏。
- 短于谐波核一半的持续音会被当瞬态（见上），极快旋律段
  谐波份音高覆盖率会掉，置信度门控照常要做。
- 中值滤波是全曲离线操作，内存约 频率bin×帧数×8 字节×几份拷贝：
  4 分钟 22050 Hz 约 1025×10300，单份 float64 约 84MB，
  长歌建议 float32 输入或分段；本原型内部用 float64 保精度。
  速度实测（本机）：60 秒音频约 5.9 秒，4 分钟完整版约 24 秒
  量级，会吃掉阶段 3 全链路 60 秒预算的四成——默认开不开要
  靠 A/B 收益决定，计时报告里单列，别挤占生成层时间。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage

from .stft import hann, stft as _repo_stft


@dataclass
class HPSSResult:
    harmonic: np.ndarray
    percussive: np.ndarray
    harmonic_energy_ratio: float
    percussive_energy_ratio: float
    harmonic_mask: np.ndarray | None = None
    percussive_mask: np.ndarray | None = None


def _odd_at_least_3(value: float) -> int:
    k = int(round(value))
    if k % 2 == 0:
        k += 1
    return max(3, k)


def _validate_kernel(kernel, name):
    if kernel is None:
        return None
    if int(kernel) != kernel or kernel < 3:
        raise ValueError(f"{name} 须为 >=3 的奇数，收到 {kernel}")
    if int(kernel) % 2 == 0:
        raise ValueError(f"{name} 须为奇数，收到 {kernel}")
    return int(kernel)


def hpss_masks(magnitude, kernel_harmonic=15, kernel_percussive=33,
               power=2.0, margin=1.0):
    """幅度谱 (bin, 帧) -> (谐波掩码, 打击掩码)，两者逐点和为 1。"""
    mag = np.asarray(magnitude, dtype=np.float64)
    if mag.ndim != 2:
        raise ValueError(f"magnitude 须为二维 (bin, 帧)，收到 shape={mag.shape}")
    kernel_harmonic = _validate_kernel(kernel_harmonic, "kernel_harmonic")
    kernel_percussive = _validate_kernel(kernel_percussive, "kernel_percussive")
    if kernel_harmonic is None or kernel_percussive is None:
        raise ValueError("hpss_masks 的核大小须显式给出（自动核在 hpss() 里算）")
    if not np.isfinite(power) or power <= 0:
        raise ValueError(f"power 须为正数，收到 {power}")
    if not np.isfinite(margin) or margin <= 0:
        raise ValueError(f"margin 须为正数，收到 {margin}")
    mag = np.nan_to_num(mag, nan=0.0, posinf=0.0, neginf=0.0)
    mag = np.maximum(mag, 0.0)
    if mag.size == 0:
        return np.full_like(mag, 0.5), np.full_like(mag, 0.5)

    # 谐波估计：沿时间轴中值，持续条纹活下来、瞬态被中位数抹掉
    harm_est = ndimage.median_filter(
        mag, size=(1, kernel_harmonic), mode="reflect")
    # 打击估计：沿频率轴中值，宽带垂直条纹活下来、窄带持续音被抹掉
    perc_est = ndimage.median_filter(
        mag, size=(kernel_percussive, 1), mode="reflect")

    h_pow = (margin * harm_est) ** power
    p_pow = perc_est ** power
    denom = h_pow + p_pow
    # 两边都为 0（静音 bin）：各半，反正乘回去还是 0
    mask_h = np.where(denom > 0, h_pow / np.maximum(denom, 1e-300), 0.5)
    return mask_h, 1.0 - mask_h


def _stft(audio, n_fft, hop):
    """居中 STFT（仓库 stft.stft：周期 Hann、两侧镜像填充），返回 (bin, 帧)。

    第 f 帧中心在原信号 f*hop 样本处，ISTFT 后不引入时间平移
    （onset 时间戳不能被前处理挪动）。原型用 np.hanning 对称窗
    自行分帧，仓库版统一到 stft.py 的周期 Hann 与中心化约定，
    _istft 必须用同一窗（hann）做包络归一化。
    """
    return _repo_stft(audio, n_fft, hop).T


def _istft(spec, n_fft, hop, length):
    """_stft 的逆：重叠相加 + 窗包络归一化，裁回原长度。

    用 bincount 做重叠相加（逐帧 Python 循环在长歌上是瓶颈）。
    前提 hop <= n_fft//2（hpss() 已校验）：否则窗包络有空洞、
    裁剪区间超出重叠相加总长，输出会短于输入。
    """
    window = hann(n_fft)  # 与 _stft 同窗（周期 Hann），包络归一化才对得上
    frames = np.fft.irfft(spec.T, n=n_fft, axis=1) * window
    n_frames = frames.shape[0]
    total = (n_frames - 1) * hop + n_fft
    idx = (np.arange(n_frames)[:, None] * hop
           + np.arange(n_fft)[None, :]).ravel()
    out = np.bincount(idx, weights=frames.ravel(), minlength=total)
    envelope = np.bincount(
        idx, weights=np.tile(window ** 2, n_frames), minlength=total)
    # 包络近 0 处（首尾窗边缘）不除，留 0；居中填充保证原信号
    # 区间内包络处处足够大
    ok = envelope > 1e-10
    out[ok] /= envelope[ok]
    pad = n_fft // 2
    return out[pad:pad + length]


def _hpss_mono(audio, n_fft, hop, kernel_harmonic, kernel_percussive,
               power, margin, return_masks):
    spec = _stft(audio, n_fft, hop)
    mask_h, mask_p = hpss_masks(
        np.abs(spec), kernel_harmonic, kernel_percussive, power, margin)
    harmonic = _istft(spec * mask_h, n_fft, hop, len(audio))
    percussive = _istft(spec * mask_p, n_fft, hop, len(audio))
    if return_masks:
        return harmonic, percussive, mask_h, mask_p
    return harmonic, percussive, None, None


def hpss(audio, sr, n_fft=2048, hop=512, kernel_harmonic=None,
         kernel_percussive=None, power=2.0, margin=1.0,
         return_masks=False):
    """谐波/打击分离。audio 单声道一维或立体声 (样本, 声道)。

    返回 HPSSResult，两份与输入同形状同长度，
    harmonic + percussive 还原原信号（数值误差内）。
    空输入返回同形状空数组；NaN/Inf 样本按 0 处理。
    """
    if sr <= 0:
        raise ValueError(f"sr 须为正，收到 {sr}")
    if n_fft < 64 or hop < 1 or hop > n_fft // 2:
        raise ValueError(
            f"须 n_fft>=64 且 1<=hop<=n_fft//2（hop 更大窗包络有空洞、"
            f"输出短于输入），收到 n_fft={n_fft}, hop={hop}")
    if not np.isfinite(power) or power <= 0:
        raise ValueError(f"power 须为正数，收到 {power}")
    if not np.isfinite(margin) or margin <= 0:
        raise ValueError(f"margin 须为正数，收到 {margin}")
    kernel_harmonic = _validate_kernel(kernel_harmonic, "kernel_harmonic")
    kernel_percussive = _validate_kernel(kernel_percussive, "kernel_percussive")
    if kernel_harmonic is None:
        # 约 0.35 秒跨度：够压掉鼓点瞬态，又不至于吃掉 8 分旋律音
        kernel_harmonic = _odd_at_least_3(0.35 * sr / hop)
    if kernel_percussive is None:
        # 约 350 Hz 跨度：宽带瞬态在频率轴上近似常数，窄带音被抹掉
        kernel_percussive = _odd_at_least_3(350.0 / (sr / n_fft))

    audio = np.asarray(audio, dtype=np.float64)
    if audio.ndim not in (1, 2) or (audio.ndim == 2 and audio.shape[1] == 0):
        raise ValueError(f"audio 须为一维或 (样本, 声道>=1)，收到 shape={audio.shape}")
    audio = np.nan_to_num(audio, nan=0.0, posinf=0.0, neginf=0.0)
    if len(audio) == 0:
        empty = np.zeros_like(audio)
        return HPSSResult(empty, empty.copy(), 0.0, 0.0)

    if audio.ndim == 1:
        harmonic, percussive, mask_h, mask_p = _hpss_mono(
            audio, n_fft, hop, kernel_harmonic, kernel_percussive,
            power, margin, return_masks)
    else:
        parts = [
            _hpss_mono(audio[:, ch], n_fft, hop, kernel_harmonic,
                       kernel_percussive, power, margin, return_masks)
            for ch in range(audio.shape[1])
        ]
        harmonic = np.stack([p[0] for p in parts], axis=1)
        percussive = np.stack([p[1] for p in parts], axis=1)
        if return_masks:
            mask_h = np.stack([p[2] for p in parts])
            mask_p = np.stack([p[3] for p in parts])
        else:
            mask_h = mask_p = None

    total_energy = float(np.sum(audio ** 2))
    if total_energy > 0:
        h_ratio = float(np.sum(harmonic ** 2)) / total_energy
        p_ratio = float(np.sum(percussive ** 2)) / total_energy
    else:
        h_ratio = p_ratio = 0.0
    return HPSSResult(harmonic, percussive, h_ratio, p_ratio,
                      mask_h, mask_p)


def split_for_analysis(audio, sr, **kwargs):
    """返回 (打击份, 谐波份)：前者喂 onset，后者喂 YIN。"""
    result = hpss(audio, sr, **kwargs)
    return result.percussive, result.harmonic


def apply_hpss(audio, sr, enabled: bool = False, **kwargs):
    """可选前处理的显式开关：默认关，关时原样返回两份拷贝。

    返回 (percussive, harmonic)：打击份喂 onset、谐波份喂音高。
    enabled=False（默认）时两份都是输入的拷贝（不共享内存，
    下游改一份不污染另一份），管线行为与未接入 HPSS 完全一致；
    enabled=True 才真正做分离，kwargs 透传 hpss()。
    """
    if not enabled:
        audio = np.asarray(audio, dtype=np.float64)
        return audio.copy(), audio.copy()
    return split_for_analysis(audio, sr, **kwargs)
