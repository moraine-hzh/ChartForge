"""ChartForge —— 从音频自动生成 BanG Dream! 风格 7 轨节奏游戏谱面（JSON）。

定位
----
模仿官方谱的写谱逻辑（音符跟随人声 / 鼓点 / 吉他 riff，按难度分层控制 note 类型与密度），
不发明新风格。

流水线
------
    audio → stft → onset（谱通量） → tempo（自相关 BPM） → pitch → chart → export(JSON)
           └────────────── 阶段 1 ──────────────┘          阶段 2    阶段 3

    audio.py   读取、单声道化、重采样
    stft.py    纯 numpy 短时傅里叶变换
    onset.py   谱通量 onset 检测（峰值拾取 + 两级时间精定位）
    tempo.py   自相关 BPM 估计（谐波求和 + 对数正态先验）
    pitch.py   音高估计（阶段 2，允许使用现成库）
    chart.py   谱面生成：节拍量化、难度分层、7 轨分配（阶段 3）
    export.py  谱面 JSON 导出（阶段 3）
"""

__version__ = "0.1.0"
