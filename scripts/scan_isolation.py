"""隔离检查：确认估计模块没有引用、也没有能力读到官方 BPM。

扫描 src/chartforge/ 下的全部模块，报告三类命中：
1. 字面词：official / bpm_official / songs.local / CALIBRATION / 对照表；
2. 官方 BPM 数值本身（从 calibration/songs.local.json 读出来再当字面量搜，含 .0 小数形式）；
3. 任何文件读取或环境变量访问（open / read_text / json.load / os.environ / pathlib.read_*）——
   估计模块不该在运行时读对照表。

命中不一定是违规（例如 88 作为某个 MIDI 值或常量出现），脚本只负责把行号列出来，由报告解释。

用法（仓库根目录）：
    python scripts/scan_isolation.py
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src" / "chartforge"
SONGS = ROOT / "calibration" / "songs.local.json"

WORDS = ("official", "bpm_official", "songs.local", "CALIBRATION", "对照表")
IO_PATTERNS = (
    re.compile(r"\bopen\("),
    re.compile(r"\.read_text\(|\.read_bytes\(|\.read\("),
    re.compile(r"\bjson\.load"),
    re.compile(r"os\.environ|getenv"),
)


def main() -> int:
    bpms: list[float] = []
    if SONGS.exists():
        for s in json.loads(SONGS.read_text(encoding="utf-8"))["songs"]:
            bpms.append(float(s["bpm"]))
    else:
        print(f"（未找到 {SONGS.name}，跳过数值扫描）")
    num_patterns = []
    for b in bpms:
        forms = {str(int(b)) if b == int(b) else str(b), f"{b:.1f}", f"{b:.2f}"}
        for f in sorted(forms):
            num_patterns.append((f, re.compile(r"(?<![\d.])" + re.escape(f) + r"(?![\d.])")))

    files = sorted(SRC.glob("*.py"))
    print(f"扫描 {len(files)} 个模块：{', '.join(f.name for f in files)}")
    print(f"官方 BPM 字面量（来自 {SONGS.name}）：{[p[0] for p in num_patterns]}\n")
    total = 0
    for f in files:
        lines = f.read_text(encoding="utf-8").splitlines()
        hits: list[tuple[int, str, str]] = []
        for i, line in enumerate(lines, 1):
            for w in WORDS:
                if w in line:
                    hits.append((i, "字面词", line.strip()))
                    break
            for text, pat in num_patterns:
                if pat.search(line):
                    hits.append((i, f"数值 {text}", line.strip()))
            for pat in IO_PATTERNS:
                if pat.search(line):
                    hits.append((i, "IO", line.strip()))
        print(f"[{f.name}] {len(hits)} 处")
        for i, kind, line in hits:
            print(f"    L{i:<4}{kind:<10}{line[:110]}")
        total += len(hits)
    print(f"\n合计 {total} 处命中（需逐条解释，见报告）")
    return 0


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    raise SystemExit(main())
