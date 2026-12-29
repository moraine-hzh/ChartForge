"""预览器实跑服务：本地 HTTP 提供预览器页面 + 导出的 Bestdori 谱 + 音频副本，供人工听第一拍 / 对齐核对。

用法（仓库根目录）：
    python scripts/serve_preview.py                 # 默认端口 8765，然后打开打印出来的 URL
    python scripts/serve_preview.py --port 8800 --difficulty HARD

做什么
------
1. 把预览器页面复制到 out/preview_serve/preview.html（gitignore 目录），复制每首歌的 <stem>/<difficulty>.bestdori.json
   为 chart<N>.bestdori.json、音频为 song<N>.m4a（音频只在本机 out/ 下，不进仓库）；
2. 给页面副本末尾注入一段自动载入脚本：?chart=chart4.bestdori.json&audio=song4.m4a&at=570.7
   打开即按预览器自己的 validateChart / applyChart / loadAudioFile 路径载入，并把音频定位到 at（毫秒）；
   不带参数时页面行为与原版完全一致；
3. 起 http.server（只绑 127.0.0.1），逐首打印可直接点开的 URL（定位到该谱第一颗音前 1.5 s）。

预览器读 Bestdori 的换算：beat 0 锚定 0 ms，音符绝对时间 = beat·60000/bpm（见页面 convertBestdori）。
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SERVE = ROOT / "out" / "preview_serve"
# 关卡 1/2 期间阶段 3 预览器原型还没并入 web/，优先用它；仓库里的 web/preview.html 是阶段 2 旧副本
# （其 drawNoteBar 引用未定义变量 h，视野里一出现长按渲染循环就崩），关卡 2 并入后顺序自然对调
PAGE_CANDIDATES = [
    ROOT / "data" / "incoming" / "stage3" / "prototypes" / "preview-prototype.html",
    ROOT / "web" / "preview.html",
]

AUTOLOAD = """
<script>
// serve_preview.py 注入：?chart=...&audio=...&at=ms 自动载入（走页面自己的载入函数）
(function () {
  var q = new URLSearchParams(location.search);
  if (!q.get("chart") && !q.get("audio")) return;
  window.addEventListener("load", function () {
    (async function () {
      try {
        // 页面自身会在启动时异步合成内置演示 click，结束后会覆盖音频；先等它结束
        var st = document.getElementById("status");
        for (var i = 0; i < 60 && /正在合成|合成中/.test(st.textContent); i++) {
          await new Promise(function (r) { setTimeout(r, 100); });
        }
        if (q.get("chart")) {
          var res = validateChart(await (await fetch(q.get("chart"))).json());
          applyChart(res.chart, q.get("chart"), false);
        }
        if (q.get("audio")) {
          var blob = await (await fetch(q.get("audio"))).blob();
          loadAudioFile(new File([blob], q.get("audio"), { type: "audio/mp4" }));
          await new Promise(function (r) { setTimeout(r, 800); });
          var at = parseFloat(q.get("at"));
          if (isFinite(at)) seekTo(at);
        }
      } catch (e) { setStatus("自动载入失败：" + e, true); }
    })();
  });
})();
</script>
"""


def prepare(difficulty: str, songs_path: Path) -> list[dict]:
    page = next((p for p in PAGE_CANDIDATES if p.exists()), None)
    if page is None:
        raise SystemExit("找不到预览器页面（web/preview.html 或 data/incoming/stage3/prototypes/preview-prototype.html）")
    songs = json.loads(songs_path.read_text(encoding="utf-8"))["songs"]
    if SERVE.exists():
        shutil.rmtree(SERVE)
    SERVE.mkdir(parents=True)
    html = page.read_text(encoding="utf-8")
    html = html.replace("</body>", AUTOLOAD + "</body>") if "</body>" in html else html + AUTOLOAD
    (SERVE / "preview.html").write_text(html, encoding="utf-8")
    entries = []
    for i, s in enumerate(songs, 1):
        bd = ROOT / "out" / Path(s["path"]).stem / f"{difficulty}.bestdori.json"
        if not bd.exists():
            continue
        shutil.copy(bd, SERVE / f"chart{i}.bestdori.json")
        shutil.copy(s["path"], SERVE / f"song{i}.m4a")
        data = json.loads(bd.read_text(encoding="utf-8"))
        singles = [e for e in data if e.get("type") in ("Single", "Directional")]
        longs = [e["connections"][0] for e in data if e.get("type") in ("Long", "Slide")]
        bpm = next(e["bpm"] for e in data if e.get("type") == "BPM")
        first_beat = min([e["beat"] for e in singles] + [c["beat"] for c in longs])
        entries.append({"n": i, "title": s["title"], "difficulty": difficulty, "bpm": bpm,
                        "first_ms": first_beat * 60000.0 / bpm})
    (SERVE / "songs.json").write_text(json.dumps(entries, ensure_ascii=False, indent=1), encoding="utf-8")
    return entries


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--difficulty", default="NORMAL")
    p.add_argument("--songs", default=str(ROOT / "calibration" / "songs.local.json"))
    p.add_argument("--no-serve", action="store_true", help="只准备目录不起服务")
    args = p.parse_args()
    entries = prepare(args.difficulty, Path(args.songs))
    base = f"http://127.0.0.1:{args.port}/preview.html"
    print(f"预览器页面：{base}（不带参数 = 原版行为；文件按钮仍可手动载入）")
    for e in entries:
        at = max(0.0, e["first_ms"] - 1500.0)
        print(f"  {e['n']}  {e['title']:<30} {e['difficulty']:<7} BPM {e['bpm']:<9.2f} 第一颗音 {e['first_ms']:8.1f} ms  "
              f"→ {base}?chart=chart{e['n']}.bestdori.json&audio=song{e['n']}.m4a&at={at:.0f}")
    print("按播放即可跟音频滚；「校准 offset」滑块可在谱面之上整体平移音符（正数 = 音符更晚）。")
    if args.no_serve:
        return 0
    import http.server
    sys.stdout.flush()
    handler = lambda *a, **k: http.server.SimpleHTTPRequestHandler(*a, directory=str(SERVE), **k)  # noqa: E731
    print(f"服务中：http://127.0.0.1:{args.port}/  （Ctrl+C 结束）")
    http.server.ThreadingHTTPServer(("127.0.0.1", args.port), handler).serve_forever()
    return 0


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    raise SystemExit(main())
