# ChartForge · 邦多利谱面生成器

导入一首歌的音频，自动生成 BanG Dream! 风格的 7 轨谱面，可实时预览、试打，并导出 Bestdori 社区谱 JSON。

在线使用：https://chartforge.moraine8268.workers.dev/

> 玩家自制工具，与游戏官方及 Bestdori 无隶属关系。网页版音频仅在浏览器本地处理，不上传，无需账号和 API 密钥。

## 功能

- 五档难度：EASY / NORMAL / HARD / EXPERT / SPECIAL，红谱与粉谱再分低（≤26）、中（27–28）、高（29–30）三档。等级区间是编排目标，不是生成后的实测等级。
- 本地分析生成；也可复制节奏摘要给自己的 AI 编排，或使用本地 MCP 插件（见 [MCP.md](MCP.md)）。
- 实时预览与试打：触屏、键盘（S D F G H J K），流速 0.3×–4×，轨道上隐与底色可调。
- 导出 Bestdori JSON，也可导入已有谱面预览。导入 Bestdori 时请搭配与生成时同一份完整音频。

## 已知限制（先读）

- 按固定 BPM 与 4/4 拍分析；变速、swing、非 4/4 拍歌曲效果不可靠。
- 慢歌可能出现倍频（半速/倍速）误判，生成后会提示，需手动指定 BPM 重新生成。
- 网页版与 Python 版是两套编排实现，同一首歌出谱可能不同；在线站以网页版为准。
- 完整清单见 [docs/LIMITATIONS.md](docs/LIMITATIONS.md)。

## 目录

- `website/` 网页版静态文件，无构建步骤，部署到任意静态托管即可（根目录含 index.html）
- `src/chartforge/` Python 核心：音频分析、节拍估计、谱面生成与导出，只依赖 numpy / scipy / soundfile
- `studio/` Python 服务与 MCP 插件编排层
- `scripts/` 训练、校准与发布脚本
- `tests/` Python 测试与前端测试
- `docs/` 架构、算法、限制与配置知识文档

## 文档

- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)：三条运行路径与模块划分
- [docs/ALGORITHM.md](docs/ALGORITHM.md)：算法管线与难度体系
- [docs/LIMITATIONS.md](docs/LIMITATIONS.md)：已知限制
- [docs/STUDY-OUTLINE.md](docs/STUDY-OUTLINE.md)：配置知识学习结论
- [CONTRIBUTING.md](CONTRIBUTING.md) · [SECURITY.md](SECURITY.md) · [CHANGELOG.md](CHANGELOG.md)

## 本地运行网页版

```bash
python -m http.server 8080 --directory website
```

浏览器打开 http://127.0.0.1:8080/

## Python 核心与测试

需要 Python 3.11 或 3.12；前端测试需要 Node 24。

```bash
python -m pip install -e ".[dev]"
python -m pytest -q tests
for f in website/*.js; do node --check "$f"; done
for f in tests/*.mjs; do node "$f"; done
```

启动 Python 服务：`python start.py`，访问 http://127.0.0.1:8765/ 。服务无鉴权、无 IP 限流，只建议本地或可信网络自托管，见 [SECURITY.md](SECURITY.md)。

## 许可证

MIT。许可证只覆盖本仓库软件本身，不覆盖任何第三方音乐、谱面数据与商标。发布谱面或视频前请确认你有权使用对应音频。
