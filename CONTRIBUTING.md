# 贡献指南

感谢你愿意帮 ChartForge 变好。先读 [docs/LIMITATIONS.md](docs/LIMITATIONS.md)，很多“问题”是已知限制，重复报告会浪费双方时间。

## 开发环境

- Python 3.11 或 3.12（CI 覆盖这两个版本）；前端测试需要 Node 24。
- 克隆后：

```bash
python -m pip install -e ".[dev]"
python -m pytest -q tests
for f in website/*.js; do node --check "$f"; done
for f in tests/*.mjs; do node "$f"; done
```

- 网页版无构建步骤：`python -m http.server 8080 --directory website` 后打开 http://127.0.0.1:8080/ 。
- Python 服务与 MCP 的额外依赖见 `studio/requirements.txt`、`studio/mcp-requirements.txt`；MCP 用法见 `MCP.md`。

## 改代码前请知道

- 网页版（`website/`）与 Python 版（`src/` + `studio/`）是两套编排实现。改一边的算法不会自动同步到另一边；PR 里请写明改的是哪条路径，是否需要另一边跟进。
- `website/weights.js`、`website/accent-weights.js`、`studio/gesture_weights.py` 是训练脚本生成的权重文件，不要手改；要更新请跑 `scripts/train_gestures.py` / `scripts/train_accents.py` 并说明数据来源。
- 配置知识以 [docs/STUDY-OUTLINE.md](docs/STUDY-OUTLINE.md) 为准。调配额或配置逻辑时，请引用总纲对应章节，并说明是落实结论还是有意偏离；不要凭单张谱的观感改全局参数。
- 双押占比按“按压”口径（绿条尾不算新按压），报物量请同时给判定点与音符对象两个口径。

## 红线

- 不要提交商业歌曲音频、官方谱面数据、抓取的社区谱面或任何你无权再分发的素材。校准数据只留本地（`.gitignore` 已排除 `data/`、`out/`、`.work/`）。
- 不要提交密钥、Cookie、令牌、本机绝对路径与个人目录结构。
- 不要把官方 BPM 或对照答案喂给估计模块；评估脚本与估计代码保持隔离。
- 不要引入需要访客填写 API 密钥的公网功能；网页版音频不上传是产品承诺，改动这条需要先开 issue 讨论。

## 提 PR

1. 一个 PR 做一件事，标题说清路径与模块（如 `website: 修复短绿尾伙伴判定`）。
2. 附上跑过的测试命令与结果；改算法的请附至少一首歌的前后对比（档位、BPM、判定点/对象数、双押按压占比）。
3. 新功能先开 issue 对齐方向再动手，避免白做。
4. 文档与代码不一致时，以改代码的 PR 顺手修文档为佳。

## 报告问题

用仓库的 issue 模板，写明：用的路径（网页/Python/MCP）、浏览器或 Python 版本、歌曲时长与大致 BPM、所选档位、期望与实际。不要上传你无权分享的音频；能用示例曲或合成信号复现的优先。
