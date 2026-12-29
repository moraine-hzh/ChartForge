# 架构说明

ChartForge 有三条彼此独立的运行路径，共享同一套谱面概念（7 轨、五档难度、Bestdori JSON），但编排实现并不相同。理解这一点是理解本仓库的前提。

| 路径 | 入口 | 运行位置 | 音频去向 |
| --- | --- | --- | --- |
| 网页版 | `website/index.html` | 访客浏览器（Web Worker） | 不离开浏览器 |
| Python 服务 | `start.py` → `studio/server.py` | 自托管机器 | 上传到自托管服务 |
| MCP 插件 | `run_mcp.py` → `studio/mcp_server.py` | 本机，stdio | 只读授权的本地目录 |

## 网页版（`website/`）

纯静态站点，无构建步骤，24 个文件直接部署。页面带严格 CSP（`default-src 'none'`，脚本/样式/连接仅同源），全站仅两处同源 `fetch`（示例谱 `orbit.json` 与示例音频 `orbit-rush.mp3`）。

- `app.js`：界面状态、文件导入、难度选择、导出与回导的接线。
- `worker.js`：Web Worker 入口，音频分析与生成在 Worker 线程跑，不阻塞界面。
- `listen.js`：听音前端。12 kHz、512 点 Hann FFT、10 ms 跳步；节拍周期评分后精修相位与速度，输出候选攻击点与小节网格。
- `voices.js`：声部分层（旋律/伴奏/高频的代理分层）、双绿段落。
- `phrases.js`：乐句角色预测、留白、双手分配。
- `challenge.js`：中/高档的配置通道（短绿、SP 曲线、机关主题等）。
- `gestures.js`：绿条与手势候选打分；硬约束优先于训练先验。
- `map.js`：选音与轨道映射。内部以十六分音符 tick 为整数时间单位，毫秒只换算一次。
- `weights.js` / `accent-weights.js`：由 `scripts/train_gestures.py`、`scripts/train_accents.py` 从本地谱面统计生成的先验权重，是生成文件，不要手改。
- `player.js` / `strike.js` / `combo.js`：预览渲染、打击音调度、试打判定与连击。判定以音频时钟为准，不以帧计数为准。
- `score.js`：导入谱面的解析与校验，只解析数据，不把导入字符串当标记渲染。
- `model.js`：“使用自己的 AI”模式。只生成节奏摘要供用户复制给自己的 AI，并严格校验回粘的编排 JSON；含密钥粘贴拦截，不接收任何凭据。

## Python 核心（`src/chartforge/`）

核心只依赖 numpy / scipy，音频读取用 soundfile；librosa 仅为可选 pyin 后端（`pip install "chartforge[pyin]"`），缺失时显式报错，不静默降级。

主要模块：

- 音频与前端：`audio.py`（读取与解码链）、`stft.py`（自实现 STFT）、`frontend.py`（一次 STFT 派生 onset 检测函数、频段、chroma、能量包络）、`hpss.py`（可选谐波/打击分离，默认关）。
- 节拍：`onset.py` / `onset_band.py` / `onset_superflux.py`（三种 onset 检测）、`tempo.py`（自相关 BPM 估计）、`beat.py`（节拍网格）、`fusion.py`（小节相位与倍频判定的唯一裁决处）。
- 音高与段落：`pitch.py` / `yin.py`（YIN 基频）、`section.py` / `section_detect.py`（段落结构，两种实现并存）。
- 生成：`chart.py`（管线入口：整首分析一次 → 五档取舍 + 轨道分配）、`generator_skeleton.py`（五档生成主流程）、`note_select.py` / `select.py`（onset 取舍与音符类型）、`lane.py` / `lane_assign.py`（Viterbi 轨道分配）、`density_model.py`（密度目标）、`difficulty_predict.py`（难度预测）。
- 导出与杂项：`export.py`（内部 JSON 与 Bestdori JSON 统一出口）、`adapters.py`（模块间结构翻译）、`unsupported.py`（变速 / rubato / swing / 非 4/4 / 三连网格等不支持项检测）。

## 编排层（`studio/`）

- `arrange.py`：音频 → 紧凑段落摘要 → 编排 → 可玩谱面。不接收任何模型凭据或模型生成的代码。
- `server.py`：同源 HTTP API（FastAPI）。任务 token 随机生成，队列与 TTL 可经环境变量配置（`CHARTFORGE_QUEUE`、`CHARTFORGE_TTL`、`CHARTFORGE_WORKERS`），上传上限 40 MB。
- `mcp_server.py`：本地 MCP 插件，stdio 连接，只访问授权的音乐目录，模型与授权由用户自己的 AI 客户端负责。用法见根目录 `MCP.md`。
- `gestures.py` / `gesture_weights.py`：与网页版同源的手势先验（权重为生成文件）。
- `hands.py`：双手可玩性后处理，修复时保持拍位。
- `offline.py`：生成不嵌入音频的离线试打页。

Python 服务与 MCP 的依赖见 `studio/requirements.txt` 与 `studio/mcp-requirements.txt`，比核心重（含 librosa、FastAPI 等）。

## 脚本与测试

- `scripts/`：训练（`train_gestures.py`、`train_accents.py`）、校准与评估、发布打包等维护脚本。部分脚本会联网抓取公开数据，运行前先读脚本说明。
- `tests/`：Python 测试（pytest）与前端测试（`tests/*.mjs`，Node 直接运行）。浏览器类测试（`tests/browser_*.py`）不在默认 pytest 集合内，需另行准备浏览器环境。

## 数据与隐私边界

仓库不包含商业歌曲音频与官方谱面数据；校准/验证音频与抓取的谱面只应留在本地（`.gitignore` 已排除 `data/`、`out/`、`.work/` 等）。贡献时不要把这类文件提交进来，见 [CONTRIBUTING.md](../CONTRIBUTING.md)。
