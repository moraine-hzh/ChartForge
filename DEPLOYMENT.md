# 邦多利谱面生成器

## 选用哪个版本

- 直接发链接给玩家，使用静态版。把 ChartForge-Static.zip 内的所有内容解压到 HTTPS 网站的根目录，确保 index.html 位于根目录。无需构建或安装依赖。它不需要制谱服务器，音频和分析都在访客的浏览器内。请让静态主机用 JavaScript MIME 类型提供 .js，允许加载同源模块 Worker。不要直接双击 HTML。
- 自己运行交接包中的 Python 分析器，使用 ChartForge-Web.zip。这个版本的网页将音频上传到自己的 FastAPI 后端，由该主机承担计算。它独立于公开的静态网站。建议只在本机或自管环境使用。
- 让 AI 客户端操作本机音乐目录，使用 chartforge-mcp.zip 或本目录 run_mcp.py。参见 [MCP 配置](MCP.md)。插件运行时无需打开网页。

两种网页都不接收 API Key。推荐在自己的 AI 客户端中运行本地 MCP 插件，可直接生成谱面和离线试打页。静态版使用浏览器解码、频谱变化与节拍估计、分段编排和双手分配。Python 版使用 FFmpeg、pYIN、ChartForge 生成器与双指检查器。同一首歌生成的谱面会有差异。

## 开始制谱

1. 先点「使用示例曲」，或选择 5 秒至 8 分钟且不超过 40 MiB 的 MP3、WAV、FLAC、M4A、OGG 或 AAC。静态版的格式支持取决于浏览器。无法解码时建议使用 MP3 或 WAV。
2. 默认内置模型可直接生成。点「切换」可配置本地 MCP 插件，或者选「使用自己的 AI」，把节奏摘要复制到自己的 AI 客户端，再把返回的 JSON 粘回网页。不要向网页、插件或对话提供任何密钥、密码、登录令牌。
3. 选择绿、蓝、黄、红、粉五种难度。红和粉另选低中高，等级区间是编排目标。制谱设置允许指定 BPM 和 AI 编排偏好。自动分析采用固定 BPM、4/4 拍，现场变速、弱起和双倍速误判都需要人工检查。
4. 制作完成后可在网页直接播放、拖动、变速和调节流速。点齿轮可分别调整音乐音量和打击音量，铃铛只开关打击音。默认灰底、直线判定。试打支持鼠标、触屏及 S D F G H J K。按键试打将划键简化成按键。触屏沿箭头划动，长按跟随绿条。手机和平板试打时先暂停再拖动进度，自动演示可直接拖动。早、准、晚只用于试手感。偏移只影响画面。
5. 下载文件为独立的 Bestdori 事件数组，在 [Bestdori 社区谱](https://bestdori.com/community/charts) 的编辑工具中导入 JSON，配同一份有权使用的音频。谱面只有事件和时间，第一条 BPM 线在 beat 0。发布前复查首拍、中段和尾段。工具不会替你发布。

## 模型和费用

网站没有模型接口和密钥输入框，无需填写账户凭据。静态网页只从同源读取静态资源，音频与映射程序都在用户设备上处理。手动复制节奏摘要给 AI 时，先检查摘要和自己输入的编排偏好。高级用户也可以用自管的 Python 网站，音频会发送至该站自己的服务。

本地 MCP 插件不监听端口，通过标准输入输出与支持 MCP 的 AI 客户端通信。运行 setup_mcp.py 可生成客户端配置片段。只选择单独的本地音乐目录。客户端提交相对文件名，模型编排节奏，插件写出 JSON 和离线试打 HTML。离线页不带原音频，无需网络。模型与凭据始终由客户端管理，选择云模型可能把聊天内容和摘要发给该服务，费用归属该客户端的账号。请检查客户端权限、隐私设置和本机环境。客户端、扩展、操作系统及第三方依赖各自有安全边界。

模型接收难度、节奏与音高摘要、段落重音和用户填写的偏好。每段返回 id、focus、density 和 pattern。模型影响每段重音、密度和选点，制谱程序计算具体时刻、轨道、键型和双指配置。不要把敏感信息写入偏好。服务商可按其政策记录请求和计费。静态托管仍有存储、流量和平台配额，迁移时请确认新平台计费规则。

## Python 一条命令启动

在解压目录运行下行命令。推荐 64 位 Python 3.12，也可用 3.11，需带 venv 和 pip。首次启动会从 PyPI 安装 studio/requirements.txt 中的依赖到当前目录 .venv。后续启动复用环境。Windows 也可双击「start-website.bat」。

```sh
python start.py
```

在 macOS 或 Linux 上如果解释器名为 python3，使用 `python3 start.py`。打开 [本机网页](http://127.0.0.1:8765/)。Ctrl+C 停止。首次音高分析可能需要预热。依赖包含 FastAPI、Uvicorn、NumPy、SciPy、librosa、soundfile、Pydantic 及 imageio-ffmpeg。常见桌面平台可直接用 imageio-ffmpeg 的 FFmpeg，其他架构可安装 FFmpeg 并设置 IMAGEIO_FFMPEG_EXE。Linux 如有需要安装 libsndfile1 和 libgomp1。

## 自管服务器部署

已有 Docker 和 Compose 的主机可运行

```sh
docker compose up -d --build
```

默认只监听宿主机 127.0.0.1:8765。检查 GET /api/health 返回 ok。容器限制 4 GiB 内存、512 MiB 临时盘，实际容量按并发测试调整。停止可用 `docker compose down`。若确需开放这套 Python 服务，先将域名解析到自管主机，配置 HTTPS、请求限速、上传限额和访问控制。部署目录的 deploy/Caddyfile 可在宿主机配合 SITE_ADDRESS 环境变量使用，它只转交本站前端和制谱接口，不参与模型请求。不要把整个源码目录设为静态根目录。

- 本地进程配置 HOST、PORT，默认 127.0.0.1 与 8765。Compose 的 PORT 控制映射端口，若更改请同步调整 Caddyfile。
- CHARTFORGE_WORKERS 默认 1 个计算线程，CHARTFORGE_QUEUE 默认同时接纳 5 个进行中或排队的任务，CHARTFORGE_TTL 默认空闲 600 秒清理一次项目。单次分析最多制谱 15 次。每次部署只运行一个 Uvicorn 进程，任务缓存在该进程内，重启会失效。高并发需自行配置资源隔离和共享任务存储。
- 上传接口 POST /api/analyze 接收 application/octet-stream，支持 bpm 与 preview 参数。返回的项目 ID 放在 X-Project 请求头中，请勿记录。GET /api/status 查询进度或结果，POST /api/generate 接收 difficulty、tier 及 sections。DELETE /api/project 释放项目。解码后在分析任务结束时删除临时原件。浏览器不能解码时可从 /api/preview 一次性获取 PCM 预览。
- Python 服务公开前应另行评估容量、上传风险、访客隐私与运维费用。静态版没有这些服务端接口。

## 验证

在 Python 虚拟环境内运行以下命令可验证 API、九种难度组合、模型编排差异、交互与 MCP 导出。

```sh
python -m pip install -r studio/mcp-requirements.txt pytest "httpx>=0.27,<0.29"
python -m pytest tests/test_studio.py -q
```

发布包只含运行代码、独立示例和说明，不含原交接包的音乐库、测试模型、任何密钥或私人工程文件。

## 连击与试打

自动演示按播放位置显示连击。点「试打」后，连击由自己的输入决定，双押两边分开计算。绿条起点、可见节点和尾各算一次，隐藏点不算。漏键或断条会断连，试打结束显示最高连击和命中数。暂停和变速保留连击，跳转进度后按新片段重新计算。只有从头到尾全部命中才显示 FULL COMBO。
