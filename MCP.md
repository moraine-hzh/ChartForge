# 邦多利谱面生成器 · 本地 MCP 插件

你的 AI 客户端负责模型和授权。插件通过本机标准输入输出 stdio 连接客户端，无监听端口，无反向代理，无 API Key 配置项。不要把 Key、Cookie、登录令牌写进指令、音乐文件名或 MCP 配置。使用云模型时，你发给客户端的内容和段落摘要可能由其发送给模型供应商。需要所有内容都留在本机时，请使用本地模型并检查客户端自己的隐私设置。

## 推荐安装

需要 Python 3.11 或 3.12，推荐 3.12。解压到可写目录。Windows 双击「install-plugin.bat」，或在目录运行 `python setup_mcp.py`。选择单独的本机音乐目录，回车可使用插件内的 Music 目录。首次安装需要联网下载依赖。把生成的 chartforge-config.json 中的 chartforge 项合并到你自己的 AI 客户端的 mcpServers 配置，保留原有条目。在客户端启用该工具，选择模型即可。脚本不会打开或修改你的 AI 客户端设置。

## 手动安装

不需要启动网页服务。虚拟环境与依赖只需安装一次。已用上方安装脚本的用户可以跳过。

Windows PowerShell

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r studio/mcp-requirements.txt
```

macOS / Linux

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r studio/mcp-requirements.txt
```

将下列示例中的绝对路径改为实际目录，加入支持 stdio 的 MCP 客户端配置。macOS / Linux 把解释器换为解压目录内的 `.venv/bin/python`。只授权单独的音乐文件夹。

```json
{"mcpServers":{"chartforge":{"command":"D:/ChartForge/.venv/Scripts/python.exe","args":["D:/ChartForge/run_mcp.py","--music-dir","D:/Music"]}}}
```

可在客户端说「分析我音乐目录中的 demo.mp3，写一张中难度粉谱，副歌用方向滑键，保留双手交互，保存 Bestdori JSON」。

1. 客户端调用 `analyze_audio(filename, bpm?)`。filename 为该目录下的相对路径。变速曲目前只支持使用单一速度。每次分析会替换上一首歌的缓存。
2. AI 按返回的每段 id、时间、强弱、延音和音高比例安排写法，调用 `generate_chart(project_id,difficulty,sections?,tier?)`。省略 sections 可由内置模型编排。AI 客户端本身仍可能计费。五档可选 EASY / NORMAL / HARD / EXPERT / SPECIAL。后两档还须传入 low、mid 或 high。每段提供 id、focus（rhythm / melody / sustain / balanced）、density（0.75–1.25）和 pattern（八个 0 或 1，表示一小节的八分重音倾向）。
3. 在授权目录的 ChartForge-output 子目录查看生成的 .bestdori.json 和同名离线 .html。双击 HTML，点击「打开原音频」选同一首歌即可试听、试打。离线页只带谱面，不嵌入原音频，不依赖网站。或者在邦多利谱面生成器网页中先选音频，再点击「导入谱面」。生成成功后插件清除分析会话，重做时重新分析。

插件只应授权你打算制谱的本地目录。输出通知使用相对路径，避免泄露用户主目录名称。AI 客户端有自己的权限边界，请不要同时授权它读取无关文件、账号配置或终端。首次部署后可用一首短曲验证。Windows 和 macOS/Linux 应使用自己机器的实际绝对路径。

运行测试可以安装 pytest 和 httpx，再在解压目录运行 python -m pytest tests/test_studio.py（需含测试文件的完整版）。启动插件后终端等待 MCP 消息属于正常情况。

## 连击与试打

自动演示按播放位置显示连击。点「试打」后，连击由自己的输入决定，双押两边分开计算。绿条起点、可见节点和尾各算一次，隐藏点不算。漏键或断条会断连，试打结束显示最高连击和命中数。暂停和变速保留连击，跳转进度后按新片段重新计算。只有从头到尾全部命中才显示 FULL COMBO。
