"""Share UI assets across the browser-only and optional Python frontends."""
from pathlib import Path
from shutil import copyfile
import re
root=Path(__file__).resolve().parents[1]
dist=root/'website'
host=root/'web'/'studio'
for f in ['logo.svg','ui.css','player.js','combo.js','strike.js','icons.js','kit.js','model.js','score.js','orbit.json']:
    copyfile(dist/f,host/f)
text=re.sub(r'app\.js\?v=\d+', 'app.js', (dist/'index.html').read_text(encoding='utf8'))
for a,b in [
    ('在浏览器生成七轨谱面','使用自管服务生成七轨谱面'),
    ('音频仅在当前浏览器处理','音频发送到当前 Python 服务，分析后删除原件'),
    ('本机运行，无需 API 密钥','自管服务分析，无需 API 密钥'),
    ('制谱和试打在你的浏览器中运行，原音频无需上传。','本版本会把音频上传给运行此网站的 Python 服务，分析后删除原件。'),
    ('最大 40 MB','最大 40 MB · 上传至自管服务'),
    ('轨道底色','背景亮度'),('max="25" step="5" value="0"','max="65" step="5" value="0"')]:
    assert a in text, a
    text=text.replace(a,b)
(host/'index.html').write_text(text,encoding='utf8',newline='\n')
style=(dist/'ui.css').read_text(encoding='utf8').replace('#scene{background:#b6b6ba}',"#scene{background:center / cover url('sky.png')}")
(host/'ui.css').write_text(style,encoding='utf8',newline='\n')
