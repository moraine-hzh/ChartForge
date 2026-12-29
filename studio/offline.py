"""Create an offline, self-contained player without embedding any audio."""
import base64
import hashlib
import json
from pathlib import Path

from . import ROOT

def make_preview(chart):
    assets=ROOT/"web"/"studio"
    def read(name):
        return (assets/name).read_text(encoding="utf-8")
    layout=read("index.html")
    panel=layout[layout.index('<section id="player"'):].split('</section>',1)[0]+'</section>'
    css=read('ui.css').replace("url('sky.png')","none")
    js="\n".join(line.removeprefix("export ") for name in ["icons.js","kit.js","combo.js","strike.js","player.js"]
                  for line in read(name).splitlines() if not line.startswith("import "))
    data=json.dumps({"meta":chart["meta"],"notes":chart["notes"]},separators=(",",":"),
                    ensure_ascii=True,allow_nan=False).replace("<","\\u003c")
    js+='\nconst localChart='+data+';\n'+"""
icons()
$('play').disabled=true
$('rewind').disabled=true
$('seek').disabled=true
$('song').textContent='请在上方打开原音频'
$('badge').textContent='离线'
$('audioFile').onchange=async e=>{
 const f=e.target.files[0]
 if(!f)return
 e.target.value=''
 pause()
 try{
  if(f.size>41943040)throw Error()
  const audioTrack=await prepare(f)
  if(Math.abs(audioTrack.duration*1000-localChart.meta.duration_ms)>650)throw Error()
  mount(localChart,audioTrack,f.name)
  $('play').disabled=$('rewind').disabled=$('seek').disabled=false
  $('status').textContent='已载入 · 可播放或试打'
 }catch{$('status').textContent='请检查是否为对应音频，或转换为相同时长的 WAV 再试。'}
}
"""
    digest=base64.b64encode(hashlib.sha256(js.encode("utf-8")).digest()).decode("ascii")
    return """<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; connect-src 'none'; script-src 'sha256-"""+digest+"""'; style-src 'unsafe-inline'; object-src 'none'; base-uri 'none'; form-action 'none'">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>邦多利谱面生成器 · 离线试打</title>
<style>"""+css+"""
body{background:#18191f;color:white}main{width:min(100%,1000px);margin:auto}
#player{height:calc(100dvh - 96px);min-height:430px}
header{padding:8px;display:flex;align-items:center;gap:14px;background:#18191f;border:0;flex-wrap:wrap}
header label{margin:0;padding:10px 15px;border-radius:10px;background:#d83159;cursor:pointer}
header small{color:#ddd}p{font-size:14px;padding:0 12px;color:#b4b6ce}
</style></head><body><main><header><b>邦多利谱面生成器</b>
<label>打开原音频<input id="audioFile" type="file" accept="audio/*" hidden></label>
<small id="status">离线试打 · 音频仅在本机读取</small>
</header>"""+panel+"""
<p>按空格播放，点击「试打」后可用触摸、鼠标或 S D F G H J K。绿键按住，粉键向上划，黄键按箭头划动。试打时漏键会断连，跳转进度会重新计数。</p></main>
<div id="toast" hidden role="status"></div>
<script>"""+js+"""</script></body></html>"""
