"""Pack a fully offline ChartForge from the public static checkout; no bundler."""
from pathlib import Path
import base64
import hashlib
import json
import re
import sys

root=Path(__file__).resolve().parent.parent
dist=Path(sys.argv[1]).resolve() if len(sys.argv)>1 else root/'chartforge-public/dist'
output=root/'ChartForge-Offline.html'

def txt(name):
    return (dist/name).read_text(encoding='utf-8')
def b64(name):
    return base64.b64encode((dist/name).read_bytes()).decode('ascii')
def part(name, exports=''):
    src='\n'.join(line.removeprefix('export ') for line in txt(name+'.js').splitlines() if not line.startswith('import '))
    if not exports:
        return ';(()=>{\n'+src+'\n})();\n'
    return 'const {'+exports+'}=(()=>{\n'+src+'\nreturn {'+exports+'}})();\n'

worker=(part('listen','analyze')+part('weights','gestureModel')+part('gestures','arrangeGestures')
        +part('phrases','readPhrases,leaveSpace,phraseHands')+part('voices','hearVoices,voiceLimit,duetSections')
        +part('accent-weights','accentWeights')+part('challenge','challengePlan,reserveRibbons,playPhrases')
        +part('map','generate')+part('worker'))
bundle="'use strict';\n"+part('icons','$,icons,toast,time')+part('kit','kitPCM')+part('combo','createCombo')+part('strike','makeKit,trial')+part('score','readScore')+part('player','prepare,mount,pause')+part('model','onModelChange,selected,modelName,compose')
bundle+='const threadURL=URL.createObjectURL(new Blob(['+json.dumps(worker,ensure_ascii=True)+'],{type:"application/javascript"}));\n'
app=re.sub(r'worker\.js\?v=\d+', 'worker.js', part('app'))
app=app.replace("new Worker(new URL('./worker.js',import.meta.url),{type:'module'})","new Worker(threadURL)")
original=next(line for line in app.splitlines() if line.startswith('const demo='))
app=app.replace(original,"const demo=Promise.resolve(["+txt("orbit.json")+",new Blob([Uint8Array.from(atob('"+b64('orbit-rush.mp3')+"'),c=>c.charCodeAt(0))],{type:'audio/mpeg'})])")
bundle+=app
assert '</script' not in bundle.lower() and 'fetch(' not in bundle and 'import.meta' not in bundle
digest=base64.b64encode(hashlib.sha256(bundle.encode()).digest()).decode()
html=txt('index.html').replace("script-src 'self'; worker-src 'self'; style-src 'self';","script-src 'sha256-"+digest+"'; worker-src blob:; style-src 'unsafe-inline';").replace("connect-src 'self'","connect-src 'none'")
html=re.sub(r'app\.js\?v=\d+', 'app.js', html)
html=html.replace('<script type="module" src="app.js"></script>','<script>'+bundle+'</script>')
html=html.replace('<link rel="stylesheet" href="ui.css">','<style>'+txt('ui.css')+'</style>')
html=html.replace('logo.svg','data:image/svg+xml;base64,'+b64('logo.svg'))
html=html.replace('href="./" class="brand"','href="#" class="brand"')
html=html.replace('href="chartforge-mcp.zip" download','href="data:application/zip;base64,'+b64('chartforge-mcp.zip')+'" download="ChartForge-MCP.zip"')
html=html.replace('<title>邦多利谱面生成器</title>','<title>邦多利谱面生成器 · 离线版</title>')
html=re.sub(r'<a href="https://bestdori.com/[^>]+>Bestdori 社区谱</a>','Bestdori 社区谱',html)
output.write_text(html,encoding='utf-8',newline='\n')
print('Portable frontend:',output.name,output.stat().st_size)
