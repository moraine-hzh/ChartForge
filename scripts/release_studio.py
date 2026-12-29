"""Build only the allowlisted end-user artifacts, never the user's Music/config."""
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
import shutil
import subprocess
import sys

root=Path(__file__).resolve().parents[1]
out=root.parent
dist=root/'website'
host=root/'web'/'studio'
title="邦多利谱面生成器"

def check(path):
    with ZipFile(path) as z:
        assert z.testzip() is None
        assert len(set(z.namelist()))==len(z.namelist())
        assert all(not any(t in f.lower() for t in ('..','chartforge-config','.venv','.work','calibration','official_chart','__pycache__','.dat')) for f in z.namelist())
        print(path.name,len(z.namelist()),path.stat().st_size,flush=True)

def pack(path,items):
    with ZipFile(path,'w',ZIP_DEFLATED) as z:
        for name,src in items:
            assert src.is_file() and not src.is_symlink(),src
            z.write(src,name)
    check(path)

def files(paths):
    return [(f.relative_to(root).as_posix(),f) for f in paths]

def build():
    subprocess.run([sys.executable,'-X','utf8',str(root/'scripts/sync_studio.py')],check=True)
    common=files([*sorted((root/'src/chartforge').glob('*.py')),
          *(root/'studio'/i for i in ['__init__.py','arrange.py','gestures.py','gesture_weights.py','hands.py','mcp_server.py','offline.py','requirements.txt','mcp-requirements.txt']),
          *(root/i for i in ['scripts/two_finger_check.py','scripts/pattern_stats.py','LICENSE','run_mcp.py','setup_mcp.py','install-plugin.bat'])])
    pack(out/'ChartForge-MCP.zip', common+[('README.md',root/'MCP.md')]+files(
        [host/i for i in ['index.html','ui.css','icons.js','kit.js','combo.js','player.js','strike.js']]))
    for d in (host,dist):shutil.copyfile(out/'ChartForge-MCP.zip',d/'chartforge-mcp.zip')
    subprocess.run([sys.executable,'-X','utf8',str(root/'build_portable.py')],check=True)
    shutil.copyfile(out/'ChartForge-Offline.html',out/(title+'.html'))
    static=['ui.css','logo.svg','index.html','app.js','icons.js','strike.js','kit.js','combo.js','score.js','player.js','orbit-rush.mp3','orbit.json','model.js','chartforge-mcp.zip']
    online=static+['listen.js','worker.js','map.js','weights.js','gestures.js','phrases.js','voices.js','accent-weights.js','challenge.js','LICENSE.txt']
    assert set(online)=={p.name for p in dist.iterdir()}
    pack(out/'ChartForge-Static.zip',[(i,dist/i) for i in online])
    extras=['studio/server.py','studio/__main__.py','MCP.md','start.py','start-website.bat','deploy/Caddyfile',
            'Dockerfile','.dockerignore','compose.yaml','tests/test_studio.py']
    pack(out/'ChartForge-Web.zip',common+files([root/i for i in extras]+[host/i for i in static+['sky.png']])+[('README.md',root/'DEPLOYMENT.md')])

def local():
    with ZipFile(out/'ChartForge-Local.zip','w',ZIP_DEFLATED) as z:
        z.write(root/'LOCAL.md','先读我.md')
        z.write(out/(title+'.html'),title+'.html')
        with ZipFile(out/'ChartForge-MCP.zip') as m:
            for name in m.namelist():z.writestr('ChartForge-MCP/'+name,m.read(name))
        for f in ['Orbit-Rush-SP.html','Orbit-Rush-SP.bestdori.json','Orbit-Rush.mp3']:
            z.write(out/'ChartForge-Example'/f,('ChartForge-MCP/Music/' if f.endswith('.mp3') else 'Example/')+f)
    check(out/'ChartForge-Local.zip')
    shutil.copyfile(out/'ChartForge-Local.zip',out/(title+'-本地版.zip'))

if __name__=='__main__':
    if '--local' in sys.argv:local()
    else:build()
