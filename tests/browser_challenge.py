"""Exercise a real upload, local worker, preview, and Bestdori round trip."""
import sys, json
from pathlib import Path
from playwright.sync_api import sync_playwright, expect
root=Path(__file__).resolve().parents[2]
dist=root.parent/'website'
preview=sys.argv[1] if len(sys.argv)>1 else (root/'ChartForge-Offline.html').as_uri()
with sync_playwright() as pw:
    browser=pw.chromium.launch(channel='chrome',headless=True,args=['--no-proxy-server'])
    p=browser.new_page(viewport={'width':1360,'height':900},accept_downloads=True)
    errors=[]
    p.on('pageerror',lambda e:errors.append(str(e)))
    p.add_init_script("""{
      window.generated=null;
      window.Worker=class extends Worker {
        constructor(...args){
          super(...args);
          this.addEventListener('message',({data})=>{
            if(data?.result?.notes) window.generated=structuredClone(data.result)
          })
        }
      }
    }""")
    if preview.startswith('file:'):p.context.set_offline(True)
    p.goto(preview,wait_until="networkidle")
    p.set_default_timeout(9000)
    p.set_input_files('#file',dist/'orbit-rush.mp3')
    for difficulty in ['EXPERT','SPECIAL']:
        p.click('[data-diff="'+difficulty+'"]')
        last=0
        for tier in ['low','mid','high']:
            p.click('[data-tier="'+tier+'"]')
            p.click('#make')
            p.locator('#download').wait_for(state='visible')
            d=p.evaluate('window.generated')
            assert d['meta']['judgement_points']>last
            assert d['meta']['difficulty']==difficulty and d['meta']['tier']==tier
            last=d['meta']['judgement_points']
            print(difficulty,tier,last,flush=True)
            with p.expect_download() as get:
                p.click('#download')
            f=get.value
            charts=json.loads(f.path().read_text('utf8'))
            assert charts==d['bestdori']
            if difficulty=='SPECIAL' and tier=='high':
                assert any(n.get('width',0)>=2 for n in charts)
                assert any(n.get('end_flick') for n in d['notes'])
                assert any(n.get('duet') for n in d['notes'])
                if '--demo' in sys.argv:
                    d['meta']['waveform']=json.loads((dist/'orbit.json').read_text('utf8'))['meta']['waveform']
                    (dist/'orbit.json').write_text(json.dumps(d,separators=(',',':'))+'\n',encoding='utf8')
                p.set_input_files('#scoreFile',{'name':'trial.json','mimeType':'application/json','buffer':json.dumps(charts).encode()})
                expect(p.locator('#badge')).to_have_text('JSON')
                assert str(last) in p.inner_text('#stats')
                p.click('#play')
                for _ in range(40):
                    if float(p.input_value('#seek'))>.6:break
                    p.wait_for_timeout(50)
                assert float(p.input_value('#seek'))>.6
                p.click('#play')
                assert int(p.inner_text('#comboValue'))>0
                assert not errors,errors
    print('Worker generation, preview, import and export OK',flush=True)
    browser.close()
