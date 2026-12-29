"""Validate the painted judgement line and its real touch mapping through rotation."""
from pathlib import Path
from playwright.sync_api import sync_playwright
import sys,json
ROOT=Path(__file__).resolve().parents[1]
target=sys.argv[1] if len(sys.argv)>1 else (ROOT.parent/'邦多利谱面生成器.html').as_uri()
with sync_playwright() as pw:
    b=pw.chromium.launch(channel='chrome',headless=True,args=['--no-proxy-server'])
    p=b.new_page(viewport=dict(width=390,height=844),has_touch=True,is_mobile=True,device_scale_factor=2)
    p.set_default_timeout(6000)
    errors=[]
    p.on('pageerror',lambda e:errors.append(str(e)))
    if target.startswith('file:'):p.context.set_offline(True)
    p.goto(target,wait_until='networkidle')
    def seek(t):
        p.evaluate("""t=>{let s=document.getElementById('seek');s.value=t;s.dispatchEvent(new Event('input'));s.dispatchEvent(new Event('change'))}""",t)
    p.tap('#practice')
    p.tap('#full')
    p.wait_for_function("()=>document.fullscreenElement||document.querySelector('#player.expand')")
    p.wait_for_timeout(300)
    def dimensions(x,y,display):
        p.set_viewport_size(dict(width=x,height=y))
        p.wait_for_timeout(160)
        seek(.01)
        values=p.evaluate("""()=>{
          const c=document.getElementById('lane'),w=c.width, h=c.height, g=c.getContext('2d')
          const y=Math.floor(h*.864), a=g.getImageData(0,y,w,1).data
          let first=w,last=0
          for(let x=0;x<w;x++)if(a[x*4]>215&&a[x*4+1]>210&&a[x*4+2]>228){
            first=Math.min(first,x);last=x
          }
          return [c.clientWidth,c.clientHeight,(last-first+1)*c.clientWidth/w,(last+first+1)*.5*c.clientWidth/w,innerWidth]
        }""")
        w,h,span,center,viewport=values
        assert abs(viewport-x)<2 and w>=x-2,(x,values)
        assert abs(center-w/2)<1.5 and abs(span-min(.96*w,1.90*h))<2,(x,values)
        old=min(.927*w,1.65*h)
        assert span>old and w*.5-3*span/7>24
        print(x,y,'canvas',w,h,'old/new',round(old,1),span,'unit',round(span/7,1),flush=True)
        if display:
            seek(10.607 if x!=768 else .01)
            p.screenshot(path=ROOT/f'.work/v7-touch-{x}x{y}.png',scale='css')
        return w,h,span
    for x,y in [(390,844),(320,640),(768,354),(844,390),(932,430),(1024,768),(1180,820),(1366,1024),(820,1180)]:
        dimensions(x,y,True)
    p.tap('#full')
    p.wait_for_timeout(300)
    p.locator('#file').set_input_files(ROOT/'website/orbit-rush.mp3')
    events=[dict(type='BPM',beat=0,bpm=120)]
    for l,d in [(0,'Left'),(6,'Right')]:
        events.extend([dict(type='Single',lane=l,beat=1),dict(type='Directional',lane=l,beat=2.2,direction=d,width=1)])
    events.sort(key=lambda n:n['beat'])
    p.locator('#scoreFile').set_input_files(dict(name='edges.json',mimeType='application/json',buffer=json.dumps(events).encode()))
    p.wait_for_function("()=>document.getElementById('stats').innerText.includes('120 BPM')")
    if p.get_attribute('#practice','aria-pressed')!='true':p.tap('#practice')
    p.tap('#full')
    p.wait_for_timeout(300)
    session=p.context.new_cdp_session(p)
    def touch(kind,points):
        session.send('Input.dispatchTouchEvent',dict(type='touch'+kind,touchPoints=points))
    for x,y in [(768,354),(1024,768),(390,844)]:
        w,h,span=dimensions(x,y,False)
        origin=p.locator('#lane').bounding_box()
        def pair(extra):
            return [dict(x=origin['x']+w/2+s*(3*span/7+extra),y=origin['y']+.864*h,id=i+1) for i,s in enumerate([-1,1])]
        p.tap('#play')
        p.wait_for_function("()=>Number(document.getElementById('seek').value)>.45")
        touch('Start',pair(span/7*.36))
        touch('End',[])
        p.wait_for_function("()=>Number(document.getElementById('seek').value)>1.044")
        touch('Start',pair(0))
        touch('Move',pair(min(28,span*.063)))
        touch('End',[])
        p.wait_for_timeout(65)
        count=p.inner_text('#comboValue')
        assert count=='4',(x,count,errors,p.inner_text('#comboName'))
        print(x,'edge taps and two outward swipes',count,flush=True)
        p.wait_for_function("()=>document.getElementById('seek').disabled")
        bar=p.locator('#seek').bounding_box()
        def onbar(f):
            return dict(x=bar['x']+bar['width']*f,y=bar['y']+bar['height']/2,id=3)
        def swipe_bar():
            touch('Start',[onbar(.35)])
            touch('Move',[onbar(.62)])
            touch('Move',[onbar(.80)])
            touch('End',[])
            p.wait_for_timeout(80)
        if x==768:
            p.screenshot(path=ROOT/'.work/v7-lock.png',scale='css')
        prev=float(p.input_value('#seek'))
        touch('Start',[onbar(.83)])
        touch('End',[])
        swipe_bar()
        # Also try a stroke that starts in the lane and ends on the scrubber.
        touch('Start',[{**onbar(.50),'y':origin['y']+h*.864}])
        touch('Move',[onbar(.7)])
        touch('End',[])
        p.wait_for_timeout(80)
        assert 0<float(p.input_value('#seek'))-prev<1.5
        assert p.inner_text('#comboValue')=='4'
        p.tap('#play')
        p.wait_for_timeout(300)
        print('paused',p.get_attribute('#play','aria-label'),p.is_enabled('#seek'),p.is_hidden('#seekLock'),p.input_value('#seek'),errors,flush=True)
        assert p.is_enabled('#seek') and p.is_hidden('#seekLock')
        swipe_bar()
        assert 18<float(p.input_value('#seek'))<21
        print(x,'scrub guarded / paused drag OK')
    p.tap('#practice')
    p.tap('#play')
    p.wait_for_timeout(240)
    assert p.is_enabled('#seek')
    touch('Start',[onbar(.42)])
    touch('End',[])
    p.wait_for_timeout(250)
    assert 9<float(p.input_value('#seek'))<11
    print('Auto playback scrub available')
    assert not errors,errors
    b.close()
