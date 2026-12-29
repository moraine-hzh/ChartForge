from playwright.sync_api import sync_playwright
import json, time, sys
from pathlib import Path
url='http://127.0.0.1:'+ (sys.argv[1] if len(sys.argv)>1 else '18986')+'/'
with sync_playwright() as pw:
 b=pw.chromium.launch(channel='chrome',headless=True,args=['--no-proxy-server'])
 p=b.new_page(viewport={'width':1440,'height':900})
 errors=[]
 p.on('pageerror',lambda e:errors.append(str(e)))
 p.on('console',lambda e:print('warning',e.text[:120]) if e.type in ['error','warning'] else None)
 p.add_init_script("""(()=>{
   const g=CanvasRenderingContext2D.prototype
   window.cf=[],window.labels=[],window.notesounds=[]
   for(const method of ['translate','clearRect','arc','fillText']){
    const f=g[method]
    g[method]=function(...a){
     if(method==='clearRect')window.cf=[]
     if(method==='arc')throw Error('No circles allowed on lane')
     if(method==='translate'&&a[0]>0)window.cf.push(a.slice(0,2))
     if(method==='fillText'&&['准','早','晚'].includes(a[0]))window.labels.push([performance.now(),a[0],a[1]])
     return f.apply(this,a)
    }
   }
   const start=AudioBufferSourceNode.prototype.start
   AudioBufferSourceNode.prototype.start=function(t,...args){
    if(this.buffer.duration<0.2)window.notesounds.push([t,this.buffer.duration])
    return start.call(this,t,...args)
   }
 })()""")
 p.goto(url,wait_until='networkidle')
 print("errors",errors)
 p.locator('#player').screenshot(path='.work/line.png')
 result=p.evaluate("""async()=>{
 const data=await fetch('orbit.json').then(r=>r.json())
 const lane=document.getElementById('lane'), seek=document.getElementById('seek')
 const W=lane.clientWidth,H=lane.clientHeight,U=Math.min(W*.927,H*1.65)/7,B=H*.864
 let test=[],edges=0
 for(const n of data.notes){
   if(n.type!=='long')test.push(n)
   else {const path=n.connections||[n,{lane:n.end_lane??n.lane,time_ms:n.end_ms}];test.push(...path.filter(c=>!c.hidden));edges++}
 }
 const bad=[]
 let max=0
 for(const n of test){
   const t=Math.floor(n.time_ms-.00001)
   seek.value=t/1000; seek.dispatchEvent(new Event('input'))
   const error=Math.min(Infinity,...window.cf.map(([x,y])=>Math.hypot(x-W/2-(n.lane-3)*U,y-B)))
   max=Math.max(max,error)
   if(error>1.1)bad.push([n.time_ms,n.lane,error])
 }
 return {total:test.length,expected:data.meta.judgement_points,holds:edges,max,bad:bad.slice(0,4)}
 }""")
 print(result,flush=True)
 assert result['total']==result['expected'] and not result['bad']
 def seek(t):
  p.evaluate("""t=>{let a=document.getElementById('seek');a.value=t;a.dispatchEvent(new Event('input'));a.dispatchEvent(new Event('change'))}""",t)
 def pos():return float(p.input_value('#seek'))
 def reach(t):
  start=time.monotonic()
  while pos()<t:
   if time.monotonic()-start>2:raise AssertionError((t,pos()))
   p.wait_for_timeout(3)
 seek(2.34);p.locator('#player').screenshot(path='.work/direction.png')
 seek(14.80);p.locator('#player').screenshot(path='.work/hold.png')
 seek(0);p.click('#play');p.wait_for_timeout(1420);p.click('#play')
 now=pos();p.wait_for_timeout(350);print('paused',now,pos(),'transients',p.evaluate('window.notesounds.length'))
 assert pos()==now and 1<now<1.9
 seek(7.312);assert pos()==7.312
 p.click('#speed');p.click('#play');p.wait_for_timeout(300)
 t0=p.evaluate('[performance.now(),Number(document.getElementById("seek").value)]')
 p.wait_for_timeout(1100)
 t1=p.evaluate('[performance.now(),Number(document.getElementById("seek").value)]')
 rate=(t1[1]-t0[1])*1000/(t1[0]-t0[0]);print('rate',rate);assert abs(rate-1.25)<.09
 p.click('#play');p.click('#practice')
 for _ in range(4):p.click('#speed')
 # The sample has a paired pink accent, a two-finger outward swipe, and a tail flick.
 notes=p.evaluate("async()=> (await (await fetch('orbit.json')).json()).notes")
 from itertools import groupby
 pairs=[list(it) for _,it in groupby(notes,lambda n:n['time_ms'])]
 left,right=next(g for g in pairs if len(g)==2 and g[0]['type']=='slide' and g[1]['type']=='slide')
 pink=next(g for g in pairs if len(g)==2 and g[0]['type']=='flick' and g[1]['type']=='flick')
 box=p.locator('#lane').bounding_box();w=box['width'];h=box['height']
 session=p.context.new_cdp_session(p)
 session.send('Emulation.setTouchEmulationEnabled',{'enabled':True,'maxTouchPoints':5})
 def point(k,l,dx=0,dy=0):
  return {'x':box['x']+w/2+(l-3)*min(w*.927,h*1.65)/7+dx,'y':box['y']+h*.864+dy,'id':k}
 def touch(kind,points):
  session.send('Input.dispatchTouchEvent',{'type':'touch'+kind,'touchPoints':points})
 def play_at(t):
  seek(t-.39);p.evaluate('window.notesounds=[];window.labels=[]')
  p.click('#play');reach(t-.054)
 def assert_trial(expected):
  p.wait_for_timeout(85)
  sounds=p.evaluate('window.notesounds')
  print('fingers',len(sounds),'want',expected,sounds,flush=True)
  assert len(sounds)==expected
  p.click('#play')
 for g,moves,n in [([left,right],[(-44,0),(44,0)],2),([left,right],[(42,0),(42,0)],1),(pink,[(0,-42),(0,-44)],2)]:
  t=g[0]['time_ms']/1000
  play_at(t)
  touch('Start',[point(i+1,a['lane']) for i,a in enumerate(g)])
  touch('Move',[point(i+1,a['lane'],*moves[i]) for i,a in enumerate(g)])
  touch('End',[])
  assert_trial(n)
 p.click('#practice');seek(left['time_ms']/1000-.28);p.locator('#player').screenshot(path='.work/dual-hit.png')
 p.click('#practice')
 # Test both playable ends of an outward directional without counting it twice.
 for direction in ('left','right'):
  note=next(n for n in notes if n.get('width')==3 and n.get('direction')==direction)
  sign=1 if direction=='right' else -1
  t=note['time_ms']/1000
  for rail in (0,1,2,-1):
   play_at(t)
   lane=note['lane']+sign*rail
   touch('Start',[point(1,lane)])
   touch('Move',[point(1,lane,sign*29)])
   touch('End',[])
   assert_trial(int(rail!=-1))
 duo=next(g for g in pairs if len(g)==2 and all(m.get('duet') for m in g))
 knots=[[c for c in m['connections'] if not c.get('hidden')] for m in duo]
 play_at(duo[0]['time_ms']/1000)
 for j,both in enumerate(zip(*knots)):
  at=both[0]['time_ms']/1000
  if j:reach(at-.048)
  touch('Move' if j else 'Start',[point(i+1,n['lane']) for i,n in enumerate(both)])
  reach(at+.035)
 touch('End',[])
 assert_trial(sum(len(g) for g in knots))
 print('duet combo',p.inner_text('#comboValue'))
 assert int(p.inner_text('#comboValue'))==sum(len(g) for g in knots)
 tail=next(n for n in notes if n.get('end_flick'))
 play_at(tail['time_ms']/1000)
 touch('Start',[point(1,tail['lane'])])
 tail_path=[c for c in tail.get('connections',[]) if not c.get('hidden')]
 for c in tail_path[1:-1]:
  reach(c['time_ms']/1000-.045)
  touch('Move',[point(1,c['lane'])])
  reach(c['time_ms']/1000+.025)
 reach(tail['end_ms']/1000-.065)
 touch('Move',[point(1,tail['end_lane'])])
 touch('Move',[point(1,tail['end_lane'],0,-46)])
 touch('End',[])
 assert_trial(len(tail_path) or 2)
 normal=next(n for n in notes if n['type']=='long' and len(n.get('connections',[]))>5 and not n.get('end_flick'))
 play_at(normal['time_ms']/1000)
 key='sdfghjk'[normal['lane']]
 p.keyboard.down(key);reach(normal['end_ms']/1000+.04);p.keyboard.up(key)
 assert_trial(len([c for c in normal['connections'] if not c.get('hidden')]))
 p.click('#practice')
 print('errors',errors);assert not errors
 b.close()
