"""Exercise lane transparency, timing-invariant flow and adjustable cover in Chrome."""
from pathlib import Path
from playwright.sync_api import sync_playwright
import sys
ROOT=Path(__file__).resolve().parents[1]
with sync_playwright() as pw:
 b=pw.chromium.launch(channel='chrome',headless=True)
 p=b.new_page(viewport={'width':1440,'height':900},has_touch=True)
 p.set_default_timeout(5500)
 errors=[]
 p.on('pageerror',lambda e:errors.append(str(e)))
 p.add_init_script("""{
 const proto=CanvasRenderingContext2D.prototype;
 window.gems=[];
 const move=proto.translate, clear=proto.clearRect;
 proto.translate=function(x,y){if(this.canvas.id==='lane'&&x>0)gems.push([x,y]);return move.call(this,x,y)}
 proto.clearRect=function(...args){if(this.canvas.id==='lane')window.gems=[];return clear.apply(this,args)}
 }""")
 url=sys.argv[1] if len(sys.argv)>1 else (ROOT.parent/'邦多利谱面生成器.html').as_uri()
 if url.startswith('file:'):p.context.set_offline(True)
 p.goto(url,wait_until='networkidle')
 def seek(t):
  p.evaluate("""t=>{const s=document.getElementById('seek');s.value=t;s.dispatchEvent(new Event('input'));s.dispatchEvent(new Event('change'))}""",t)
 def setvalue(key,v):p.locator('#'+key).fill(str(v))
 def pixels():
  return p.evaluate("""()=>{
   const c=document.getElementById('lane'), g=c.getContext('2d'), w=c.width,h=c.height
   const bottom=h*.864, top=Math.min(h*.17,80), near=Math.min(w*.96,h*1.90), far=near*.32
   const sample=(x,y)=>Array.from(g.getImageData(Math.round(x),Math.round(y),1,1).data)
   let outside=[]
   for(const sign of [1,-1])for(let i=0;i<7;i++){
    const f=i*.019
    const border=(far+(near-far)*f)/2
    outside.push(sample(w/2+sign*(border+10),top+(bottom-top)*f)[3])
   }
   return [Math.max(...outside),sample(w/2,top+4)[3],sample(w/2,(top+bottom)/2)[3],sample(w/2,bottom)]
  }""")
 seek(10.607)
 p.screenshot(path=ROOT/'.work/v6-desktop.png')
 p.locator('#player').screenshot(path=ROOT/'.work/v6-arrows.png')
 seek(15.031)
 p.locator('#player').screenshot(path=ROOT/'.work/v6-contour.png')
 seek(.01)
 p.click('#settings')
 assert p.input_value('#cover')=='0'
 assert pixels()[0]==0 and pixels()[1]>210,pixels()
 for light in [0,10,25]:
  setvalue('light',light)
  for value in [0,25,68,100]:
   setvalue('cover',value)
   a,top,mid,line=pixels()
   assert a==0 and (top<4 if value else top>210) and (mid<4 if value>55 else mid>210),(light,value,pixels())
   assert min(line)>218,(value,line)
 setvalue('cover',0)
 counts=[]
 seek(10.607)
 combo=p.inner_text('#comboValue')
 for f in ['0.3','1','4']:
  setvalue('flow',f)
  counts.append(p.evaluate('window.gems.length'))
  assert p.inner_text('#flowOut')==f'{float(f):.1f}×'
  assert p.inner_text('#comboValue')==combo
 assert counts[0]>counts[1]>counts[2]>0,counts
 print('visible gems, slow to fast',counts,'combo',combo)
 setvalue('cover',47)
 p.locator('#player').screenshot(path=ROOT/'.work/v6-options.png')
 p.click('#resetView')
 assert (p.input_value('#cover'),p.input_value('#flow'))==('0','1')
 p.click('#hideOptions')
 for width,height in [(390,844),(320,640)]:
  p.set_viewport_size({'width':width,'height':height})
  p.wait_for_timeout(160)
  p.locator('#player').screenshot(path=ROOT/f'.work/v6-mobile-{width}.png')
  p.tap('#settings')
  for k in ('volume','hitVol','cover','flow'):
   p.locator('#'+k).scroll_into_view_if_needed()
   box=p.locator('#'+k).bounding_box()
   assert box['x']>=0 and box['x']+box['width']<=width
  p.tap('#hideOptions')
 assert not errors,errors
 print('light / cover matrix, reset, mobile OK')
 b.close()
