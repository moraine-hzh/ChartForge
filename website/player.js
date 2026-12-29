import {$,icons,time,toast} from './icons.js?v=10'
import {makeKit,trial} from './strike.js?v=10'
import {createCombo} from './combo.js?v=10'
const canvas=$('lane'), g=canvas.getContext('2d'), seek=$('seek')
const waveform=$('waveform'),pen=waveform.getContext('2d')
let peaks=[],lastProgress=-1,bars=[],longestBar=0
function summarize(audioBuffer){
 const samples=audioBuffer.getChannelData(0)
 const n=384,bin=samples.length/n,step=Math.max(1,Math.floor(bin/600))
 let peak=.0001
 const values=Array.from({length:n},(_,i)=>{
  let sum=0,count=0
  for(let j=Math.floor(i*bin);j<(i+1)*bin&&j<samples.length;j+=step){
   sum+=samples[j]*samples[j];count++
  }
  const v=Math.sqrt(sum/Math.max(1,count))
  peak=Math.max(peak,v)
  return v
 })
 return values.map(v=>v/peak)
}
function showWave(progress){
 const W=waveform.width,H=waveform.height
 const x=Math.floor(W*progress)
 if(!W||!H||x===lastProgress)return
 lastProgress=x
 pen.clearRect(0,0,W,H)
 const count=Math.min(peaks.length,Math.max(1,Math.floor(waveform.clientWidth/4)))
 if(!count){pen.fillStyle='#55565e';pen.fillRect(0,H/2-1,W,2);return}
 const step=W/count
 for(let i=0;i<count;i++){
  const v=peaks[Math.floor(i*peaks.length/count)]
  const size=Math.max(2,H*(.09+.85*v))
  pen.fillStyle=i*step<=x?'#ff7595':'#6d6e79'
  pen.fillRect(i*step,(H-size)*.5,Math.max(1,step*.59),size)
 }
}
let w,h,chart,ctx,musicGain,src,decoded,buffer,pending,playing=false,from=0,start=0,speed=1,flow=1,cover=0,offset=0,raf=0
let hits=[],index=0,clicks=true,worker=0,clickGain,active=0,loading=0,hitSound,near=0
const streak=createCombo()
let lastCount=-1,lastMiss=0,missUntil=0
const hands=trial(canvas,()=>({hits,ms:position()*1000-offset,speed,playing}),
 hit=>{if(playing&&clicks)hitSound(clickGain,hit,ctx.currentTime)},()=>{if(playing)draw()},streak)
const clamp=(v,min,max)=>Math.min(max,Math.max(v,min))
const palette={tap:['#8dfaff','#2db9ff','#316bff'],long:['#bbffb8','#3cf192','#00a579'],flick:['#ffb5eb','#ff5fbb','#cb3496'],slide:['#fff295','#ffb83b','#e36624']}
// Both volume controls feed the destination in parallel. Each playback gets
// a new hit bus so a seek can discard already scheduled hits immediately.
function outputBus(level){
 const bus=ctx.createGain()
 bus.gain.value=level
 bus.connect(ctx.destination)
 return bus
}
function setLevel(bus,level){
 if(!bus)return
 const gain=bus.gain,now=ctx.currentTime
 // Smooth rapid slider changes, reaching exact silence within 8 ms.
 const current=gain.value
 gain.cancelScheduledValues(now)
 gain.setValueAtTime(current,now)
 gain.linearRampToValueAtTime(level,now+.008)
}
function musicVolume(){
 setLevel(musicGain,+$('volume').value/100)
 $('volumeOut').textContent=$('volume').value+'%'
}
function hitVolume(){
 setLevel(clickGain,clicks?+$('hitVol').value/100:0)
 $('ticks').ariaPressed=String(clicks)
 $('hitVolOut').textContent=(clicks?'':'已静音 · ')+$('hitVol').value+'%'
}
function audio(){
 if(!ctx){
  ctx=new AudioContext({latencyHint:'interactive'})
  hitSound=makeKit(ctx)
  musicGain=outputBus(+$('volume').value/100)
 }
 return ctx
}
export async function prepare(blob){
 return audio().decodeAudioData(await blob.arrayBuffer())
}
export function mount(result,source,name,example=false){
 pause();active++;from=0;chart=result;buffer=source;decoded=null;pending=null
 if(source instanceof AudioBuffer)decoded=source
 $('song').textContent=name
 const m=chart.meta
 peaks=decoded?summarize(decoded):(m.waveform||[])
 lastProgress=-1
 $('badge').textContent=example?'示例 · SP':m.difficulty+({low:' · 低',mid:' · 中',high:' · 高'}[m.tier]||'')
 $('stats').textContent=Number(m.bpm.toFixed(2))+' BPM　'+m.judgement_points+' 音符'
 seek.max=m.duration_ms/1000;$('duration').textContent='/ '+time(+seek.max)
 hits=[];bars=[];longestBar=0
 for(const n of result.notes){
  if(n.type==='long'){
   bars.push(n);longestBar=Math.max(longestBar,n.end_ms-n.time_ms)
   n.path=n.connections||[{time_ms:n.time_ms,lane:n.lane},{time_ms:n.end_ms,lane:n.end_lane??n.lane}]
   n.points=[]
   for(const c of n.path)if(!c.hidden){
    const tail=c===n.path.at(-1),node=!tail&&c!==n.path[0]
    const hit={ms:c.time_ms,l:c.lane,k:c.flick||tail&&n.end_flick?'flick':'long',tail,node,parent:n}
    if(tail)n.tail=hit
    n.points.push(hit);hits.push(hit)
   }
  }else hits.push({ms:n.time_ms,l:n.lane,k:n.type,d:n.direction,width:n.width||1})
 }
 bars.sort((a,b)=>a.time_ms-b.time_ms)
 hits.sort((a,b)=>a.ms-b.ms)
 resetAttempt()
 draw()
}
function resetAttempt(){
 hands.reset()
 streak.reset(hits,from*1000-offset,from>.001)
 lastCount=-1;lastMiss=0;missUntil=0
 $('summary').hidden=true
}
function drawCombo(ms,atEnd){
 const manual=hands.enabled,now=performance.now()
 const count=manual?streak.current:atEnd?hits.length:!playing&&from===0?0:firstAt(hits,ms+.001,'ms')
 const display=$('combo'),value=$('comboValue')
 display.hidden=!manual&&!count||manual&&streak.finished
 if(manual&&lastMiss!==streak.misses){
  lastMiss=streak.misses;missUntil=now+370
 }
 const missed=manual&&now<missUntil
 if(display.classList.contains('miss')!==missed){
  display.classList.toggle('miss',missed)
  $('comboName').textContent=missed?'MISS':'COMBO'
 }
 if(count!==lastCount){
  value.textContent=count
  $('comboBest').hidden=!manual
  if(manual)$('comboBest').textContent='最高 '+streak.best
  if(playing&&count>lastCount&&value.animate&&!matchMedia('(prefers-reduced-motion: reduce)').matches){
   value.animate([{transform:'scale(1.12)'},{transform:'scale(1)'}],{duration:102,easing:'ease-out'})
  }
  lastCount=count
 }
 if(manual&&streak.finished&&$('summary').hidden){
  const full=!streak.partial&&streak.total>0&&streak.hits===streak.total&&!streak.misses
  $('finishTitle').textContent=full?'FULL COMBO':streak.partial?'本段结束':'试打结束'
  $('finishScore').textContent='最高连击 '+streak.best+'　命中 '+streak.hits+' / '+streak.total
  $('summary').classList.toggle('complete',full)
  $('summary').hidden=false
 }
}
// Read the hardware presentation clock on each frame. Never advance by frame count.
function position(){
 if(!playing)return from
 let presented=ctx.currentTime
 if(ctx.getOutputTimestamp){
  const stamp=ctx.getOutputTimestamp()
  if(stamp.contextTime>0&&stamp.performanceTime>0){
   presented=Math.min(ctx.currentTime,stamp.contextTime+Math.max(0,performance.now()-stamp.performanceTime)/1000)
  }
 }
 return clamp(from+(presented-start)*speed,from,+seek.max)
}
function schedule(){
 if(!playing||hands.enabled)return
 const horizon=ctx.currentTime+.14
 while(index<hits.length){
  const ms=hits[index].ms,first=index
  const when=start+(ms/1000-from)/speed
  if(when>horizon)break
  let accent=hits[index++]
  while(index<hits.length&&hits[index].ms-ms<.5){
   if(['flick','slide'].includes(hits[index].k))accent=hits[index]
   index++
  }
  if(when<ctx.currentTime-.015)continue
  if(index-first===2&&hits[first].k==='slide'&&hits[first+1].k==='slide'){
   hitSound(clickGain,hits[first],when,.86)
   hitSound(clickGain,hits[first+1],when,.86)
  }else hitSound(clickGain,accent,when,index-first>1?1.09:1)
 }
}
const touchPlayer=matchMedia('(pointer: coarse)')
function guardSeek(){
 const lock=playing&&hands.enabled&&touchPlayer.matches
 // Only change a lock we own. Loading audio also disables this control.
 if(lock===seek.parentElement.classList.contains('locked'))return
 seek.parentElement.classList.toggle('locked',lock)
 seek.disabled=lock
 seek.ariaLabel=lock?'试打中，暂停后可拖动进度':'播放进度'
 $('seekLock').hidden=!lock
}
touchPlayer.addEventListener('change',guardSeek)
function skin(){
 guardSeek()
 $('play').firstElementChild.dataset.i=playing?'pause':'play'
 $('play').ariaLabel=playing?'暂停':'播放';icons()
}
export function pause(){
 loading++;cancelAnimationFrame(raf);clearInterval(worker)
 from=position();playing=false
 if(src){src.onended=null;src.stop();src.disconnect();src=null}
 clickGain?.disconnect();clickGain=null;skin();draw()
}
async function play(){
 if(!chart)return
 const id=++loading,version=active
 try{
  await audio().resume()
  if(!decoded){
   pending ||= prepare(buffer)
   const result=await pending
   if(version!==active)return
   decoded=result
  }
  if(id!==loading||playing)return
  if(from>=Math.min(+seek.max,decoded.duration)-.003){from=0;resetAttempt()}
  src=ctx.createBufferSource();src.buffer=decoded;src.playbackRate.value=speed;src.connect(musicGain)
  clickGain=outputBus(clicks?+$('hitVol').value/100:0)
  start=ctx.currentTime+.065
  src.start(start,from)
  playing=true;skin()
  index=firstAt(hits,from*1000-.1,'ms')
  schedule();worker=setInterval(schedule,45)
  loop()
 }catch(err){pending=null;pause();toast('浏览器未能播放音频，请重新选择文件。')}
}
function loop(){
 if(!playing)return
 if(position()>=Math.min(+seek.max,decoded.duration)-.002){
  if(hands.enabled){hands.update(+seek.max*1000-offset,speed);streak.finish()}
  pause();from=+seek.max;draw();return
 }
 draw();raf=requestAnimationFrame(loop)
}
function jump(t){
 const was=playing
 pause();from=clamp(t,0,+seek.max);resetAttempt();draw();if(was)play()
}
function resize(){
 w=canvas.clientWidth;h=canvas.clientHeight
 near=hands.resize(w,h)
 const ratio=Math.min(devicePixelRatio||1,2)
 canvas.width=Math.round(w*ratio);canvas.height=Math.round(h*ratio);g.setTransform(ratio,0,0,ratio,0,0);draw()
 waveform.width=Math.round(waveform.clientWidth*ratio);waveform.height=Math.round(waveform.clientHeight*ratio)
 lastProgress=-1;showWave(position()/+seek.max)
}
function poly(pts,fill,stroke,line=1){
 g.beginPath();pts.forEach(([x,y],i)=>i?g.lineTo(x,y):g.moveTo(x,y));g.closePath()
 if(fill){g.fillStyle=fill;g.fill()}
 if(stroke){g.strokeStyle=stroke;g.lineWidth=line;g.stroke()}
}
function path(x,y,u,v,color,size=1){
 g.beginPath();g.moveTo(x,y);g.lineTo(u,v);g.strokeStyle=color;g.lineWidth=size;g.stroke()
}
function gem(x,y,size,type,dir,node,width=1){
 const [top,mid,low]=palette[type]
 const r=size*(node ? .20 : .395),hh=Math.max(2.4,Math.min(r*.30,h*.029)),b=hh*.52
 g.save();g.translate(x,y)
 g.shadowColor=mid;g.shadowBlur=3
 const gradient=g.createLinearGradient(0,-hh,0,hh)
 gradient.addColorStop(0,top);gradient.addColorStop(.46,mid);gradient.addColorStop(.52,low);gradient.addColorStop(1,mid)
 if(type==='slide'){
  // Keep the inward edge fixed. Extra rails extend in the swipe direction.
  g.scale(dir==='left'?-1:1,1)
  const a=hh*1.12,extra=(width-1)*size
  g.lineJoin='round'
  poly([[-r,-a*.68],[-r+b,-a],[extra+r*.43,-a],[extra+r*1.12,0],[extra+r*.43,a],[-r+b,a],[-r,a*.68]],
   gradient,'#fff6aa',1.3)
  g.shadowBlur=0
  for(let i=0;i<width;i++)for(const c of [-.42,.17]){
   const x=i*size+c*r
   poly([[x-.25*r,-a*.84],[x+.13*r,-a*.84],[x+.54*r,0],[x+.13*r,a*.84],
    [x-.25*r,a*.84],[x+.14*r,0]],'#fff','#9e4707',Math.max(.85,r*.052))
  }
  g.restore()
  return
 }
 poly([[-r+b,-hh],[r-b,-hh],[r,-hh+b],[r,hh-b],[r-b,hh],[-r+b,hh],[-r,hh-b],[-r,-hh+b]],gradient,top,1.4)
 g.shadowBlur=0
 path(-r+b,-hh*.55,r-b,-hh*.55,'#ffffffc5',Math.max(1,hh*.22))
 if(type==='flick'){
  g.translate(0,-hh*.9)
  g.scale(1.12,1.12)
  for(const dy of [0,-.98*hh]){
   poly([[-1.15*hh,dy],[0,dy-hh],[1.15*hh,dy],[1.15*hh,dy+.61*hh],[0,dy-.25*hh],[-1.15*hh,dy+.61*hh]],'#fff',low,1)
  }
 }
 g.restore()
}
// Seeking a long chart should cost roughly as much as replaying its opening.
function firstAt(items,needle,key){
 let lo=0,hi=items.length
 while(lo<hi){const mid=(lo+hi)>>1;if(items[mid][key]<needle)lo=mid+1;else hi=mid}
 return lo
}
function draw(){
 if(!w||!h||!chart)return
 const sec=position(),ms=sec*1000-offset,travel=1550/flow
 seek.value=sec;showWave(sec/Number(seek.max));$('now').textContent=time(sec)
 const top=Math.min(h*.17,80),bottom=h*.864,far=near*.32
 const height=bottom-top
 const W=p=>far+(near-far)*p,X=(l,p)=>w*.5+(l-3)*W(p)/7,Y=p=>top+p*height
 const P=t=>Math.pow(clamp(1-(t-ms)/travel,0,1),1.46)
 if(hands.enabled&&playing)hands.update(ms,speed)
 drawCombo(ms,sec>=+seek.max)
 g.clearRect(0,0,w,h)
 const slope=1.0+(h-bottom)/height
 for(let i=0;i<7;i++){
  const u=i-.5,v=i+.5
  poly([[X(u,0),top],[X(v,0),top],[X(v,slope),h],[X(u,slope),h]],i%2?'#14151ae8':'#191a20ec')
 }
 for(let i=0;i<8;i++)path(X(i-.5,0),top,X(i-.5,slope),h,i%7?'#50515c':'#aaaabb',i%7?1:2)
 const m=chart.meta,step=60000/m.bpm
 for(let j=Math.ceil((ms-m.offset_ms)/step);j*step+m.offset_ms<=ms+travel;j++){
  const p=P(m.offset_ms+j*step)
  path(X(-.5,p),Y(p),X(6.5,p),Y(p),(j-m.bar_start_mod)%4===0?'#ffffff40':'#ffffff17')
 }
 path(X(-.5,1),bottom,X(6.5,1),bottom,'#f6f5ff',3)
 // Brief local contact, with no permanent targets on the judgement line.
 const unit=near/7
 function pulse(hit,age){
  const swipe=hit.k==='flick'||hit.k==='slide'
  const life=swipe?146:hit.tail?80:107
  if(age<0||age>=life)return
  const p=age/life,fade=(1-p)**1.55,x=X(hit.l,1)
  const high=Math.min(60,unit*.65),mid=palette[hit.k][1]
  const taper=g.createLinearGradient(0,bottom,0,bottom-high)
  taper.addColorStop(0,mid);taper.addColorStop(1,'#00000000')
  g.save();g.globalAlpha=fade*(hit.node ? .26 : .60)
  g.fillStyle=taper;g.fillRect(x-unit*.46,bottom-high,unit*.92,high)
  g.globalAlpha=fade;g.shadowColor=mid;g.shadowBlur=8
  const half=unit*(.39+.06*p)
  path(x-half,bottom,x+half,bottom,mid,hit.tail?5:7)
  path(x-half,bottom,x+half,bottom,'#fff',3)
  if(swipe){
   const sign=hit.d==='left'?-1:1
   const dx=hit.k==='slide'?unit*.42*sign:0,dy=hit.k==='flick'?-high*.78:-3
   path(x+dx*p*.45,bottom-3+dy*p*.45,x+dx*(.5+p*.5),bottom-3+dy*(.5+p*.5),'#fff',2.5)
  }
  g.restore()
 }
 const visible=[]
 for(let j=firstAt(bars,ms-longestBar,'time_ms');j<bars.length;j++){
  const n=bars[j]
  if(n.time_ms>ms+travel)break
  if(n.end_ms<ms||hands.enabled&&hands.used.has(n.tail))continue
  for(let i=1;i<n.path.length;i++){
   const a=n.path[i-1],b=n.path[i],span=b.time_ms-a.time_ms
   if(a.time_ms>ms+travel||b.time_ms<ms)continue
   const point=t=>{
    const p=P(t),l=a.lane+(b.lane-a.lane)*(t-a.time_ms)/span
    return [X(l,p),Y(p),W(p)/7*.28]
   }
   const [x,y,r]=point(Math.max(a.time_ms,ms)),[xx,yy,rr]=point(Math.min(b.time_ms,ms+travel))
   poly([[x-r,y],[xx-rr,yy],[xx+rr,yy],[x+r,y]],'#11d98293')
   path(x-r,y,xx-rr,yy,'#71f9b4',1.4)
   path(x+r,y,xx+rr,yy,'#71f9b4',1.4)
   path(x,y,xx,yy,'#a6ffde9f',2)
   if(a.time_ms<ms&&b.time_ms>ms){
    if(!hands.enabled||hands.holding(n)){
     g.save();g.shadowColor='#40ef9f';g.shadowBlur=9
     path(x-r,y,x+r,y,'#baffdb',6);g.restore()
     visible.push([x,y,r/.28,'long',null,false])
    }
   }
  }
 }
 let prev
 const flashes=[]
 for(let i=firstAt(hits,ms-150*speed,'ms');i<hits.length;i++){
  const hit=hits[i]
  if(hands.enabled&&hands.used.has(hit))continue
  if(hit.ms>ms+travel)break
  const p=P(hit.ms),x=X(hit.l,p),y=Y(p)
  if(hit.ms<ms){
   if(!hands.enabled)flashes.push(hit)
   continue
  }
  if(prev&&Math.abs(prev.ms-hit.ms)<.5)path(prev.x,y,x,y,'#ebefffd0',2)
  prev={ms:hit.ms,x};visible.push([x,y,W(p)/7,hit.k,hit.d,hit.node,hit.width])
 }
 visible.reverse().forEach(n=>gem(...n))
 // Erase only the gameplay layer. Transparent pixels reveal the exact scene,
 // including custom images. Keep the judgement line and feedback readable.
 if(cover>0){
  const edge=top+cover*(height-2),fade=Math.min(height*.038,edge-top)
  g.save()
  g.globalCompositeOperation='destination-out'
  const mask=g.createLinearGradient(0,edge-fade,0,edge)
  mask.addColorStop(0,'#000');mask.addColorStop(1,'#0000')
  g.fillStyle=mask;g.fillRect(0,0,w,edge)
  g.restore()
 }
 for(const hit of flashes)pulse(hit,(ms-hit.ms)/speed)
 if(hands.enabled)hands.paint(g,X,bottom,unit,pulse)
}
$('play').onclick=()=>playing?pause():play()
// A recent two-finger gesture can suppress the browser's synthetic click.
// Accept a stationary tap that began and ended on the pause button itself.
let pauseFinger=null
$('play').addEventListener('touchstart',e=>{
 if(playing&&hands.enabled&&e.changedTouches.length===1)pauseFinger=e.changedTouches[0]
},{passive:true})
$('play').addEventListener('touchcancel',()=>{pauseFinger=null})
$('play').addEventListener('touchend',e=>{
 const start=pauseFinger
 pauseFinger=null
 if(!start||!e.cancelable||!playing||!hands.enabled)return
 const t=Array.from(e.changedTouches).find(a=>a.identifier===start.identifier)
 if(!t)return
 e.preventDefault()
 const b=$('play').getBoundingClientRect()
 if(Math.hypot(t.clientX-start.clientX,t.clientY-start.clientY)<12&&
    t.clientX>=b.left&&t.clientX<=b.right&&t.clientY>=b.top&&t.clientY<=b.bottom)pause()
},{passive:false})
$('rewind').onclick=()=>jump(0)
let resume=false
seek.oninput=()=>{const t=Number(seek.value);if(playing){resume=true;pause()}from=t;resetAttempt();draw()}
seek.onchange=()=>{if(resume){resume=false;play()}}
$('speed').onclick=()=>{const was=playing;pause();speed=({1:1.25,1.25:1.5,1.5:.5,.5:.75,.75:1})[speed];$('speed').textContent=(speed===1?'1.0':speed)+'×';if(was)play()}
$('ticks').onclick=()=>{clicks=!clicks;hitVolume();toast(clicks?'已开启打击音':'已关闭打击音')}
$('practice').onclick=()=>{
 const was=playing
 pause();hands.toggle();resetAttempt()
 $('practice').ariaPressed=String(hands.enabled)
 $('playMode').textContent=hands.enabled?'自动演示':'试打'
 $('liveText').textContent=hands.enabled?'试打模式':'实时预览'
 draw()
 if(hands.enabled)toast(touchPlayer.matches?'点击轨道试打，暂停后可拖动进度':'按播放后，点击轨道或用 S D F G H J K 试打')
 if(was)play()
}
$('settings').onclick=()=>$('options').hidden=!$('options').hidden
$('hideOptions').onclick=()=>$('options').hidden=true
function settings(){
 flow=Number($('flow').value);offset=Number($('offset').value)
 cover=Number($('cover').value)/100
 $('coverOut').textContent=$('cover').value+'%'
 $('flowOut').textContent=flow.toFixed(1)+'×'
 $('offsetOut').textContent=(offset>0?'+':'')+offset+' ms'
 const light=Number($('light').value)
 $('scene').hidden=!light;$('scene').style.opacity=light/100;$('lightOut').textContent=light?light+'%':'纯灰'
 draw()
}
$('volume').oninput=musicVolume
$('hitVol').oninput=hitVolume
for(const name of ['flow','cover','offset','light'])$(name).oninput=settings
$('resetView').onclick=()=>{
 for(const field of $('options').querySelectorAll('input'))field.value=field.defaultValue
 clicks=true;musicVolume();hitVolume();settings()
}
$('full').onclick=async()=>{
 const p=$('player')
 if(document.fullscreenElement)await document.exitFullscreen()
 else if(p.classList.contains('expand'))p.classList.remove('expand')
 else try{await p.requestFullscreen()}catch{p.classList.add('expand')}
}
document.addEventListener('keydown',e=>{
 if(document.querySelector('dialog[open]')||e.target.matches('input,textarea,select')||e.ctrlKey||e.metaKey)return
 if(e.code==='Escape'){$('player').classList.remove('expand');$('options').hidden=true}
 if(e.code==='Space'){e.preventDefault();if(!e.repeat)$('play').click()}
 if(e.key==='ArrowRight'||e.key==='ArrowLeft'){e.preventDefault();jump(position()+(e.key==='ArrowLeft'?-3:3))}
})
new ResizeObserver(resize).observe(canvas)
new ResizeObserver(resize).observe(waveform)
