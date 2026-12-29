import {kitPCM} from './kit.js?v=10'

// Ready buffers avoid a network or decode wait on the first tap. A green
// head, checkpoint and release reuse the tap sample at different gains.
export function makeKit(ctx){
 const bank={}
 for(const [name,bytes] of Object.entries(kitPCM)){
  const binary=atob(bytes)
  const buf=ctx.createBuffer(1,binary.length/2,32000)
  const samples=buf.getChannelData(0)
  for(let i=0;i<samples.length;i++){
   const x=binary.charCodeAt(2*i)+256*binary.charCodeAt(2*i+1)
   samples[i]=(x>=32768?x-65536:x)/32768
  }
  bank[name]=buf
 }
 const recent=new WeakMap()
 return (dest,hit,when,level=1)=>{
  const node=ctx.createBufferSource(),gain=ctx.createGain()
  const type=hit.k==='long'?'tap':hit.k
  node.buffer=bank[type]
  // Two real fingers may land almost together. Balance their actual
  // transients without merging the two judgements.
  const prev=recent.get(dest)
  const paired=prev&&Math.abs(when-prev.when)<.024
  if(paired)prev.gain.gain.value*=.67
  const amount=hit.node ? .52 : hit.tail&&hit.k==='long' ? .70 : type==='slide' ? 1.10 : type==='flick' ? .91 : .93
  gain.gain.value=level*amount*(paired?.67:1)
  recent.set(dest,{gain,when})
  node.connect(gain)
  if(type==='slide'&&ctx.createStereoPanner){
   const pan=ctx.createStereoPanner()
   const sign=hit.d==='left'?-1:1
   pan.pan.setValueAtTime(sign*.22,when)
   pan.pan.linearRampToValueAtTime(sign*.60,when+.032)
   gain.connect(pan);pan.connect(dest)
  }else gain.connect(dest)
  node.start(when)
 }
}

const letters='SDFGHJK'
const laneKeys=[...letters].map(c=>'Key'+c)
const skip=e=>e.target.matches('input:not(#seek),textarea,select')||document.querySelector('dialog[open]')||e.metaKey||e.ctrlKey||e.altKey

export function trial(canvas,read,playHit,redraw,combo){
 const fingers=new Map(),used=combo.handled,effects=[]
 const touch=matchMedia('(any-pointer: coarse)')
 // Measure the judgement line once for both the renderer and input.
 // On touch screens, use more of the sides but keep room to flick out.
 let span=0,swipe=9
 function resize(w,h){
  const compact=Math.min(w*.927,h*1.65)
  span=touch.matches||navigator.maxTouchPoints>0?Math.min(w*.96,h*1.90):compact
  // A wider target should not demand a longer swipe.
  swipe=Math.min(20,Math.max(9,compact/7*.18))
  return span
 }
 let enabled=false
 const reset=()=>{fingers.clear();effects.length=0}
 function strike(h,delta){
  const {ms,speed,playing}=read()
  if(!playing||!combo.accept(h,ms,speed))return
  effects.push({...h,delta,at:performance.now()})
  playHit(h);if(delta!==null)redraw()
 }
 function down(id,pos,x,y,keyboard){
  const {hits,ms,speed,playing}=read()
  if(!enabled||!playing||fingers.has(id))return
  let best=null,score=Infinity
  for(const h of hits){
   const d=(h.ms-ms)/speed
   if(d < -115)continue
   if(d > 115)break
   if(used.has(h)||h.tail||h.node)continue
   const reach=h.k==='slide'?(h.width||1)-1:0
   const along=(pos-h.l)*(h.d==='left'?-1:1)
   const distance=Math.max(0,-along,along-reach)
   if(distance>(keyboard ? .49 : .71))continue
   const cost=Math.abs(d)+distance*55
   if(cost<score){score=cost;best=h}
  }
  const f={x,y,pos,keyboard}
  fingers.set(id,f)
  if(!best){redraw();return}
  if(!keyboard&&['slide','flick'].includes(best.k))f.pending=best
  else{
   if(best.parent)f.hold=best.parent
   strike(best,(ms-best.ms)/speed)
  }
 }
 function move(id,x,y){
  const f=fingers.get(id)
  if(!f||!read().playing)return
  f.pos=lane(x)
  const {ms,speed}=read(),dx=x-f.x,dy=y-f.y
  const h=f.pending||f.hold?.tail
  if(!h||used.has(h))return
  if(Math.abs(ms-h.ms)>140*speed){
   if(f.hold){f.x=x;f.y=y}
   return
  }
  // A turning hold can travel several lanes before its tail. A horizontal
  // approach isn't part of the final upward stroke. Re-anchor on arrival.
  const dist=swipe
  if(f.hold&&h.k==='flick'&&Math.abs(dx)>dist&&Math.abs(dy)<dist){
   f.x=x;f.y=y;return
  }
  const good=h.k==='flick'?(-dy>=dist&&-dy>.65*Math.abs(dx)):
    h.k==='slide'&&Math.abs(dx)>=dist&&Math.abs(dx)>.65*Math.abs(dy)&&(h.d==='left'?dx<0:dx>0)
  if(good&&(!f.hold||(Math.abs(f.pos-h.l)<1.05&&f.hold.points.every(p=>!p.node||used.has(p))))){strike(h,(ms-h.ms)/speed);f.pending=f.hold=null}
  else if(f.hold&&Math.abs(ms-h.ms)>80*speed&&Math.abs(dx)>Math.abs(dy)){f.x=x;f.y=y}
 }
 function lift(id,release=true){
  const f=fingers.get(id)
  if(!f)return
  fingers.delete(id)
  if(!read().playing)return
  const {ms,speed}=read(),h=f.hold?.tail
  if(release&&h&&f.hold.points.every(p=>!p.node||used.has(p))&&!used.has(h)&&(f.keyboard||h.k==='long'&&Math.abs(f.pos-h.l)<.95)&&Math.abs(ms-h.ms)<=115*speed)
   strike(h,(ms-h.ms)/speed)
  else if(h&&!used.has(h))combo.miss(h)
  redraw()
 }
 function lane(x){return 3+(x-canvas.getBoundingClientRect().left-canvas.clientWidth/2)*7/span}
 canvas.addEventListener('pointerdown',e=>{
  if(!enabled||!span||e.button!==0||!read().playing)return
  const pos=lane(e.clientX)
  if(pos<-.8||pos>6.8||e.clientY-canvas.getBoundingClientRect().top<canvas.clientHeight*.48)return
  e.preventDefault();canvas.setPointerCapture(e.pointerId)
  down(e.pointerId,pos,e.clientX,e.clientY,false)
 })
 canvas.addEventListener('pointermove',e=>move(e.pointerId,e.clientX,e.clientY))
 canvas.addEventListener('pointerup',e=>{move(e.pointerId,e.clientX,e.clientY);lift(e.pointerId)})
 for(const event of ['pointercancel','lostpointercapture'])canvas.addEventListener(event,e=>lift(e.pointerId,false))
 document.addEventListener('keydown',e=>{
  const l=laneKeys.indexOf(e.code)
  if(!enabled||l<0||skip(e)||!read().playing)return
  e.preventDefault()
  if(!e.repeat)down(e.code,l,0,0,true)
 })
 document.addEventListener('keyup',e=>lift(e.code))
 window.addEventListener('blur',()=>fingers.clear())
 return {
  get enabled(){return enabled},
  toggle(){enabled=!enabled;reset();canvas.classList.toggle('manual',enabled)},
  reset,used,resize,
  holding:n=>[...fingers.values()].some(f=>f.hold===n),
  update(ms,speed){
   for(const f of fingers.values()){
    if(!f.hold)continue
    for(const h of f.hold.points){
     if(!h.node&&!h.tail||used.has(h)||h.ms>ms)continue
     if(ms-h.ms>140*speed){f.hold=null;break}
     if(!f.keyboard&&(Math.abs(h.l-f.pos)>.97||h.k==='flick'))break
     strike(h,null)
     if(h.tail){f.hold=null;break}
    }
   }
   combo.advance(ms,speed)
  },
  paint(g,X,base,unit,pulse){
   const now=performance.now()
   while(effects.length&&now-effects[0].at>200)effects.shift()
   g.save();g.textAlign='center';g.textBaseline='middle'
   const font=Math.min(14,unit*.3,base*.05)
   g.font='600 '+font+'px system-ui'
   for(let i=0;i<7;i++){
    const active=[...fingers.values()].some(f=>Math.round(f.pos)===i)
    if(effects.some(e=>e.delta!==null&&Math.round(e.l)===i&&now-e.at<170))continue
    g.fillStyle=active?'#fff':'#b2b3c4'
    g.fillText(letters[i],X(i,1),base+base*.095)
    if(active){g.fillStyle='#c9ddff28';g.fillRect(X(i,1)-unit*.46,base-unit*.21,unit*.92,unit*.21)}
   }
   for(const e of effects){
    const dt=now-e.at
    pulse(e,dt)
    if(e.delta===null)continue
    g.globalAlpha=Math.min(1,(200-dt)/85)
    g.fillStyle=Math.abs(e.delta)<46?'#aefff3':'#ffe8a3'
    g.fillText(Math.abs(e.delta)<46?'准':e.delta<0?'早':'晚',X(e.l,1),base+base*.095)
   }
   g.restore()
  }
 }
}
