import {gestureModel} from './weights.js?v=10'
const model=gestureModel.voices
const clip=(x,a,b)=>Math.max(a,Math.min(b,x))

// Compare like beats across the surrounding bars. Let the middle register
// carry a phrase even when the bass plays the same pattern underneath it.
export function hearVoices(track,recipe){
 const by=new Map(track.raw.map(p=>[p.tick,p]))
 const focus=new Map(recipe.sections.map(s=>[s.id,s.focus]))
 let lastAir=-100
 const raw=track.raw.map(p=>{
  const t=p.tick,before=by.get(t-2)
  const voiced=p.voice>.36&&p.tone>0
  const step=voiced&&before?.voice>.34?Math.abs(p.tone-before.tone):0
  const turn=step>=2&&step<20?Math.min(1,step*.25):0
  const entrance=voiced&&(!before||before.voice<.26)
  const line=clip(.76*p.voice+.5*turn+(entrance?.4:0)+.19*p.sustain,0,1.35)
  const repeat=[-16,-8,-4,4,8,16].filter(j=>{
   const r=by.get(t+j)
   return r&&r.kick>.31&&Math.abs(r.v-p.v)<Math.max(.35,p.v*.48)
  }).length
  const drum=.86*p.kick+.14*p.drum
  const f=focus.get(p.id)
  const backing=repeat>=2&&drum>.34&&line<.64&&p.phase!==0&&f!=='rhythm'
  const lead=voiced?p.tone:p.pitch
  // Ignore a repeated accompaniment pulse under a continuing or entering
  // pitched phrase. At most one omitted pulse per bar, never the downbeat.
  const after=by.get(t+2)
  const air=backing&&!(p.tick%2)&&t-lastAir>=26&&p.echo<.27&&
   Math.max(before?.voice||0,after?.voice||0)>.62&&
   (before?.sustain>.55||after?.v>.68)&&(p.phase%4===2||p.v<1.18||repeat>=4)
  if(air)lastAir=t
  return {...p,drum,line,turn,pitch:lead,backing,air,
   sustain:Math.min(1,.72*p.sustain+.28*p.voice),
   voiceBias:.96*turn+.64*line+.28*Number(entrance)-.88*Number(backing)}
 })
 return {...track,raw}
}

// Budgets are deliberately pooled across neighbouring tiers: a tiny high
// tier should not reverse the difficulty ladder. Spend the extra notes on
// musical fills. A bar without a supported figure can have no sixteenths.
export function voiceLimit(group,recipe,drive){
 const {difficulty,tier}=recipe
 const prior=model[difficulty+tier]
 const ratio=.8*({low:.13,mid:.28,high:.385})[tier]+.2*prior.rapid
 const strength=group.filter(p=>p.tick%2&&!p.reserved&&(p.v>.48||p.turn&&p.voice>.53)).length
 const line=group.reduce((s,p)=>s+p.line,0)/Math.max(group.length,1)
 const focus=group[0].focus
 const role=focus==='rhythm'?.55:focus==='sustain'?-.86:0
 const rate=ratio*(.68+drive*.72)+.018*Math.min(4,strength)-.14*Math.max(0,line-.6)
 const target=8*rate/(2-rate)+role+(tier==='high'&&strength>=3?.42:0)
 const limit={low:1,mid:3,high:4}[tier]
 return clip(Math.round(target+.15),0,limit)
}

function duetScore(a,b,p,by,recipe,bpm){
 const hit=t=>!by.get(t)?.air&&by.get(t)?.v>.45
 const density=(t,sign)=>{
  let n=0
  for(let j=3;j<=8;j++)if(hit(t+j*sign))n++
  return n/6
 }
 const x=[1,recipe.tier==='mid',recipe.tier==='high',recipe.difficulty==='SPECIAL',(bpm-160)/60,
   p.phase===0,p.phase%4===0,p.phase>=8,b-a>=6,b-a>=8,b-a>=12,
   hit(a-1),hit(a-2),hit(a-4),hit(b+1),hit(b+2),density(a,-1),density(b,1)]
 const z=model.pair.reduce((s,w,i)=>s+w*x[i],0)
 return 1/(1+Math.exp(-z))
}

// Convert a rising pitch into one held gesture. Give the release its own
// target only when the audio comes back down. Small oscillations stay flat.
function soloSections(track,by,recipe,rapid){
 const step=track.grid.beat/4
 const tick=t=>Math.round((t-track.grid.origin)/step)
 const gap=Math.ceil(Math.max(.155,(rapid+2)/1000)/step)
 const result=[]
 for(const bend of track.bends||[]){
  const a=tick(bend.start),b=tick(bend.end),p=by.get(a),end=by.get(b)
  if(!p||!end||b-a<gap*2||p.s<.06||result.length&&a-result.at(-1).b<12)continue
  const top=clip(tick(bend.peak),a+gap,b-gap)
  const h=bend.amount>=2.7?0:Number(p.pitch>=19),start=h?4:0
  const height=bend.amount>=2.7&&top-a>=2*gap?2:1
  const release=bend.fall!=null?clip(tick(bend.fall),top+gap,b):b
  const points=[[a,start]]
  const rise=tick(bend.rise)
  if(rise>=a+gap&&top-rise>=gap)points.push([rise,start])
  points.push([top,start+height])
  const high=tick(bend.high)
  if(bend.fall!==null&&high>=top+gap&&release-high>=gap)points.push([high,start+height])
  if(bend.fall!==null&&b-release>=gap)points.push([release,start])
  points.push([b,bend.fall===null?start+height:start])
  if(points.some(([k])=>!by.has(k)))continue
  const path=[]
  for(const [k,lane] of points){
   const time_ms=by.get(k).s*1000,prev=path.at(-1)
   if(recipe.difficulty==='SPECIAL'&&prev&&prev.lane!==lane){
    for(const u of [.25,.5,.75])path.push({time_ms:prev.time_ms+(time_ms-prev.time_ms)*u,
     lane:prev.lane+(lane-prev.lane)*u*u*(3-2*u),hidden:true})
   }
   path.push({time_ms,lane})
  }
  const notes=[{type:'long',lane:start,hand:h,time_ms:p.s*1000,connections:path,
   end_ms:end.s*1000,end_lane:path.at(-1).lane,bend:true}]
  // Optional punctuation in the free hand. Do not trace the drum loop.
  for(let j=a+gap;j<=b-gap;j++){
   const q=by.get(j)
   if(!q||q.phase%4||q.air||q.v<.82||q.backing||points.some(([t])=>Math.abs(t-j)<gap))continue
   notes.push({type:'tap',hand:1-h,lane:h?1:5,time_ms:q.s*1000})
  }
  result.push({a,b,p,end,notes})
 }
 return result
}

// Plan two simultaneous holds before placing taps. No stray attack can
// consume a third hand while these voices overlap. Keep clearance at both ends.
export function duetSections(track,selected,recipe,rapid){
 const {difficulty,tier}=recipe,{beat,bpm}=track.grid,ms=beat*250
 const shape=model[difficulty],prior=model[difficulty+tier]
 const by=new Map(track.raw.map(p=>[p.tick,p]))
 const options=[],minGap=Math.max(rapid+2,148)
 const clean=Math.ceil(minGap/ms)-1
 const solos=soloSections(track,by,recipe,rapid)
 for(const p of selected){
  if(ms<67||selected.length<10)break
  if(p.s<1.1||p.tick%2||p.v<.54||p.backing||p.focus==='rhythm'||p.level<.27)continue
  const a=p.tick
  for(const len of (tier==='low'?[4,6,8]:[4,6,8,10,12])){
   const b=a+len,end=by.get(b)
   if(solos.some(s=>b>=s.a-6&&a<=s.b+6))continue
   if(len*ms<320||len*ms>1430||!end||end.s>track.summary.duration-.34)continue
   if(end.air||end.v<.26&&end.floor>p.floor*.68)continue
   let voice=0,body=0,hard=0,stable=0,turn=0
   const targets=[]
   for(let j=0;j<len;j++){
    const q=by.get(a+j)
    if(!q||q.level<.13||q.floor<.055){hard=100;break}
    body+=Math.min(1,q.floor/Math.max(.18,p.level))
    voice+=q.voice;stable+=q.sustain
    if(j%2&&q.v>1.35)hard++
    if(j>0&&j%2===0&&!q.air){
     turn+=q.turn
     targets.push({j,q,value:.7*q.turn+.42*q.line+.4*Math.min(2,q.v)+.23*q.echo+.22*Number(q.phase%4===0)})
    }
   }
   if(hard||body/len<.245||voice/len<.34||stable/len<.23)continue
   const z=duetScore(a,b,p,by,recipe,bpm)
   // Prefer a resolving phrase with a pitched body, not a loud isolated kick.
   const score=1.9*z+1.35*voice/len+.8*body/len+.69*stable/len+.3*Math.min(turn,2)+
     .34*Math.min(1.5,p.v)+.2*Math.min(1.5,end.v)+.16*p.echo+.14*Number(p.phase%4===0)+
     (p.focus==='sustain'?.6:0)+(len<8?shape.short:1-shape.short)*.48
   if(score<2.45)continue
   options.push({score,a,b,p,end,targets})
  }
 }
 const phrases=[]
 const count=Math.round(track.summary.duration/(4*beat)*(.065+prior.duets)*({low:.69,mid:.94,high:1.12})[tier])
 for(const o of options.sort((a,b)=>b.score-a.score)){
  if(phrases.length>=count)break
  if(phrases.some(r=>Math.abs(r.a-o.a)<(tier==='low'?60:44)))continue
  phrases.push(o)
 }
 if(!phrases.length&&!solos.length)return selected
 const sections=phrases.concat(solos)
 const result=selected.filter(q=>!sections.some(o=>q.tick>=o.a-clean&&q.tick<=o.b+clean))
 for(const {p,end,notes} of solos){
  result.push({...p,value:1,duet:notes,legato:true,kind:'duet'},{...end,legato:true,kind:'duetEnd'})
 }
 const spacing=Math.ceil(minGap/ms)
 for(const [id,{p,end,a,b,targets}] of phrases.entries()){
  // Mirror a swell, move together on a rise, or anchor one sustained side.
  // All visible knots use one-lane steps. An early release leaves silence.
  const change=(end.pitch||p.pitch)-p.pitch
  const mode=(id*.618+(p.phase%8)*.061+.055)%1
  const motion=mode<shape.mirror+.12?'mirror':mode<shape.mirror+shape.parallel+.22?'parallel':'anchor'
  const signs=motion==='mirror'?[1,-1]:motion==='parallel'?(change<0?[-1,-1]:[1,1]):[id%2?-1:0,id%2?0:1]
  const spots=[]
  for(const s of targets.sort((x,y)=>y.value-x.value)){
   if(spots.length>=(tier==='low'?1:tier==='high'?3:2)||s.value<.49)break
   if(s.j<spacing||b-a-s.j<spacing||spots.some(k=>Math.abs(s.j-k)<spacing))continue
   spots.push(s.j)
  }
  spots.sort((x,y)=>x-y)
  const early=tier!=='low'&&spots.length&&spots.at(-1)>=4&&(id*.382+.72)%1>1-shape.stagger
  const paths=[0,1].map(h=>{
   const slope=signs[h],home=h?5:1
   // A pedal tone can stay pressed without echoing each turn on the lead.
   const knots=!slope?[b-a]:early&&h===Number(change<0)?spots:[...spots,b-a]
   const start=home-(knots.length>=2?slope:0)
   const path=[{time_ms:p.s*1000,lane:start}]
   let lane=start
   for(const [i,j] of knots.entries()){
    if(slope){
     if(!i)lane+=slope
     else if(i===1&&knots.length>2&&motion!=='mirror')lane+=slope
     else if(i===knots.length-1)lane-=slope
    }
    const prev=path.at(-1),time_ms=by.get(a+j).s*1000
    if(difficulty==='SPECIAL'&&prev.lane!==lane&&time_ms-prev.time_ms>180){
     for(const u of [.25,.5,.75])path.push({time_ms:prev.time_ms+(time_ms-prev.time_ms)*u,
       lane:prev.lane+(lane-prev.lane)*u*u*(3-2*u),hidden:true})
    }
    path.push({time_ms,lane})
   }
   return {type:'long',hand:h,time_ms:p.s*1000,lane:start,end_ms:path.at(-1).time_ms,
    end_lane:lane,connections:path,duet:true}
  })
  result.push({...p,duet:paths,legato:true,kind:'duet'},{...end,legato:true,kind:'duetEnd'})
 }
 return result.sort((a,b)=>a.tick-b.tick)
}
