import {accentWeights} from './accent-weights.js?v=10'

const clip=(x,a,b)=>Math.max(a,Math.min(b,x))
const sum=(a,f)=>a.reduce((s,p)=>s+f(p),0)
const swipe=n=>n.type==='slide'||n.type==='flick'
const knots=n=>n.connections?.filter(p=>!p.hidden)||
 [{time_ms:n.time_ms,lane:n.lane},{time_ms:n.end_ms,lane:n.end_lane}]

// Read the mix in phrases. Ranking inside the song matters on compressed
// masters. Partial bars, long gaps and an unchanging loop cannot create peaks.
function dynamics(bars,sections,high){
 const frames=[]
 for(const [id,ps] of bars){
  const hits=ps.filter(p=>!p.air&&!p.backing&&(p.v>.39||p.turn>.4&&p.voice>.45))
  const body=sum(ps,p=>Math.min(1.32,p.level)*.33+Math.min(1.1,p.floor)*.13)/16
  const detail=sum(ps,p=>Math.min(1.9,p.v)*.285+.105*p.drum+.11*p.bright+
   .07*p.turn*p.voice+.04*Math.min(1,p.voice))/16
  const score=body+detail+.09*hits.length/16
  frames.push({id,score,valid:ps.length>=13&&body>.10&&hits.length>=4,
   density:sections.get(ps[0].id)?.density??1})
 }
 const result=new Map()
 const window=(f,weights)=>{
  let w=0,s=0
  for(const [j,v] of weights.entries()){
   const a=frames[f+j-2]
   if(!a?.valid||a.id!==frames[f].id+j-2)continue
   s+=v*a.score;w+=v
  }
  return s/(w||1)
 }
 const scores=frames.map((a,i)=>a.valid?window(i,[1,2,3,2,1]):null)
 const ranks=scores.filter(x=>x!==null).sort((a,b)=>a-b)
 if(ranks.length<6)return result
 const q=u=>ranks[Math.floor((ranks.length-1)*u)]
 const spread=q(.9)-q(.1)
 // Soft knees keep one loud attack or a silent interlude from setting
 // the reference for every chorus on either side.
 const floor=Math.max(.024,spread*.14)
 const weight=clip((spread-.009)/.037,0,1)
 if(!weight)return result
 const heat=frames.map((a,i)=>{
  if(!a.valid)return 0
  const level=.73*scores[i]+.27*a.score
  const delta=level-q(.5)
  const range=delta>0?q(.89)-q(.5):q(.5)-q(.14)
  const relative=clip(delta/Math.max(floor,range),-1,1)
  const onset=clip((a.score-(scores[i-2]??scores[i]))/Math.max(.065,spread),0,1)
  return weight*clip(.91*relative+.18*onset+(a.density-1)*.65,-1,1)
 })
 let run=0,recover=0
 for(let i=0;i<frames.length;i++){
  const a=frames[i]
  const next=frames[i+1]?.id===a.id+1?heat[i+1]:0
  const prev=frames[i-1]?.id===a.id-1?heat[i-1]:0
  // Two adjacent strong bars establish the accent. An isolated cut or
  // a sustained quiet voice never schedules a stream by itself.
  // Smoothing must not spread an isolated accent to neighbouring bars.
  // Check for a second independently strong bar in the original signal.
  const confirmed=frames.slice(Math.max(0,i-2),i+3).filter(b=>
   b.valid&&Math.abs(b.id-a.id)<=2&&b.score>q(.5)+.06*spread).length>=2
  const peak=confirmed&&heat[i]>=.44&&Math.max(prev,next)>.28&&a.density>=.88
  if(!peak)run=0
  if(recover>0){recover--;run=0}
  else if(peak)run++
  const burst=run>0
  const build=!burst&&next>.5&&heat[i]>-.16
  const value=burst?heat[i]:peak?.12:build?.23:Math.min(heat[i],.34)
  result.set(a.id,{value,burst,run,build})
  if(run>=(high?4:3))recover=1
 }
 return result
}

// Allocate a theme to each bar before picking notes. Grades describe the
// local writing style, not a promise of an exact rating for an entire track.
export function challengePlan(track,recipe,plan){
 const high=recipe.tier==='high',sp=recipe.difficulty==='SPECIAL'
 const {bpm}=track.grid
 const bars=new Map()
 for(const p of track.raw){
  if(!bars.has(p.bar))bars.set(p.bar,[])
  bars.get(p.bar).push(p)
 }
 const choices=new Map(),sections=new Map(recipe.sections.map(s=>[s.id,s]))
 const contour=dynamics(bars,sections,high)
 let last='',streak=0,lead=0
 for(const [id,ps] of bars){
  const first=ps[0],s=track.summary.sections[first.id]
  const pattern=sections.get(first.id)
  const strength=sum(ps,p=>Math.min(1,p.level)*.34+Math.min(1,p.v*1.45)*.66)/16
  const fine=ps.filter(p=>p.tick%2&&!p.air&&!p.backing&&(p.v>.42||p.turn>.3&&p.v>.19)).length
  const tone=sum(ps,p=>p.voice*p.sustain)/16
  const drive=plan.get(first.tick)?.emphasis||0
  const quiet=strength<.36||s.energy<.24||s.onsets_per_s<1.1
  const opening=first.s<Math.min(5,track.summary.duration*.08)
  const energy=clip(.68*strength+.33*drive+.11*Number(s.onsets_per_s>5),0,1)
  const envelope=contour.get(id)
  const burst=!!envelope?.burst&&!quiet&&!opening
  const lift=quiet?0:opening?Math.min(0,envelope?.value??0):envelope?.value??0
  const rest=lift<-.42
  const crest=burst||!rest&&!quiet&&!opening&&streak<(high?5:3)&&energy>=(high?.64:.71)
  const grade=(high?29:27)+Number(crest)
  const melody=pattern?.focus==='sustain'||tone>.42&&fine<=3
  // Preserve contrast in sparse bridges and melodic phrases. A repeated
  // accent can become a change of hands instead of a longer stream.
  let theme=quiet||melody?'line':fine>=3&&bpm<=205&&last!=='flow'&&
    (pattern?.focus==='rhythm'||energy>.66&&(!sp||fine>=5))?'flow':
    sp&&crest||!high&&crest?'short':high&&tone>.17?'fold':'answer'
  if(theme==='short'&&last===theme)theme='answer'
  if(theme==='flow'&&sp&&grade===27)theme='answer'
  // Start on a strong two-hand landing, then answer with one technical
  // motif at a time. A sustained lead takes priority over a drum fill.
  if(rest&&theme==='flow')theme=tone>.18?'line':'answer'
  if(burst){
   if(melody)theme=sp?'line':'fold'
   else if(envelope.run%2===0&&fine>=3&&bpm<=196&&last!=='flow')theme='flow'
   else if(sp)theme=last==='short'?'answer':'short'
   else theme=last==='fold'||tone<.12?'answer':'fold'
  }
  if(id%2===0)lead=1-lead
  const pressure=quiet?.68:opening?.88:clip(.86+.2*energy+(crest?.045:0),.84,1.1)
  const aim=(high?(sp?9.95:9.62):(sp?8.52:8.32))*pressure*(1+(lift<0?.24:.16)*lift)
  const cap=bpm>214?0:bpm>190?2:bpm>170?3:bpm<125?6:4
  const extra=clip((theme==='flow'?3:theme==='line'||theme==='short'?1:2)+
   Number(high&&theme!=='short')+Number(bpm<148)+Number(bpm<123),0,cap)
  choices.set(id,{grade,energy,aim,theme,quiet,opening,lead,extra,crest,
   lift,burst,rest,build:!!envelope?.build&&!quiet&&!opening})
  last=theme;streak=crest?streak+1:0
 }
 return choices
}

// Reserve a voiced pair or trio of eighths BEFORE ordinary holds compete
// for these attacks. The last point must be a sounded, free landing.
export function reserveRibbons(choices,selected,track,recipe,rapid){
 const ms=track.grid.beat*250,sp=recipe.difficulty==='SPECIAL'
 if(ms*2<Math.max(144,rapid+1))return
 const raw=new Map(track.raw.map(p=>[p.tick,p]))
 const options=[],ranked=new Map()
 for(let i=1;i<selected.length-3;i++){
  const p=selected[i],bar=choices.get(p.bar)
  if(p.tick%2||p.s<.8||p.tick-selected[i-1].tick<2||bar.quiet||bar.opening||
     bar.theme==='line'||bar.theme==='flow'||p.v<.33||p.duet||p.kind||p.backing||
     !sp&&bar.grade!==28)continue
  const window=[p]
  for(let j=1;j<=(sp&&bar.grade===30?3:2);j++){
   const q=selected[i+j],body=raw.get(p.tick+2*j-1)
   if(!q||q.duet||q.kind||q.tick!==p.tick+2*j||q.bar!==p.bar||q.v<.26||
      !body||body.floor<.06||body.v>1.45||q.backing||q.lockLength||p.lockLength)break
   window.push(q)
  }
  while(window.length>=3&&selected[i+window.length]?.tick-window.at(-1).tick<2)window.pop()
  if(window.length<3)continue
  const weight=sum(window,q=>Math.min(q.v,1.4)+.38*q.turn+.25*q.echo)/window.length+.68*bar.lift+
    .3*bar.energy+.16*Number(!p.phase)+.45*Number(bar.theme==='short')
  if(weight<.72)continue
  options.push({p,window,weight})
 }
 const cap=Math.round(choices.size*(sp?(recipe.tier==='high'?.29:.17):.14))
 for(const {p,window} of options.sort((a,b)=>b.weight-a.weight)){
  if(ranked.size>=cap)break
  if(ranked.has(p.bar)||ranked.get(p.bar-1)>p.tick-12||ranked.get(p.bar+1)<p.tick+12)continue
  ranked.set(p.bar,p.tick)
  for(const q of window){q.chain=true;q.legato=true}
  choices.get(p.bar).chain=p.tick
 }
}

// The fit only sees the rhythm skeleton. Heads, releases and visible
// checkpoints all occupy one group. Hidden controls are never an input.
function predict(k,p,bpm,sp,grade,ratio,groups){
 const x=[1,sp,Math.min(grade,29)-27,grade===28,(bpm-160)/60,
  p.phase===0,p.phase%4===0,p.phase>=12,ratio]
 for(const i of [-8,-4,-2,-1,1,2,4,8,-16,16])x.push(groups.has(k+i))
 for(const sign of [-1,1]){
  let n=0
  for(let j=1;j<=8;j++)n+=Number(groups.has(k+sign*j))
  x.push(n/8)
 }
 return accentWeights.map(w=>1/(1+Math.exp(-w.reduce((s,v,i)=>s+v*x[i],0))))
}

function groupNotes(notes,tick,raw,bars,step){
 const all=new Map()
 function at(k){
  if(!all.has(k)){
   const p=raw.get(k)
   all.set(k,{k,p,bar:bars.get(p.bar),heads:[],ends:[],inside:[],nodes:[]})
  }
  return all.get(k)
 }
 const holds=[]
 for(const n of notes){
  const a=tick(n.time_ms)
  at(a).heads.push(n)
  if(n.type!=='long')continue
  const b=tick(n.end_ms)
  at(b).ends.push(n)
  for(const c of knots(n).slice(1,-1))at(tick(c.time_ms)).nodes.push(n)
  holds.push([n,a,b])
 }
 for(const [n,a,b] of holds)for(let k=a+1;k<b;k++)all.get(k)?.inside.push(n)
 const list=[...all.values()].sort((a,b)=>a.k-b.k)
 for(const [i,g] of list.entries()){
  g.count=g.heads.length+g.ends.length+g.nodes.length
  g.before=(g.k-(list[i-1]?.k??-1e6))*step
  g.after=((list[i+1]?.k??1e6)-g.k)*step
 }
 return {all,list,holds}
}

// Choose the direction and the landing as a unit. A half-return deliberately
// leaves the thumb on a different rail. Keep sustained solos and duets intact.
function shape(notes,ctx){
 const {raw,step,sp,high,tick,bars}=ctx
 for(const n of notes){
  if(n.type!=='long'||n.bend||n.duet)continue
  const a=tick(n.time_ms),b=tick(n.end_ms),p=raw.get(a),q=raw.get(b),bar=bars.get(p.bar)
  if(b-a===2&&!n.connections&&(p.turn||p.voice>.35||q.v>.58)){
   const lane=n.hand?5:1,sign=Math.sign(q.pitch-p.pitch)||(n.hand?-1:1)
   n.lane=lane;n.end_lane=lane+sign
   n.connections=[{time_ms:n.time_ms,lane},{time_ms:n.end_ms,lane:lane+sign}]
  }
  if(!n.connections)continue
  const path=knots(n),legs=path.length-1
  if(legs<2||bar.quiet||bar.theme==='flow'&&legs<3)continue
  const wide=high&&bar.grade===30&&(bar.lead===n.hand||bar.burst&&bar.theme==='fold')&&legs>=2&&
   path.every((point,j)=>!j||point.time_ms-path[j-1].time_ms>=148)
  const mirror=n.hand?6:0,sign=n.hand?-1:1
  const first=raw.get(tick(path[1].time_ms))
  const turn=first.turn>.24||p.pitch&&first.pitch&&
    (first.pitch-p.pitch)*(q.pitch-first.pitch)<0
  const focus=bar.theme==='fold'||turn||bar.energy>.74
  const weight=bar.burst|| (sp?bar.grade===30:high)
  let pattern
  if(legs===2&&focus&&weight){
   // Overshoot or partial return follows the louder attack of the two.
   pattern=bar.burst&&turn?(wide?[1,3,1]:[0,2,0]):first.v>q.v?[0,2,1]:[1,2,0]
  }else if(legs===2&&!high&&!turn&&bar.theme==='answer')pattern=[0,1,2]
  else if(legs===3&&focus){
   pattern=wide?[0,2,3,1]:turn?[0,2,0,1]:[1,2,1,0]
  }else if(legs===4&&focus){
   pattern=wide?[2,3,2,1,0]:turn?[0,2,1,2,0]:[0,1,2,1,0]
  }
  if(!pattern)continue
  if(pattern.some((v,j)=>j&&Math.abs(v-pattern[j-1])===2&&
    path[j].time_ms-path[j-1].time_ms<149))continue
  if(!wide&&(p.pitch>q.pitch)!==!!n.hand)pattern=pattern.map(v=>2-v)
  for(let i=0;i<path.length;i++)path[i].lane=mirror+sign*pattern[i]
  n.lane=path[0].lane;n.end_lane=path.at(-1).lane;n.connections=path
 }
}

// Convert a sounded eighth-note figure into a short diagonal and a free
// hand answer. Two or three successive ribbons hand off at the SAME beat.
// Refuse gaps with fast neighbours, a held voice, or no release to play.
function ribbons(state,ctx){
 const {list,all,holds}=state,{sp,high,step,raw,rapid}=ctx
 if(2*step<Math.max(144,rapid+1))return
 const free=g=>g&&!g.p.air&&!g.inside.length&&!g.ends.length&&g.heads.length===1&&
  g.heads[0].type==='tap'&&Math.min(g.before,g.after)>rapid+.01
 const already=holds.filter(([,a,b])=>b-a===2).length
 const target=sp?(high?.53:.43):high?.245:.35
 let room=Math.max(0,Math.round((target*holds.length-already)/(1-target)))
 const opts=[]
 for(const g of list){
  const {p,k,bar}=g
  if(k%2||!free(g)||p.v<.35||bar.quiet||bar.theme==='flow'||p.s<.6||p.backing)continue
  const path=[g]
  for(let j=1;j<=(bar.theme==='short'&&high?3:2);j++){
   const next=all.get(k+2*j),body=raw.get(k+2*j-1)
   if(!free(next)||!body||body.floor<.06||next.p.v<.29||
      body.v>1.45||next.bar.theme==='flow'||next.p.backing)break
   path.push(next)
  }
  if(path.length===1)continue
  const score=(bar.chain===k?4:0)+g.short*2.7+bar.energy+.7*bar.lift+.28*p.line+.24*p.echo+.26*Math.min(p.v,2)+
   .38*(path.length-2)+(bar.theme==='short'?.95:0)
  opts.push({path,score})
 }
 const taken=new Set()
 for(const {path} of opts.sort((a,b)=>b.score-a.score)){
  if(room<=0)break
  const start=path[0],{k,bar}=start
  if(taken.has(k)||path.some(g=>taken.has(g.k)))continue
  // Do not reassign the free hand right after a flick or before a new hold.
  let unsafe=false
  for(let i=k-4;i<k;i++){
   const g=all.get(i)
   if(g&&(g.heads.some(swipe)||g.ends.some(n=>n.end_flick)))unsafe=true
  }
  if(unsafe)continue
  let h=start.heads[0].hand
  for(let j=0;j<path.length-1&&room>0;j++){
   const curr=path[j],next=path[j+1],n=curr.heads[0],m=next.heads[0]
   if(!ctx.spend(next,1))break
   const inward=next.p.pitch&&curr.p.pitch?(next.p.pitch>curr.p.pitch)!==!!h:j%2===0
   const width=step>=83&&bar.crest&&(next.p.turn||curr.p.v>1||bar.burst&&j===0)?2:1
   const base=h?6:0,sign=h?-1:1
   const lane=base+sign*(inward?0:width),end=base+sign*(inward?width:0)
   Object.assign(n,{type:'long',hand:h,lane,end_ms:m.time_ms,end_lane:end,
    connections:[{time_ms:n.time_ms,lane},{time_ms:m.time_ms,lane:end}]})
   h=1-h;m.hand=h;m.lane=h?5:1
   next.ends.push(n);room--
  }
  for(let t=k-4;t<=path.at(-1).k+4;t++)taken.add(t)
 }
}

// Count judgement points exactly once, including visible knots but never
// hidden easing points. Bound EVERY sliding two-second window containing an
// addition, not just aligned bars. The musical evidence can leave room unused.
function allowance(list,ctx){
 const {step,high}=ctx,span=Math.ceil(2000/step-1e-6)
 const first=list[0].k-span,last=list.at(-1).k
 const counts=new Uint16Array(last-first+1),spent=new Map(),groups=new Map()
 function put(g,n){for(let j=g.k-first;j>g.k-first-span;j--)counts[j]+=n}
 for(const g of list){
  put(g,g.count)
  groups.set(g.p.bar,(groups.get(g.p.bar)||0)+1)
  spent.set(g.p.bar,(spent.get(g.p.bar)||0)+g.count)
 }
 const max=high?34:30
 const whole=1000/step
 let room=Math.floor((last-list[0].k+1)/whole*(high?10.34:9.05))-sum(list,g=>g.count)
 return (g,cost)=>{
  const {p,bar}=g,used=spent.get(p.bar)
  const cap=Math.min(Math.ceil(groups.get(p.bar)*(bar.quiet?1.32:bar.rest?1.31:bar.burst?1.91:bar.crest?1.81:1.66)),
   Math.ceil(bar.aim*16*step/1000*(bar.crest?1.22:1.15)))
  if(room<cost||used+cost>cap)return false
  for(let j=g.k-first;j>g.k-first-span;j--)if(counts[j]+cost>max)return false
  put(g,cost);g.count+=cost;spent.set(p.bar,used+cost);room-=cost
  return true
 }
}

// Reinforce one sustained line only where the recording supplies a second
// attack. The counter-hand may answer a held note, never a duet or a bend.
function counterpoint(notes,state,ctx){
 const {all,holds}=state,{step,raw,high,rapid,tick}=ctx
 if(step*2<Math.max(146,rapid+1))return
 for(const [n,a,b] of holds){
  if(n.bend||n.duet||b-a<4)continue
  const path=knots(n)
  const choices=[]
  for(let k=a+2;k<=b-2;k+=2){
   const g=all.get(k),p=raw.get(k)
   if(!p||p.air||p.backing||!g||g.count!==1||g.inside.length!==1||
      Math.min(g.before,g.after)<=rapid||g.bar.quiet)continue
   if(!high&&!g.bar.burst)continue
   if(g.heads.length===0&&g.nodes[0]===n&&p.v>(g.bar.burst?.34:.46)&&
      p.drum+.6*p.turn>(g.bar.burst?.21:.33)){
    choices.push({g,cost:p.v+.45*p.turn+p.drum,layer:true})
   }else if((n.connections||g.bar.burst)&&g.heads.length===1&&p.turn>=.48&&p.voice>.43&&p.v>.39){
    // A real pitch reversal, not a relay on a stationary lane.
    const index=path.findIndex(pt=>tick(pt.time_ms)>k)
    const l=path[index-1],r=path[index]
    const prev=raw.get(k-2),next=raw.get(k+2)
    if(!l||!r||!prev?.pitch||!next?.pitch||(p.pitch-prev.pitch)*(next.pitch-p.pitch)>=0||
       Math.abs(l.lane-r.lane)>1||Math.max(l.lane,r.lane)===3||n.hand===1&&Math.min(l.lane,r.lane)===3)continue
    const base=n.hand?5:1
    const lane=clip(base+Math.sign(p.pitch-prev.pitch),Math.max(l.lane,r.lane)-2,Math.min(l.lane,r.lane)+2)
    if(lane===l.lane||lane===r.lane)continue
    choices.push({g,cost:p.turn+p.voice+.3*p.v,index,lane})
   }
  }
  const best=choices.sort((a,b)=>b.cost-a.cost)[0]
  if(!best||!ctx.spend(best.g,1))continue
  const {g}=best
  if(best.layer){
   const h=1-n.hand
   const m={time_ms:g.p.s*1000,lane:h?5:1,hand:h,type:'tap'}
   notes.push(m);g.heads.push(m)
  }else{
   path.splice(best.index,0,{time_ms:g.p.s*1000,lane:best.lane})
   n.connections=path;g.nodes.push(n)
  }
 }
}

// In a hand-off, the release is a judgement but not another press.
// Prioritize those answers separately from the new-head double budget.
function answers(notes,state,ctx){
 const {all,list}=state,{step,high,rapid,sp,tick}=ctx
 const opts=[],busy=[new Set(),new Set()],press=new Set()
 for(const g of list){
  for(const n of [...g.ends,...g.heads]){
   if(swipe(n)||n.end_flick&&g.ends.includes(n)){
    for(let j=1;j*step<180.001;j++)busy[n.hand].add(g.k+j)
   }
  }
  if(g.heads.length===2)press.add(g.k)
 }
 for(const g of list){
  const {k,p,bar}=g
  if(k%2||p.air||bar.quiet&&p.v<.85||p.s<.45||p.v<.25||g.count!==1||
     g.inside.length||Math.min(g.before,g.after)<=rapid+.01)continue
  const tail=g.ends[0],n=tail||g.heads[0]
  if(!n||n.bend||n.duet||tail?.end_flick||busy[1-n.hand].has(k))continue
  const short=tail&&k-tick(n.time_ms)===2
  if(!short&&(p.backing&&p.v<.8||p.v<(high?.29:.34)&&p.turn<.22||bar.opening&&p.phase%4))continue
  const voice=.24*Math.min(2.4,p.v)+.24*p.bright+.26*p.drum+.28*p.turn+.16*p.echo
  const chord=g.chord+.31*Number(!p.phase)+.24*Number(!tail&&n.type==='long')+
    .34*Number(swipe(n))+.19*Number(bar.theme==='answer')
  if(voice<(bar.burst?.18:bar.rest?.45:.24)&&!short)continue
  opts.push({g,tail,n,score:voice+chord+.26*bar.energy+.81*bar.lift+(short?2.5:tail?.63:0)})
 }
 // Spend a share in each two-bar phrase first. A strong repeated figure
 // gets a second accent only after the softer phrases have had their turn.
 const bins=new Map()
 for(const option of opts.sort((a,b)=>b.score-a.score)){
  const id=Math.floor(option.g.p.bar/2)
  option.rank=(bins.get(id)||0)
  bins.set(id,option.rank+1)
 }
 const ordered=opts.sort((a,b)=>b.score-a.score+.19*(a.rank-b.rank))
 const target=Math.round(list.length*(high?(sp?.227:.236):.208))
 for(const {g,n,tail} of ordered){
  const {k,p,bar}=g
  if(!tail){
   if(press.size>=target)continue
   const adjacent=press.has(k-2)||press.has(k+2)
   // On a voiced accent a two- or three-group phrase may advance
   // together. Keep flanking chords out of a sixteenth run.
   if(adjacent){
    if(bar.rest||!bar.crest&&!high||bar.theme==='flow'&&!high||swipe(n)||p.v<(bar.burst?.35:high?.41:.52))continue
    if(!bar.burst&&(press.has(k-4)||press.has(k+4)||press.has(k-2)&&press.has(k+2)))continue
    if(bar.burst){
     let width=1
     for(let j=k-2;press.has(j);j-=2)width++
     for(let j=k+2;press.has(j);j+=2)width++
     if(width>(high&&p.turn+.55*p.drum>.36?3:2))continue
    }
   }
   if(adjacent&&[k-2,k+2].some(t=>all.get(t)?.heads.some(swipe)))continue
  }
  if(!ctx.spend(g,1))continue
  const h=1-n.hand
  const m={time_ms:tail?n.end_ms:n.time_ms,type:'tap',hand:h,lane:h?5:1}
  g.heads.push(m);notes.push(m)
  if(!tail)press.add(k)
 }
}

// Movement inside a short sixteenth run is priced per hand. Follow a
// melodic turn with the outer/inner rails, keeping the other anchor close.
// A single offbeat never switches sides across a held note.
function motion(list,ctx){
 const {rapid,high,step}=ctx
 let run=[],debt=0
 const flush=()=>{
  if(run.length>=4){
   const first=run[0],shape=first.bar
   const turn=run.reduce((a,b)=>b.p.turn+.3*b.p.v>a.p.turn+.3*a.p.v?b:a)
   const mirrored=shape.lead!==first.heads[0].hand
   const direction=turn.p.pitch>first.p.pitch?1:turn.p.pitch<first.p.pitch?-1:mirrored?1:-1
   const leap=shape.crest&&step>=78&&(shape.burst||turn.p.turn>.24||turn.p.v>.95)
   const last=[null,null],shift=[direction,mirrored?-direction:direction]
   const strong=turn.heads[0].hand
   for(const [j,g] of run.entries()){
    const n=g.heads[0],h=n.hand,home=h?5:1
    if(last[h]===null){
     // Keep the starting stroke just inside the next change of direction.
     n.lane=home-(leap||j===0?shift[h]:0)
    }else{
     let d=shift[h]
     if(Math.abs(last[h]+d-home)>1)d=shift[h]=-d
     const answer=shape.burst&&high&&step>=82&&run.length>=6&&j<4&&h!==strong
     const reach=leap&&(h===strong&&j<4||answer)&&Math.abs(last[h]-home)===1
     const pedal=!leap&&j<4&&g.p.drum>.68&&h===strong
     n.lane=last[h]+(pedal?0:reach?2:1)*d
    }
    last[h]=n.lane
   }
  }
  run=[]
 }
 let reset=-1e7
 for(const g of list){
  const [n]=g.heads
  const single=g.count===1&&n?.type==='tap'&&!g.inside.length
  if(!single||run.length&&run.at(-1).k+1!==g.k)flush()
  if(single&&Math.min(g.before,g.after)<=rapid)run.push(g)
  else if(single&&g.k>=reset&&Math.min(g.before,g.after)>rapid+.01&&
    Math.abs(debt)>=(high?3:2)&&Number(debt>0)===n.hand){
   n.hand=1-n.hand;n.lane=6-n.lane
  }
  if(g.heads.some(swipe)||g.ends.some(n=>n.end_flick))reset=g.k+Math.ceil(180.001/step)
  for(const h of g.heads)debt+=h.hand?1:-1
 }
 flush()
}

// A single central hand per phrase. Approach the middle in small steps,
// keep at least one open rail to the other thumb and leave fast runs alone.
function routes(state,ctx){
 const {list,holds}=state,{high,rapid}=ctx
 const last=[1,5],lastAt=[-1e6,-1e6],lastType=['','']
 let lastCentre=-100,previousBar=null,excursions=0
 for(const g of list){
  const {bar,p,k}=g
  if(previousBar!==p.bar){previousBar=p.bar;excursions=0}
  const held=[...g.inside,...g.ends]
  const near=Math.min(g.before,g.after)<=rapid+.01
  const shift=bar.crest||bar.theme==='answer'
  const touches=g.heads.filter(n=>n.type==='tap')
  for(const n of g.heads){
   const h=n.hand,home=h?5:1,side=h?-1:1
   const free=!held.length&&g.heads.every(n=>n.type==='tap')
   const partner=g.heads.find(m=>m!==n)||held[0]
   if(n.type==='tap'&&!near){
    if(held.length||partner&&partner.type!=='tap'){
     if(n.lane===3||held.length&&Math.abs(n.lane-3)<2)n.lane=home
     if(held.length&&last[h]===n.lane&&lastType[h]==='tap'&&k-lastAt[h]<=2){
      n.lane=home-side
     }
    }else if(free&&partner){
     const beat=p.phase%4===0
     const pinch=shift&&(!beat||p.turn>.38)
     const toward=h===bar.lead?side:-side
     n.lane=home+(pinch?side:!p.phase&&p.v>1.5?-side:p.pitch&&p.pitch%3===1?toward:0)
     if(bar.burst&&bar.theme==='answer'){
      // One hand holds the pulse, the other opens and closes by two rails.
      n.lane=home+(h===bar.lead?(beat?-side:side):p.turn>.3?side:0)
     }
    }
    // Let one thumb open out and answer back while the other anchors
    // a chord or a held melody. Never jump more than two rails.
    if(bar.burst&&excursions<(high?3:2)&&g.before>=148&&g.after>=148&&k-lastAt[h]<=4&&
       (held.length||free&&h===bar.lead)&&last[h]!==3&&
       (p.turn>.25||p.v>.59||p.phase%4===0)){
     n.lane=last[h]===home?home-side:2*home-last[h]
     if(Math.abs(last[h]-n.lane)===2)excursions++
    }
    const handoff=partner&&!g.inside.length&&!swipe(partner)&&
     Math.abs((g.ends.length?partner.end_lane:partner.lane)-3)>=2
    if((free||handoff)&&h===bar.lead&&k-lastCentre>=(bar.burst?4:high?5:7)&&Math.abs(last[h]-3)<=2&&
       (bar.grade>=28||p.echo>.08)&&!bar.quiet&&p.phase!==0&&
       (shift||p.turn>.4||p.v>.8)&&g.after>=145&&g.before>=145){
     n.lane=3;lastCentre=k
    }else if(n.lane===3)n.lane=home
    if(k-lastAt[h]<=2&&Math.abs(last[h]-n.lane)>2)n.lane=home
   }
  }
  if(touches.length===2){
   const c=touches.find(n=>n.lane===3)
   if(c)touches.find(n=>n!==c).lane=c.hand?1:5
  }
  for(const n of [...g.heads,...g.ends]){
   last[n.hand]=g.ends.includes(n)?n.end_lane:n.lane
   lastAt[n.hand]=k;lastType[n.hand]=n.type
  }
 }
 // A three-lane excursion can only share its phrase with a distant tap.
 // For a following or preceding run, use the nearer half-return if needed.
 for(const [n,a,b] of holds){
  if(!n.connections||!n.connections.some(c=>c.lane===3))continue
  for(let k=a;k<=b;k++){
   for(const o of state.all.get(k)?.heads||[]){
    if(o.type==='tap'&&o.hand!==n.hand)o.lane=o.hand?5:1
   }
  }
 }
}

// Keep directional anchors at the INWARD end of their outward footprint.
// A width is a playable rail range, never extra combo or an extra hand.
function punctuation(state,ctx){
 const {list}=state,{high,sp,step}=ctx
 const opts=[]
 let arrows=0
 for(const g of list){
  const {k,p,bar}=g
  for(const n of g.heads.filter(swipe)){
   if(k%2||bar.opening&&p.s<Math.min(3.2,step*.032)){
    n.type='tap';delete n.direction;continue
   }
   if(!sp)continue
   if(n.type==='slide')arrows++
   if(!g.inside.length&&!g.ends.length&&!g.heads.some(q=>q.type==='long'))
     opts.push({n,g,score:g.swipe+.24*bar.energy+.51*bar.lift+.17*Number(!p.phase)+.2*p.turn+.18*p.bright})
  }
 }
 if(!sp)return
 opts.sort((a,b)=>b.score-a.score)
 // Replace isolated upward accents, never one side of a matched pair.
 for(const {n,g} of opts){
  if(arrows>=list.length*(high?.104:.085))break
  if(n.type==='flick'&&g.heads.filter(swipe).length===1){
   n.type='slide';n.direction=n.hand?'right':'left';n.lane=n.hand?5:1
   arrows++
  }
 }
 let triples=Math.round(arrows*(high?.205:.12)),wide=Math.round(arrows*(high?.56:.42))
 for(const {g,n} of opts){
  if(n.type!=='slide'||!wide||g.bar.quiet||g.after<178||g.before<145)continue
  const other=g.heads.find(m=>m!==n)
  const three=triples>0&&g.p.phase%4===0&&g.after>=Math.max(180,step*2-.01)&&
    (!other||Math.abs(other.lane-3)>=2)
  n.width=three?3:2;n.lane=n.hand?7-n.width:n.width-1
  if(three)triples--
  wide--
 }
}

// A sparse vocal answer or a held line can occupy one thumb for a whole
// phrase. If ordinary taps did not repay it, mirror a complete phrase at
// a safe boundary. Never mirror a guitar bend or split a run or a hold.
function balance(notes,list,{rapid,step}){
 let debt=sum(notes,n=>n.hand?1:-1)
 if(Math.abs(debt)<=notes.length*.03)return
 let start=list[0].k,part=[],lastSwipe=-1e8
 const candidates=[]
 const finish=()=>{
  if(part.length&&!part.some(n=>n.bend)&&part.length<=50){
   const offset=sum(part,n=>n.hand?1:-1)
   if(offset*debt>0)candidates.push({part,offset})
  }
  part=[]
 }
 for(const g of list){
  if(g.k-start>=16&&g.before>rapid+.01&&g.k-lastSwipe>=Math.max(4,290/step)&&
     !g.inside.length&&!g.ends.length){
   finish();start=g.k
  }
  part.push(...g.heads)
  if(g.heads.some(swipe)||g.ends.some(n=>n.end_flick))lastSwipe=g.k
 }
 finish()
 for(const c of candidates.sort((a,b)=>Math.abs(b.offset)-Math.abs(a.offset))){
  if(Math.abs(debt)<=notes.length*.025)break
  if(Math.abs(debt-2*c.offset)>=Math.abs(debt))continue
  for(const n of c.part){
   n.hand=1-n.hand;n.lane=6-n.lane
   if(n.type==='slide')n.direction=n.hand?'right':'left'
   if(n.type==='long'){
    n.end_lane=6-n.end_lane
    for(const p of n.connections||[])p.lane=6-p.lane
   }
  }
  debt-=2*c.offset
 }
 // A brief excerpt may have no complete phrase to mirror. Pay back only
 // isolated taps in gaps that allow either thumb to approach from home.
 for(const g of list){
  if(Math.abs(debt)<=Math.max(1,notes.length*.03))break
  const n=g.heads[0]
  if(n?.type!=='tap'||g.count!==1||g.inside.length||g.bar.burst||
     Math.min(g.before,g.after)<=Math.max(180,rapid)+.01||n.hand!==Number(debt>0))continue
  n.hand=1-n.hand;n.lane=n.hand?5:1
  debt+=n.hand?2:-2
 }
}

function curve(n,step){
 if(!n.connections||n.bend||n.duet)return
 const path=[]
 for(const p of knots(n)){
  const a=path.at(-1)
  if(a&&a.lane!==p.lane&&p.time_ms-a.time_ms>=148){
   // Front-load the movement, then settle into the next visible anchor.
   const pieces=Math.min(16,Math.round((p.time_ms-a.time_ms)/step*4))
   for(let i=1;i<pieces;i++){
    const t=i/pieces
    path.push({hidden:true,time_ms:a.time_ms+(p.time_ms-a.time_ms)*t,
      lane:+(a.lane+(p.lane-a.lane)*(1-(1-t)**2.25)).toFixed(4)})
   }
  }
  path.push(p)
 }
 n.connections=path
}

export function playPhrases(notes,track,recipe,bars,rapid){
 const {bpm,beat,origin}=track.grid,step=beat*250
 const sp=recipe.difficulty==='SPECIAL',high=recipe.tier==='high'
 const tick=t=>Math.round((t-origin*1000)/step)
 const raw=new Map(track.raw.map(p=>[p.tick,p]))
 const ctx={raw,sp,step,tick,high,rapid,bars}
 shape(notes,ctx)
 const state=groupNotes(notes,tick,raw,bars,step)
 const {list,all}=state
 for(const [i,g] of list.entries()){
  if(g.k%2)continue
  ;[g.chord,g.short,g.swipe]=predict(g.k,g.p,bpm,sp,g.bar.grade,i/list.length,all)
 }
 ctx.spend=allowance(list,ctx)
 ribbons(state,ctx)
 counterpoint(notes,state,ctx)
 answers(notes,state,ctx)
 punctuation(state,ctx)
 motion(list,ctx)
 routes(state,ctx)
 balance(notes,list,ctx)
 if(sp){
  for(const n of notes){
   if(n.type!=='long'||!n.connections||n.duet||n.bend)continue
   const p=raw.get(tick(n.time_ms)),bar=bars.get(p.bar)
   if((p.turn>.25||p.echo>.06||p.sustain>.48&&bar.crest)&&
      !bar.quiet)curve(n,step)
   else n.connections=knots(n)
  }
 }
 notes.sort((a,b)=>a.time_ms-b.time_ms||a.hand-b.hand)
 const paired=list.filter(g=>g.heads.length===2&&g.heads.every(swipe)).length
 return {notes,paired}
}
