import {arrangeGestures} from './gestures.js?v=10'
import {gestureModel} from './weights.js?v=10'
import {challengePlan,reserveRibbons,playPhrases} from './challenge.js?v=10'
import {readPhrases,leaveSpace,phraseHands} from './phrases.js?v=10'
import {hearVoices,voiceLimit,duetSections} from './voices.js?v=10'
// The mapper works in integer 16th-note ticks. Milliseconds are derived once.
const clip=(x,a,b)=>Math.max(a,Math.min(b,x))
const mod=(a,b)=>((a%b)+b)%b
const sets={
 // heads per bar, 16th cap/bar, doubles per attack, hold rate, flick and directional shares
 EASY:[1.7,0,.045,.10,0,0],
 NORMAL:[3.3,0,.083,.11,0,0],
 HARD:[5.6,0,.116,.115,.042,0],
 EXPERTlow:[6.65,2,.154,.12,.047,0],
 EXPERTmid:[9.22,5,.185,.15,.063,0],
 EXPERThigh:[12.85,7,.197,.17,.078,0],
 SPECIALlow:[6.66,2,.142,.145,.031,.048],
 SPECIALmid:[9.2,5,.166,.174,.038,.073],
 SPECIALhigh:[12.8,7,.181,.19,.044,.096]
}
// In each two-bar phrase find one sustained line with a clear entry and
// resolution. Reject competing transients rather than silencing a drum fill.
function reserveLines(bars,raw){
 const all=new Map(raw.map(p=>[p.tick,p]))
 const byPhrase=new Map()
 for(const [id,group] of bars){
  const key=Math.floor(id/2)
  for(const p of group){
   if(p.tick%4||p.phase>8||p.v<.5||p.focus==='rhythm')continue
   for(const len of [6,8]){
    const tail=all.get(p.tick+len)
    if(!tail||tail.v<.32)continue
    let score=0
    for(let i=0;i<len;i++){
     const q=all.get(p.tick+i)
     if(!q||q.floor<.04||i%2&&q.v>2.25){score=-Infinity;break}
     score+=.5*q.sustain+.42*Math.min(1,q.floor/Math.max(.1,p.level))+.18*Number(q.pitch>0)
      -(i%2?.27*q.v:0)
    }
    score=score/len+.07*Math.min(2,tail.v)+.08*p.echo
    if(score>.37&&score>(byPhrase.get(key)?.score||0))byPhrase.set(key,{p,len,group,score})
   }
  }
 }
 for(const {p,len,group} of byPhrase.values()){
  p.lockLength=len
  for(const q of group)if(q.tick>=p.tick-1&&q.tick<=p.tick+len+1){
   if(q.tick%2)q.reserved=true
   else {q.legato=true;q.value+=.38}
  }
 }
}
// Group fine attacks around a strong phrase instead of peppering every gap
// with an isolated sixteenth. Leave the most sustained side free for a hold.
function shapeBurst(group,cap,tier){
 const n=Math.min(tier==='low'?1:tier==='mid'?3:5,Math.max(1,cap-8))
 const odd=group.filter(p=>p.tick%2&&!p.reserved)
 if(!odd.length)return
 let best=-Infinity,begin=0
 for(let i=1;i+2*(n-1)<=15;i+=2){
  let score=0
  for(const p of odd)if(p.phase>=i&&p.phase<i+2*n)
   score+=.55+Math.min(2,p.v)+p.echo+.45*p.drum-.46*p.sustain
  if(score>best){best=score;begin=i}
 }
 for(const p of odd){
  if(p.phase>=begin&&p.phase<begin+2*n)p.value+=tier==='high'?1.64:1.15
  else p.value-=tier==='high'?1.3:.8
 }
}
function select(track,recipe,profile,plan,challenge){
 const {grid,raw,summary}=track
 const {beat,bpm}=grid,[base,fine]=profile
 const anchor=gestureModel.motion[recipe.difficulty+recipe.tier]
 const tier=recipe.tier
 // Blend small-sample tier medians with a conservative per-bar cap. Fast
 // tempos need fewer subdivisions. Never backfill a rest to reach a target.
 const targetRate=anchor?anchor.nps:0
 // Raise the base by 3/4 of a level, using a smoothed local NPS slope.
 // This biases selection, not the level printed on the difficulty buttons.
 const model=gestureModel.motion
 const slope=anchor?clip((model[recipe.difficulty+'high'].nps-model[recipe.difficulty+'low'].nps)/4.5,.45,.8):0
 const density=anchor?(.72*base+.28*targetRate*1.22+.75*slope*1.22)*clip((164/bpm)**(tier==='high'?.89:.59),.82,1.14):base
 const avg=summary.sections.reduce((s,p)=>s+p.energy,0)/summary.sections.length
 const plans=new Map(recipe.sections.map(p=>[p.id,p]))
 const bars=new Map()
 for(const p of raw){
  const a=plans.get(p.id),s=summary.sections[p.id]
  if(p.air)continue
  const weak=p.tick%4!==0,fast=!!(p.tick%2)
  const rhythm=plan?.get(p.tick)
  const pickup=fast&&rhythm?.emphasis>.32&&rhythm.pickup>.31&&p.level>.21&&
    (p.v>.26||p.v>.14&&p.turn>.5&&p.voice>.54)&&p.echo>-.23
  const drumFill=pickup||fast&&tier==='high'&&p.turn>.35&&p.voice>.48&&p.v>.15
  const bar=challenge?.get(p.bar)
  const pickupFloor=bar&&!bar.quiet&&bar.theme==='flow'?.25:fine>=4?.32:.5
  if(fast&&(!fine||!drumFill&&p.v<pickupFloor||beat<.24))continue
  if(anchor&&p.backing&&p.tick%4&&p.echo<.14&&p.v<(bar?.burst&&!fast?.54:1.05))continue
  if(weak&&density<2)continue
  if(weak&&density<4&&p.v<1.1)continue
  if(!bars.has(p.bar))bars.set(p.bar,[])
  const motif=a?.pattern[Math.floor(p.phase/2)]==='1'
  let value=Math.min(p.v,4)*.64+.55*p.level+(fast?-.86:weak?.03:.61)+(p.phase===0?.55:0)+.24*p.drum
  if(a){
   value+=(motif?.53:-.34)
   if(a.focus==='melody')value+=p.pitch?.72:-.14
   if(a.focus==='sustain')value+=.88*p.sustain
   if(a.focus==='rhythm')value+=.5*p.drum+.28*p.v
  }
  value+=.93*p.echo+.11*p.sustain
  if(fast&&p.v>.8)value+=Math.min(.82,.21*p.v+.14)
  if(anchor)value+=p.voiceBias-.32*p.drum
  if(bar){
   // A clean offbeat in a fill can carry the phrase. Keep soft sustained
   // notes and the melodic entrances audible on the way back down.
   if(bar.burst&&fast&&bar.theme==='flow'&&!p.backing)value+=.72
   if(bar.rest&&weak&&!p.turn&&p.echo<.1)value-=.5
   if(bar.build&&p.phase>=10&&p.v>.62)value+=.28
  }
  if(fast&&rhythm)value+=.74*rhythm.pickup+.23*rhythm.emphasis
  const scale=clip(p.drive+.25*(s.energy-avg)+.024*(s.onsets_per_s-5),.62,1.14)
  bars.get(p.bar).push({...p,drumFill,rhythm,focus:a?.focus,value,lift:bar?.lift||0,density:scale*(a?.density||1)})
 }
 const chosen=[]
 if(tier==='high'||tier==='mid')reserveLines(bars,raw)
 let remainder=0
 for(const [id,group] of bars){
  const span=Math.min(16,group.at(-1).tick-group[0].tick+Math.min(4,16-group.at(-1).phase))
  const drive=group[0].rhythm?.emphasis||0
  const lift=drive*({low:1.13,mid:1.46,high:1.68}[tier]||0)
  const bar=challenge?.get(id)
  // Compensate for tempo in seconds. Leave room in the total for
  // matched eighths, hand-offs and sustained voices.
  const capacity=bar?bar.aim*240/bpm/1.31+(bar.theme==='flow'?.75:.12):0
  const baseRate=bar?clip(capacity+(bar.quiet?0:tier==='high'?1.6:1.05),Math.min(7.4,density),15):density+lift
  const pulse=bar?.rest?1+.10*bar.lift:1
  const target=baseRate*group[0].density*pulse*span/16+remainder
  const cap=Math.max(1,Math.round(target))
  remainder=clip(target-cap,-.5,.5)
  const previous=chosen.slice(-12),current=[]
  let extra=anchor?voiceLimit(group,recipe,drive):fine
  if(bar&&!bar.quiet){
   extra=bar.theme==='flow'?bar.extra:Math.min(bar.extra,extra+Number(bpm<=165))
   if(bar.theme==='short'&&bpm>=130)extra=tier==='high'?1:0
   if(bar.rest)extra=Math.min(extra,bpm<125?2:bar.lift<-.73?0:1)
   if(bar.burst&&bpm<=205){
    if(bar.theme==='flow')extra=Math.min(bpm>178?3:5,extra+1)
    else if(bar.theme!=='short'&&bpm<171)extra=Math.min(4,extra+1)
   }
   if(bar.opening)extra=Math.min(extra,1)
  }
  if(anchor&&extra)shapeBurst(group,8+extra,tier)
  if(bar){
   // Hold the eighth-note pulse through a fill. Do not scatter isolated
   // sixteenths into phrases reserved for short holds and hand-offs.
   for(const p of group){
    if(p.tick%2===0&&!p.backing&&p.v>.3)p.value+=.68
    if(p.tick%2&&p.value<.48&&p.turn<.3&&p.v<.59)p.reserved=true
   }
  }
  let sixteenths=0
  for(const p of [...group].sort((a,b)=>b.value-a.value)){
   if(current.length>=cap)break
   if(p.reserved||p.tick%2&&sixteenths>=extra)continue
   const gap=density<2?6:density<4?3:fine&&bpm<=214?1:2
   const all=previous.concat(current)
   if(all.some(c=>Math.abs(p.tick-c.tick)<gap))continue
   if(fine){
    const ticks=new Set(all.map(c=>c.tick))
    let run=1
    const stride=bpm>=239.98?2:1
    for(let i=p.tick-stride;ticks.has(i);i-=stride)run++
    for(let i=p.tick+stride;ticks.has(i);i+=stride)run++
    const limit=tier==='high'?(bpm>197?6:9):tier==='mid'?(bar?.burst&&bpm<=178?7:6):4
    if(run>limit)continue
    if(p.tick%2)sixteenths++
   }
   if(p.v<.14&&p.level<.13||!p.drumFill&&p.v<.16&&p.tick%4!==0&&p.echo<.12)continue
   current.push(p)
  }
  if(bar&&!bar.quiet&&!bar.rest&&bpm<178&&(tier==='high'||bar.burst)){
   // Keep a clearly articulated attack at the centre of a run, even
   // when the bar budget was spent on two louder surrounding attacks.
   const taken=new Set(current.map(p=>p.tick))
   for(const p of group){
    if(p.tick%2||p.backing||p.reserved||taken.has(p.tick)||p.v<.39||
       !taken.has(p.tick-1)&&!taken.has(p.tick+1))continue
    let len=1
    for(let t=p.tick-1;taken.has(t);t--)len++
    for(let t=p.tick+1;taken.has(t);t++)len++
    if(len<=(tier==='high'?9:6)){current.push(p);taken.add(p.tick)}
   }
  }
  chosen.push(...current.sort((a,b)=>a.tick-b.tick))
 }
 return anchor?leaveSpace(chosen,beat*250,recipe):chosen
}
export function generate(track,recipe){
 const {grid,down,summary}=track,{beat,bpm}=grid
 const {difficulty,tier}=recipe
 const profile=sets[difficulty+(tier||'')]
 if(!profile)throw Error('请检查难度设置。')
 const easy=difficulty==='EASY'
 if(tier)track=hearVoices(track,recipe)
 const plan=tier?readPhrases(track,recipe):null
 const challenge=tier==='mid'||tier==='high'?challengePlan(track,recipe,plan):null
 let selected=select(track,recipe,profile,plan,challenge)
 let notes=[]
 if(!selected.length)throw Error('可用的音符太少，请检查音频或指定 BPM。')
 const step=beat*250
 const rapid=Math.max(difficulty==='HARD'?160:difficulty==='NORMAL'?220:difficulty==='EASY'?300:125.01,.251*60000/bpm)
 if(tier)selected=duetSections(track,selected,recipe,rapid)
 if(challenge)reserveRibbons(challenge,selected,track,recipe,rapid)
 for(let i=0;i<selected.length;i++){
  const p=selected[i]
  p.index=i
  p.before=(p.tick-(selected[i-1]?.tick??-100))*step
  p.after=((selected[i+1]?.tick??1e8)-p.tick)*step
  p.run=Math.min(p.before,p.after)<=rapid
 }
 let {paired}=arrangeGestures(track,selected,recipe,profile,rapid)
 const lastLane=[-1,-1],lastHit=[-1e6,-1e6]
 let prev=1,priorPitch=0
 const distance=(h,t)=>t-lastHit[h]
 function laneFor(h,p){
  const zone=h?[4,5,6]:[0,1,2]
  if(!p.run&&!p.double&&!p.guard&&!p.kind&&notes.at(-1)?.lane!==3&&
    (tier?p.before>205&&p.after>205&&p.phase%4===2&&p.echo>.14&&p.v>.83:p.tick%11===0))return 3
  if(p.double&&p.kind)return h?5:1
  let j=mod(Math.round(p.pitch||p.v*5)+Math.floor(p.phase/2)+Math.floor(p.bar/2),3)
  if(priorPitch&&p.pitch&&p.pitch!==priorPitch&&!p.double&&!p.run){
   j=clip(lastLane[h]-zone[0]+Math.sign(p.pitch-priorPitch),0,2)
  }
  if(easy)return h?4+(j%2):1+(j%2)
  if(p.kind==='slide')return h?4+j%2:1+j%2
  if(lastLane[h]===zone[j])j=(j+1)%3
  if(p.run&&Math.abs(lastLane[h]-zone[j])>=2)j=1
  return zone[j]
 }
 function add(p,hand){
  const lane=laneFor(hand,p),type=p.kind||'tap'
  const n={time_ms:p.s*1000,lane,hand,type}
  if(type==='slide')n.direction=hand?'right':'left'
  if(type==='flick')n.direction='up'
  if(type==='long'){
   n.end_ms=n.time_ms+p.len*step
   n.end_lane=lane
   if(p.tailFlick)n.end_flick=true
   if(p.path){
    // Translate and reflect the relative contour as one unit. Clamping
    // individual knots would flatten a turn at the edge of the playfield.
    const zone=hand?4:0,offsets=[0,...p.path.map(k=>k.x)]
    const low=Math.min(...offsets),high=Math.max(...offsets)
    const start=clip(lane,zone-low,zone+2-high)
    n.lane=start
    const path=[{time_ms:n.time_ms,lane:start}]
    // A visible checkpoint marks a real change. Hidden points only shape
    // the curve. They never trigger an extra hit or click.
    function segment(to,at){
     const a=path.at(-1)
     if(difficulty==='SPECIAL'&&a.lane!==to&&at-a.time_ms>180){
      for(const r of [.25,.5,.75])path.push({time_ms:a.time_ms+(at-a.time_ms)*r,
         lane:a.lane+(to-a.lane)*r*r*(3-2*r),hidden:true})
     }
     path.push({time_ms:at,lane:to})
    }
    for(const k of p.path)segment(start+k.x,n.time_ms+k.at*step)
    n.end_lane=path.at(-1).lane
    n.connections=path
   }
  }
  notes.push(n);lastLane[hand]=n.end_lane??n.lane;lastHit[hand]=n.end_ms??n.time_ms
 }
 for(const p of selected){
  if(p.duet){
   for(const n of p.duet){
    notes.push(n);lastLane[n.hand]=n.end_lane??n.lane;lastHit[n.hand]=n.end_ms??n.time_ms
   }
   prev=Number(lastHit[1]>lastHit[0]);continue
  }
  if(p.kind==='duetEnd')continue
  if(p.release){prev=p.release.hand;continue}
  const now=p.s*1000
  if(p.double){
   add(p,0);add(p,1);prev=1-prev
   continue
  }
  let hand=p.hand??(1-prev)
  if(!p.run&&p.hand===undefined&&p.pitch&&priorPitch&&p.before>200&&Math.abs(priorPitch-p.pitch)>4)hand=Number(p.pitch>priorPitch)
  if(p.guard)hand=1-p.guard.hand
  else if(distance(hand,now)<Math.min(140,2*step)&&distance(1-hand,now)>distance(hand,now)&&p.kind!=='slide')hand=1-hand
  p.hand=hand
  add(p,hand)
  if(p.partner)add({...p,kind:null,double:true},1-hand)
  prev=hand
  priorPitch=p.pitch||priorPitch
 }
 if(tier)({notes,paired}=phraseHands(notes,track,recipe,plan,rapid))
 if(challenge)({notes,paired}=playPhrases(notes,track,recipe,challenge,rapid))
 const byBeat=ms=>+(ms*bpm/60000).toFixed(6)
 const bestdori=[{type:'BPM',beat:0,bpm}]
 const free=[-1,-1]
 for(const n of notes){
  if(n.time_ms<=free[n.hand]+.001)throw Error('手位检查未通过，请调整难度再试。')
  free[n.hand]=n.end_ms??n.time_ms
  const e={beat:byBeat(n.time_ms),lane:n.lane}
  if(n.type==='long'){
   const points=n.connections||[n,{time_ms:n.end_ms,lane:n.end_lane}]
   bestdori.push({type:n.connections?'Slide':'Long',connections:points.map(c=>({
    beat:byBeat(c.time_ms),lane:c.lane,...(c.hidden?{hidden:true}:{}),...(c===points.at(-1)&&n.end_flick?{flick:true}:{})
   }))})
  }else if(n.type==='slide')bestdori.push({type:'Directional',...e,direction:n.direction==='left'?'Left':'Right',width:n.width||1})
  else bestdori.push({type:'Single',...e,...(n.type==='flick'?{flick:true}:{})})
 }
 const green=notes.filter(n=>n.type==='long')
 const count=notes.length+green.reduce((sum,n)=>sum+(n.connections?n.connections.filter(c=>!c.hidden).length-1:1),0)
 return {meta:{difficulty,tier,bpm,duration_ms:summary.duration*1000,offset_ms:grid.origin*1000,bar_start_mod:down,
  judgement_points:count,objects:notes.length,green:green.length,paired,duets:green.filter(n=>n.duet).length/2,
  bends:green.filter(n=>n.bend).length,backing_skipped:track.raw.filter(p=>p.air).length,model_phrases:recipe.sections.length,
  hands:{solvable:true,verdict:'PASS'}},notes,bestdori}
}
