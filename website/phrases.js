import {gestureModel} from './weights.js?v=10'

// Predict the role of one tick using only surrounding attacks. The audio
// front end stays the gate: a high probability alone never creates a note.
const learned=gestureModel.phrase
const clamp=(v,a,b)=>Math.min(b,Math.max(a,v))
export function readPhrases(track,recipe){
 const {difficulty,tier}=recipe
 const marked=new Set(),bars=new Map(),grid=new Map()
 for(const p of track.raw){
  if(p.v>.48||p.v>.23&&p.drum>.58&&p.level>.19)marked.add(p.tick)
  if(!bars.has(p.bar))bars.set(p.bar,[])
  bars.get(p.bar).push(p)
 }
 const support=(t,phase,what)=>{
  const context=[1,tier==='mid',tier==='high',difficulty==='SPECIAL',(track.grid.bpm-160)/60,
   phase<2,phase>=12,phase%4<=1,[7,8,9,15].includes(phase)]
  for(const j of [-4,-3,-2,2,3,4,-16,-32,-8,8])context.push(marked.has(t+j))
  let count=0
  for(let j=5;j<=16;j++)if(marked.has(t-j))count++
  context.push(count/8)
  const z=learned[what].reduce((s,v,i)=>s+v*context[i],0)
  return 1/(1+Math.exp(-z))
 }
 const levels=[]
 for(const ps of bars.values()){
  let energy=0,attacks=0,activity=0
  for(const p of ps){
   energy+=Math.min(1.2,p.level)
   if(marked.has(p.tick))attacks++
   activity+=Math.min(p.v,2.5)*.48+.23*p.drum+.29*Math.min(1,p.level)
  }
  levels.push({ps,energy:energy/16,attacks,activity:activity/16})
 }
 const sorted=levels.map(x=>x.activity).sort((a,b)=>a-b)
 const mid=sorted[Math.floor(sorted.length*.5)]||.5
 const crest=Math.max(mid+.08,sorted[Math.floor(sorted.length*.88)]||mid)
 let previous=0,consecutive=0
 for(const {ps,energy,attacks,activity} of levels){
  const solid=attacks>=5&&energy>.23&&ps.length>=13
  // Use rising or already driving phrases, then leave a recovery bar.
  let emphasis=solid?clamp(.62+(activity-mid)*.62/(crest-mid)+.25*(activity-previous),0,1.15):0
  if(consecutive>=2&&tier==='low')emphasis=0
  consecutive=emphasis>.35?consecutive+1:0
  previous=activity
  for(const p of ps){
   const odd=!!(p.tick%2)
   const markedBoth=marked.has(p.tick-1)&&marked.has(p.tick+1)
   const pickup=odd&&markedBoth?support(p.tick,p.phase,'pickup'):0
   const accent=!odd?support(p.tick,p.phase,'accent'):0
   grid.set(p.tick,{pickup,accent,emphasis})
  }
 }
 return grid
}

// On very fast songs, make room for a two-handed resolution by dropping
// one weak offbeat after an emphatic hit. Never cut a run or a held line.
export function leaveSpace(notes,step,recipe){
 if(step>=90||step<74||recipe.tier==='low')return notes
 const landings=[],skip=new Set()
 for(let i=1;i+2<notes.length;i++){
  const a=notes[i-1],p=notes[i],q=notes[i+1],b=notes[i+2]
  if(p.phase%4||p.tick-a.tick<2||q.tick-p.tick!==2||b.tick-q.tick<2||
     p.legato||q.legato||p.s<1||p.v<1.06||q.v>Math.min(.75,p.v*.45)||
     q.echo>.18||q.sustain>.61||p.rhythm.emphasis<.25)continue
  landings.push({p,q,value:p.rhythm.accent+.8*p.bright+Math.min(p.v,3)-q.v+p.echo})
 }
 const used=[]
 for(const {p,q} of landings.sort((a,b)=>b.value-a.value)){
  if(used.some(t=>Math.abs(t-p.tick)<64))continue
  p.landing=true
  used.push(p.tick)
  skip.add(q)
 }
 return notes.filter(p=>!skip.has(p))
}

// The only edit that changes finger occupancy. Start a new phrase on the
// free side when a hold releases. Either reuse its partner or add a voiced
// head. The next tap becomes the release, with no extra action at that time.
function relay(notes,plan,style,options){
 const {step,raw,tick,rapid,tier}=options
 const at=new Map(),blocked=new Set(),press=new Set(),swipes=new Set()
 const mark=(k,n)=>{
  if(!at.has(k))at.set(k,[])
  at.get(k).push(n)
  press.add(k)
 }
 const holds=notes.filter(n=>n.type==='long')
 for(const n of notes){
  const a=tick(n.time_ms)
  mark(a,n)
  if(n.type==='long'){
   const b=tick(n.end_ms)
   mark(b,n)
   if(n.end_flick)swipes.add(b)
   for(let k=a+1;k<b;k++)blocked.add(k)
   for(const pt of n.connections||[])if(!pt.hidden)press.add(tick(pt.time_ms))
  }else if(n.type!=='tap')swipes.add(a)
 }
 const busy=k=>press.has(k-1)||press.has(k+1)
 const stable=(a,b)=>{
  for(let k=a;k<b;k++){
   const p=raw.get(k)
   if(!p||p.level<.12||p.floor<.048)return false
  }
  return true
 }
 const candidates=[]
 for(const n of holds){
  if(n.duet||n.bend)continue
  const a=tick(n.end_ms),p=raw.get(a)
  if(!p||n.end_flick||busy(a)||blocked.has(a)||p.v<.48||p.s<1||p.phase%2||
     p.sustain<.21&&p.floor<.14||2*step<=rapid)continue
  const h=1-n.hand,partner=at.get(a).find(o=>o!==n)
  if(partner&&(partner.hand!==h||partner.type!=='tap'))continue
  if(!partner&&plan.get(a).emphasis===0)continue
  const prev=at.get(a-2)||[]
  if(prev.length===2||prev.some(m=>m.hand===h&&m.type!=='tap'))continue
  // When two sustained voices dovetail, extend the next green head back
  // one eighth. The original attack remains a visible checkpoint.
  const next=at.get(a+2)||[],join=next[0]
  if(tier!=='low'&&join?.type==='long'&&!join.bend&&!join.duet&&next.length===1&&
     !busy(a+2)&&stable(a,a+2)&&p.v>.63&&raw.get(a+2)?.v>.4&&
     !swipes.has(a-2)&&!swipes.has(a+2)&&step>=73&&
     (n.end_ms-n.time_ms>step*3.9||join.end_ms-join.time_ms>step*3.9)){
   let hit=join
   if(join.hand!==h){
    // An isolated slide can change hands as a whole. Never reflect just
    // the head, or move a tap while its destination thumb is occupied.
    const end=tick(join.end_ms)
    if(!partner||busy(end)||join.end_flick||end-a>8)continue
    let isolated=true
    for(let k=a+3;k<=end;k++)if(at.get(k)?.some(m=>m!==join))isolated=false
    if(!isolated)continue
    hit={...join,hand:h,lane:6-join.lane,end_lane:6-join.end_lane,
      connections:join.connections?.map(c=>({...c,lane:6-c.lane}))}
   }
   const score=plan.get(a).accent+.6*p.sustain+Math.min(2,p.v)+.25*p.echo
   candidates.push({n,hit,original:join,partner,a,stop:a+2,h,p,prev,score})
   continue
  }
  if(n.end_ms-n.time_ms<step*3.98)continue
  let hit=null,stop=0,unsafe=false
  for(let k=a+1;k<=a+8;k++){
   const group=at.get(k)||[]
   if(blocked.has(k)||group.length>1||group.some(m=>m.type!=='tap')){unsafe=true;break}
   if(group.length&&group[0].hand===h){hit=group[0];stop=k;break}
   if(group.length&&busy(k)){unsafe=true;break}
  }
  if(unsafe||!hit||stop-a<4||busy(stop)||(stop-a)%2||!stable(a,stop))continue
  if(!raw.get(stop)||raw.get(stop).v<.29)continue
  let near=false
  for(let k=a-3;k<=stop+2;k++)if(swipes.has(k)){near=true;break}
  if(near||Math.min(2*step,hit.time_ms-n.end_ms)<=rapid)continue
  const score=.66*plan.get(a).accent+Math.min(1.5,p.v)+.65*p.sustain+
   .32*Number(!!partner)+.24*p.echo+.2*Number(stop-a>4)
  candidates.push({n,hit,partner,a,stop,h,p,prev,score})
 }
 const omit=new Set(),created=[],used=new Set()
 const amount=({low:.33,mid:.62,high:.95})[tier]
 const limit=Math.round(holds.length*style.transfer*amount)
 for(const {n,hit,original=hit,partner,a,stop,h,p,prev} of candidates.sort((u,v)=>v.score-u.score)){
  if(created.length>=limit)break
  if(omit.has(n)||omit.has(original)||used.has(Math.floor(a/32))||created.some(o=>Math.abs(o.time_ms-n.end_ms)<Math.max(1800,18*step)))continue
  // Keep moving thumb and partner clear of the middle. The new hand
  // starts no farther than one lane from its last nearby tap.
  const home=h?5:1,last=prev.find(m=>m.hand===h)
  if(hit.lane===3)continue
  let start=partner?.lane??home
  if(start===hit.lane)start=home===hit.lane?home+(p.pitch>raw.get(stop).pitch?1:-1):home
  if(last&&Math.abs(start-last.lane)>1)start=home
  if(Math.abs(start-hit.lane)>1)start=home
  if(Math.abs(start-n.end_lane)<2)continue
  const path=[{time_ms:n.end_ms,lane:start}]
  if(hit.type==='long'){
   path.push(...(hit.connections||[{time_ms:hit.time_ms,lane:hit.lane},{time_ms:hit.end_ms,lane:hit.end_lane}]))
   created.push({...hit,lane:start,time_ms:n.end_ms,connections:path})
  }else{
   const hinge=raw.get(a+2)
   if(hinge&&!hinge.air&&hinge.v>.62&&start!==hit.lane&&tier!=='low'&&!busy(a+2)){
    path.push({time_ms:n.end_ms+2*step,lane:hinge.sustain>p.sustain?hit.lane:start})
   }
   path.push({time_ms:hit.time_ms,lane:hit.lane})
   created.push({type:'long',hand:h,lane:start,time_ms:n.end_ms,end_lane:hit.lane,end_ms:hit.time_ms,connections:path})
  }
  omit.add(original)
  if(partner)omit.add(partner)
  used.add(Math.floor(a/32))
 }
 return notes.filter(n=>!omit.has(n)).concat(created).sort((a,b)=>a.time_ms-b.time_ms||a.lane-b.lane)
}

// Repeated phrases retain a recognizable hand pattern. Strong beats can
// hold one side in place while the opposite hand follows the melodic contour.
function traceRuns(groups,style,options){
 const {raw,tier,step}=options
 let run=[]
 const answers=new Map()
 function flush(){
  if(run.length<3){run=[];return}
  const head=run[0],start=raw.get(head.k),end=raw.get(run.at(-1).k)
  const voiced=run.map(g=>raw.get(g.k)).filter(n=>n.pitch)
  const trend=voiced.length>1?voiced.at(-1).pitch-voiced[0].pitch:end.level-start.level
  const strong=run.reduce((best,g)=>raw.get(g.k).v>raw.get(best.k).v?g:best)
  const key=start.phase+':'+Math.min(6,run.length)
  const prev=answers.get(key)
  const echo=prev&&start.bar-prev.bar<=8&&start.echo>.04
  const dir=echo?prev.dir:Math.sign(trend)||(start.bright>.3?1:-1)
  const anchor=strong.notes[0].hand
  const drum=raw.get(strong.k).drum
  const pivot=echo?prev.pivot:drum>.97-style.pivot&&run.length>=4
  const parallel=echo?prev.parallel:Math.abs(trend)>2||start.bright>.76-style.parallel
  answers.set(key,{dir,pivot,parallel,bar:start.bar})
  const count=[0,0],last=[1,5],delta=[dir,parallel?dir:-dir]
  for(let j=0;j<run.length;j++){
   const n=run[j].notes[0],h=n.hand,i=count[h]++,home=h?5:1
   if(i===0){last[h]=n.lane;continue}
   if(pivot&&h===anchor&&i===1){n.lane=last[h];continue}
   if(Math.abs(last[h]+delta[h]-home)>1)delta[h]*=-1
   let to=last[h]+delta[h]
   // Exit close to the next gesture. Never force a leap to finish a shape.
   if(i>1&&step<80&&tier!=='high')to=home
   n.lane=last[h]=to
  }
  run=[]
 }
 for(const g of groups){
  if(!g.free||g.notes.length!==1||g.notes[0].type!=='tap'||g.notes[0].lane===3){flush();continue}
  const next=run.at(-1)
  if(next&&(g.k!==next.k+1||next.notes[0].hand===g.notes[0].hand))flush()
  run.push(g)
 }
 flush()
}

// A bright chord can have a tap on one side and one swipe on the other.
// Keep both timestamps intact and prefer the hand with the longer recovery.
function answerChords(groups,plan,style,options){
 const {step,raw,tier,difficulty}=options
 const candidates=[]
 const isSwipe=n=>n.type==='slide'||n.type==='flick'||n.end_flick
 let count=0
 for(let i=1;i+1<groups.length;i++){
  const g=groups[i],p=raw.get(g.k)
  if(g.notes.length!==2)continue
  count++
  if(!g.free||g.notes.some(n=>n.type!=='tap')||!p||p.v<.7||p.s<.7||
     Math.min(g.k-groups[i-1].k,groups[i+1].k-g.k)*step<148)continue
  const around=groups.slice(Math.max(0,i-4),i+5).filter(q=>q!==g&&Math.abs(q.k-g.k)*step<295)
  if(around.some(q=>q.notes.some(isSwipe))||groups[i+1].k-g.k<4&&groups[i+1].notes.some(n=>n.type==='long'))continue
  const available=g.notes.filter(n=>around.every(q=>!q.notes.some(m=>m.hand===n.hand)||
   Math.abs(q.k-g.k)*step>=(q.k<g.k?155:220)))
  if(!available.length)continue
  const change=raw.get(groups[i+1].k)?.pitch-p.pitch
  const note=available.find(n=>n.hand===Number(change>0))||available[0]
  const probability=plan.get(g.k)
  candidates.push({note,p,score:.45*Math.min(3,p.v)+.82*p.bright+.54*p.echo+
    probability.accent+.4*probability.emphasis})
 }
 const chosen=[]
 const max=Math.round(count*style.split*({low:.7,mid:1,high:1.2})[tier])
 for(const {note,p} of candidates.sort((a,b)=>b.score-a.score)){
  if(chosen.length>=max)break
  if(chosen.some(x=>Math.abs(p.s-x)<1.5))continue
  note.type=difficulty==='SPECIAL'&&p.drum>.46?'slide':'flick'
  note.direction=note.type==='slide'?(note.hand?'right':'left'):'up'
  if(note.type==='slide')note.lane=note.hand?5:1
  chosen.push(p.s)
 }
}

// Check the final route including simultaneous hands and hold releases.
// Let the other thumb swipe alone when the first one has an early answer.
function recover(notes,step){
 const paths=[[],[]]
 for(const n of notes)paths[n.hand].push(n)
 for(const path of paths){
  for(let i=1;i<path.length;i++){
   const a=path[i-1],b=path[i],gap=b.time_ms-(a.end_ms??a.time_ms)
   if((a.type==='slide'||a.type==='flick'||a.end_flick)&&
      (gap<180||gap<290&&(b.type==='slide'||b.type==='flick')||b.type==='long'&&gap<4*step-.01)){
    if(a.type==='long')delete a.end_flick
    else {a.type='tap';delete a.direction}
   }
   const lane=a.end_lane??a.lane,home=b.hand?5:1
   if(gap<=step*2+.01&&Math.abs(b.lane-lane)>=3){
    if(b.type==='tap')b.lane=home
    else if(a.type==='tap')a.lane=home
   }
  }
 }
}

export function phraseHands(notes,track,recipe,plan,rapid){
 const {tier,difficulty}=recipe
 const style=learned[difficulty+tier],step=track.grid.beat*250
 const tick=t=>Math.round((t-track.grid.origin*1000)/step)
 const raw=new Map(track.raw.map(p=>[p.tick,p]))
 const options={step,tick,raw,rapid,tier,difficulty}
 const result=relay(notes,plan,style,options)
 const groups=[]
 let until=-1e6
 for(const n of result){
  const k=tick(n.time_ms)
  if(k!==groups.at(-1)?.k)groups.push({k,notes:[],free:n.time_ms>until+.01})
  const g=groups.at(-1)
  g.notes.push(n)
  if(n.type==='long'){until=Math.max(until,n.end_ms);g.free=false}
 }
 traceRuns(groups,style,options)
 answerChords(groups,plan,style,options)
 recover(result,step)
 const paired=groups.filter(g=>g.notes.length===2&&g.notes.every(n=>n.type==='flick'||n.type==='slide')).length
 return {notes:result,paired}
}
