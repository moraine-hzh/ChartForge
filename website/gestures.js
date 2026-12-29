import {gestureModel} from './weights.js?v=10'

// The trained logits rank proposals. Hard constraints always take precedence.
// Time is in ticks (1/4 beat), except explicit millisecond recovery tests.
function assignScores(notes,difficulty,bpm){
 const counts=new Map()
 for(const p of notes)counts.set(p.bar,(counts.get(p.bar)||0)+1)
 const w=gestureModel.weights
 for(const p of notes){
  const gap=15000/bpm,prev=Math.round(p.before/gap),next=Math.round(p.after/gap)
  const x=[1,p.phase===0,p.phase%4===0,!!(p.phase%2),prev<2,prev>=4,prev>4,
   next<2,next>=4,next>4,Math.min(counts.get(p.bar),12)/8,(bpm-150)/60,
   difficulty==='EASY',difficulty==='NORMAL',difficulty==='HARD',difficulty==='SPECIAL']
  const z=weights=>weights.reduce((s,v,i)=>s+v*x[i],0)
  p.greenScore=z(w.green)
  p.swipeScore=z(w.swipe)
  p.pairScore=z(w.pair)
  p.chordScore=z(w.chord)
 }
}
function ranked(list,score){return list.map(p=>({p,r:score(p)})).sort((a,b)=>b.r-a.r).map(o=>o.p)}
const far=(list,p,gap)=>list.every(q=>Math.abs(q.tick-p.tick)>=gap)
const accent=p=>.58*p.value+.44*Math.min(3.5,p.v)+.95*p.bright+.42*p.echo+.85*(p.lift||0)
const occupied=(p)=>p.release||p.guard||p.kind||p.chain
function spaced(options,cap,gap){
 // Reserve phrase-level coverage before filling a second slot in any window.
 const result=[],seen=new Set()
 for(const pass of [0,1]){
  for(const p of options){
   if(result.length>=cap)return result
   const bin=Math.floor(p.tick/64)
   if(pass===0&&seen.has(bin)||!far(result,p,gap))continue
   seen.add(bin);result.push(p)
  }
 }
 return result
}

function greenOptions(track,notes,style,recipe,rapid){
 const {difficulty,tier}=recipe
 const raw=new Map(track.raw.map(p=>[p.tick,p]))
 const ms=track.grid.beat*250
 const beginner=difficulty==='EASY'||difficulty==='NORMAL'
 const maxInner=beginner?1:difficulty==='HARD'?2:tier==='low'?4:6
 const innerGap={EASY:410,NORMAL:290,HARD:202,EXPERT:152,SPECIAL:145}[difficulty]
 const minLen=difficulty==='EASY'?8:beginner||difficulty==='HARD'?4:2
 const options=[]
 for(const p of notes){
  // A run may resolve into one held finger. The other hand must be free
  // from the first following subdivision, with no simultaneous head.
  if(occupied(p)||p.run&&(!tier||p.after<=rapid)||p.tick%2||p.v<.26||p.tick<0||tier&&p.s<.36)continue
  const prev=notes[p.index-1]
  if(prev?.kind&&p.before<=Math.max(235,ms*2+.01))continue
  let support=0,pitched=0,change=0,prior=p.pitch
  const possible=[]
  for(let len=1;len<=16;len++){
   const t=p.tick+len,body=raw.get(t-1),tail=raw.get(t)
   if(!body||!tail||tail.s>track.summary.duration-.04||body.floor<.023)break
   support+=Math.min(1,body.floor/Math.max(.08,p.level))* .62+body.sustain*.38
   if(body.pitch){
    pitched++
    if(prior&&len%2===1&&len>=4&&Math.abs(body.pitch-prior)>2)change++
    prior=body.pitch
   }
   if(tail.air||len<minLen||len%2||len*ms<Math.max(152,rapid+2))continue
   const inner=[]
   let end=null,next=null,conflict=false
   for(let j=p.index+1;j<notes.length;j++){
    const n=notes[j]
    if(n.tick>t){next=n;break}
    // A release may lead into a run, provided it stays a single judgement.
    if(occupied(n)||n.run&&!(tier&&n.tick===t&&n.before>rapid)){conflict=true;break}
    if(n.tick===t)end=n
    else inner.push(n)
   }
   if(conflict||inner.length>maxInner)break
   if(!end?.run&&next&&(next.tick-t)*ms<=rapid+.01||inner.length&&(t-inner.at(-1).tick)*ms<=rapid+.01)continue
   if(inner.some((q,i)=>i&&q.before<innerGap))continue
   if(next?.double&&(next.tick-t)*ms<200)continue
   const weight=style.length[len/2-1],coverage=support/len
   // Do not bridge rests, and let a stronger competing line win a busy bar.
   if(coverage<.22||len>=8&&coverage<.34||len>8&&pitched<2&&coverage<.54)continue
   const voice=pitched/len
   const sustainBias=p.focus==='sustain'?.98:p.focus==='rhythm'?-.32:0
   const closure=tail.v>.47?Math.min(1.7,tail.v*.59):tail.level<body.level*.67?.76:0
   const score=2.1*coverage+.64*voice+Math.log(weight+.016)*.59+.56*closure+
    (tail.phase%4===0?.37:0)+(end?.08:.26)+Math.min(2.1,len*.19)*(.39+coverage*.45+voice*.35)+
    Math.min(.52,.26*change)-.14*inner.length+(len>=6?sustainBias*.54:0)+
    (tier&&len>=4?.42*coverage:0)+(tier&&len>=6?.28*Math.min(2,change)+.19:0)+
    (p.lockLength===len?2.6:0)+(tier&&len>=4?.7*voice+.36*coverage+.36*Math.min(change,2):0)
   possible.push({p,len,tail,inner,end,change,delta:p.pitch?prior-p.pitch:0,coverage,score,
    after:next?(next.tick-t)*ms:1e6,next,
    rank:score+.48*p.greenScore+.3*p.value+.98*p.sustain+sustainBias})
  }
  if(possible.length){
   possible.sort((a,b)=>b.score-a.score)
   options.push(...possible)
  }
 }
 return options.sort((a,b)=>b.rank-a.rank)
}

// Learn how many bends need a checkpoint, a straight section or a reversal
// from duration-conditioned statistics. Locate those gestures on this song.
function traceHolds(track,bends,recipe,rapid){
 const {tier,difficulty}=recipe
 const raw=new Map(track.raw.map(q=>[q.tick,q]))
 const step=track.grid.beat*250
 const skill=tier==='high'?1:tier==='mid'?.68:tier==='low'?.32:0
 const priors=gestureModel.motion[difficulty]
 const options=[]
 for(const o of bends){
  const {p,len,inner}=o
  const prior=priors?.[len<=4?0:len<=8?1:2]||{mixed:0,reverse:.6,multi:0,stepped:.37,wide:0}
  const knots=[]
  for(let at=2;at<=len-2;at+=2){
   if(Math.min(at,len-at)*step<=rapid||inner.some(q=>{
    const gap=Math.abs(q.tick-p.tick-at)
    return gap>0&&gap*step<=rapid
   }))continue
   const a=raw.get(p.tick+at-2),b=raw.get(p.tick+at),c=raw.get(p.tick+at+2)
   if(b.air)continue
   const motion=(a,b)=>a.pitch&&b.pitch?Math.sign(b.pitch-a.pitch):Math.sign(b.level-a.level)*Number(Math.abs(b.level-a.level)>.13)
   const u=motion(a,b),v=motion(b,c)
   const ease=a.sustain-b.sustain
   const hinge=(u===0)!==(v===0)
   knots.push({at,u,v,hinge,ease,score:.48*Math.min(2,b.v)+.41*b.echo+.25*b.drum+
    .34*Number(b.phase%4===0)+.6*Number(u*v<0)+.34*Number(hinge)+.18*Math.abs(ease)})
  }
  knots.sort((a,b)=>b.score-a.score)
  const wide=prior.wide>.41&&len*step>=275&&(Math.abs(o.delta)>2||o.change&&o.coverage>.52)
  p.path=[{at:len,x:p.slope*(wide?2:1)}]
  if(knots.length&&(tier||len>=6))options.push({...o,knots,prior})
 }
 // Short slides can lean without a checkpoint. Prioritize real inflections
 // when allocating the limited number of extra judgements in a phrase.
 const quota=(list,fn)=>Math.min(list.length,Math.round(list.reduce((s,o)=>s+fn(o),0)))
 const steps=ranked(options,o=>o.knots[0].score+o.prior.stepped+.17*o.len+.3*o.change)
  .slice(0,quota(options,o=>o.prior.stepped*(.84+.61*skill)))
 const mixed=new Set(ranked(steps,o=>o.prior.mixed+.32*Number(o.knots[0].hinge)+.23*Math.abs(o.knots[0].ease)+.07*o.len)
  .slice(0,quota(steps,o=>tier?Math.min(.53,.14+o.prior.mixed*1.8+.11*skill):0)))
 const extended=steps.filter(o=>o.knots.length>1)
 const multi=new Set(ranked(extended,o=>o.knots[1].score+.35*o.change+o.prior.multi)
  .slice(0,quota(extended,o=>o.prior.multi*(.8+skill))))
 for(const o of steps){
  const {p,knots,len,prior}=o
  const count=multi.has(o)?(tier==='high'&&knots.length>2&&o.change>=2?3:2):1
  const pivots=[]
  for(const k of knots){
   if(pivots.every(q=>Math.abs(q.at-k.at)*step>rapid))pivots.push(k)
   if(pivots.length===count)break
  }
  pivots.sort((a,b)=>a.at-b.at)
  const main=knots[0],index=pivots.indexOf(main)
  const flat=mixed.has(o)?index+(main.u===0&&main.v!==0||main.ease>.12?0:1):-1
  const reverse=main.u*main.v<0||main.u*main.v===0&&prior.reverse+.22*skill>.5
  const legs=[...pivots.map(k=>k.at),len]
  let x=0,sign=p.slope,turned=false
  p.path=legs.map((at,i)=>{
   if(i!==flat){
    if(x!==0&&(!turned&&reverse||Math.abs(x)===2||i>0&&pivots[i-1].u*pivots[i-1].v<0)){
     sign=-Math.sign(x);turned=true
    }
    if(x===0)sign=p.slope
    x+=sign
   }
   return {at,x}
  })
 }
}

function placeHolds(track,notes,recipe,profile,style,rapid,doubleLimit){
 const {difficulty,tier}=recipe
 const candidates=greenOptions(track,notes,style,recipe,rapid)
 const chosen=[],covered=new Set()
 const cap=Math.round(notes.length*(profile[3]*.45+style.holdRate*.43))
 const used=new Set(),lengths=style.length.map(()=>0)
 // Spend the learned duration budget on the most convincing sustained
 // passages first. A sparse song may leave bins empty. Never invent a tail.
 for(const pass of [0,1,2]){
  for(const o of candidates){
   if(chosen.length>=cap)break
   const {p,len}=o,key=Math.floor(p.tick/32),bin=len/2-1
   if(used.has(p)||!pass&&covered.has(key))continue
   if(tier&&len===2&&lengths[bin]>=Math.ceil(cap*.55))continue
   if(pass<2&&lengths[bin]>=Math.round(cap*style.length[bin]*(tier?(len>=6?1.55:len===2?.74:1):1)))continue
   if(pass===0&&len<6&&o.coverage>.46)continue
   if(chosen.some(q=>{
    const rest=tier&&!(len===2&&q.len===2)?1:2
    return p.tick<=q.p.tick+q.len+rest&&p.tick+len+rest>=q.p.tick
   }))continue
   used.add(p);chosen.push(o);covered.add(key);lengths[bin]++
  }
 }
 for(const {p,len,inner,end,delta} of chosen){
  p.kind='long';p.len=len
  p.slope=delta?Math.sign(delta):p.phase%8===0?1:-1
  for(const n of inner)n.guard=p
  // A release can replace a tap on that exact beat. Never put another
  // judgement immediately before the release just to fill a subdivision.
  if(end)end.release=p
 }
 const bends=ranked(chosen.filter(o=>o.len>=(tier?2:4)&&difficulty!=='EASY'&&difficulty!=='NORMAL'),
  o=>Math.min(o.len,10)*.09+.55*o.change+.15*Math.abs(o.delta||0)+o.coverage+(o.p.focus==='melody'?.75:0))
   .slice(0,Math.round(chosen.length*style.bend*({low:.89,mid:1.05,high:1.24}[tier]||1)))
 traceHolds(track,bends,recipe,rapid)
 if(!['EASY','NORMAL'].includes(difficulty)){
  const tails=ranked(chosen.filter(o=>o.tail.v>.45&&o.after>=Math.max(150,track.grid.beat*495)&&
   !o.next?.kind&&(o.len>=4||tier&&o.tail.v>.76)),o=>o.tail.v+o.tail.bright+.9*Number(o.after>320)+.24*o.p.value+.25*Number(o.len>=4)+
   (tier&&o.p.path?.length>1&&o.tail.v>.68?1.35:0))
  for(const o of tails.slice(0,Math.round(chosen.length*style.tail)))o.p.tailFlick=true
 }
 // Let the free hand articulate a distinct onset at one end of a hold.
 // This spends the same chord budget as ordinary double taps.
 const styleTier=gestureModel.motion[difficulty+tier]
 if(styleTier){
  const fraction={low:.44,mid:.64,high:.77}[tier]
  const room=Math.max(0,Math.min(doubleLimit,Math.round(notes.length*.092)))
  const partners=[]
  for(const o of ranked(chosen.filter(o=>o.end&&!o.end.run&&!o.p.tailFlick&&o.end.v>.54),
    o=>accent(o.end)+.45*o.end.chordScore)){
   if(partners.length>=Math.min(room,Math.round(chosen.length*styleTier.release*fraction)))break
   if(!far(partners,o.end,5))continue
   o.end.release=false;o.end.guard=o.p;o.end.partnerTail=true;partners.push(o.end)
  }
  const limit=Math.min(room,partners.length+Math.round(chosen.length*styleTier.start*fraction))
  for(const o of ranked(chosen.filter(o=>!o.p.run&&o.p.v>.67&&(!o.end?.partnerTail||tier==='high'&&o.len>=8)),o=>accent(o.p)+.45*o.p.chordScore)){
   if(partners.length>=limit)break
   if(!far(partners,o.p,5))continue
   o.p.partner=true;partners.push(o.p)
  }
 }
 return chosen.map(o=>o.p)
}

export function arrangeGestures(track,notes,recipe,profile,rapid){
 const {difficulty}=recipe,style=gestureModel.style[difficulty]
 const {beat,bpm}=track.grid,step=250*beat
 const [,fine,doubleRate,,flickRate,dirRate]=profile
 const quota=Math.round(notes.length*(dirRate+flickRate))
 const doubleLimit=Math.floor(doubleRate*notes.length*(recipe.tier?.86:1))
 assignScores(notes,difficulty,bpm)
 // Choose paired flicks as a single musical event. Both hands must have
 // time to prepare and recover. Reserve from both budgets, never stack on a run.
 const candidates=notes.filter(p=>!p.legato&&p.s>.68&&p.s<track.summary.duration-.2&&!p.run&&p.v>.64&&p.before>=Math.max(148,step*1.97)&&
  p.after>=Math.max(recipe.tier==='high'?148:recipe.tier==='mid'?156:183,step*1.97)&&(p.after>=step*3.95||p.bright>.26||p.v>1.42))
 const pairCap=Math.min(Math.floor(quota/3),doubleLimit,Math.round(notes.length*style.pair))
 const pairs=spaced(ranked(candidates,p=>accent(p)+.9*p.pairScore+(p.landing?3:0)-
  (recipe.tier&&p.after<180?3:0)),pairCap,Math.max(24,1950/step))
 const sidePairs=Math.round(pairs.length*style.side)
 const open=pairs.filter(p=>p.after>=180)
 const openArrows=Math.round(open.length*style.side)
 let roomy=0,short=0
 for(const p of pairs){
  const arrow=p.after>=180?roomy++<openArrows:short++<sidePairs-openArrows
  p.double=true;p.kind=arrow?'slide':'flick'
 }
 // Give a few unpaired accents priority before sustained notes consume all
 // viable recovery gaps. Leave the remainder to the normal spacing pass.
 const soloLimit=Math.floor(Math.max(0,quota-2*pairs.length)*
   ({low:.12,mid:.28,high:.43}[recipe.tier]||0))
 const accents=spaced(ranked(notes.filter(p=>p.s>=.36&&!p.legato&&!p.kind&&!p.run&&p.v>.61&&
  p.before>=145&&p.after>=148&&far(pairs,p,5)),p=>accent(p)+.69*p.swipeScore),
  soloLimit,Math.max(7,490/step))
 for(const p of accents)p.kind='flick'
 const holds=placeHolds(track,notes,recipe,profile,style,rapid,doubleLimit-pairs.length)
 const safeForSwipe=p=>{
  if(occupied(p)||p.run||p.v<.45||p.after<146||p.before<126||p.s<.36)return false
  const next=notes[p.index+1]
  if(next?.kind==='long'&&p.after<=Math.max(202,step*2+.01))return false
  if(holds.some(h=>p.tick>=h.tick&&p.tick<=h.tick+h.len+(h.tailFlick?4:1)))return false
  return far(pairs,p,Math.max(4,290/step))&&far(accents,p,Math.max(3,285/step))
 }
 const singles=accents.concat(spaced(ranked(notes.filter(safeForSwipe),p=>accent(p)+.69*p.swipeScore+
  (p.after>=beat*865?.54:0)),Math.max(0,quota-2*pairs.length-accents.length),Math.max(3,285/step)))
 const nDir=Math.min(Math.max(0,Math.round(notes.length*dirRate)-2*sidePairs),
  Math.max(0,singles.length-(flickRate?Math.max(1,Math.round(singles.length*.25)):0)))
 for(const [i,p] of singles.entries())p.kind=i<nDir?'slide':'flick'
 const directional=singles.slice(0,nDir).sort((a,b)=>a.tick-b.tick)
 let last=1
 for(let i=0;i<directional.length;i+=2){
  const a=directional[i],b=directional[i+1],diff=a.pitch-(b?.pitch||a.pitch)
  a.hand=Math.abs(diff)>1?Number(diff>0):1-last
  if(b)b.hand=1-a.hand
  last=b?.hand??a.hand
 }
 // The other hand can answer the end of a held phrase. Reuse an existing
 // companion tap and its judgement time. Never stack a second swipe on a tail.
 if(recipe.tier==='high'){
  const spare=Math.min(quota-2*pairs.length-singles.length,Math.round(notes.length*.022))
  const answers=ranked(notes.filter(p=>p.partnerTail&&p.guard.len>=4&&!p.guard.tailFlick&&
   p.before>=146&&p.after>=168&&p.v>.8&&far(pairs,p,5)&&far(singles,p,5)&&
   !holds.some(h=>h.tick>p.tick&&h.tick-p.tick<4)),accent)
  for(const p of spaced(answers,Math.max(0,spare),9))p.kind=dirRate?'slide':'flick'
 }
 const doubles=[...pairs,...notes.filter(p=>p.partner||p.partnerTail)]
 const ranks=ranked(notes.filter(p=>!occupied(p)&&!p.run&&p.s>=.36&&p.tick%(recipe.tier?2:4)===0&&p.v>.42),
  p=>p.value+.82*p.chordScore+1.18*(p.rhythm?.accent||0))
 for(const p of ranks){
  if(doubles.length>=doubleLimit)break
  if(doubles.some(q=>Math.abs(p.index-q.index)<=1||Math.abs(p.tick-q.tick)<(fine?4:8)))continue
  if(holds.some(q=>p.tick>q.tick&&(p.tick-q.tick-q.len)*step<Math.max(rapid+1,145)))continue
  p.double=true;doubles.push(p)
 }
 return {holds,paired:pairs.length}
}
