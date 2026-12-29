// Audio stays in this worker. 512-sample Hann FFT, 10 ms hop at 12 kHz.
const clip=(x,a,b)=>Math.min(b,Math.max(a,x))
const quantile=(a,q)=>a[Math.floor((a.length-1)*q)]||0
const ordered=a=>Array.from(a).sort((x,y)=>x-y)
function spectrum(samples,progress){
 const N=512,H=120,M=N>>1,F=Math.floor((samples.length-N)/H)
 const rev=new Uint16Array(N),window=new Float64Array(N),cos=new Float64Array(M),sin=new Float64Array(M)
 const re=new Float64Array(N),im=new Float64Array(N),old=new Float64Array(M)
 const attack=new Float32Array(F),power=new Float32Array(F),tone=new Float32Array(F),bass=new Float32Array(F),color=new Float32Array(F)
 const lead=new Float32Array(F),confidence=new Float32Array(F)
 for(let i=0;i<N;i++){
  window[i]=.5-.5*Math.cos(i*2*Math.PI/(N-1))
  rev[i]=(rev[i>>1]>>1)|((i&1)<<8)
  if(i<M){cos[i]=Math.cos(-2*Math.PI*i/N);sin[i]=Math.sin(-2*Math.PI*i/N)}
 }
 for(let f=0;f<F;f++){
  if(f%1600===0)progress('在浏览器分析音频 · '+Math.round(100*f/F)+'%')
  im.fill(0)
  for(let i=0;i<N;i++)re[rev[i]]=samples[f*H+i]*window[i]
  for(let half=1;half<N;half*=2){
   const delta=M/half
   for(let j=0;j<N;j+=2*half){
    for(let a=j,k=0;a<j+half;a++,k+=delta){
     const b=a+half,r=re[b]*cos[k]-im[b]*sin[k],s=im[b]*cos[k]+re[b]*sin[k]
     re[b]=re[a]-r;im[b]=im[a]-s;re[a]+=r;im[a]+=s
    }
   }
  }
  let total=0,flux=0,hi=0,low=0,pitch=0,peak=0,sum=0
  for(let k=2;k<M;k++){
   const energy=re[k]*re[k]+im[k]*im[k]
   total+=energy
   if(k>=6&&k<68){if(energy>peak){peak=energy;pitch=k};sum+=energy}
   const v=Math.log1p(energy*2),diff=Math.max(0,v-old[k])
   flux+=diff*(k<10?1.45:1)
   if(k<9)low+=diff
   if(k>64)hi+=diff
   old[k]=v
  }
  power[f]=Math.sqrt(total)/N
  attack[f]=flux;bass[f]=low;color[f]=hi/(flux+.001)
  tone[f]=peak>.22*sum?pitch:0
  // Estimate the pitched line above the kick. A stable spectral ridge in
  // several post-attack frames matters more than the loudest transient.
  let ridge=0,bin=0,band=0
  for(let k=9;k<=61;k++){
   const e=re[k]*re[k]+im[k]*im[k]
   band+=e
   if(e>ridge){bin=k;ridge=e}
  }
  if(band>.05*total&&ridge>.105*band){
   const level=k=>Math.log(1e-12+re[k]*re[k]+im[k]*im[k])
   const lo=level(bin-1),mid=level(bin),hi=level(bin+1)
   lead[f]=bin+clip(.5*(hi-lo)/Math.max(.001,2*mid-hi-lo),-.5,.5)
   confidence[f]=Math.min(1,ridge/(.36*band))
  }
 }
 const reference=quantile(ordered(power),.9)
 if(reference<1e-6)throw Error('没有检测到足够的声音。')
 const score=new Float32Array(F),kick=new Float32Array(F)
 for(let f=1;f<F-1;f++){
  if(power[f]<reference*.009)continue
  let avg=0,lo=0
  const first=Math.max(0,f-16),end=Math.min(F,f+17)
  for(let j=first;j<end;j++){avg+=attack[j];lo+=bass[j]}
  kick[f]=clip((bass[f]/(.05+lo/(end-first))-1)/2.4,0,1)
  score[f]=Math.max(0,(attack[f]-.77*avg/(end-first))/(.05+avg/(end-first)))*.84+
    .16*clip(bass[f]/(.05+lo/(end-first))-.8,0,6)
 }
 const peaks=[]
 for(let i=2;i<F-2;i++){
  if(score[i]<.38||score[i]<score[i+1]||score[i]<=score[i-1])continue
  const p={s:(i*H+N/2)/12000,val:Math.min(5.8,score[i]),i}
  if(peaks.length&&i-peaks.at(-1).i<5){
   if(peaks.at(-1).val<p.val)peaks[peaks.length-1]=p
  }else peaks.push(p)
 }
 if(peaks.length<5)throw Error('没有足够的节奏变化，请试一段节拍更清晰的音频。')
 return {peaks,score,power,bass,tone,color,reference,lead,confidence,kick}
}
// Score beat periodicity on the entire clip, then refine phase and tempo
// together. Grid subdivision evidence disambiguates half and double tempos.
function tempo(x,forced){
 const peak=x.peaks, N=x.score.length
 const ac=new Float64Array(401)
 for(let lag=14;lag<=400;lag++){
  let v=0
  for(let i=lag;i<N;i++)v+=Math.min(3,x.score[i])*Math.min(3,x.score[i-lag])
  ac[lag]=v/Math.max(1,N-lag)
 }
 const interp=t=>{
  const i=Math.floor(t),r=t-i
  return (ac[i]||0)*(1-r)+(ac[i+1]||0)*r
 }
 const strength=b=>{
  const t=6000/b,prior=Math.exp(-.40*Math.log2(b/147)**2)
  return prior*(interp(t)+.78*interp(2*t)+.47*interp(3*t)+.62*interp(4*t)+.23*interp(.5*t))
 }
 const pool=[]
 if(!forced){
  for(let b=68;b<226;b+=.25)pool.push({b,v:strength(b)})
  pool.sort((a,b)=>b.v-a.v)
 }
 const candidates=[]
 for(const a of pool){
  if(candidates.every(b=>Math.abs(b-a.b)>2.5))candidates.push(a.b)
  if(candidates.length===8)break
 }
 const hist=new Float64Array(80)
 function phase(b){
  hist.fill(0)
  const step=b/60
  for(const p of peak){
   const z=Math.round(p.s*step*80)%80
   hist[z]+=Math.min(3.1,p.val)**1.28*(1+.07*Math.min(5,x.bass[p.i]))
  }
  let rank=0,shift=0
  for(let k=0;k<80;k++){
   let s=0
   for(let j=-5;j<=5;j++){
    const a=(k+j+80)%80
    s+=(hist[a]+.55*hist[(a+40)%80]+.16*(hist[(a+20)%80]+hist[(a+60)%80]))*(6-Math.abs(j))
   }
   if(s>rank){shift=k;rank=s}
  }
  return {b,origin:shift/80/step,rank:rank*(.58+.42*strength(b)/(pool[0]?.v||1))}
 }
 let best
 if(forced)best=phase(forced)
 else{
  const increment=clip(18/(N/100),.055,.25)
  for(const c of candidates){
   for(let j=-1.8;j<=1.81;j+=increment){
    const score=phase(c+j)
    if(!best||score.rank>best.rank)best=score
   }
  }
  const center=best.b
  for(let j=-increment;j<=increment;j+=increment/12){
   const score=phase(center+j)
   if(score.rank>best.rank)best=score
  }
  const rounded=phase(Math.round(best.b))
  if(Math.abs(best.b-rounded.b)<.25&&rounded.rank>=best.rank*.99)best=rounded
 }
 const bpm=+best.b.toFixed(4),beat=60/bpm
 // Refine the position inside the highest scoring phase bin.
 let correction=0,w=0
 for(const p of peak){
  const b=(p.s-best.origin)/beat,r=(b-Math.round(b*2)/2)*beat
  if(Math.abs(r)>.032)continue
  correction+=r*p.val;w+=p.val
 }
 const origin=(best.origin+correction/Math.max(.001,w)+beat)%beat
 return {bpm,beat,origin,ambiguous:!forced&&[bpm/2,bpm*2].some(b=>b>=65&&b<230&&strength(b)>strength(bpm)*.94)}
}
// Follow a continuous pitched ridge in semitones. Ignore short ornaments,
// discontinuous changes of note, and vibrato around a stationary pitch.
function findBends(x){
 const result=[],frames=[]
 const finish=()=>{
  if(frames.length<38){frames.length=0;return}
  const pt=frames.map((f,i)=>{
   const part=frames.slice(Math.max(0,i-3),i+4).map(k=>k.note).sort((a,b)=>a-b)
   return {...f,value:part[part.length>>1]}
  })
  frames.length=0
  for(let i=0;i+32<pt.length;i+=3){
   const start=pt[i],base=start.value
   if(pt.slice(i,i+5).some(f=>Math.abs(f.value-base)>.34))continue
   let up=0,peak=0,climb=0,first=-1,returned=-1,last=i
   for(let j=i+1;j<pt.length&&pt[j].t-start.t<=4.5;j++){
    const f=pt[j],d=f.value-base,step=f.value-pt[j-1].value
    if(d<-.62||d>5.7||Math.abs(step)>.76)break
    if(first<0&&d>.24)first=j
    if(d>up+.04){
     up=d;peak=j
     if(step>.025)climb++
    }
    if(up>1.25&&d<up*.32&&returned<0)returned=j
    if(returned>0&&d>up*.78)break
    last=j
   }
   if(up<1.18||first<0||climb<3||peak-first<3||pt[peak].t-pt[first].t>1.45)continue
   let top=first
   while(top<peak&&pt[top].value-base<up*.83)top++
   if(pt[top].t-pt[first].t<.055)continue
   let high=top
   while(high<last&&pt[high+1].value-base>=up*.67)high++
   if(pt[high].t-pt[top].t<.18||pt[last].t-start.t<.81)continue
   const end=pt[last].t
   if(end-start.t<(last-i)*.018||last-i<(end-start.t)*33)continue
   const quality=pt.slice(i,last+1).reduce((s,q)=>s+q.weight,0)/(last-i+1)
   if(quality<.48)continue
   result.push({start:start.t,rise:pt[first].t,peak:pt[top].t,high:pt[high].t,
    fall:returned>high?pt[returned].t:null,end,amount:up,quality})
   i=last
  }
 }
 for(let f=0;f<x.lead.length;f+=2){
  const t=f*.01+.0213
  if(x.confidence[f]<.32||x.power[f]<.09*x.reference)continue
  const note=12*Math.log2(x.lead[f]),last=frames.at(-1)
  if(last&&(t-last.t>.075||Math.abs(note-last.note)>1.15))finish()
  frames.push({t,note,weight:x.confidence[f]})
 }
 finish()
 return result
}
export function analyze(samples,rate=12000,bpm=0,progress=()=>{}){
 if(rate!==12000||samples.length<rate*5||samples.length>rate*480)throw Error('请选择 5 秒至 8 分钟的音频。')
 if(bpm&&!(bpm>=60&&bpm<=250))throw Error('指定 BPM 应在 60 到 250 之间。')
 const duration=samples.length/rate,x=spectrum(samples,progress)
 progress('定位节拍和乐句')
 const grid=tempo(x,bpm),{origin,beat}=grid
 const raw=[],barScores=[0,0,0,0]
 for(let tick=-3;tick<duration/beat*4;tick++){
  const s=origin+tick*beat/4
  if(s<.045||s>duration-.04)continue
  const frame=Math.round((s-256/12000)*100)
  const radius=Math.min(5,Math.round(beat*10.5))
  let v=0,f=frame
  for(let j=frame-radius;j<=frame+radius;j++){
   const w=(x.score[j]||0)*(1-.4*Math.abs(j-frame)/(radius+1))
   if(w>v){v=w;f=j}
  }
  const energy=x.power.subarray(Math.max(0,frame),frame+Math.ceil(beat*24))
  const level=Math.max(...energy)/x.reference
  if(level<.026)continue
  const pitch=x.tone[f+3]||x.tone[f]||0
  let stable=0
  for(let j=f+1;j<f+beat*50;j++){
   if(x.power[j]>.14*x.reference&&(pitch?Math.abs(x.tone[j]-pitch)<2:x.score[j]<.65))stable++
  }
  const sustain=stable/(beat*50)
  if(tick%4===0)barScores[(tick/4+4)%4]+=Math.min(4,v)+.09*Math.min(x.bass[f],10)
  // A loud attack alone isn't an audible held note. Retain the energy
  // floor in the body of the subdivision, past the attack transient.
  const body=x.power.subarray(Math.max(0,frame+Math.round(beat*9)),frame+Math.round(beat*23))
  const floor=body.length?Math.min(...body)/x.reference:0
  const first=Math.max(0,frame+2),last=Math.min(x.lead.length,first+Math.max(4,Math.round(beat*20)))
  let voice=0,tone=0
  for(let j=first;j<last;j++){
   const t=x.lead[j]
   if(!t)continue
   let weight=0
   for(let k=first;k<last;k++)if(Math.abs(x.lead[k]-t)<2)weight+=x.confidence[k]
   if(weight>voice){voice=weight;tone=t}
  }
  voice/=Math.max(1,last-first)
  raw.push({tick,s,level,pitch,tone:Math.round(tone),voice,kick:x.kick[f]||0,v:Math.min(5.5,v),sustain,floor,bright:x.color[f]||0,
   drum:Math.min(1,(x.bass[f]||0)/3)})
 }
 if(raw.length<4)throw Error('请换一首节奏更清晰的音频。')
 const down=barScores.indexOf(Math.max(...barScores))
 const width=16*Math.max(2,Math.round(13/(beat*4)))
 const parts=[]
 for(const p of raw){
  const bar=Math.floor((p.tick-4*down)/16)
  const i=Math.max(0,Math.floor((p.tick-4*down)/width))
  if(!parts.length||parts.at(-1).index!==i)parts.push({index:i,notes:[]})
  p.bar=bar;p.phase=((p.tick-4*down)%16+16)%16
  parts.at(-1).notes.push(p)
 }
 if(parts.length>1&&parts.at(-1).notes.length<24)parts.at(-2).notes.push(...parts.pop().notes)
 const sections=parts.map(({notes},id)=>{
  let accents=Array(8).fill(0),sustained=0,pitched=0,level=0,peaks=0
  for(const p of notes){
   p.id=id
   level+=Math.min(1.3,p.level)
   if(p.v>.55)peaks++
   if(p.pitch)pitched++
   if(p.sustain>.6)sustained++
   accents[Math.floor(p.phase/2)]+=p.v
  }
  const end=notes.at(-1).s+beat/4,start=notes[0].s
  const top=Math.max(.01,...accents),round=v=>+v.toFixed(3)
  return {id,start:round(start),end:round(Math.min(duration,end)),energy:round(level/notes.length),
   onsets_per_s:round(peaks/(end-start)),pitched:round(pitched/notes.length),sustained:round(sustained/notes.length),
   accents:accents.map(v=>Math.round(v*9/top))}
 })
 learnBars(raw)
 return {raw,down,grid,bends:findBends(x),summary:{duration,bpm:grid.bpm,sections,ambiguous:grid.ambiguous}}
}

// Learn a soft accent template from this track only. Compare centered
// 16-bin onset fingerprints. A repeated figure can reinforce, never invent,
// a hit. Ignore partial/silent bars and avoid matching only the common kick.
function learnBars(raw){
 const groups=new Map()
 for(const p of raw){
  if(!groups.has(p.bar))groups.set(p.bar,[])
  groups.get(p.bar).push(p)
 }
 const bars=[...groups.values()].map(group=>{
  const a=new Float32Array(16)
  let energy=0,activity=0
  for(const p of group){
   a[p.phase]=Math.min(3,p.v)+.24*p.drum
   energy+=Math.min(1.4,p.level)
   activity+=Math.min(1,p.v*.85)
  }
  const avg=a.reduce((s,v)=>s+v,0)/16
  const x=a.map(v=>v-avg),norm=Math.hypot(...x)
  return {group,x:x.map(v=>v/(norm||1)),valid:group.length>=13&&norm>1.2,drive:(energy+activity)/group.length}
 })
 const center=quantile(ordered(bars.map(b=>b.drive)),.5)
 for(const a of bars){
  let matches=[]
  if(a.valid)for(const b of bars){
   if(!b.valid||b===a)continue
   let dot=0
   for(let k=0;k<16;k++)dot+=a.x[k]*b.x[k]
   if(dot>.68)matches.push({b,w:dot-.68})
  }
  matches.sort((p,q)=>q.w-p.w);matches=matches.slice(0,4)
  for(const p of a.group){
   let sum=0,wt=.15
   for(const {b,w} of matches){sum+=b.x[p.phase]*w;wt+=w}
   p.echo=clip(sum/wt,-.35,.7)
   p.drive=clip(1+.40*(a.drive-center),.66,1.16)
  }
 }
}
