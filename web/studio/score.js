// Parse only data. Never render imported strings or objects as markup.
export function readScore(data,duration){
 if(!Array.isArray(data)||data.length<2||data.length>8000||data[0].type!=='BPM'||data[0].beat!==0)throw Error()
 const bpm=data[0].bpm
 if(!Number.isFinite(bpm)||bpm<40||bpm>350||!Number.isFinite(duration)||duration>481)throw Error()
 const notes=[]
 let count=0
 function point(c){
  if(!Number.isFinite(c.lane)||c.lane<0||c.lane>6||!Number.isFinite(c.beat)||c.beat<0)throw Error()
  const time_ms=c.beat*60000/bpm
  if(time_ms>duration*1000+300)throw Error()
  return {lane:c.lane,time_ms}
 }
 for(const e of data.slice(1)){
  if(e.type==='Single'){
   notes.push({...point(e),type:e.flick===true?'flick':'tap'});count++
  }else if(e.type==='Directional'&&['Left','Right'].includes(e.direction)){
   notes.push({...point(e),type:'slide',direction:e.direction.toLowerCase()});count++
  }else if(e.type==='Long'||e.type==='Slide'){
   if(!Array.isArray(e.connections)||e.connections.length<2||e.connections.length>512)throw Error()
   let last=-1
   const connections=e.connections.map(c=>{
    const p=point(c)
    if(p.time_ms<=last)throw Error()
    last=p.time_ms
    if(c.hidden===true)p.hidden=true
    else count++
    if(c.flick===true)p.flick=true
    return p
   })
   const head=connections[0],end=connections.at(-1)
   if(head.hidden||end.hidden)throw Error()
   notes.push({...head,type:'long',end_ms:end.time_ms,end_lane:end.lane,end_flick:!!end.flick,connections})
  }else throw Error()
 }
 notes.sort((a,b)=>a.time_ms-b.time_ms||a.lane-b.lane)
 return {notes,meta:{bpm,offset_ms:0,bar_start_mod:0,difficulty:'JSON',duration_ms:duration*1000,judgement_points:count,objects:notes.length}}
}
