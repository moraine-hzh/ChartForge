// Trial state is independent of the audio scheduler and rendering cadence.
// Input is sorted by audio time and contains visible judgement points only.
export function createCombo(){
 const handled=new Set()
 let sequence=[],cursor=0
 const score={handled,current:0,best:0,hits:0,misses:0,total:0,partial:false,finished:false}
 function reset(points,from=0,partial=false){
  sequence=points;cursor=0;handled.clear()
  Object.assign(score,{current:0,best:0,hits:0,misses:0,total:points.length,partial,finished:false})
  if(partial){
   // Starting midway through a hold cannot require a head before the seek.
   for(const h of points)if((h.parent?.time_ms??h.ms)<from-.001){
    handled.add(h);score.total--
   }
  }
 }
 function miss(h){
  if(handled.has(h))return
  score.current=0
  // Losing the head or a checkpoint invalidates the rest of this hold once.
  // It must not repeatedly break a new streak on the free hand.
  for(const point of h.parent?.points||[h]){
   if(!handled.has(point)){handled.add(point);score.misses++}
  }
 }
 function advance(ms,speed){
  while(cursor<sequence.length){
   const h=sequence[cursor]
   if(handled.has(h)){cursor++;continue}
   const window=h.node||h.tail||h.k==='slide'||h.k==='flick'?140:115
   if(ms-h.ms<=window*speed)break
   miss(h);cursor++
  }
 }
 function accept(h,ms,speed){
  if(score.finished||handled.has(h))return false
  advance(ms,speed)
  if(handled.has(h))return false
  handled.add(h);score.hits++;score.current++
  score.best=Math.max(score.best,score.current)
  return true
 }
 function finish(){
  if(score.finished)return
  for(;cursor<sequence.length;cursor++)miss(sequence[cursor])
  score.finished=true
 }
 return Object.assign(score,{reset,advance,accept,miss,finish})
}
