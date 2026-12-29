// No audio or network required. Test the phrase planner on fixed controls.
import assert from 'node:assert/strict'
import {challengePlan} from '../website/challenge.js'
import {readPhrases} from '../website/phrases.js'

function timeline(levels,difficulty,tier,density=1){
 const recipe={difficulty,tier,sections:[{id:0,focus:'melody',density}]}
 const track={grid:{bpm:160},summary:{duration:levels.length*1.5,sections:[{energy:.77,onsets_per_s:6}]},raw:[]}
 for(const [bar,a] of levels.entries()){
  for(let phase=0;phase<16;phase++){
   const tick=bar*16+phase
   track.raw.push({bar,phase,tick,s:tick*.09375,id:0,level:a,v:a*(phase%2?.58:1.12),
    floor:.7*a,bright:.43*a,voice:.48,turn:phase%4===0?.4:0,drum:.42*a,sustain:.56})
  }
 }
 return [...challengePlan(track,recipe,readPhrases(track,recipe)).values()]
}
for(const d of ['EXPERT','SPECIAL'])for(const tier of ['mid','high']){
 const uniform=Array(24).fill(.85)
 assert(timeline(uniform,d,tier).every(b=>!b.burst&&!b.rest))
 const single=uniform.slice()
 single[9]=1.3
 const levels=[.56,.56,.55,.66,.69,.86,1,1.15,1.12,1.13,1.04,.75,.53,.52,.50,.47,.74,.90,1.05,1.2,1.17,1.11,.83,.55]
 const bars=timeline(levels,d,tier)
 assert(bars.slice(6,11).some(b=>b.burst))
 assert(bars.slice(18,22).some(b=>b.burst))
 assert(bars.slice(12,16).every(b=>b.rest&&!b.burst))
 assert(!bars[0].burst)
 assert(timeline(levels,d,tier,.75).every(b=>!b.burst))
 let streak=0
 for(const b of bars){
  streak=b.burst?streak+1:0
  assert(streak<=(tier==='mid'?3:4))
 }
 assert(timeline(single,d,tier).filter(b=>b.burst).length<=1,'a single accent expanded to a whole peak')
 console.log(d,tier,bars.map(a=>a.burst?'*':a.rest?'_':a.build?'+':'.').join(''))
}
