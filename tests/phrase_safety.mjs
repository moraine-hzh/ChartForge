// Regressions for arbitrary BPM, quiet sections and external arrangements.
import assert from 'node:assert/strict'
import {readFileSync} from 'node:fs'
import {analyze} from '../website/listen.js'
import {generate} from '../website/map.js'
import {readPhrases} from '../website/phrases.js'
import {readScore} from '../website/score.js'

let checked=0,points=0,issues=0
function check(chart) {
 const {notes,bestdori,meta}=chart
 const hands=[-1,-1],events=new Map(),recovery=[-1,-1]
 for(const n of notes){
  const h=n.hand
  assert(n.time_ms>hands[h])
  hands[h]=n.end_ms??n.time_ms
  assert(n.time_ms>=recovery[h]-.0001,'no time to recover')
  if(n.type==='flick'||n.type==='slide'||n.end_flick)recovery[h]=hands[h]+180
  for(const c of (n.connections||(n.type==='long'?[n,{time_ms:n.end_ms,lane:n.end_lane}]:[n]))){
   if(c.hidden)continue
   const k=Math.round(c.time_ms*1000)
   if(!events.has(k))events.set(k,[])
   events.get(k).push(h)
   assert(c.lane>=0&&c.lane<=6)
  }
 }
 let prior,prev,count=0
 for(const [k,g] of [...events].sort((a,b)=>a[0]-b[0])){
  assert(g.length<=2&&g.length===new Set(g).size)
  if(prior!==undefined&&(k-prior)/1000<=Math.max(125,15060/meta.bpm)){
   assert(g.length===1&&prev.length===1&&prev[0]!==g[0],'rapid conflict at '+k/1000)
  }
  prior=k;prev=g;count+=g.length
 }
 assert.equal(count,meta.judgement_points)
 assert.equal(readScore(bestdori,meta.duration_ms/1e3).meta.judgement_points,count)
 checked++;points+=count
}
for(const file of process.argv.slice(2)){
 const buf=readFileSync(file)
 const samples=new Float32Array(buf.buffer,buf.byteOffset,Math.min(buf.length/4,240000))
 for(const bpm of [60,72,112,119.99,120,121,146,166.667,180,200,214,215,225,239,240,250]){
  const track=analyze(samples,12000,bpm)
  for(const difficulty of ['EXPERT','SPECIAL']){
   for(const tier of ['low','mid','high']){
    const recipe={difficulty,tier,sections:track.summary.sections.map(({id})=>({
      id,focus:id%2?'sustain':'rhythm',pattern:id%2?'10101010':'11101101',density:id%2?.8:1.25}))}
    try{check(generate(track,recipe))}
    catch(e){if(++issues<14)console.error(file,bpm,difficulty,tier,e.message)}
   }
  }
 }
}
const sparse={grid:{bpm:160},raw:Array.from({length:48},(_,i)=>({
 tick:i,bar:i>>4,phase:i%16,v:i%8===0?1.8:.04,level:.12,drum:.1}))}
for(const p of readPhrases(sparse,{difficulty:'SPECIAL',tier:'high'}).values())assert.equal(p.emphasis,0)
console.log({checked,points,issues})
assert.equal(issues,0)
