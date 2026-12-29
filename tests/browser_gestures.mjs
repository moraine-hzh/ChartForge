// From chartforge-full run node tests/browser_gestures.mjs [12-kHz-mono-float32.pcm ...]
// No publishing or network. Use the supplied demo chart for the no-argument check.
import assert from 'node:assert/strict'
import {readFileSync} from 'node:fs'
import {analyze} from '../website/listen.js'
import {generate} from '../website/map.js'
import {readScore} from '../website/score.js'

function validate({notes,meta,bestdori}){
 const groups=new Map()
 const free=[-1,-1]
 const add=(n,time,role)=>{
  const k=Math.round(time*1000)
  if(!groups.has(k))groups.set(k,[])
  groups.get(k).push({...n,type:role})
 }
 let turns=0,tail=0
 for(const n of notes){
  assert(n.time_ms>free[n.hand])
  free[n.hand]=n.end_ms??n.time_ms
  assert(n.lane>=0&&n.lane<=6)
  assert(n.time_ms>=0&&free[n.hand]<=meta.duration_ms)
  add(n,n.time_ms,n.type)
  if(n.type==='slide')assert.equal(meta.difficulty,'SPECIAL')
  if(n.type==='long'){
   add(n,n.end_ms,'release')
   tail+=Number(!!n.end_flick)
   const path=n.connections||[]
   for(const [i,c] of path.entries()){
    if(i)assert(c.time_ms>path[i-1].time_ms)
    if(i&&i<path.length-1&&!c.hidden){turns++;add(n,c.time_ms,'turn')}
    if(c.hidden)assert.equal(meta.difficulty,'SPECIAL')
   }
  }
 }
 const ts=[...groups.keys()].sort((a,b)=>a-b)
 let rapid=0,pair=0,pink=0,count=0
 for(const [i,t] of ts.entries()){
  const g=groups.get(t)
  count+=g.length
  assert(g.length<=2)
  if(g.length===2){
   assert.notEqual(g[0].hand,g[1].hand)
   if(g.every(n=>n.type==='slide')){
    pair++
    assert.deepEqual(g.map(n=>n.direction),['left','right'])
    assert(g[1].lane-g[0].lane>=3)
   }
   if(g.every(n=>n.type==='flick'))pink++
  }
  if(i&&(t-ts[i-1])/1000<=Math.max(125,15060/meta.bpm)){
   rapid++
   const last=groups.get(ts[i-1])
   assert.equal(g.length+last.length,2)
   assert.notEqual(g[0].hand,last[0].hand)
  }
 }
 const decoded=readScore(bestdori,meta.duration_ms/1000)
 assert.equal(decoded.meta.judgement_points,count)
 assert.equal(count,meta.judgement_points)
 assert.equal(decoded.notes.filter(n=>n.end_flick).length,tail)
 assert.equal(pair+pink,meta.paired)
 return {count,rapid,pair,pink,turns,tail}
}
const sample=JSON.parse(readFileSync(new URL('../website/orbit.json',import.meta.url),'utf8'))
const demo=validate(sample)
assert(demo.pair&&demo.pink&&demo.turns&&demo.tail)
console.log('Demo',demo)
let scores=0,runs=0
for(const file of process.argv.slice(2)){
 const data=readFileSync(file)
 const pcm=new Float32Array(data.buffer,data.byteOffset,data.byteLength/4)
 const song=analyze(pcm)
 for(const difficulty of ['EASY','NORMAL','HARD','EXPERT','SPECIAL']){
  let last=0
  for(const tier of ['EXPERT','SPECIAL'].includes(difficulty)?['low','mid','high']:[null]){
   const plan={difficulty,tier,sections:[]}
   const output=generate(song,plan)
   const check=validate(output)
   assert(check.count>last)
   last=check.count
   runs+=check.rapid;scores++
   if(tier==='mid')assert.deepEqual(output.bestdori,generate(song,plan).bestdori)
  }
 }
}
console.log('Generated charts',scores,'rapid adjacent events',runs)
