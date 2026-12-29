// Isolated frequency sweeps for the detector. No instrument samples needed.
import assert from 'node:assert/strict'
import {analyze} from '../website/listen.js'
import {generate} from '../website/map.js'
import {readScore} from '../website/score.js'
for(const type of ['rise','return','vibrato','pulse','jump']){
 const pcm=new Float32Array(12000*6)
 let phase=0
 for(let i=0;i<pcm.length;i++){
  const t=i/12000
  const sweep=type==='jump'?Number(t>1.9):type==='rise'||type==='return'?Math.max(0,Math.min(1,(t-1.6)/.53,type==='return'?(3.5-t)/.48:1)):0
  phase+=2*Math.PI*426*2**((2.4*sweep+.16*Math.sin(t*33))/12)/12000
  const v=t>1&&t<4?Math.min(1,(t-1)*15,(4-t)*10):0
  pcm[i]=(type==='pulse'?0:.4*v*(Math.sin(phase)+.34*Math.sin(2*phase)))+.24*Math.exp(-38*(t%.25))*Math.sin(2*Math.PI*83*t)
 }
 const input=analyze(pcm,12000,120)
 const yes=type==='rise'||type==='return'
 console.log(type,input.bends.map(b=>[b.start,b.peak,b.high,b.fall,b.end,b.amount].map(a=>a?.toFixed(2))))
 assert.equal(input.bends.length,Number(yes))
 for(const difficulty of ['EXPERT','SPECIAL'])for(const tier of ['low','mid','high']){
  const out=generate(input,{tier,difficulty,sections:[]})
  const bends=out.notes.filter(n=>n.bend)
  assert.equal(bends.length,Number(yes))
  if(!yes)continue
  const n=bends[0],path=n.connections.filter(c=>!c.hidden)
  assert(n.end_ms-n.time_ms>2600)
  assert(Math.max(...path.map(c=>c.lane))>n.lane)
  assert.equal(n.end_lane===n.lane,type==='return')
  assert.equal(out.meta.judgement_points,readScore(out.bestdori,6).meta.judgement_points)
 }
}
