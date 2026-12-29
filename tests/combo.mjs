import {createCombo} from '../website/combo.js'
import assert from 'node:assert/strict'

const score=createCombo()
const hold={time_ms:750}
const a={ms:400,k:'slide'},b={ms:400,k:'slide'},c={ms:1100,k:'tap'}
const head={ms:750,k:'long',parent:hold}
const bend={ms:1200,k:'long',parent:hold,node:true}
const tail={ms:1900,k:'flick',parent:hold,tail:true}
hold.points=[head,bend,tail]
const chart=[a,b,head,c,bend,tail]
function play(h){return score.accept(h,h.ms,1)}
score.reset(chart)
assert(play(b)&&play(a))
assert.equal(score.current,2)
assert(!play(a))
assert(play(head)&&play(c)&&play(bend)&&play(tail))
score.finish()
assert.equal(score.best,6)
assert.equal(score.misses,0)
assert.equal(score.hits,score.total)
score.reset(chart)
play(a);score.advance(541,1)
assert.equal(score.current,0)
assert.equal(score.misses,1)
play(head)
score.miss(tail)
assert.equal(score.current,0)
assert.equal(score.misses,3)
play(c);score.advance(2400,1)
assert.equal(score.current,1)
assert(!play(tail))
score.reset(chart,850,true)
assert.equal(score.total,1)
assert(!play(tail))
assert(play(c))
score.finish()
assert(score.partial&&score.finished&&score.hits===score.total)
score.reset(chart)
score.advance(480,.5)
assert.equal(score.misses,2)
assert.equal(score.best,0)
console.log('Paired input, duplicate events, dropped holds, partial runs and speed-scaled windows passed.')
