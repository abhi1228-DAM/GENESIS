'use strict';
const assert=require('node:assert/strict');
const D=require('./data');
const a=D.experiences(2);
assert.deepEqual(a,D.experiences(2));
assert.equal(a.length,4);
for(const s of a){
  assert.equal(s.rows.length,12);
  for(const [x,y] of s.rows){assert.equal(x.length,26);assert.equal(y.length,2);assert(x.concat(y).every(Number.isFinite))}
}
const x=D.inputs(2,83000);
assert.equal(x.length,60);
const result=D.score(x.map(()=>[0,0]),2,83000);
assert.equal(result.length,5);
for(const r of result){assert(r.solved>=0&&r.solved<=2&&Number.isFinite(r.mean_error_mm))}
console.log('Continual learning: deterministic experience stream, shape and scoring tests passed');
