'use strict';
const assert=require('node:assert/strict');
const {benchmark,run}=require('./benchmark');
const predict=(_context,q)=>q;
const a=benchmark(predict,10,70000);
assert.deepEqual(a,benchmark(predict,10,70000));
for(const r of a){
  assert.equal(r.executed+r.abstained,r.tasks);
  assert.equal(r.solved+r.failed,r.executed);
  assert.equal(r.baseline_solved+r.baseline_failed,r.tasks);
  assert(r.recalibrated<=r.initial_rejected);
  assert(r.mean_probes>=8-1e-9 && r.mean_probes<=16+1e-9);
}
for(const condition of ['standard','fifth','third','seventh']){
  const r=run(70000,condition,predict,[2,0,1]);
  assert.equal(r.final===null,!r.executed);
  assert.equal(r.probes,r.first.every(e=>e<=5)?8:16);
  if(r.executed)assert(r.verification.every(e=>e<=5));
}
console.log('Verification protocol: deterministic accounting, gating and probe budget passed');
