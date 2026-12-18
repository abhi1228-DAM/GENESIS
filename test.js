const assert = require('node:assert/strict');
const G = require('./engine');
for(const stress of [false,true,2]) {
  for(let seed=1;seed<=100;seed++) {
    const s=G.scene(seed,undefined,stress);
    const trial=G.run(s,'active');
    assert.deepEqual(trial,G.run(s,'active'));
    assert.equal(new Set(trial.cal.map(v=>v.command.join(','))).size,6);
    assert.deepEqual(trial.cal.slice(0,3),G.run(s,'active',3).cal);
    assert.deepEqual(G.run(s,'active',0).movements,G.run(s,'geo').movements);
    assert(Number.isFinite(trial.mean));
  }
}
assert.deepEqual(G.benchmark(200,50000),require('./benchmark.json'));
console.log('300 adaptive trials and benchmark reproducibility passed');
