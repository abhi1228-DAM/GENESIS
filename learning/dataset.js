'use strict';
const G = require('../engine');
const fs = require('fs');
const orders = [[2,0,1],[1,2,0],[0,1,2]];
const modes = [false,true,2];

function episode(seed, stress, order) {
  const s = G.scene(seed, order, stress);
  const fixed = G.run(s,'fixed');
  const context = fixed.cal.flatMap(({command,observed}) => {
    const measured = G.ik(observed,G.student);
    return [...command,...measured.map((v,i)=>v-command[i])];
  });
  const goals = s.targets.flat().map(pt=>G.ik(pt,G.student));
  return {s, fixed, context, goals};
}
function oracle(s, goal) {
  let q = [...goal];
  for(let j=0;j<80;j++) {
    const actual = s.plant(q);
    q = q.map((v,i)=>v+goal[i]-actual[i]);
  }
  if(G.dist(s.plant(q),goal)>1e-6) throw Error('Oracle convergence failure');
  return q.map((v,i)=>v-goal[i]);
}
function data(n) {
  const train=[], test=[];
  for(let i=0;i<n;i++) {
    const e=episode(100000+i,!!(i%2),orders[i%3]);
    for(const g of e.goals) train.push([[...e.context,...g],oracle(e.s,g)]);
  }
  for(const stress of modes) for(let i=0;i<200;i++) {
    const e=episode(50000+i,stress,orders[i%3]);
    for(const g of e.goals) test.push([...e.context,...g]);
  }
  return {train,test};
}
function evaluate(predictions) {
  if(predictions.length!==3600 || predictions.some(p=>p.length!==2||!p.every(Number.isFinite))) throw Error('Invalid predictions');
  let index=0;
  return modes.map(stress=>{
    const results={stress, tasks:200, neural:{solved:0,mean:0},fixed:{solved:0,mean:0},active:{solved:0,mean:0}};
    for(let i=0;i<200;i++){
      const e=episode(50000+i,stress,orders[i%3]);
      const errors=e.goals.map((g,k)=>{
        const correction=predictions[index++];
        const q=g.map((v,j)=>v+correction[j]);
        return G.dist(G.fk(e.s.plant(q),G.student)[1],e.s.targets.flat()[k]);
      });
      results.neural.solved+=Number(errors.every(x=>x<=10));
      results.neural.mean+=errors.reduce((a,b)=>a+b,0)/6/200;
      const active=G.run(e.s,'active');
      for(const [name,result] of [['fixed',e.fixed],['active',active]]){
        results[name].solved+=Number(result.score===3);
        results[name].mean+=result.mean/200;
      }
    }
    return results;
  });
}
if(require.main===module){
  if(process.argv[2]==='data') {
    const n=Number(process.argv[3]||1200);
    if(!Number.isInteger(n)||n<10||n>10000)throw Error('Invalid episode count');
    process.stdout.write(JSON.stringify(data(n)));
  } else if(process.argv[2]==='evaluate'){
    process.stdout.write(JSON.stringify(evaluate(JSON.parse(fs.readFileSync(0,'utf8')))));
  } else throw Error('Use data or evaluate');
}
module.exports={data,evaluate};
