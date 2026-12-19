'use strict';
// Simulation-only experience stream. Learning labels come from noisy measurements.
const G=require('../engine');
const fs=require('fs');
const stages=['standard','fifth','third','seventh'];
const conditions=[...stages,'ninth'];
const orders=[[2,0,1],[1,2,0],[0,1,2]];
function rng(seed){let s=seed>>>0;return ()=>((s=(Math.imul(s,1664525)+1013904223)>>>0)+.5)/4294967296}
function scene(seed,condition){
  const s=G.scene(seed,orders[seed%3],condition==='fifth'?true:condition==='third'?2:false);
  if(condition==='seventh'||condition==='ninth'){
    const h=condition==='seventh'?7:9,plant=s.plant;
    s.plant=q=>plant(q).map((v,i)=>v+.075*(i?Math.cos(h*q[1]):Math.sin(h*q[0])));
  }
  return s;
}
function episode(seed,condition){
  const s=scene(seed,condition),fixed=G.run(s,'fixed');
  const context=fixed.cal.flatMap(({command,observed})=>[...command,...G.ik(observed,G.student).map((v,i)=>v-command[i])]);
  return {s,context};
}
function experiences(n){
  return stages.map((condition,k)=>{
    const rows=[];
    for(let i=0;i<n;i++){
      const seed=200000+k*10000+i,{s,context}=episode(seed,condition);
      const u=rng(seed^0x51f15e);
      for(let j=0;j<6;j++){
        const command=G.ik([100+250*u(),110+135*u()],G.student);
        const observed=G.fk(s.plant(command),G.student)[1].map(x=>x+3*(u()-.5));
        const measured=G.ik(observed,G.student);
        rows.push([[...context,...measured],command.map((v,i)=>v-measured[i])]);
      }
    }
    return {condition,rows};
  });
}
function inputs(n,start){
  return conditions.flatMap(c=>Array.from({length:n},(_,i)=>{
    const {s,context}=episode(start+i,c);
    return s.targets.flat().map(pt=>[...context,...G.ik(pt,G.student)]);
  }).flat());
}
function score(predictions,n,start){
  if(predictions.length!==conditions.length*n*6||predictions.some(p=>p.length!==2||!p.every(Number.isFinite)))throw Error('Invalid prediction array');
  let index=0;
  return conditions.map(condition=>{
    let solved=0,sum=0;
    for(let i=0;i<n;i++){
      const {s}=episode(start+i,condition);
      const errors=s.targets.flat().map(pt=>{
        const goal=G.ik(pt,G.student),p=predictions[index++];
        return G.dist(pt,G.fk(s.plant(goal.map((v,j)=>v+p[j])),G.student)[1]);
      });
      solved+=Number(errors.every(e=>e<=10));sum+=errors.reduce((a,b)=>a+b,0);
    }
    return {condition,tasks:n,solved,mean_error_mm:sum/(n*6)};
  });
}
if(require.main===module){
  const mode=process.argv[2],n=Number(process.argv[3]),start=Number(process.argv[4]||83000);
  if(!Number.isInteger(n)||n<1||n>1000||!Number.isSafeInteger(start))throw Error('Invalid arguments');
  const r=mode==='train'?experiences(n):mode==='inputs'?inputs(n,start):mode==='score'?score(JSON.parse(fs.readFileSync(0,'utf8')),n,start):null;
  if(!r)throw Error('Invalid mode');
  console.log(JSON.stringify(r));
}
module.exports={experiences,inputs,score};
