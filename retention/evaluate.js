'use strict';
const G=require('../engine');
const fs=require('fs');
const conditions=['standard','fifth','third','seventh','ninth'];
const orders=[[2,0,1],[1,2,0],[0,1,2]];
const probes=[[115,145],[345,225]];
function rng(seed){let s=seed>>>0;return ()=>((s=(Math.imul(s,1664525)+1013904223)>>>0)+.5)/4294967296}
function episode(seed,condition){
  const s=G.scene(seed,orders[seed%3],condition==='fifth'?true:condition==='third'?2:false);
  if(condition==='seventh'||condition==='ninth'){
    const h=condition==='seventh'?7:9,plant=s.plant;
    s.plant=q=>plant(q).map((v,i)=>v+.075*(i?Math.cos(h*q[1]):Math.sin(h*q[0])));
  }
  const context=G.run(s,'fixed').cal.flatMap(({command,observed})=>[...command,...G.ik(observed,G.student).map((v,i)=>v-command[i])]);
  return {s,context,points:[...s.targets.flat(),...probes]};
}
function inputs(n,start,nconditions){
  return conditions.slice(0,nconditions).flatMap(c=>Array.from({length:n},(_,i)=>{
    const {context,points}=episode(start+i,c);
    return points.map(pt=>[...context,...G.ik(pt,G.student)]);
  }));
}
function score(predictions,n,start,nconditions){
  if(predictions.length!==n*nconditions||predictions.some(p=>p.length!==8||p.some(q=>q.length!==2||!q.every(Number.isFinite))))throw Error('Invalid predictions');
  let index=0;
  return conditions.slice(0,nconditions).map(condition=>{
    const r={condition,tasks:n,solved:0,executed:0,verified_solved:0,failed:0,abstained:0,unnecessary_abstention:0,mean_mm:0,probes_per_scene:8};
    for(let i=0;i<n;i++){
      const seed=start+i,{s,points}=episode(seed,condition),u=rng(seed^0x9e3779b9),correction=predictions[index++];
      const positions=points.map((pt,k)=>G.fk(s.plant(G.ik(pt,G.student).map((v,j)=>v+correction[k][j])),G.student)[1]);
      const errors=positions.slice(0,6).map((p,k)=>G.dist(p,points[k]));
      const pass=positions.slice(6).every((p,k)=>G.dist(p.map(v=>v+3*(u()-.5)),probes[k])<=5);
      const success=errors.every(e=>e<=10);
      r.solved+=Number(success);r.mean_mm+=errors.reduce((a,b)=>a+b,0)/6/n;
      if(pass){r.executed++;r.verified_solved+=Number(success);r.failed+=Number(!success)}
      else{r.abstained++;r.unnecessary_abstention+=Number(success)}
    }
    return r;
  });
}
if(require.main===module){
  const mode=process.argv[2],n=Number(process.argv[3]),start=Number(process.argv[4]),nc=Number(process.argv[5]);
  if(!Number.isInteger(n)||n<1||n>1000||!Number.isSafeInteger(start)||![4,5].includes(nc))throw Error('Invalid arguments');
  console.log(JSON.stringify(mode==='inputs'?inputs(n,start,nc):mode==='score'?score(JSON.parse(fs.readFileSync(0,'utf8')),n,start,nc):null));
}
module.exports={inputs,score};
